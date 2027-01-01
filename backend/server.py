"""LLM Lab API server. Run:  .venv/bin/python backend/server.py"""
from __future__ import annotations

import asyncio
import base64
import contextvars
import copy
import functools
import gc
import hashlib
import json
import math
import os
import re
import secrets
import sys
import threading
import time
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import unquote, urlparse

import torch
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, str(Path(__file__).parent))
from lab.analysis import Analysis  # noqa: E402
from lab.control import (  # noqa: E402
    BookmarkRequest,
    BranchRequest,
    BranchResumeRequest,
    BreakpointRequest,
    CacheApplyRequest,
    CachePreviewRequest,
    CancelRequest,
    CircuitJobRequest,
    CircuitJobResumeRequest,
    CircuitJobStartRequest,
    CloseRequest,
    ControlError,
    ControlManager,
    ControlResult,
    EditApplyRequest,
    EditPreviewRequest,
    EditRedoRequest,
    EditResetRequest,
    EditRunRequest,
    EditStepRequest,
    EditUndoRequest,
    EmbeddingApplyRequest,
    EmbeddingPreviewRequest,
    Geometry3DBasisRequest,
    Geometry3DDistanceRequest,
    Geometry3DEditApplyRequest,
    Geometry3DEditPreviewRequest,
    Geometry3DNeighborsRequest,
    Geometry3DRequest,
    Geometry3DSearchRequest,
    HistoryRequest,
    MixApplyRequest,
    MixPreviewRequest,
    Memory3DRequest,
    MlpApplyRequest,
    MlpPreviewRequest,
    NormApplyRequest,
    NormPreviewRequest,
    PositionApplyRequest,
    PositionPreviewRequest,
    QkvApplyRequest,
    QkvPreviewRequest,
    PauseRequest,
    ReadoutApplyRequest,
    ReadoutPreviewRequest,
    RunUntilRequest,
    SamplingApplyNextRequest,
    SamplingApplyRequest,
    SamplingPreviewRequest,
    SamplingRestoreLiveRequest,
    ScoresApplyRequest,
    ScoresPreviewRequest,
    SearchConfigureRequest,
    SearchForkRequest,
    SearchJobRequest,
    SearchJobStartRequest,
    SearchPhaseRequest,
    SearchRestoreRequest,
    SearchStepRequest,
    SeekRequest,
    StartRequest,
    StatusRequest,
    StepRequest,
    SurgeryApplyRequest,
    SurgeryPreviewRequest,
    TensorChartRequest,
    TensorDescribeRequest,
    TensorSliceRequest,
    VolumeCompareRequest,
    VolumeGraphRequest,
    VolumeRequest,
    VolumeScalarRequest,
    TextApplyRequest,
    TextPreviewRequest,
    Attention3DRequest,
    WeightsApplyRequest,
    WeightsPreviewRequest,
    error_body as control_error_body,
)
from lab import embeddings as EMBMOD  # noqa: E402
from lab import norms as NORMMOD  # noqa: E402
from lab import position as POSMOD  # noqa: E402
from lab import mix as MIXMOD  # noqa: E402
from lab import mlp as MLPMOD  # noqa: E402
from lab import qkv as QKVMOD  # noqa: E402
from lab import readout as READOUTMOD  # noqa: E402
from lab import sampling as SAMPLINGMOD  # noqa: E402
from lab import cache as CACHEMOD  # noqa: E402
from lab import context as CONTEXTMOD  # noqa: E402
from lab import weights as WEIGHTMOD  # noqa: E402
from lab import surgery as SURGERYMOD  # noqa: E402
from lab import memory3d as MEMORYMOD  # noqa: E402
from lab import scores as SCOREMOD  # noqa: E402
from lab import text as T  # noqa: E402
from lab import notebook as NB  # noqa: E402
from lab import workspace as WSMOD  # noqa: E402
from lab import registry as REGMOD  # noqa: E402
from lab import builder as BUILDERMOD  # noqa: E402
from lab import moe as MOEMOD  # noqa: E402
from lab import cross as CROSSMOD  # noqa: E402
from lab import state as STATEMOD  # noqa: E402
from lab import compare as COMPAREMOD  # noqa: E402
from lab import corpus as CORPUSMOD  # noqa: E402
from lab import vocab as VOCABMOD  # noqa: E402
from lab import batch as BATCHMOD  # noqa: E402
from lab import loss as LOSSMOD  # noqa: E402
from lab import backward as BACKMOD  # noqa: E402
from lab import optimizer as OPTMOD  # noqa: E402
from lab import fit as FITMOD  # noqa: E402
from lab import scratch as SCRATCHMOD  # noqa: E402
from lab import checkpoint as CHECKPOINTMOD  # noqa: E402
from lab import evaluation as EVALMOD  # noqa: E402
from lab import adapt as ADAPTMOD  # noqa: E402
from lab import preference as PREFMOD  # noqa: E402
from lab import distill as DISTMOD  # noqa: E402
from lab import speculate as SPECMOD  # noqa: E402
from lab import structured as STRUCTMOD  # noqa: E402
from lab import retrieval as RETRIEVALMOD  # noqa: E402
from lab import multimodal as MULTIMODALMOD  # noqa: E402
from lab import runtime as RUNTIMEMOD  # noqa: E402
from lab import features as FEATURESMOD  # noqa: E402
from lab import lessons as LESSONSMOD  # noqa: E402
from lab import memory as MEMMOD  # noqa: E402
from lab.model import ACTIVATIONS, Model  # noqa: E402
from lab.sampler import DEFAULT_SAMPLER, STAGES  # noqa: E402
from lab.session import Session  # noqa: E402
from lab.tokenizer import Tok  # noqa: E402
from lab.weights import Weights  # noqa: E402
from lab.surgery import SurgeryManager  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.environ.get("LAB_MODEL", ROOT / "models" / "SmolLM2-135M-Instruct"))
MODEL_REGISTRY = REGMOD.LocalModelRegistry(default_model_dir=MODEL_DIR)
if os.environ.get("LAB_THREADS"):
    torch.set_num_threads(int(os.environ["LAB_THREADS"]))
# Otherwise keep torch's own choice: one thread per real core (or OMP_NUM_THREADS).

# ---------------------------------------------------------- workspace isolation
# One server process owns many independent workspaces.  The legacy default
# workspace wraps the module-level runtime objects used by single-machine v1
# operation; additional browser tabs/clients get their own Model, Tok, Session,
# cache, managers, controls, sweeps and local file/notebook roots.  Request code
# resolves these per-request through context-local proxies (never by swapping
# module globals across threads).
WORKSPACE_COOKIE = "glassbox_workspace"
WORKSPACE_HEADER = "x-lab-workspace"
WORKSPACE_TTL = WSMOD.env_float("LAB_WORKSPACE_TTL", 3600.0, minimum=0.0)
MAX_WORKSPACES = WSMOD.env_int("LAB_MAX_WORKSPACES", 8, minimum=1)
# An open page asks for something every 15 seconds, and a hidden one about once a minute. A workspace silent for this
# long belongs to a page that is gone or asleep, so its place may go to somebody else.
WORKSPACE_SILENCE = WSMOD.env_float("LAB_WORKSPACE_SILENCE", 300.0, minimum=0.0)
# A page that said goodbye on pagehide has its place freed after this shorter grace; never longer than WORKSPACE_SILENCE.
WORKSPACE_LEAVE_GRACE = WSMOD.env_float("LAB_WORKSPACE_LEAVE_GRACE", 30.0, minimum=0.0)
# Silent workspaces with unsaved changes stay in memory beside the open places, up to this many.
MAX_KEPT_WORKSPACES = WSMOD.env_int("LAB_MAX_KEPT_WORKSPACES", 8, minimum=0)
KEEP_FREE_BYTES = WSMOD.env_int("LAB_KEEP_FREE_BYTES", 2 * 1024 * 1024 * 1024, minimum=0)
# Opening any other place needs this much, so a server that is short of memory refuses instead of being stopped.
LEAST_FREE_BYTES = min(KEEP_FREE_BYTES, 512 * 1024 * 1024)
FULL_RETRY_SECONDS = 5  # as often as a waiting page asks
MAX_REQUEST_BYTES = WSMOD.env_int("LAB_MAX_REQUEST_BYTES", 64 * 1024 * 1024, minimum=1024)
LEGACY_NOTEBOOK_DIR = Path(os.environ.get("LAB_NOTEBOOK_DIR") or (ROOT / "notebook-data"))


def _workspace_data_root() -> Path:
    raw = os.environ.get("LAB_WORKSPACE_DIR")
    if raw:
        return Path(raw)
    nb = os.environ.get("LAB_NOTEBOOK_DIR")
    if nb:
        return Path(nb) / "workspaces"
    return ROOT / "workspace-data"


WORKSPACE_DATA_ROOT = _workspace_data_root()
OWNERS_ROOT = WORKSPACE_DATA_ROOT / "owners"
OWNER_COOKIE = "glassbox_owner"
OWNER_COOKIE_MAX_AGE = 365 * 24 * 60 * 60
OWNER_SCHEMA = WSMOD.OWNER_SCHEMA
OWNER_VERSION = WSMOD.OWNER_VERSION
ALLOW_LAN = str(os.environ.get("LAB_ALLOW_LAN", "")).strip().lower() in ("1", "true", "yes", "on")
TRUSTED_ORIGINS = {
    x.strip().rstrip("/").lower()
    for x in str(os.environ.get("LAB_ALLOWED_ORIGINS", "")).split(",")
    if x.strip()
}


def _control_manager(session: Any) -> Any:
    return ControlManager(
        session,
        default_lease_seconds=float(os.environ.get("LAB_CONTROL_LEASE", "30")),
        max_history_events=int(os.environ.get("LAB_HISTORY_MAX_EVENTS", "2048")),
        max_checkpoints=int(os.environ.get("LAB_HISTORY_MAX_CHECKPOINTS", "12")),
        max_history_bytes=int(os.environ.get("LAB_HISTORY_MAX_BYTES", str(64 * 1024 * 1024))),
    )


def _notebook_limits() -> dict[str, int]:
    return {
        "max_records": WSMOD.env_int("LAB_MAX_RECORDS", NB.DEFAULT_MAX_RECORDS, minimum=1),
        "max_record_bytes": WSMOD.env_int("LAB_MAX_RECORD_BYTES", NB.DEFAULT_MAX_RECORD_BYTES, minimum=1024),
        "max_manifest_bytes": WSMOD.env_int("LAB_MAX_MANIFEST_BYTES", NB.DEFAULT_MAX_MANIFEST_BYTES, minimum=1024),
        "max_weights_bytes": WSMOD.env_int("LAB_MAX_WEIGHTS_BYTES", NB.DEFAULT_MAX_WEIGHTS_BYTES, minimum=1024),
    }


class Runtime:
    """All mutable live state owned by one workspace runtime."""

    def __init__(
        self,
        workspace_id: str,
        *,
        model: Any,
        tok: Any,
        S: Any,
        A: Any,
        Wt: Any,
        SURGERY: Any,
        ctl: Any,
        TXT: Any,
        EMB: Any,
        NORM: Any,
        QKV: Any,
        POS: Any,
        SCORES: Any,
        MIX: Any,
        MLP: Any,
        READOUT: Any,
        SAMPLING: Any,
        CACHE: Any,
        files: Any,
        notebook_dir: Path,
        legacy: bool = False,
        model_revision: int = 1,
        model_id: str | None = None,
        model_info: dict[str, Any] | None = None,
        model_state: str = "loaded",
    ):
        self.workspace_id = workspace_id
        self.legacy = bool(legacy)
        self.model = model
        self.tok = tok
        self.S = S
        self.A = A
        self.Wt = Wt
        self.SURGERY = SURGERY
        self.ctl = ctl
        self.TXT = TXT
        self.EMB = EMB
        self.NORM = NORM
        self.QKV = QKV
        self.POS = POS
        self.SCORES = SCORES
        self.MIX = MIX
        self.MLP = MLP
        self.READOUT = READOUT
        self.SAMPLING = SAMPLING
        self.CACHE = CACHE
        self.files = files
        self.notebook_dir = Path(notebook_dir)
        self.model_revision = int(model_revision)
        self.model_id = model_id if model_id is not None else (getattr(model, "model_id", None) if model is not None else None)
        self.model_info = dict(model_info or {})
        self.model_state = "loaded" if model is not None else "unloaded"
        if model_state == "unloaded" or model is None:
            self.model_state = "unloaded"
        self.superseded = False
        self.cross_engine = None
        self.state_engine = None
        if S is not None:
            try:
                setattr(S, "model_revision", int(self.model_revision))
                setattr(S, "model_id", self.model_id)
            except Exception:
                pass
        if model is not None:
            try:
                setattr(model, "workspace_id", workspace_id)
                setattr(model, "model_revision", int(self.model_revision))
                setattr(model, "model_id", self.model_id)
            except Exception:
                pass
        self._notebook_lock = threading.RLock()
        self._notebook_key: Any = None
        self._notebook_mgr: Any = None

    def bind_owner(self, workspace_id: str, workspace_dir: Path) -> None:
        """Bind a fresh/prebuilt runtime to its tab workspace's durable private store."""
        self.workspace_id = workspace_id
        self.legacy = False
        self.files = WSMOD.WorkspaceFileStore(Path(workspace_dir) / "files")
        self.notebook_dir = Path(workspace_dir) / "notebook"
        with self._notebook_lock:
            mgr, self._notebook_mgr, self._notebook_key = self._notebook_mgr, None, None
        if mgr is not None:
            try:
                mgr.shutdown()
            except Exception:
                pass
        try:
            setattr(self.model, "workspace_id", workspace_id)
            if self.S is not None:
                setattr(self.S, "model_revision", int(self.model_revision))
                setattr(self.S, "model_id", self.model_id)
        except Exception:
            pass

    def notebook_manager(self) -> Any:
        """Lazy notebook manager keyed to this runtime's objects and owner store."""
        if self.model is None or self.S is None or self.tok is None:
            raise WSMOD.WorkspaceError(
                "unloaded", "no model is loaded in this workspace", status=409, reason="model_unloaded",
            )
        with self._notebook_lock:
            key = (
                id(self.S), id(self.model), id(self.tok), id(self.ctl), id(self.Wt),
                str(self.notebook_dir), self.workspace_id,
            )
            if self._notebook_key != key:
                limits = _notebook_limits()
                self._notebook_mgr = NB.NotebookManager(
                    self.S, self.model, self.tok,
                    control=self.ctl, weights=self.Wt,
                    store_dir=self.notebook_dir,
                    **limits,
                )
                self._notebook_key = key
            return self._notebook_mgr

    def shutdown(self) -> None:
        """Release live model/session/cache/control/sweep state; never touches durable owner data."""
        self.superseded = True
        try:
            if getattr(self, "cross_engine", None) is not None:
                self.cross_engine.close()
                self.cross_engine = None
        except Exception:
            pass
        try:
            if getattr(self, "state_engine", None) is not None:
                self.state_engine.close()
                self.state_engine = None
        except Exception:
            pass
        try:
            if self.S is not None:
                self.S.stop_flag = True
        except Exception:
            pass
        try:
            if self.ctl is not None:
                self.ctl.shutdown()
        except Exception:
            pass
        with self._notebook_lock:
            mgr, self._notebook_mgr, self._notebook_key = self._notebook_mgr, None, None
        if mgr is not None:
            try:
                mgr.shutdown()
            except Exception:
                pass
        try:
            if self.model is not None:
                POSMOD._PROBE_CACHE.pop(id(self.model), None)
        except Exception:
            pass


def _model_load_path() -> Path:
    try:
        ref = globals().get("_DEFAULT_RUNTIME")
        if ref is not None:
            p = getattr(getattr(ref, "model", None), "path", None)
            if p is not None and Path(p).is_dir() and (Path(p) / "config.json").is_file():
                return Path(p)
    except Exception:
        pass
    try:
        g_model = globals().get("model")
        if g_model is not None and not isinstance(g_model, _RuntimeProxy if "_RuntimeProxy" in globals() else object):
            p = getattr(g_model, "path", None)
            if p is not None and Path(p).is_dir() and (Path(p) / "config.json").is_file():
                return Path(p)
    except Exception:
        pass
    return MODEL_DIR


def _runtime_loaded(
    workspace_id: str,
    *,
    workspace_dir: Path,
    model: Any,
    tok: Any,
    model_info: dict[str, Any],
    model_revision: int = 1,
    legacy: bool = False,
) -> Runtime:
    s = Session(model, tok)
    return Runtime(
        workspace_id,
        model=model, tok=tok, S=s, A=Analysis(s), Wt=Weights(s), SURGERY=SurgeryManager(s),
        ctl=_control_manager(s),
        TXT=T.TextSandboxManager(s, tok, model),
        EMB=EMBMOD.EmbeddingManager(s, model, tok),
        NORM=NORMMOD.NormManager(s, model, tok),
        QKV=QKVMOD.QkvManager(s, model, tok),
        POS=POSMOD.PositionManager(s, model, tok),
        SCORES=SCOREMOD.ScoresManager(s, model, tok),
        MIX=MIXMOD.MixManager(s, model, tok),
        MLP=MLPMOD.MlpManager(s, model, tok),
        READOUT=READOUTMOD.ReadoutManager(s, model, tok),
        SAMPLING=SAMPLINGMOD.SamplingManager(s, model, tok),
        CACHE=CACHEMOD.CacheManager(s, model, tok),
        files=WSMOD.WorkspaceFileStore(Path(workspace_dir) / "files"),
        notebook_dir=Path(workspace_dir) / "notebook",
        legacy=legacy,
        model_revision=int(model_revision),
        model_id=str(model_info.get("id") or getattr(model, "model_id", "") or ""),
        model_info=model_info,
        model_state="loaded",
    )


def _make_unloaded_runtime(
    workspace_id: str,
    *,
    workspace_dir: Path,
    model_revision: int = 1,
    model_id: str | None = None,
    legacy: bool = False,
    recovery: dict[str, Any] | None = None,
) -> Runtime:
    info = {
        "id": model_id, "loaded": False, "compatible": False,
        "capabilities": REGMOD._capabilities(None, None, compatible=False),
        "recovery": copy.deepcopy(recovery) if recovery else None,
    }
    return Runtime(
        workspace_id,
        model=None, tok=None, S=None, A=None, Wt=None, SURGERY=None, ctl=None,
        TXT=None, EMB=None, NORM=None, QKV=None, POS=None, SCORES=None, MIX=None,
        MLP=None, READOUT=None, SAMPLING=None, CACHE=None,
        files=WSMOD.WorkspaceFileStore(Path(workspace_dir) / "files"),
        notebook_dir=Path(workspace_dir) / "notebook",
        legacy=legacy,
        model_revision=int(model_revision),
        model_id=model_id,
        model_info=info,
        model_state="unloaded",
    )


def _make_runtime(
    workspace_id: str,
    *,
    workspace_dir: Path,
    legacy: bool = False,
    model_path: str | Path | None = None,
    model_id: str | None = None,
    model_revision: int = 1,
) -> Runtime:
    path = Path(model_path) if model_path is not None else _model_load_path()
    m, t, info = MODEL_REGISTRY.load_path(path, model_id=model_id)
    return _runtime_loaded(
        workspace_id, workspace_dir=workspace_dir, model=m, tok=t,
        model_info=info, model_revision=model_revision, legacy=legacy,
    )


def _build_prebuilt_runtime() -> Runtime:
    return _make_runtime(
        WSMOD.new_workspace_id(),
        workspace_dir=WORKSPACE_DATA_ROOT / "_unbound",
        model_path=MODEL_DIR,
        model_id=MODEL_REGISTRY.id_for_path(MODEL_DIR) or Path(MODEL_DIR).name,
        model_revision=1,
    )


MODEL_SELECTION_SCHEMA = "glassbox.v2.model-selection"
MODEL_SELECTION_VERSION = 1


def _selection_path(workspace_dir: Path) -> Path:
    return Path(workspace_dir) / "model-selection.json"


def _read_model_selection(workspace_dir: Path) -> dict[str, Any] | None:
    try:
        ws_dir = Path(workspace_dir)
        if ws_dir.is_symlink() or not ws_dir.is_dir():
            return None
        p = _selection_path(ws_dir)
        if p.is_symlink() or not p.is_file():
            return None
        if p.stat().st_size > 65536:
            return None
        obj = json.loads(p.read_text(encoding="utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite")))
        if not isinstance(obj, dict) or obj.get("schema") != MODEL_SELECTION_SCHEMA or int(obj.get("version", 0)) != MODEL_SELECTION_VERSION:
            return None
        rev = obj.get("model_revision")
        if isinstance(rev, bool) or not isinstance(rev, int) or rev < 1:
            return None
        unloaded = bool(obj.get("unloaded", False))
        mid = obj.get("model_id")
        if mid is not None and (not isinstance(mid, str) or not re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$", mid)):
            mid = None
        return {"model_id": mid, "unloaded": unloaded, "model_revision": int(rev)}
    except Exception:
        return None


def _write_model_selection(workspace_dir: Path, *, model_id: str | None, unloaded: bool, model_revision: int) -> bool:
    try:
        ws_dir = Path(workspace_dir)
        if ws_dir.is_symlink() or not ws_dir.is_dir():
            return False
        p = _selection_path(ws_dir)
        if p.is_symlink():
            try:
                p.unlink()
            except Exception:
                return False
        payload = {
            "schema": MODEL_SELECTION_SCHEMA,
            "version": MODEL_SELECTION_VERSION,
            "model_id": model_id,
            "unloaded": bool(unloaded),
            "model_revision": int(model_revision),
            "updated_at": time.time(),
        }
        WSMOD._atomic_write(p, json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("utf-8"))
        return True
    except Exception:
        return False


def _workspace_builder_store(workspace_dir: str | Path) -> "BUILDERMOD.BuiltModelStore":
    return BUILDERMOD.BuiltModelStore(Path(workspace_dir))


def _attach_builder_metadata(info: dict[str, Any], store: "BUILDERMOD.BuiltModelStore", model_id: str) -> dict[str, Any]:
    prov = store.provenance(model_id)
    is_trained = bool(prov and prov.get("source") == "scratch_training" and prov.get("trained"))
    out = dict(info)
    out["id"] = model_id
    out["source"] = "workspace_builder"
    out["built"] = True
    out["untrained"] = not is_trained
    out["trained"] = is_trained
    if is_trained:
        st = prov.get("scratch_training") if isinstance(prov.get("scratch_training"), Mapping) else {}
        out["training_status"] = "locally_trained"
        out["local_training"] = {
            "source": "scratch_training",
            "updates": int(prov.get("training_steps") or 0),
            **copy.deepcopy(dict(st)),
        }
    out["provenance"] = prov
    out["builder"] = prov or {
        "untrained": True, "trained": False, "training_steps": 0,
        "source": "builder_from_scratch", "model_id": model_id,
        "labels": {"training": "untrained: randomly initialized from scratch; no training performed"},
    }
    return out


def _inspect_model_from_workspace_dir(workspace_dir: str | Path, model_id: str) -> dict[str, Any] | None:
    """Resolve an opaque id against this workspace's adapt copies, builder store, then global roots."""
    copy_path = ADAPTMOD.copy_path_for_model(workspace_dir, model_id)
    if copy_path is not None:
        info = MODEL_REGISTRY.inspect_path(copy_path, model_id=model_id)
        prov = ADAPTMOD.copy_provenance(copy_path)
        out = dict(info)
        out.update({
            "id": model_id, "source": "adapt_merged_copy", "built": False,
            "merged_copy": True, "provenance": prov,
            "trained": bool(prov and (prov.get("enabled_adapters") or prov.get("selected_tensors"))),
            "untrained": not bool(prov and (prov.get("enabled_adapters") or prov.get("selected_tensors"))),
            "training_status": "adapted_merged_copy",
        })
        return out
    export_path = DISTMOD.DistillStore(workspace_dir).find_export_dir(model_id)
    if export_path is not None:
        info = MODEL_REGISTRY.inspect_path(export_path, model_id=model_id)
        prov = DISTMOD.DistillStore(workspace_dir).export_provenance(model_id)
        out = dict(info)
        out.update({
            "id": model_id, "source": "distill_student_export", "built": False,
            "standalone_student": True, "provenance": prov, "trained": True,
            "untrained": False, "training_status": "distilled_student_export",
        })
        return out
    store = _workspace_builder_store(workspace_dir)
    if store.exists(model_id):
        info = MODEL_REGISTRY.inspect_path(store.path_for(model_id), model_id=model_id)
        return _attach_builder_metadata(info, store, model_id)
    return MODEL_REGISTRY.inspect_id(model_id)


def _load_model_from_workspace_dir(workspace_dir: str | Path, model_id: str,
                                   cancel_event: Any = None) -> tuple[Any, Any, dict[str, Any]]:
    """Load a workspace adaptation copy, built checkpoint (owner-private) or catalog checkpoint."""
    copy_path = ADAPTMOD.copy_path_for_model(workspace_dir, model_id)
    if copy_path is not None:
        m, t, info = MODEL_REGISTRY.load_path(copy_path, model_id=model_id, cancel_event=cancel_event)
        prov = ADAPTMOD.copy_provenance(copy_path)
        info = dict(info)
        info.update({"id": model_id, "source": "adapt_merged_copy", "built": False,
                     "merged_copy": True, "provenance": prov,
                     "trained": bool(prov and (prov.get("enabled_adapters") or prov.get("selected_tensors"))),
                     "untrained": not bool(prov and (prov.get("enabled_adapters") or prov.get("selected_tensors")))})
        return m, t, info
    export_path = DISTMOD.DistillStore(workspace_dir).find_export_dir(model_id)
    if export_path is not None:
        m, t, info = MODEL_REGISTRY.load_path(export_path, model_id=model_id, cancel_event=cancel_event)
        prov = DISTMOD.DistillStore(workspace_dir).export_provenance(model_id)
        info = dict(info)
        info.update({"id": model_id, "source": "distill_student_export", "built": False,
                     "standalone_student": True, "provenance": prov, "trained": True,
                     "untrained": False, "training_status": "distilled_student_export"})
        return m, t, info
    store = _workspace_builder_store(workspace_dir)
    if store.exists(model_id):
        path = store.path_for(model_id)
        m, t, info = MODEL_REGISTRY.load_path(path, model_id=model_id, cancel_event=cancel_event)
        info = _attach_builder_metadata(dict(info), store, model_id)
        # Built tokenizer EOS ids come from config (validated against the byte tokenizer).
        try:
            eoses = info.get("config", {}).get("eos_token_ids") or []
            if len(eoses) == 1:
                t.eos_id = int(eoses[0])
        except Exception:
            pass
        return m, t, info
    return MODEL_REGISTRY.load_by_id(model_id, cancel_event=cancel_event)


def _create_workspace_runtime(
    token: str,
    *,
    workspace_dir: Path,
    selection: dict[str, Any] | None,
) -> tuple[Runtime, dict[str, Any] | None]:
    """Build a fresh runtime for a workspace, falling back safely if a saved choice fails."""
    recovery: dict[str, Any] | None = None
    revision = int(selection["model_revision"]) if selection else 1
    if selection and selection.get("unloaded"):
        return _make_unloaded_runtime(
            token, workspace_dir=workspace_dir, model_revision=revision,
            model_id=selection.get("model_id"),
        ), None
    if selection and selection.get("model_id"):
        try:
            m, t, info = _load_model_from_workspace_dir(workspace_dir, str(selection["model_id"]))
            return _runtime_loaded(
                token, workspace_dir=workspace_dir, model=m, tok=t,
                model_info=info, model_revision=revision,
            ), None
        except REGMOD.RegistryError as exc:
            recovery = {
                "action": "fallback_default",
                "failed_model_id": selection.get("model_id"),
                "reason": str(exc.details.get("reason") or exc.code),
                "message": exc.message,
                "at": time.time(),
                "active_preserved": True,
            }
        except Exception as exc:
            recovery = {
                "action": "fallback_default",
                "failed_model_id": selection.get("model_id"),
                "reason": "load_failed",
                "message": f"{type(exc).__name__}: {exc}",
                "at": time.time(),
                "active_preserved": True,
            }
    try:
        default_path = MODEL_DIR
        default_id = MODEL_REGISTRY.id_for_path(default_path) or Path(default_path).name
        m, t, info = MODEL_REGISTRY.load_path(default_path, model_id=default_id)
        return _runtime_loaded(
            token, workspace_dir=workspace_dir, model=m, tok=t,
            model_info=info, model_revision=revision,
        ), recovery
    except Exception as exc:
        rec2 = {
            "action": "unloaded",
            "reason": str(getattr(getattr(exc, "details", {}), "get", lambda *_: None)("reason") or "default_load_failed"),
            "message": str(getattr(exc, "message", None) or f"{type(exc).__name__}: {exc}"),
            "at": time.time(),
            "active_preserved": True,
        }
        if recovery is not None:
            rec2["prior_recovery"] = recovery
        return _make_unloaded_runtime(
            token, workspace_dir=workspace_dir, model_revision=revision,
            model_id=None, recovery=rec2,
        ), rec2


def _runtime_model_public(rt: Runtime) -> dict[str, Any]:
    info = dict(rt.model_info or {})
    loaded = bool(rt.model is not None and rt.model_state == "loaded")
    builder_meta = copy.deepcopy(info.get("builder")) if isinstance(info.get("builder"), Mapping) else None
    special = getattr(rt.tok, "special", {}) if loaded else {}
    fit_prov = getattr(rt.model, "fit_provenance", None) if loaded else None
    local_training = copy.deepcopy(dict(fit_prov)) if isinstance(fit_prov, Mapping) else (
        copy.deepcopy(info.get("local_training")) if isinstance(info.get("local_training"), Mapping) else None
    )
    fit_updates = int((local_training or {}).get("updates") or 0)
    locally_trained = bool(loaded and fit_updates > 0)
    untrained = bool(loaded and not locally_trained and (builder_meta is not None or info.get("untrained")))
    out: dict[str, Any] = {
        "loaded": loaded,
        "state": "loaded" if loaded else "unloaded",
        "model_id": rt.model_id,
        "name": getattr(rt.model, "name", None) if loaded else None,
        "family": (info.get("family") or getattr(rt.model, "family", REGMOD.FAMILY)) if loaded else None,
        "adapter_id": (info.get("adapter_id") or getattr(rt.model, "adapter_id", REGMOD.ADAPTER_ID)) if loaded else None,
        "model_revision": int(rt.model_revision),
        "fingerprint": info.get("fingerprint") if loaded else None,
        "params": int((((info.get("weights") or {}).get("params")) or 0)) if loaded else 0,
        "dtypes": list((info.get("weights") or {}).get("dtypes") or []) if loaded else [],
        "format": (info.get("weights") or {}).get("format") if loaded else None,
        "source": "workspace_builder" if (loaded and builder_meta is not None) else "local_registry",
        "untrained": bool(untrained),
        "trained": bool(loaded and not untrained),
        "locally_trained": locally_trained,
        "local_training": local_training,
        "training_status": (
            "locally_trained" if locally_trained else (
                "untrained" if untrained else ("pretrained_or_unknown" if loaded else "unloaded")
            )
        ),
        "builder": builder_meta if loaded else None,
        "provenance": builder_meta if loaded else None,
        "config": copy.deepcopy(info.get("config") or {}) if loaded else {},
        "weights": copy.deepcopy(info.get("weights") or {}) if loaded else {},
        "capabilities": copy.deepcopy(info.get("capabilities") or {}) if loaded else REGMOD._capabilities(None, None, compatible=False),
        "labels": {
            "authoritative": "logits, hooks, cache, edits, gradients and stop decisions are calculated in Python",
            "derived": "capability matrix and memory estimates are derived by inspect-before-load from local metadata",
            "identity": "model_revision scopes requests, traces, breakpoints, tours and background jobs for this workspace",
            "training": (
                (
                    (
                        f"trained from scratch on {local_training.get('text_title') or 'your text'}"
                        + (f" ({local_training.get('size_label') or local_training.get('size')})" if (local_training.get("size_label") or local_training.get("size")) else "")
                        + f" for {fit_updates:,} rounds"
                        + (f" in {float(local_training['seconds']):g} seconds" if isinstance(local_training.get("seconds"), (int, float)) else "")
                        + (", then edited" if local_training.get("edited") else "")
                        + "; this is not a pretrained general model"
                        if (local_training or {}).get("source") == "scratch_training" else
                        f"locally trained with {fit_updates} committed optimizer update(s) on a small local corpus; "
                        "this is not a pretrained general model"
                    )
                    if locally_trained else
                    "untrained: this model was randomly initialized from scratch by the builder; no training has been performed"
                )
                if untrained or locally_trained else
                "local registry checkpoint; training provenance is not claimed beyond local metadata"
            ),
        },
    }
    if not loaded and info.get("recovery"):
        out["recovery"] = copy.deepcopy(info.get("recovery"))
    return out


def _swap_public(swap: dict[str, Any] | None) -> dict[str, Any] | None:
    if not swap:
        return None
    return {
        "swap_id": swap.get("swap_id"),
        "target_model_id": swap.get("target_model_id"),
        "started_at": swap.get("started_at"),
        "cancelling": bool(swap.get("cancelled") or (swap.get("cancel_event") is not None and swap["cancel_event"].is_set())),
        "model_revision": swap.get("base_revision"),
    }


def _model_status_payload(ws: WorkspaceState) -> dict[str, Any]:
    rt = ws.runtime
    return {
        "ok": True,
        "schema": REGMOD.REGISTRY_SCHEMA,
        "version": REGMOD.REGISTRY_VERSION,
        "workspace_id": ws.id,
        "model_revision": int(rt.model_revision),
        "active": _runtime_model_public(rt),
        "swap": _swap_public(ws.model_swap),
        "recovery": copy.deepcopy(ws.last_model_recovery),
        "revision_log": copy.deepcopy(ws.model_revision_log[-16:]),
        "offline": True,
        "labels": {
            "source": "local inspect-before-load registry; no network downloads or remote code",
            "binding": "every payload is bound to model_revision; stale requests must refresh before mutating",
            "values": "authoritative Python model calculations; registry metadata and memory limits are derived from local files",
        },
    }


def _catalog_payload(ws: WorkspaceState) -> dict[str, Any]:
    rt = ws.runtime
    try:
        built_models = _workspace_builder_store(ws.workspace_dir).list_models()
    except Exception:
        built_models = []
    try:
        copy_models = []
        for cp in ADAPTMOD.AdapterStore(ws.workspace_dir).list_copies():
            try:
                info = _inspect_model_from_workspace_dir(ws.workspace_dir, cp["copy_id"])
                if info is not None:
                    info.setdefault("name", cp.get("name") or cp["copy_id"])
                    copy_models.append(info)
            except Exception:
                continue
    except Exception:
        copy_models = []
    try:
        distill_models = []
        for ex in DISTMOD.DistillStore(ws.workspace_dir).list_exports():
            try:
                info = _inspect_model_from_workspace_dir(ws.workspace_dir, ex["export_id"])
                if info is not None:
                    info.setdefault("name", ex.get("name") or ex["export_id"])
                    distill_models.append(info)
            except Exception:
                continue
    except Exception:
        distill_models = []
    built_ids = ({str(m.get("id")) for m in built_models} | {str(m.get("id")) for m in copy_models}
                 | {str(m.get("id")) for m in distill_models})
    models = built_models + copy_models + distill_models + [m for m in MODEL_REGISTRY.list_models() if str(m.get("id")) not in built_ids]
    return {
        "ok": True,
        "schema": REGMOD.REGISTRY_SCHEMA,
        "version": REGMOD.REGISTRY_VERSION,
        "workspace_id": ws.id,
        "model_revision": int(rt.model_revision),
        "active": _runtime_model_public(rt),
        "swap": _swap_public(ws.model_swap),
        "recovery": copy.deepcopy(ws.last_model_recovery),
        "models": models,
        "offline": True,
        "roots_count": len(MODEL_REGISTRY.roots),
        "labels": {
            "source": "local configured model roots only (offline by default)",
            "compatibility": "inspect-before-load validates config, tokenizer, safetensors/shard indexes, keys, shapes, dtypes, tie rules, special IDs, context, size and memory before allocation",
            "path_safety": "clients choose opaque catalog ids; arbitrary filesystem paths and checkpoint code are never accepted",
        },
    }


class WorkspaceState:
    def __init__(self, workspace_id: str, runtime: Runtime, *, owner_hash: str, owner_dir: Path, workspace_dir: Path, legacy: bool = False):
        self.id = workspace_id
        self.runtime = runtime
        self.owner_hash = str(owner_hash)
        self.owner_dir = Path(owner_dir)
        self.workspace_dir = Path(workspace_dir)
        self.legacy = bool(legacy)
        self.created_at = time.time()
        self.last_used = self.created_at
        self.left_at: float | None = None  # the page said goodbye then; a later request clears it
        self.closed = False
        self.requests = 0  # being answered now
        self.unsaved = False  # may hold something that exists nowhere else
        self.use_lock = threading.Lock()
        self.model_lock = threading.RLock()
        self.model_swap: dict[str, Any] | None = None
        self.last_model_recovery: dict[str, Any] | None = None
        self.model_revision_log: list[dict[str, Any]] = []

    def enter(self, writes: bool = False) -> bool:
        """Start answering a request here. False if the workspace was closed in the meantime."""
        with self.use_lock:
            if self.closed:
                return False
            self.requests += 1
            self.unsaved = self.unsaved or writes
            self.left_at = None
        return True

    def leave(self) -> None:
        with self.use_lock:
            self.requests -= 1
            self.last_used = time.time()

    def say_goodbye(self, now: float | None = None) -> bool:
        """Remember that this page is going. Never counts as use, unsaved work, or cancels itself."""
        with self.use_lock:
            if self.closed:
                return False
            self.left_at = time.time() if now is None else float(now)
            return True

    def silent(self, now: float, seconds: float) -> bool:
        return self.requests == 0 and now - self.last_used >= seconds

    def _place_silent_locked(self, now: float, seconds: float, grace: float) -> bool:
        if self.requests != 0:
            return False
        if self.left_at is None:
            return now - self.last_used >= seconds
        return now - max(self.last_used, self.left_at) >= min(seconds, grace)

    def place_silent(self, now: float, seconds: float, grace: float) -> bool:
        with self.use_lock:
            return self._place_silent_locked(now, seconds, grace)

    def close_if_silent(self, now: float, seconds: float, *, saved_only: bool) -> bool:
        """Close unless a request is being answered or, with ``saved_only``, something unsaved may be in here."""
        with self.use_lock:
            if self.closed or not self.silent(now, seconds) or (saved_only and self.unsaved):
                return False
            self.closed = True
            return True

    def close_if_place_silent(self, now: float, seconds: float, grace: float, *, saved_only: bool) -> bool:
        """Close a place as silent, using the shorter grace after the page said goodbye."""
        with self.use_lock:
            if self.closed or not self._place_silent_locked(now, seconds, grace) or (saved_only and self.unsaved):
                return False
            self.closed = True
            return True

    def touch(self, now: float | None = None) -> None:
        with self.use_lock:
            self.last_used = time.time() if now is None else float(now)
            self.left_at = None
        try:
            if self.workspace_dir.is_dir() and not self.workspace_dir.is_symlink():
                os.utime(self.workspace_dir, None)
        except Exception:
            pass


# Code and libraries never become garbage. Leaving them out keeps the collection after a workspace closes short.
# This must come before the first model is loaded, or that one could never be collected.
gc.collect()
gc.freeze()
_PREBUILT_RUNTIME: Runtime | None = _build_prebuilt_runtime()
_DEFAULT_RUNTIME: Runtime | None = _PREBUILT_RUNTIME
_WORKSPACES: dict[str, WorkspaceState] = {}
_WORKSPACES_LOCK = threading.RLock()
TRIMMER = MEMMOD.Trimmer()
_MODEL_DELETE_LOCK = threading.Lock()
_CURRENT_RT: contextvars.ContextVar[Runtime | None] = contextvars.ContextVar("lab_workspace_runtime", default=None)
_CURRENT_WS: contextvars.ContextVar["WorkspaceState | None"] = contextvars.ContextVar("lab_workspace_state", default=None)

_MANAGED_RUNTIME_NAMES = (
    "model", "tok", "S", "A", "Wt", "SURGERY", "ctl", "TXT", "EMB", "NORM", "QKV", "POS",
    "SCORES", "MIX", "MLP", "READOUT", "SAMPLING", "CACHE",
)


class _RuntimeProxy:
    """Attribute proxy resolving the context-local workspace runtime.

    Outside a request (direct test/manual access to server.S etc.) it resolves
    to the legacy prebuilt runtime while one is still active, preserving v1
    behavior.  Once released (expiry/shutdown) no live model/cache is kept.
    """

    __slots__ = ("_name",)

    def __init__(self, name: str):
        object.__setattr__(self, "_name", name)

    def _target(self) -> Any:
        rt = _CURRENT_RT.get() or _DEFAULT_RUNTIME
        if rt is None:
            raise RuntimeError("no active workspace runtime outside a request")
        return getattr(rt, object.__getattribute__(self, "_name"))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._target(), name, value)

    def __repr__(self) -> str:
        return repr(self._target())

    def __bool__(self) -> bool:
        return bool(self._target())

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._target()(*args, **kwargs)


for _proxy_name in _MANAGED_RUNTIME_NAMES:
    globals()[_proxy_name] = _RuntimeProxy(_proxy_name)


def _legacy_globals_patched() -> bool:
    g = globals()
    return any(g.get(n) is not None and not isinstance(g.get(n), _RuntimeProxy) for n in _MANAGED_RUNTIME_NAMES)


def current_runtime() -> Runtime:
    rt = _CURRENT_RT.get() or _DEFAULT_RUNTIME
    if rt is None:
        raise RuntimeError("no active workspace runtime")
    return rt


def current_workspace() -> WorkspaceState:
    ws = _CURRENT_WS.get()
    if ws is None:
        raise RuntimeError("no active workspace")
    return ws


_NOTEBOOK_MANAGER: dict[str, Any] = {"key": None, "mgr": None}


def notebook_manager():
    """Lazy per-workspace notebook manager; legacy patched tests use module globals."""
    g = globals()
    if any(g.get(n) is not None and not isinstance(g.get(n), _RuntimeProxy) for n in ("S", "model", "tok", "ctl", "Wt")):
        store = WORKSPACE_DATA_ROOT / "_patched" / "notebook"
        key = (id(g["S"]), id(g["model"]), id(g["tok"]), id(g.get("ctl")), id(g.get("Wt")), str(store))
        if _NOTEBOOK_MANAGER.get("key") != key:
            _NOTEBOOK_MANAGER["mgr"] = NB.NotebookManager(
                g["S"], g["model"], g["tok"], control=g.get("ctl"), weights=g.get("Wt"),
                store_dir=store, **_notebook_limits(),
            )
            _NOTEBOOK_MANAGER["key"] = key
        return _NOTEBOOK_MANAGER["mgr"]
    return current_runtime().notebook_manager()


_PATCHED_WORKSPACE: dict[str, Any] = {"key": None, "ws": None}


def _patched_or(name: str, factory):
    g = globals()
    v = g.get(name)
    if v is not None and not isinstance(v, _RuntimeProxy):
        return v
    return factory()


def _patched_workspace() -> WorkspaceState:
    g = globals()
    key = tuple(id(g.get(n)) for n in ("model", "tok", "S", "A", "Wt", "ctl"))
    if _PATCHED_WORKSPACE.get("key") != key:
        m = g["model"]
        t = g["tok"]
        s = g["S"]
        rt = Runtime(
            "ws-patched",
            model=m, tok=t, S=s,
            A=_patched_or("A", lambda: Analysis(s)),
            Wt=_patched_or("Wt", lambda: Weights(s)),
            SURGERY=_patched_or("SURGERY", lambda: SurgeryManager(s)),
            ctl=_patched_or("ctl", lambda: _control_manager(s)),
            TXT=_patched_or("TXT", lambda: T.TextSandboxManager(s, t, m)),
            EMB=_patched_or("EMB", lambda: EMBMOD.EmbeddingManager(s, m, t)),
            NORM=_patched_or("NORM", lambda: NORMMOD.NormManager(s, m, t)),
            QKV=_patched_or("QKV", lambda: QKVMOD.QkvManager(s, m, t)),
            POS=_patched_or("POS", lambda: POSMOD.PositionManager(s, m, t)),
            SCORES=_patched_or("SCORES", lambda: SCOREMOD.ScoresManager(s, m, t)),
            MIX=_patched_or("MIX", lambda: MIXMOD.MixManager(s, m, t)),
            MLP=_patched_or("MLP", lambda: MLPMOD.MlpManager(s, m, t)),
            READOUT=_patched_or("READOUT", lambda: READOUTMOD.ReadoutManager(s, m, t)),
            SAMPLING=_patched_or("SAMPLING", lambda: SAMPLINGMOD.SamplingManager(s, m, t)),
            CACHE=_patched_or("CACHE", lambda: CACHEMOD.CacheManager(s, m, t)),
            files=WSMOD.WorkspaceFileStore(WORKSPACE_DATA_ROOT / "_patched" / "files"),
            notebook_dir=WORKSPACE_DATA_ROOT / "_patched" / "notebook",
            legacy=False,
        )
        ws = WorkspaceState(
            "ws-patched", rt, owner_hash="patched",
            owner_dir=WORKSPACE_DATA_ROOT / "_patched",
            workspace_dir=WORKSPACE_DATA_ROOT / "_patched" / "workspace",
            legacy=False,
        )
        _PATCHED_WORKSPACE["ws"] = ws
        _PATCHED_WORKSPACE["key"] = key
    return _PATCHED_WORKSPACE["ws"]


# --------------------------------------------------------------- owner store
def _cookie_value(headers: dict[str, str], name: str) -> str | None:
    raw = headers.get("cookie")
    if not raw:
        return None
    try:
        jar = SimpleCookie()
        jar.load(raw)
        morsel = jar.get(name)
        if morsel is not None and morsel.value:
            return str(morsel.value)
    except Exception:
        pass
    for part in raw.split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            if k.strip() == name:
                return v.strip()
    return None


def _owner_dir(token: str) -> Path:
    return OWNERS_ROOT / WSMOD.owner_storage_id(token)


def _owner_exists(token: Any) -> bool:
    if not isinstance(token, str) or not WSMOD.OWNER_CAPABILITY_RE.match(token):
        return False
    d = _owner_dir(token)
    try:
        if d.is_symlink() or not d.is_dir():
            return False
        marker = d / "owner.json"
        if marker.is_symlink() or not marker.is_file():
            return False
        obj = json.loads(marker.read_text(encoding="utf-8"))
        return (
            isinstance(obj, dict)
            and obj.get("schema") == OWNER_SCHEMA
            and int(obj.get("version", 0)) == OWNER_VERSION
        )
    except Exception:
        return False


def _ensure_owner_dirs(owner_dir: Path) -> None:
    if OWNERS_ROOT.is_symlink():
        raise WSMOD.WorkspaceError("unsafe_path", "owners root must not be a symlink", reason="unsafe_path")
    OWNERS_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(OWNERS_ROOT, 0o700)
    except Exception:
        pass
    if owner_dir.is_symlink():
        raise WSMOD.WorkspaceError("unsafe_path", "owner directory must not be a symlink", reason="unsafe_path")
    owner_dir.mkdir(mode=0o700, exist_ok=True)
    try:
        os.chmod(owner_dir, 0o700)
    except Exception:
        pass
    sp = owner_dir / "workspaces"
    if sp.is_symlink():
        raise WSMOD.WorkspaceError("unsafe_path", "owner workspaces directory must not be a symlink", reason="unsafe_path")
    sp.mkdir(mode=0o700, exist_ok=True)
    try:
        os.chmod(sp, 0o700)
    except Exception:
        pass


def _create_owner(now: float | None = None) -> tuple[str, Path]:
    now = time.time() if now is None else float(now)
    token = WSMOD.new_owner_capability()
    d = _owner_dir(token)
    if d.exists() or d.is_symlink():
        token = WSMOD.new_owner_capability()
        d = _owner_dir(token)
    try:
        _ensure_owner_dirs(d)
        marker = d / "owner.json"
        meta = {
            "schema": OWNER_SCHEMA,
            "version": OWNER_VERSION,
            "created_at": now,
            "labels": {
                "capability": "opaque owner capability is kept only in the client HttpOnly cookie; this directory key is a one-way hash",
            },
        }
        WSMOD._atomic_write(marker, json.dumps(meta, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("utf-8"))
    except WSMOD.WorkspaceError:
        raise
    except Exception as exc:
        try:
            WSMOD.remove_tree_within(d, OWNERS_ROOT)
        except Exception:
            pass
        raise WSMOD.WorkspaceError(
            "write_failed", f"could not create private owner store: {type(exc).__name__}",
            status=500, reason="owner_store_failed",
        )
    return token, d


def _workspace_owner_dir(owner_dir: Path, token: str) -> Path:
    if not isinstance(token, str) or not WSMOD.WORKSPACE_ID_RE.match(token):
        raise WSMOD.WorkspaceError("invalid_workspace", "workspace id is not a valid opaque token", status=400, reason="invalid_workspace_id")
    return Path(owner_dir) / "workspaces" / token


def _ensure_workspace_dirs(owner_dir: Path, token: str) -> Path:
    ws_dir = _workspace_owner_dir(owner_dir, token)
    parent = ws_dir.parent
    if parent.is_symlink():
        raise WSMOD.WorkspaceError("unsafe_path", "workspace store parent must not be a symlink", reason="unsafe_path")
    parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(parent, 0o700)
    except Exception:
        pass
    if ws_dir.is_symlink():
        raise WSMOD.WorkspaceError("unsafe_path", "workspace directory must not be a symlink", reason="unsafe_path")
    ws_dir.mkdir(mode=0o700, exist_ok=True)
    try:
        os.chmod(ws_dir, 0o700)
    except Exception:
        pass
    for sub in ("notebook", "files"):
        sp = ws_dir / sub
        if sp.is_symlink():
            raise WSMOD.WorkspaceError("unsafe_path", "workspace store directory must not be a symlink", reason="unsafe_path")
        sp.mkdir(mode=0o700, exist_ok=True)
        try:
            os.chmod(sp, 0o700)
        except Exception:
            pass
    marker = ws_dir / "workspace.json"
    if not marker.exists():
        try:
            WSMOD._atomic_write(marker, json.dumps({
                "schema": WSMOD.WORKSPACE_SCHEMA,
                "version": WSMOD.WORKSPACE_VERSION,
                "created_at": time.time(),
            }, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("utf-8"))
        except Exception:
            pass
    return ws_dir


def _workspace_dir_token_ok(owner_dir: Path, token: str) -> bool:
    try:
        if not WSMOD.WORKSPACE_ID_RE.match(token):
            return False
        d = _workspace_owner_dir(owner_dir, token)
        return d.is_dir() and not d.is_symlink() and not d.parent.is_symlink()
    except Exception:
        return False


def _latest_owner_workspace_token(owner_dir: Path) -> str | None:
    base = Path(owner_dir) / "workspaces"
    try:
        if base.is_symlink() or not base.is_dir():
            return None
        entries = []
        for p in base.iterdir():
            if p.is_symlink() or not p.is_dir() or not WSMOD.WORKSPACE_ID_RE.match(p.name):
                continue
            try:
                ts = max(p.stat().st_mtime, (p / "files").stat().st_mtime if (p / "files").is_dir() else 0.0, (p / "notebook").stat().st_mtime if (p / "notebook").is_dir() else 0.0)
            except Exception:
                ts = 0.0
            entries.append((ts, p.name))
        entries.sort(reverse=True)
        return entries[0][1] if entries else None
    except Exception:
        return None


def _owner_from_headers(headers: dict[str, str]) -> tuple[str | None, str | None, Path | None]:
    token = _cookie_value(headers, OWNER_COOKIE)
    if token and _owner_exists(token):
        return token, WSMOD.owner_storage_id(token), _owner_dir(token)
    return None, None, None


def _workspace_info(ws: WorkspaceState) -> dict[str, Any]:
    rt = ws.runtime
    try:
        file_summary = rt.files.summary()
    except Exception:
        file_summary = {"count": 0, "total_bytes": 0, "quota": {}}
    now = time.time()
    runtime_expires_at = (ws.last_used + WORKSPACE_TTL) if WORKSPACE_TTL > 0 else None
    return {
        "ok": True,
        "schema": WSMOD.WORKSPACE_SCHEMA,
        "version": WSMOD.WORKSPACE_VERSION,
        "workspace_id": ws.id,
        "legacy": False,
        "created_at": ws.created_at,
        "last_used": ws.last_used,
        "ttl_seconds": WORKSPACE_TTL,
        "runtime_expires_at": runtime_expires_at,
        "expires_at": runtime_expires_at,
        "limits": {
            "max_workspaces": MAX_WORKSPACES,
            "max_request_bytes": MAX_REQUEST_BYTES,
            **file_summary.get("quota", {}),
        },
        "files": {"count": file_summary.get("count", 0), "total_bytes": file_summary.get("total_bytes", 0)},
        "persistence": {
            "owner_scoped": True,
            "owner_capability": {
                "transport": "HttpOnly SameSite=Strict cookie",
                "cookie_name": OWNER_COOKIE,
                "exposed_in_urls_or_logs": False,
                "note": "Opaque owner capability is sent only as a cookie; it is never placed in URLs, response bodies or logs.",
            },
            "workspace_runtime": {
                "retention": "idle expiry releases live model/tokenizer/session/cache/controls/jobs; a fresh runtime is rebuilt on the next request",
                "expires_at": runtime_expires_at,
                "ttl_seconds": WORKSPACE_TTL,
            },
            "saved_records": {
                "persistent": True,
                "retention": "until explicitly deleted",
                "survives_runtime_expiry": True,
                "survives_restart": True,
                "recovery": "reopened by the same owner capability cookie",
            },
            "saved_files": {
                "persistent": True,
                "retention": "exactly each file's expires_at, or indefinitely when expires_at is null; runtime expiry never shortens an explicit lifetime",
                "default_ttl_seconds": rt.files.default_ttl_seconds,
                "survives_runtime_expiry": True,
                "survives_restart": True,
                "recovery": "downloadable/exportable by the same owner capability cookie and tab workspace token",
            },
            "legacy_local_data": {
                "path": "notebook-data",
                "auto_exposed_to_new_owners": False,
                "note": "Existing legacy local records/files are left untouched on disk and are not assigned to a new client by a first cookie.",
            },
        },
        "privacy": {
            "loopback_only": not ALLOW_LAN,
            "trusted_lan_opt_in": bool(ALLOW_LAN),
            "same_origin_required": True,
            "tab_workspace_header": "X-Lab-Workspace",
            "owner_capability_cookie": OWNER_COOKIE,
            "cookie": WORKSPACE_COOKIE,
            "note": "Private reads/mutations require same-origin authorization. Live model/session/cache/controls are scoped per tab workspace; saved notebook records/files are scoped to the opaque owner capability cookie and survive runtime expiry/restart for that owner only.",
        },
        "labels": {
            "ownership": "Each owner owns persistent notebook records/files; each browser tab workspace owns its live model/tokenizer/session/cache/edits/training/controls/jobs.",
            "retention": "Idle expiry only releases live runtime state; deliberate saves and explicit file lifetimes persist. Delete/export controls are explicit.",
        },
    }


def _backward_release_ws(ws: WorkspaceState, reason: str = "workspace_closed", *, wait_fit: bool = False) -> None:
    fit_mgr = getattr(ws, "fit_manager", None)
    if fit_mgr is not None:
        try:
            fit_mgr.release_workspace(reason, wait=wait_fit)
        except Exception:
            pass
    mgr = getattr(ws, "backward_manager", None)
    if mgr is not None:
        try:
            mgr.release_workspace(reason)
        except Exception:
            pass
    opt_mgr = getattr(ws, "optimizer_manager", None)
    if opt_mgr is not None:
        try:
            opt_mgr.release_workspace(reason)
        except Exception:
            pass
    spec_mgr = getattr(ws, "speculate_manager", None)
    if spec_mgr is not None:
        try:
            spec_mgr.release_workspace(reason)
        except Exception:
            pass
    struct_mgr = getattr(ws, "structured_manager", None)
    if struct_mgr is not None:
        try:
            struct_mgr.release_workspace(reason)
        except Exception:
            pass
    retr_mgr = getattr(ws, "retrieval_manager", None)
    if retr_mgr is not None:
        try:
            retr_mgr.release_workspace(reason)
        except Exception:
            pass
    mm_mgr = getattr(ws, "multimodal_manager", None)
    if mm_mgr is not None:
        try:
            mm_mgr.release_workspace(reason)
        except Exception:
            pass
    rt_mgr = getattr(ws, "runtime_manager", None)
    if rt_mgr is not None:
        try:
            rt_mgr.release_workspace(reason)
        except Exception:
            pass
    feat_mgr = getattr(ws, "features_manager", None)
    if feat_mgr is not None:
        try:
            feat_mgr.release_workspace(reason)
        except Exception:
            pass
    lesson_mgr = getattr(ws, "lessons_manager", None)
    if lesson_mgr is not None:
        try:
            lesson_mgr.release_workspace(reason)
        except Exception:
            pass


def _replace_default_runtime(old: Runtime, new: Runtime | None) -> None:
    """The first visitor's runtime is also the default one. Follow it, or its model stays in memory for good."""
    global _DEFAULT_RUNTIME
    if _DEFAULT_RUNTIME is old:
        _DEFAULT_RUNTIME = new


def _cleanup_workspace(ws: WorkspaceState) -> None:
    try:
        with ws.model_lock:
            swap = ws.model_swap
            if swap is not None and swap.get("cancel_event") is not None:
                swap["cancel_event"].set()
    except Exception:
        pass
    _backward_release_ws(ws, "workspace_closed", wait_fit=True)
    scratch_mgr = getattr(ws, "scratch_manager", None)
    if scratch_mgr is not None:
        try:
            scratch_mgr.release_workspace("workspace_closed", wait=True)
        except Exception:
            pass
    try:
        ws.runtime.shutdown()
    except Exception:
        pass
    _replace_default_runtime(ws.runtime, None)
    # Durable owner data (notebook records/files/model selection) is deliberately
    # untouched: only live/volatile runtime state is released on idle expiry.


def _make_room(now: float, *, release: bool = True) -> None:
    """Find a place for one more workspace, or say that Glassbox is full. Call with ``_WORKSPACES_LOCK`` held.

    When every place is taken, the workspaces silent longest are released first, but only those where nothing unsaved
    can be lost. A silent workspace that may hold unsaved changes stays as it is, running jobs included, and stops
    counting as a taken place while there is memory for it.
    """
    def held() -> list[WorkspaceState]:
        return [ws for ws in _WORKSPACES.values() if not ws.closed]

    def full() -> WSMOD.WorkspaceError:
        return WSMOD.WorkspaceError(
            "quota_exceeded", "Glassbox is full right now. A place opens up when somebody leaves.",
            status=429, reason="workspace_quota_exceeded", max_workspaces=MAX_WORKSPACES,
            retry_after_seconds=FULL_RETRY_SECONDS,
        )

    def need(least: int) -> None:
        free = MEMMOD.free_bytes()
        if free is not None and free < least:
            # Never clean up here: that can wait for a job or for a lock somebody else holds. The page asks again soon.
            TRIMMER.released()
            raise full()

    if len(held()) < MAX_WORKSPACES:
        # The very first model always loads, however small the computer. One that is still being let go counts.
        if held() or TRIMMER.closing():
            need(LEAST_FREE_BYTES)
        return
    if sum(not ws.place_silent(now, WORKSPACE_SILENCE, WORKSPACE_LEAVE_GRACE) for ws in held()) >= MAX_WORKSPACES:
        raise full()
    can_go = sorted((ws for ws in held() if not ws.unsaved and ws.place_silent(now, WORKSPACE_SILENCE, WORKSPACE_LEAVE_GRACE)), key=lambda ws: ws.last_used)
    if not release:
        if can_go:
            return
    else:
        for ws in can_go:
            if len(held()) < MAX_WORKSPACES:
                break
            if ws.close_if_place_silent(now, WORKSPACE_SILENCE, WORKSPACE_LEAVE_GRACE, saved_only=True):
                _WORKSPACES.pop(ws.id, None)
                TRIMMER.released(functools.partial(_cleanup_workspace, ws))
    count = len(held())
    if count >= MAX_WORKSPACES + MAX_KEPT_WORKSPACES:
        raise full()
    if count or TRIMMER.closing():
        need(LEAST_FREE_BYTES if count < MAX_WORKSPACES else KEEP_FREE_BYTES)


def _check_room() -> None:
    """Refuse a new visitor before anything is written for them, so waiting for a place leaves nothing behind."""
    with _WORKSPACES_LOCK:
        _make_room(time.time(), release=False)


def _create_first_workspace(now: float | None = None) -> tuple[WorkspaceState, str]:
    """A workspace for a visitor nobody knows yet. If another visitor takes the last place, no record of this one stays."""
    _check_room()
    owner_token, owner_dir = _create_owner(now)
    try:
        return _create_workspace(WSMOD.owner_storage_id(owner_token), owner_dir, now=now), owner_token
    except WSMOD.WorkspaceError:
        WSMOD.remove_tree_within(owner_dir, OWNERS_ROOT)
        raise


def _create_workspace(
    owner_hash: str,
    owner_dir: Path,
    *,
    now: float | None = None,
    workspace_id: str | None = None,
) -> WorkspaceState:
    global _PREBUILT_RUNTIME, _DEFAULT_RUNTIME
    now = time.time() if now is None else float(now)
    _expire_stale_workspaces(now)
    with _WORKSPACES_LOCK:
        same = _WORKSPACES.get(workspace_id) if workspace_id else None
        if same is not None and not same.closed and same.owner_hash == owner_hash:
            return same  # Two requests of one returning page: the first already opened it.
        _make_room(now)
        token = workspace_id
        if token is None:
            token = WSMOD.new_workspace_id()
            while token in _WORKSPACES:
                token = WSMOD.new_workspace_id()
        elif token in _WORKSPACES:
            raise WSMOD.WorkspaceError("conflict", "workspace already exists", status=409, reason="workspace_exists")
        ws_dir = _ensure_workspace_dirs(owner_dir, token)
        selection = _read_model_selection(ws_dir)
        recovery = None
        if selection is None and _PREBUILT_RUNTIME is not None and not _legacy_globals_patched():
            rt = _PREBUILT_RUNTIME
            _PREBUILT_RUNTIME = None
            _DEFAULT_RUNTIME = rt
            rt.bind_owner(token, ws_dir)
        else:
            rt, recovery = _create_workspace_runtime(token, workspace_dir=ws_dir, selection=selection)
        ws = WorkspaceState(token, rt, owner_hash=owner_hash, owner_dir=owner_dir, workspace_dir=ws_dir)
        ws.created_at = now
        ws.last_used = now
        if recovery is not None:
            ws.last_model_recovery = recovery
        ws.model_revision_log.append({
            "at": now, "action": "open", "model_revision": int(rt.model_revision),
            "model_id": rt.model_id, "unloaded": rt.model_state == "unloaded",
            "recovered": recovery is not None,
        })
        _WORKSPACES[token] = ws
        return ws


def _expire_stale_workspaces(now: float | None = None) -> list[str]:
    if WORKSPACE_TTL <= 0:
        return []
    now = time.time() if now is None else float(now)
    with _WORKSPACES_LOCK:
        expired = [
            ws for ws in list(_WORKSPACES.values())
            if ws.close_if_silent(now, WORKSPACE_TTL, saved_only=False)
        ]
        for ws in expired:
            _WORKSPACES.pop(ws.id, None)
            TRIMMER.released(functools.partial(_cleanup_workspace, ws))  # Counted before anybody can look for a place.
    return [ws.id for ws in expired]


def _prune_expired_owner_files(now: float | None = None) -> None:
    if not OWNERS_ROOT.is_dir() or OWNERS_ROOT.is_symlink():
        return
    try:
        entries = list(OWNERS_ROOT.iterdir())
    except Exception:
        return
    for entry in entries:
        try:
            if entry.is_symlink() or not entry.is_dir():
                continue
            ws_root = entry / "workspaces"
            if ws_root.is_symlink() or not ws_root.is_dir():
                continue
            for ws_dir in list(ws_root.iterdir()):
                if ws_dir.is_symlink() or not ws_dir.is_dir():
                    continue
                files_dir = ws_dir / "files"
                if files_dir.is_symlink() or not files_dir.is_dir():
                    continue
                WSMOD.WorkspaceFileStore(files_dir).prune(now=now)
        except Exception:
            continue


# Expired files are already refused and removed when they are listed or opened. The
# sweep only frees disk space, and it walks every folder of every visitor.
FILE_SWEEP_SECONDS = 30.0


def _reaper_loop() -> None:
    next_sweep = 0.0
    while True:
        interval = min(max(((WORKSPACE_TTL / 4.0) if WORKSPACE_TTL > 0 else 0.25), 0.05), 0.5)
        time.sleep(interval)
        try:
            _expire_stale_workspaces()
        except Exception:
            pass
        if time.monotonic() < next_sweep:
            continue
        try:
            _prune_expired_owner_files()
        except Exception:
            pass
        next_sweep = time.monotonic() + FILE_SWEEP_SECONDS


threading.Thread(target=_reaper_loop, name="workspace-reaper", daemon=True).start()
TRIMMER.start()


def _scope_headers(scope: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in scope.get("headers") or []:
        try:
            key = k.decode("latin-1").lower()
            val = v.decode("latin-1")
        except Exception:
            continue
        if key in out:
            out[key] = out[key] + ", " + val
        else:
            out[key] = val
    return out


def _origin_allowed(scope: dict[str, Any], headers: dict[str, str]) -> bool:
    path = str(scope.get("path") or "")
    if not path.startswith("/api"):
        return True
    origin = headers.get("origin")
    host = headers.get("host", "")
    site = (headers.get("sec-fetch-site") or "").strip().lower()
    if origin is not None:
        if origin.strip().lower() == "null":
            return False
        low = origin.strip().rstrip("/").lower()
        if low in TRUSTED_ORIGINS:
            return True
        try:
            u = urlparse(origin.strip())
            if u.scheme in ("http", "https") and host and u.netloc.lower() == host.lower():
                return True
        except Exception:
            pass
        return False
    if site == "cross-site":
        return False
    return True


def _is_open_already(headers: dict[str, str]) -> bool:
    """Whether the request names a workspace that is live, so finding it takes no time."""
    if _legacy_globals_patched():
        return True
    token = headers.get(WORKSPACE_HEADER) or _cookie_value(headers, WORKSPACE_COOKIE)
    ws = _WORKSPACES.get(token.strip()) if token else None
    return ws is not None and not ws.closed


# These requests only read, or write to the visitor's saved files. Every other one may leave something behind that
# exists nowhere else: a changed weight, a prompt, a lesson, a running job. A new route counts as such until listed here.
_KEEPS_NOTHING = {
    "/api/workspace/leave",
    "/api/tokenize", "/api/bpe", "/api/text/inspect", "/api/compose/preview", "/api/builder/preview", "/api/peek",
    "/api/induction", "/api/positions/table", "/api/neighbors", "/api/embeddings/values", "/api/embeddings/neighbors",
    *(f"/api/{part}/inspect" for part in (
        "embeddings", "norms", "qkv", "positions", "scores", "mix", "mlp", "readout", "sampling", "cache", "weights")),
}
_SAVED_FILES = ("/api/files", "/api/workspace/files")


def _may_leave_unsaved(method: str, path: str) -> bool:
    if method in ("GET", "HEAD", "OPTIONS") or path in _KEEPS_NOTHING:
        return False
    return not any(path == root or path.startswith(root + "/") for root in _SAVED_FILES)


def _resolve_workspace(headers: dict[str, str]) -> tuple[WorkspaceState, str | None, str | None]:
    now = time.time()
    if _legacy_globals_patched():
        ws = _patched_workspace()
        ws.touch(now)
        return ws, None, None
    owner_token, owner_hash, owner_dir = _owner_from_headers(headers)
    owner_valid = owner_token is not None and owner_hash is not None and owner_dir is not None
    header_tok = headers.get(WORKSPACE_HEADER)
    if header_tok is not None:
        token = header_tok.strip()
        if not WSMOD.WORKSPACE_ID_RE.match(token):
            raise WSMOD.WorkspaceError(
                "invalid_workspace", "X-Lab-Workspace is not a valid opaque workspace token",
                status=400, reason="invalid_workspace_id",
            )
        ws = _WORKSPACES.get(token)
        if ws is not None and not ws.closed:
            if not owner_valid or ws.owner_hash != owner_hash:
                raise WSMOD.WorkspaceError(
                    "forbidden", "workspace does not belong to this owner capability",
                    status=403, reason="owner_mismatch",
                )
            ws.touch(now)
            return ws, None, None
        if not owner_valid:
            raise WSMOD.WorkspaceError(
                "not_found", "workspace is unknown or expired", status=404,
                reason="workspace_not_found", workspace_id=token,
            )
        # Same owner may reopen after idle expiry/restart; volatile runtime is fresh,
        # durable records/files stay in this tab workspace's owner store.
        assert owner_hash is not None and owner_dir is not None
        ws = _create_workspace(owner_hash, owner_dir, now=now, workspace_id=token)
        return ws, None, None
    ws_tok = _cookie_value(headers, WORKSPACE_COOKIE)
    if owner_valid:
        assert owner_hash is not None and owner_dir is not None
        if ws_tok and WSMOD.WORKSPACE_ID_RE.match(ws_tok):
            ws = _WORKSPACES.get(ws_tok)
            if ws is not None and not ws.closed and ws.owner_hash == owner_hash:
                ws.touch(now)
                return ws, None, None
            if _workspace_dir_token_ok(owner_dir, ws_tok):
                ws = _create_workspace(owner_hash, owner_dir, now=now, workspace_id=ws_tok)
                return ws, None, None
        ws = _create_workspace(owner_hash, owner_dir, now=now)
        return ws, ws.id, None
    # No valid owner capability: create a fresh owner + runtime workspace.  Legacy
    # local records are never inherited by a first cookie/client.
    ws, owner_token = _create_first_workspace(now)
    return ws, ws.id, owner_token


def _workspace_error_headers(exc: WSMOD.WorkspaceError) -> dict[str, str]:
    headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
    if "retry_after_seconds" in exc.details:
        headers["Retry-After"] = str(int(exc.details["retry_after_seconds"]))
    return headers


def _workspace_error_body(exc: WSMOD.WorkspaceError) -> dict[str, Any]:
    details = dict(exc.details)
    return {
        "ok": False,
        "schema": WSMOD.WORKSPACE_SCHEMA,
        "version": WSMOD.WORKSPACE_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if exc.status < 500 and exc.status != 429 else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(exc.status >= 500 or exc.status == 429),
                "message": exc.message,
            },
        },
    }


def _registry_error_body(exc: REGMOD.RegistryError) -> dict[str, Any]:
    details = dict(exc.details)
    return {
        "ok": False,
        "schema": REGMOD.REGISTRY_SCHEMA,
        "version": REGMOD.REGISTRY_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if exc.status in (400, 422) else ("load_local_model" if exc.code in ("incompatible_model", "not_found") else "refresh_and_retry"),
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(exc.status >= 500 or exc.status == 429 or exc.code == "cancelled"),
                "message": exc.message,
                "valid_actions": ["refresh_models", "swap_or_load", "unload"],
            },
        },
    }


def _model_revision_error_body(rt: Runtime, supplied: int) -> dict[str, Any]:
    message = f"request was bound to model revision {supplied} but the active revision is {int(rt.model_revision)}"
    return {
        "ok": False,
        "schema": REGMOD.REGISTRY_SCHEMA,
        "version": REGMOD.REGISTRY_VERSION,
        "detail": message,
        "error": {
            "code": "stale",
            "message": message,
            "status": 409,
            "details": {
                "reason": "model_revision_changed",
                "supplied_model_revision": int(supplied),
                "current_model_revision": int(rt.model_revision),
                "model_id": rt.model_id,
            },
            "recovery": {
                "action": "refresh_and_retry",
                "reason": "model_revision_changed",
                "retryable": True,
                "message": "Reload the active model state and retry against the current model revision.",
                "model_revision": int(rt.model_revision),
                "valid_actions": ["refresh"],
            },
        },
    }


def _model_unloaded_body(rt: Runtime) -> dict[str, Any]:
    message = "no local model is loaded in this workspace; choose a compatible checkpoint first"
    return {
        "ok": False,
        "schema": REGMOD.REGISTRY_SCHEMA,
        "version": REGMOD.REGISTRY_VERSION,
        "detail": message,
        "error": {
            "code": "unloaded",
            "message": message,
            "status": 409,
            "details": {"reason": "model_unloaded", "model_revision": int(rt.model_revision)},
            "recovery": {
                "action": "load_model",
                "reason": "model_unloaded",
                "retryable": True,
                "message": "Open the local model picker and load a compatible checkpoint.",
                "model_revision": int(rt.model_revision),
                "valid_actions": ["swap_or_load"],
            },
        },
    }


_MODEL_UNLOADED_ALLOWED_EXACT = {"/api/info", "/api/state", "/api/workspace", "/api/workspace/open", "/api/workspace/delete"}
_MODEL_UNLOADED_ALLOWED_PREFIXES = ("/api/model", "/api/models", "/api/builder", "/api/workspace/files", "/api/files", "/api/corpus", "/api/vocab", "/api/batch", "/api/loss", "/api/backward", "/api/optimizer", "/api/fit", "/api/scratch", "/api/checkpoints", "/api/eval", "/api/adapt", "/api/preference", "/api/distill", "/api/speculate", "/api/structured", "/api/retrieval", "/api/multimodal", "/api/runtime", "/api/lessons")
_MODEL_STALE_EXEMPT_EXACT = {
    "/api/state", "/api/info", "/api/models", "/api/model/status", "/api/model/swap/cancel",
    "/api/workspace", "/api/workspace/open",
    "/api/scratch", "/api/scratch/start", "/api/scratch/pause", "/api/scratch/resume",
    "/api/scratch/stop", "/api/scratch/more", "/api/scratch/write", "/api/scratch/use",
}


def _model_path_allowed_unloaded(path: str) -> bool:
    if path in _MODEL_UNLOADED_ALLOWED_EXACT:
        return True
    if path.startswith("/api/compare/"):
        return True
    return any(path == pre or path.startswith(pre + "/") for pre in _MODEL_UNLOADED_ALLOWED_PREFIXES)


class LabIsolationMiddleware:
    """ASGI middleware: same-origin authorization, bounded requests, workspace binding.

    It sets context-local runtime/workspace variables around each request and
    adds response headers/cookies without ever mutating module globals.
    """

    def __init__(self, app_):
        self.app = app_

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        path = str(scope.get("path") or "")
        if not path.startswith("/api"):
            await self.app(scope, receive, send)
            return
        headers = _scope_headers(scope)
        if not _origin_allowed(scope, headers):
            exc = WSMOD.WorkspaceError(
                "forbidden", "cross-origin requests are not authorized for private data or mutations",
                status=403, reason="invalid_origin",
            )
            resp = JSONResponse(status_code=403, content=_workspace_error_body(exc), headers={
                "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
            })
            await resp(scope, receive, send)
            return
        method = str(scope.get("method") or "GET").upper()
        cl = headers.get("content-length")
        if method in ("POST", "PUT", "PATCH", "DELETE") and cl is not None:
            try:
                if int(cl) > MAX_REQUEST_BYTES:
                    exc = WSMOD.WorkspaceError(
                        "oversized", f"request body exceeds {MAX_REQUEST_BYTES} bytes",
                        status=413, reason="request_too_large", max_bytes=MAX_REQUEST_BYTES,
                    )
                    await JSONResponse(status_code=413, content=_workspace_error_body(exc), headers={
                        "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                    })(scope, receive, send)
                    return
            except ValueError:
                pass
        is_open = path == "/api/workspace/open" and method == "POST"
        is_leave = path == "/api/workspace/leave" and method == "POST"
        async def _send_security_wrapped(app_call):
            async def send_wrapped(message):
                if message.get("type") == "http.response.start":
                    hdrs = list(message.get("headers") or [])
                    existing = {k.decode("latin-1").lower() for k, _ in hdrs if isinstance(k, (bytes, bytearray))}
                    if "x-content-type-options" not in existing:
                        hdrs.append((b"x-content-type-options", b"nosniff"))
                    if "referrer-policy" not in existing:
                        hdrs.append((b"referrer-policy", b"no-referrer"))
                    if "cache-control" not in existing:
                        hdrs.append((b"cache-control", b"no-store"))
                    message["headers"] = hdrs
                await send(message)
            await app_call(send_wrapped)
        if is_open or is_leave:
            # The open endpoint resolves/creates the owner capability itself and
            # sets both HttpOnly cookies on its own response. Leave checks the
            # header token and owner cookie itself, before a workspace could open.
            await _send_security_wrapped(lambda sw: self.app(scope, receive, sw))
            return
        TRIMMER.used()
        try:
            while True:
                if _is_open_already(headers):
                    found = _resolve_workspace(headers)
                else:  # Opening one loads a model. The other visitors' requests go on meanwhile.
                    found = await run_in_threadpool(_resolve_workspace, headers)
                if found[0].enter(_may_leave_unsaved(method, path)) or _legacy_globals_patched():
                    break
        except WSMOD.WorkspaceError as exc:
            await JSONResponse(status_code=exc.status, content=_workspace_error_body(exc),
                               headers=_workspace_error_headers(exc))(scope, receive, send)
            return
        try:
            await self._answer(scope, receive, send, headers, path, *found)
        finally:
            found[0].leave()

    async def _answer(self, scope, receive, send, headers, path, ws, set_ws_cookie, set_owner_cookie):
        rt = ws.runtime
        if path not in _MODEL_STALE_EXEMPT_EXACT and not path.startswith("/api/corpus") and not path.startswith("/api/vocab") and not path.startswith("/api/batch") and not path.startswith("/api/eval"):
            raw_rev = headers.get("x-lab-model-revision")
            if raw_rev is not None:
                raw_txt = str(raw_rev).strip()
                try:
                    supplied = int(raw_txt)
                    if supplied < 0 or str(supplied) != raw_txt:
                        raise ValueError
                except Exception:
                    msg = "X-Lab-Model-Revision must be a non-negative integer"
                    await JSONResponse(status_code=400, content={
                        "ok": False, "detail": msg,
                        "error": {"code": "invalid_request", "message": msg, "status": 400,
                                  "details": {"reason": "invalid_model_revision"},
                                  "recovery": {"action": "fix_request", "reason": "invalid_model_revision",
                                               "retryable": False, "message": msg,
                                               "model_revision": int(rt.model_revision), "valid_actions": []}},
                    }, headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})(scope, receive, send)
                    return
                if supplied != int(rt.model_revision):
                    await JSONResponse(status_code=409, content=_model_revision_error_body(rt, supplied), headers={
                        "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                    })(scope, receive, send)
                    return
        if rt.model_state == "unloaded" and not _model_path_allowed_unloaded(path):
            await JSONResponse(status_code=409, content=_model_unloaded_body(rt), headers={
                "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
            })(scope, receive, send)
            return
        rt_tok = _CURRENT_RT.set(rt)
        ws_tok = _CURRENT_WS.set(ws)
        try:
            async def send_wrapped(message):
                if message.get("type") == "http.response.start":
                    hdrs = list(message.get("headers") or [])
                    existing = {k.decode("latin-1").lower() for k, _ in hdrs if isinstance(k, (bytes, bytearray))}
                    if set_ws_cookie is not None:
                        cookie_val = (
                            f"{WORKSPACE_COOKIE}={set_ws_cookie}; Path=/; HttpOnly; SameSite=Strict; Max-Age=604800"
                        )
                        hdrs.append((b"set-cookie", cookie_val.encode("latin-1")))
                    if set_owner_cookie is not None:
                        owner_val = (
                            f"{OWNER_COOKIE}={set_owner_cookie}; Path=/; HttpOnly; SameSite=Strict; Max-Age={OWNER_COOKIE_MAX_AGE}"
                        )
                        hdrs.append((b"set-cookie", owner_val.encode("latin-1")))
                    if "x-content-type-options" not in existing:
                        hdrs.append((b"x-content-type-options", b"nosniff"))
                    if "referrer-policy" not in existing:
                        hdrs.append((b"referrer-policy", b"no-referrer"))
                    if "cache-control" not in existing:
                        hdrs.append((b"cache-control", b"no-store"))
                    message["headers"] = hdrs
                await send(message)

            await self.app(scope, receive, send_wrapped)
        finally:
            _CURRENT_RT.reset(rt_tok)
            _CURRENT_WS.reset(ws_tok)


app = FastAPI(title="LLM Lab")
app.add_middleware(LabIsolationMiddleware)


@app.exception_handler(WSMOD.WorkspaceError)
async def workspace_error_handler(request: Request, exc: WSMOD.WorkspaceError):
    return JSONResponse(status_code=exc.status, content=_workspace_error_body(exc), headers=_workspace_error_headers(exc))


@app.exception_handler(ValueError)
async def not_numbers_handler(request: Request, exc: ValueError):
    """Some edits, such as every norm switched off, make the scores too large to be numbers, and JSON can't carry those.
    Say so in plain words. Any other ValueError stays the server error it was."""
    if not str(exc).startswith("Out of range float values"):
        raise exc
    return JSONResponse(status_code=422, content={
        "detail": "With these changes some of the model's numbers grew too large to work out, so there is nothing to show here. "
                  "Undo the last change to go on."})


@app.exception_handler(REGMOD.RegistryError)
async def registry_error_handler(request: Request, exc: REGMOD.RegistryError):
    return JSONResponse(status_code=exc.status, content=_registry_error_body(exc), headers={
        "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
    })


@app.exception_handler(BUILDERMOD.BuilderError)
async def builder_error_handler(request: Request, exc: BUILDERMOD.BuilderError):
    details = copy.deepcopy(dict(exc.details))
    body = {
        "ok": False,
        "schema": BUILDERMOD.BUILDER_SCHEMA,
        "version": BUILDERMOD.BUILDER_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if int(exc.status) < 500 else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(int(exc.status) >= 500),
                "message": exc.message,
                "field": details.get("field"),
                "errors": copy.deepcopy(details.get("errors") or []),
            },
        },
        "labels": {
            "safety": "validation, saving and activation are atomic with respect to the active model; failure preserves the current model revision",
            "fields": "field-level diagnostics never silently ignore unsupported combinations",
        },
    }
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(MOEMOD.MoeError)
async def moe_error_handler(request: Request, exc: MOEMOD.MoeError):
    details = copy.deepcopy(dict(exc.details))
    body = {
        "ok": False,
        "schema": MOEMOD.MOE_SCHEMA,
        "version": MOEMOD.MOE_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if int(exc.status) in (400, 409) else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(int(exc.status) >= 500),
                "message": exc.message,
                "field": details.get("field"),
            },
        },
        "labels": {
            "safety": "MoE previews/gradients never mutate the live model; apply validates before changing workspace routing knobs",
            "fields": "unsupported MoE request fields and overrides are rejected explicitly",
        },
    }
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(CROSSMOD.CrossError)
async def cross_error_handler(request: Request, exc: CROSSMOD.CrossError):
    details = copy.deepcopy(dict(exc.details))
    body = {
        "ok": False,
        "schema": CROSSMOD.CROSS_SCHEMA,
        "version": CROSSMOD.CROSS_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if int(exc.status) in (400, 409) else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(int(exc.status) >= 500),
                "message": exc.message,
                "field": details.get("field"),
            },
        },
        "labels": {
            "safety": "cross previews/interventions are workspace-scoped and bound to model/state revisions; unsupported actions are rejected explicitly",
            "fields": "unknown request fields and unsupported configurations are rejected rather than ignored",
        },
    }
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(STATEMOD.StateError)
async def state_error_handler(request: Request, exc: STATEMOD.StateError):
    details = copy.deepcopy(dict(exc.details))
    body = {
        "ok": False,
        "schema": STATEMOD.STATE_SCHEMA,
        "version": STATEMOD.STATE_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if int(exc.status) in (400, 409) else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(int(exc.status) >= 500),
                "message": exc.message,
                "field": details.get("field"),
            },
        },
        "labels": {
            "safety": "recurrent-memory previews/edits/gradients are workspace-scoped and bound to model/state revisions; unavailable attention tools and unsupported actions are rejected explicitly",
            "fields": "unknown request fields and unsupported configurations are rejected rather than ignored",
        },
    }
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(COMPAREMOD.CompareError)
async def compare_error_handler(request: Request, exc: COMPAREMOD.CompareError):
    details = copy.deepcopy(dict(exc.details))
    body = {
        "ok": False,
        "schema": COMPAREMOD.COMPARE_SCHEMA,
        "version": COMPAREMOD.COMPARE_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if int(exc.status) in (400, 409, 413) else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(int(exc.status) >= 500),
                "message": exc.message,
                "field": details.get("field"),
            },
        },
        "labels": {
            "safety": "comparison loads fresh local models sequentially and releases them; the live workspace model/session/cache/revision is never mutated",
            "authoritative": "scores, hidden summaries, offsets and byte-prefix alignment are calculated in Python/PyTorch",
            "errors": "cross-vocabulary ID subtraction, incompatible hidden bases and memory-budget overruns are rejected explicitly",
        },
    }
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(CORPUSMOD.CorpusError)
async def corpus_error_handler(request: Request, exc: CORPUSMOD.CorpusError):
    details = copy.deepcopy(dict(exc.details))
    body = {
        "ok": False,
        "schema": CORPUSMOD.CORPUS_SCHEMA,
        "version": CORPUSMOD.CORPUS_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if int(exc.status) in (400, 404, 409, 413) else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(int(exc.status) >= 500 or exc.code == "stale"),
                "message": exc.message,
                "field": details.get("field"),
            },
        },
        "labels": {
            "privacy": "corpus errors never include private row text or source contents",
            "authoritative": "parsing, transforms, duplicate grouping, splits, weights and fingerprints are calculated in Python",
        },
    }
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(VOCABMOD.VocabError)
async def vocab_error_handler(request: Request, exc: VOCABMOD.VocabError):
    details = copy.deepcopy(dict(exc.details))
    body = {
        "ok": False,
        "schema": VOCABMOD.VOCAB_SCHEMA,
        "version": VOCABMOD.VOCAB_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if int(exc.status) in (400, 404, 409, 413) else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(int(exc.status) >= 500 or exc.code == "stale"),
                "message": exc.message,
                "field": details.get("field"),
            },
        },
        "labels": {
            "privacy": "vocab errors never include private train row text",
            "authoritative": "BPE counts, merges, compression and held-out coverage are calculated in Python",
        },
    }
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(BATCHMOD.BatchError)
async def batch_error_handler(request: Request, exc: BATCHMOD.BatchError):
    details = copy.deepcopy(dict(exc.details))
    body = {
        "ok": False,
        "schema": BATCHMOD.BATCH_SCHEMA,
        "version": BATCHMOD.BATCH_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if int(exc.status) in (400, 404, 409, 413, 429) else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(int(exc.status) >= 500 or exc.code == "stale"),
                "message": exc.message,
                "field": details.get("field"),
            },
        },
        "labels": {
            "privacy": "batch errors never include private row text or token contents",
            "authoritative": "batch construction, masks, labels and counts are calculated in Python",
        },
    }
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(LOSSMOD.LossError)
async def loss_error_handler(request: Request, exc: LOSSMOD.LossError):
    details = copy.deepcopy(dict(exc.details))
    body = {
        "ok": False,
        "schema": LOSSMOD.LOSS_SCHEMA,
        "version": LOSSMOD.LOSS_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if int(exc.status) in (400, 404, 409, 413, 429) else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(int(exc.status) >= 500 or exc.code == "stale"),
                "message": exc.message,
                "field": details.get("field"),
            },
        },
        "labels": {
            "privacy": "loss errors never include private row text or token contents",
            "authoritative": "loss, logsumexp, masks, gradients and reductions are calculated in Python/PyTorch",
        },
    }
    rt = _CURRENT_RT.get()
    if rt is not None:
        body["model_revision"] = int(rt.model_revision)
        body["error"]["details"].setdefault("current_model_revision", int(rt.model_revision))
        body["error"]["recovery"]["model_revision"] = int(rt.model_revision)
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(EVALMOD.EvalError)
async def eval_error_handler(request: Request, exc: EVALMOD.EvalError):
    details = copy.deepcopy(dict(exc.details))
    body = {
        "ok": False,
        "schema": EVALMOD.EVAL_SCHEMA,
        "version": EVALMOD.EVAL_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if int(exc.status) in (400, 404, 409, 413, 429) else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(int(exc.status) >= 500 or exc.code == "stale"),
                "message": exc.message,
                "field": details.get("field"),
            },
        },
        "labels": {
            "privacy": "evaluation errors never include private row or prompt text",
            "authoritative": "evaluation metrics are computed in Python/PyTorch on a private shadow model",
        },
    }
    rt = _CURRENT_RT.get()
    if rt is not None:
        body["model_revision"] = int(rt.model_revision)
        body["error"]["details"].setdefault("current_model_revision", int(rt.model_revision))
        body["error"]["recovery"]["model_revision"] = int(rt.model_revision)
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(BACKMOD.BackwardError)
async def backward_error_handler(request: Request, exc: BACKMOD.BackwardError):
    details = copy.deepcopy(dict(exc.details))
    body = {
        "ok": False,
        "schema": BACKMOD.BACKWARD_SCHEMA,
        "version": BACKMOD.BACKWARD_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if int(exc.status) in (400, 404, 409, 413, 429) else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(int(exc.status) >= 500 or exc.code == "stale"),
                "message": exc.message,
                "field": details.get("field"),
            },
        },
        "labels": {
            "privacy": "backward errors never include private row text or token contents",
            "authoritative": "loss and local VJP calculations are performed in Python/PyTorch; live weights are never mutated",
        },
    }
    rt = _CURRENT_RT.get()
    if rt is not None:
        body["model_revision"] = int(rt.model_revision)
        body["error"]["details"].setdefault("current_model_revision", int(rt.model_revision))
        body["error"]["recovery"]["model_revision"] = int(rt.model_revision)
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(OPTMOD.OptimizerError)
async def optimizer_error_handler(request: Request, exc: OPTMOD.OptimizerError):
    details = copy.deepcopy(dict(exc.details))
    body = {
        "ok": False,
        "schema": OPTMOD.OPTIMIZER_SCHEMA,
        "version": OPTMOD.OPTIMIZER_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if int(exc.status) in (400, 404, 409, 413, 429) else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(int(exc.status) >= 500 or exc.code == "stale"),
                "message": exc.message,
                "field": details.get("field"),
            },
        },
        "labels": {
            "privacy": "optimizer errors never include private row text or token contents",
            "authoritative": "gradient accumulation, clipping, SGD/AdamW, schedules and commits are performed in Python/PyTorch; nonfinite updates abort atomically",
        },
    }
    rt = _CURRENT_RT.get()
    if rt is not None:
        body["model_revision"] = int(rt.model_revision)
        body["error"]["details"].setdefault("current_model_revision", int(rt.model_revision))
        body["error"]["recovery"]["model_revision"] = int(rt.model_revision)
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(SCRATCHMOD.ScratchError)
async def scratch_error_handler(request: Request, exc: SCRATCHMOD.ScratchError):
    details = copy.deepcopy(dict(exc.details))
    return JSONResponse(status_code=exc.status, content={
        "ok": False,
        "schema": SCRATCHMOD.SCRATCH_SCHEMA,
        "version": SCRATCHMOD.SCRATCH_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if int(exc.status) < 500 else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(int(exc.status) >= 500),
                "message": exc.message,
            },
        },
    })


@app.exception_handler(FITMOD.FitError)
async def fit_error_handler(request: Request, exc: FITMOD.FitError):
    details = copy.deepcopy(dict(exc.details))
    body = {
        "ok": False,
        "schema": FITMOD.FIT_SCHEMA,
        "version": FITMOD.FIT_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if int(exc.status) in (400, 404, 409, 413, 429) else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(int(exc.status) >= 500 or exc.code == "stale"),
                "message": exc.message,
                "field": details.get("field"),
            },
        },
        "labels": {
            "privacy": "fit errors never include private row text or token contents",
            "authoritative": "loss, real autograd backward, optimizer updates, schedules, validation and fixed-prompt generation are performed in Python/PyTorch",
            "state": "paused edits and resets record provenance; live weights change only on committed optimizer updates or an explicit start reset",
        },
    }
    rt = _CURRENT_RT.get()
    if rt is not None:
        body["model_revision"] = int(rt.model_revision)
        body["error"]["details"].setdefault("current_model_revision", int(rt.model_revision))
        body["error"]["recovery"]["model_revision"] = int(rt.model_revision)
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(CHECKPOINTMOD.CheckpointError)
async def checkpoint_error_handler(request: Request, exc: CHECKPOINTMOD.CheckpointError):
    details = copy.deepcopy(dict(exc.details))
    body = {
        "ok": False,
        "schema": CHECKPOINTMOD.CHECKPOINT_SCHEMA,
        "version": CHECKPOINTMOD.CHECKPOINT_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if int(exc.status) in (400, 404, 409, 413, 429) else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(int(exc.status) >= 500 or exc.code == "stale"),
                "message": exc.message,
                "field": details.get("field"),
            },
        },
        "labels": {
            "privacy": "checkpoint errors never include private row/prompt text or absolute filesystem paths",
            "safety": "validation failures leave the active model, job, plan and prior snapshots unchanged",
        },
    }
    rt = _CURRENT_RT.get()
    if rt is not None:
        body["model_revision"] = int(rt.model_revision)
        body["error"]["details"].setdefault("current_model_revision", int(rt.model_revision))
        body["error"]["recovery"]["model_revision"] = int(rt.model_revision)
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(CACHEMOD.CacheError)
async def cache_error_handler(request: Request, exc: CACHEMOD.CacheError):
    body = {
        "schema": CACHEMOD.CACHE_SCHEMA,
        "version": CACHEMOD.CACHE_VERSION,
        "ok": False,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": exc.details,
            "recovery": {
                "action": "fix_request" if exc.status == 400 else "refresh_and_retry",
                "reason": str(exc.details.get("reason") or exc.code),
                "retryable": bool(exc.status >= 500 or exc.code == "stale"),
                "message": exc.message,
                "session_revision": int(S.revision),
                "valid_actions": [],
                "closed": False,
            },
        },
    }
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(ADAPTMOD.AdaptError)
async def adapt_error_handler(request: Request, exc: ADAPTMOD.AdaptError):
    details = copy.deepcopy(dict(exc.details))
    body = {
        "ok": False,
        "schema": ADAPTMOD.ADAPT_SCHEMA,
        "version": ADAPTMOD.ADAPT_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if int(exc.status) in (400, 404, 409, 413, 429) else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(int(exc.status) >= 500 or exc.code == "stale"),
                "message": exc.message,
                "field": details.get("field"),
            },
        },
        "labels": {
            "privacy": "adaptation errors never include private row or prompt text",
            "authoritative": "selections, LoRA factors, update math and drift metrics are computed in Python/PyTorch",
        },
    }
    rt = _CURRENT_RT.get()
    if rt is not None:
        body["model_revision"] = int(rt.model_revision)
        body["error"]["details"].setdefault("current_model_revision", int(rt.model_revision))
        body["error"]["recovery"]["model_revision"] = int(rt.model_revision)
    return JSONResponse(status_code=exc.status, content=body, headers={
        "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
    })


@app.exception_handler(PREFMOD.PreferenceError)
async def preference_error_handler(request: Request, exc: PREFMOD.PreferenceError):
    details = copy.deepcopy(dict(exc.details))
    body = {
        "ok": False,
        "schema": PREFMOD.PREF_SCHEMA,
        "version": PREFMOD.PREF_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if int(exc.status) in (400, 404, 409, 413, 429) else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(int(exc.status) >= 500 or exc.code == "stale"),
                "message": exc.message,
                "field": details.get("field"),
            },
        },
        "labels": {
            "privacy": "preference errors never include private row, prompt or completion text",
            "authoritative": "preference losses, gradients, reference checks and held-out metrics are computed in Python/PyTorch",
        },
    }
    rt = _CURRENT_RT.get()
    if rt is not None:
        body["model_revision"] = int(rt.model_revision)
        body["error"]["details"].setdefault("current_model_revision", int(rt.model_revision))
        body["error"]["recovery"]["model_revision"] = int(rt.model_revision)
    return JSONResponse(status_code=exc.status, content=body, headers={
        "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
    })


@app.exception_handler(DISTMOD.DistillError)
async def distill_error_handler(request: Request, exc: DISTMOD.DistillError):
    details = copy.deepcopy(dict(exc.details))
    body = {
        "ok": False,
        "schema": DISTMOD.DISTILL_SCHEMA,
        "version": DISTMOD.DISTILL_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if int(exc.status) in (400, 404, 409, 413, 429) else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(int(exc.status) >= 500 or exc.code == "stale"),
                "message": exc.message,
                "field": details.get("field"),
            },
        },
        "labels": {
            "privacy": "distillation errors never include private row, prompt or generated text",
            "authoritative": "distillation losses, gradients, teacher checks and held-out metrics are computed in Python/PyTorch",
        },
    }
    rt = _CURRENT_RT.get()
    if rt is not None:
        body["model_revision"] = int(rt.model_revision)
        body["error"]["details"].setdefault("current_model_revision", int(rt.model_revision))
        body["error"]["recovery"]["model_revision"] = int(rt.model_revision)
    return JSONResponse(status_code=exc.status, content=body, headers={
        "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
    })


@app.exception_handler(SPECMOD.SpeculateError)
async def speculate_error_handler(request: Request, exc: SPECMOD.SpeculateError):
    details = copy.deepcopy(dict(exc.details))
    body = {
        "ok": False,
        "schema": SPECMOD.SPECULATE_SCHEMA,
        "version": SPECMOD.SPECULATE_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if int(exc.status) in (400, 404, 409, 413, 429) else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(int(exc.status) >= 500 or exc.code == "stale"),
                "message": exc.message,
                "field": details.get("field"),
            },
        },
        "labels": {
            "authoritative": "speculative decoding math, caches, draws and parity checks are computed in Python/PyTorch",
            "phase": "engine state is paused between requests; no speculative work runs while paused",
        },
    }
    rt = _CURRENT_RT.get()
    if rt is not None:
        body["model_revision"] = int(rt.model_revision)
        body["error"]["details"].setdefault("current_model_revision", int(rt.model_revision))
        body["error"]["recovery"]["model_revision"] = int(rt.model_revision)
    return JSONResponse(status_code=exc.status, content=body, headers={
        "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
    })


@app.exception_handler(STRUCTMOD.StructuredError)
async def structured_error_handler(request: Request, exc: STRUCTMOD.StructuredError):
    details = copy.deepcopy(dict(exc.details))
    body = {
        "ok": False,
        "schema": STRUCTMOD.STRUCTURED_SCHEMA,
        "version": STRUCTMOD.STRUCTURED_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if int(exc.status) in (400, 404, 409, 413, 429) else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(int(exc.status) >= 500),
                "message": exc.message,
                "field": details.get("field"),
            },
        },
        "labels": {
            "authoritative": "constraint byte transitions, token masks, sampler arithmetic, renormalization, template rendering and tokenization are computed in Python/PyTorch",
            "conflicts": "constraint conflicts and budget exhaustion do not mutate committed cache/parser/output/RNG state; undo restores the previous snapshot",
        },
    }
    rt = _CURRENT_RT.get()
    if rt is not None:
        body["model_revision"] = int(rt.model_revision)
        body["error"]["details"].setdefault("current_model_revision", int(rt.model_revision))
        body["error"]["recovery"]["model_revision"] = int(rt.model_revision)
    return JSONResponse(status_code=exc.status, content=body, headers={
        "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
    })


@app.exception_handler(RETRIEVALMOD.RetrievalError)
async def retrieval_error_handler(request: Request, exc: RETRIEVALMOD.RetrievalError):
    details = copy.deepcopy(dict(exc.details))
    body = {
        "ok": False,
        "schema": RETRIEVALMOD.RETRIEVAL_SCHEMA,
        "version": RETRIEVALMOD.RETRIEVAL_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if int(exc.status) in (400, 404, 409, 413, 429) else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(int(exc.status) >= 500),
                "message": exc.message,
                "field": details.get("field"),
            },
        },
        "labels": {
            "authoritative": "chunk offsets, pooling, similarity scores, prompt tokenization, paired forwards, target log-probabilities and attention patterns are computed in Python/PyTorch",
            "retrieval": "retrieval ranks local document text only; it does not verify facts or create a verified citation",
        },
    }
    rt = _CURRENT_RT.get()
    if rt is not None:
        body["model_revision"] = int(rt.model_revision)
        body["error"]["details"].setdefault("current_model_revision", int(rt.model_revision))
        body["error"]["recovery"]["model_revision"] = int(rt.model_revision)
    return JSONResponse(status_code=exc.status, content=body, headers={
        "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
    })


@app.exception_handler(MULTIMODALMOD.MultimodalError)
async def multimodal_error_handler(request: Request, exc: MULTIMODALMOD.MultimodalError):
    details = copy.deepcopy(dict(exc.details))
    body = {
        "ok": False,
        "schema": MULTIMODALMOD.MULTIMODAL_SCHEMA,
        "version": MULTIMODALMOD.MULTIMODAL_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if int(exc.status) in (400, 404, 409, 413, 429) else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(int(exc.status) >= 500),
                "message": exc.message,
                "field": details.get("field"),
            },
        },
        "labels": {
            "authoritative": "image decode/resize/patch projection/vision encoder/connector/decoder logits, target loss and connector updates are computed in Python/PyTorch",
            "untrained": "scratch decoder and vision encoder are untrained; connector outputs before training are untrained examples",
        },
    }
    rt = _CURRENT_RT.get()
    if rt is not None:
        body["model_revision"] = int(rt.model_revision)
        body["error"]["details"].setdefault("current_model_revision", int(rt.model_revision))
        body["error"]["recovery"]["model_revision"] = int(rt.model_revision)
    return JSONResponse(status_code=exc.status, content=body, headers={
        "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
    })


@app.exception_handler(RUNTIMEMOD.RuntimeLabError)
async def runtime_error_handler(request: Request, exc: RUNTIMEMOD.RuntimeLabError):
    details = copy.deepcopy(dict(exc.details))
    body = {
        "ok": False,
        "schema": RUNTIMEMOD.RUNTIME_SCHEMA,
        "version": RUNTIMEMOD.RUNTIME_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if int(exc.status) in (400, 404, 409, 413, 429) else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(int(exc.status) >= 500),
                "message": exc.message,
                "field": details.get("field"),
            },
        },
        "labels": {
            "authoritative": "timings, attention outputs/parity, storage counts and precision/optimizer updates are computed in Python/PyTorch",
            "revision": "runtime measurement state is bound to the active workspace model revision/weights/tokenizer",
        },
    }
    rt = _CURRENT_RT.get()
    if rt is not None:
        body["model_revision"] = int(rt.model_revision)
        body["error"]["details"].setdefault("current_model_revision", int(rt.model_revision))
        body["error"]["recovery"]["model_revision"] = int(rt.model_revision)
    return JSONResponse(status_code=exc.status, content=body, headers={
        "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
    })


@app.exception_handler(LESSONSMOD.LessonError)
async def lesson_error_handler(request: Request, exc: LESSONSMOD.LessonError):
    details = copy.deepcopy(dict(exc.details))
    body = {
        "ok": False,
        "schema": LESSONSMOD.LESSONS_SCHEMA,
        "version": LESSONSMOD.LESSONS_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if int(exc.status) in (400, 404, 409, 413) else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(int(exc.status) >= 500 or exc.code == "stale_baseline"),
                "message": exc.message,
                "field": details.get("field"),
            },
        },
        "labels": {
            "safety": "lesson baselines/challenges are workspace-scoped and bound to the active model revision; failures leave state unchanged",
            "authoritative": "formula values, checks and parameter counts are computed in Python/PyTorch",
        },
    }
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(FEATURESMOD.FeatureError)
async def feature_error_handler(request: Request, exc: FEATURESMOD.FeatureError):
    details = copy.deepcopy(dict(exc.details))
    body = {
        "ok": False,
        "schema": FEATURESMOD.FEATURES_SCHEMA,
        "version": FEATURESMOD.FEATURES_VERSION,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": details,
            "recovery": {
                "action": "fix_request" if int(exc.status) in (400, 404, 409, 413, 429) else "refresh_and_retry",
                "reason": str(details.get("reason") or exc.code),
                "retryable": bool(int(exc.status) >= 500 or exc.code == "stale"),
                "message": exc.message,
                "field": details.get("field"),
            },
        },
        "labels": {
            "authoritative": "captures, probe/SAE math, intervention logits and parity checks are computed in Python/PyTorch",
            "binding": "feature workbench state is bound to workspace/model revision, weights/tokenizer and capture/basis fingerprints",
            "hypotheses": "feature names/labels supplied by the user are unverified hypotheses, never facts",
        },
    }
    rt = _CURRENT_RT.get()
    if rt is not None:
        body["model_revision"] = int(rt.model_revision)
        body["error"]["details"].setdefault("current_model_revision", int(rt.model_revision))
        body["error"]["recovery"]["model_revision"] = int(rt.model_revision)
    return JSONResponse(status_code=exc.status, content=body, headers={
        "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
    })


@app.exception_handler(WEIGHTMOD.WeightsError)
async def weights_error_handler(request: Request, exc: WEIGHTMOD.WeightsError):
    body = {
        "schema": WEIGHTMOD.WEIGHTS_SCHEMA,
        "version": WEIGHTMOD.WEIGHTS_VERSION,
        "ok": False,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": exc.details,
            "recovery": {
                "action": "fix_request" if exc.status == 400 else "refresh_and_retry",
                "reason": str(exc.details.get("reason") or exc.code),
                "retryable": bool(exc.status >= 500 or exc.code == "stale"),
                "message": exc.message,
                "session_revision": int(S.revision),
                "valid_actions": [],
                "closed": False,
            },
        },
        "bind": {
            "session_revision": int(S.revision),
            "compute_revision": int(S.compute_revision),
            "model_version": int(model.version),
            "cache_version": int(S.cache.version),
            "branch": S.branch,
        },
    }
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(SURGERYMOD.SurgeryError)
async def surgery_error_handler(request: Request, exc: SURGERYMOD.SurgeryError):
    action = "fix_request" if exc.status == 400 else ("route_to_builder" if exc.code == "requires_builder" else "refresh_and_retry")
    body = {
        "schema": SURGERYMOD.SURGERY_SCHEMA,
        "version": SURGERYMOD.SURGERY_VERSION,
        "ok": False,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": exc.details,
            "recovery": {
                "action": action,
                "reason": str(exc.details.get("reason") or exc.code),
                "retryable": bool(exc.status >= 500 or exc.code == "stale"),
                "message": exc.message,
                "session_revision": int(S.revision),
                "valid_actions": [],
                "closed": False,
            },
        },
        "bind": {
            "session_revision": int(S.revision),
            "compute_revision": int(S.compute_revision),
            "model_version": int(model.version),
            "cache_version": int(S.cache.version),
            "branch": S.branch,
        },
    }
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(ControlError)
async def control_error_handler(request: Request, exc: ControlError):
    return JSONResponse(status_code=exc.status_code, content=exc.body())


@app.exception_handler(NB.NotebookError)
async def notebook_error_handler(request: Request, exc: NB.NotebookError):
    body = {
        "schema": NB.NOTEBOOK_SCHEMA,
        "version": NB.NOTEBOOK_VERSION,
        "ok": False,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": exc.details,
            "recovery": {
                "action": "fix_request" if exc.status < 500 else "refresh_and_retry",
                "reason": str(exc.details.get("reason") or exc.code),
                "retryable": bool(exc.status >= 500 or exc.code in ("incompatible_model", "incompatible_tokenizer", "incompatible_knobs", "missing_asset", "unsupported_state", "manifest_integrity_failed")),
                "message": exc.message,
            },
        },
    }
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(T.TextError)
async def text_error_handler(request: Request, exc: T.TextError):
    body = {
        "schema": T.TEXT_SCHEMA,
        "version": T.TEXT_VERSION,
        "ok": False,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": exc.details,
            "recovery": {
                "action": "fix_request" if exc.status == 400 else "refresh_and_retry",
                "reason": str(exc.details.get("reason") or exc.code),
                "retryable": bool(exc.status >= 500 or exc.code == "stale"),
                "message": exc.message,
                "session_revision": int(S.revision),
                "valid_actions": [],
                "closed": False,
            },
        },
    }
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(EMBMOD.EmbeddingError)
async def embedding_error_handler(request: Request, exc: EMBMOD.EmbeddingError):
    body = {
        "schema": EMBMOD.EMBEDDING_SCHEMA,
        "version": EMBMOD.EMBEDDING_VERSION,
        "ok": False,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": exc.details,
            "recovery": {
                "action": "fix_request" if exc.status == 400 else "refresh_and_retry",
                "reason": str(exc.details.get("reason") or exc.code),
                "retryable": bool(exc.status >= 500 or exc.code == "stale"),
                "message": exc.message,
                "session_revision": int(S.revision),
                "valid_actions": [],
                "closed": False,
            },
        },
    }
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(NORMMOD.NormError)
async def norm_error_handler(request: Request, exc: NORMMOD.NormError):
    body = {
        "schema": NORMMOD.NORM_SCHEMA,
        "version": NORMMOD.NORM_VERSION,
        "ok": False,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": exc.details,
            "recovery": {
                "action": "fix_request" if exc.status == 400 else "refresh_and_retry",
                "reason": str(exc.details.get("reason") or exc.code),
                "retryable": bool(exc.status >= 500 or exc.code == "stale"),
                "message": exc.message,
                "session_revision": int(S.revision),
                "valid_actions": [],
                "closed": False,
            },
        },
    }
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(QKVMOD.QkvError)
async def qkv_error_handler(request: Request, exc: QKVMOD.QkvError):
    body = {
        "schema": QKVMOD.QKV_SCHEMA,
        "version": QKVMOD.QKV_VERSION,
        "ok": False,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": exc.details,
            "recovery": {
                "action": "fix_request" if exc.status == 400 else "refresh_and_retry",
                "reason": str(exc.details.get("reason") or exc.code),
                "retryable": bool(exc.status >= 500 or exc.code == "stale"),
                "message": exc.message,
                "session_revision": int(S.revision),
                "valid_actions": [],
                "closed": False,
            },
        },
    }
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(CONTEXTMOD.ContextError)
async def context_error_handler(request: Request, exc: CONTEXTMOD.ContextError):
    body = {
        "schema": CONTEXTMOD.CONTEXT_SCHEMA,
        "version": CONTEXTMOD.CONTEXT_VERSION,
        "ok": False,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": exc.details,
            "recovery": {
                "action": "fix_request" if exc.status in (400, 422) else "refresh_and_retry",
                "reason": str(exc.details.get("reason") or exc.code),
                "retryable": bool(exc.status >= 500 or exc.code == "stale"),
                "message": exc.message,
                "session_revision": int(S.revision),
                "valid_actions": [],
                "closed": False,
            },
        },
    }
    return JSONResponse(status_code=exc.status, content=body, headers={"Cache-Control": "no-store"})


@app.exception_handler(POSMOD.PositionError)
async def position_error_handler(request: Request, exc: POSMOD.PositionError):
    body = {
        "schema": POSMOD.POSITION_SCHEMA,
        "version": POSMOD.POSITION_VERSION,
        "ok": False,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": exc.details,
            "recovery": {
                "action": "fix_request" if exc.status == 400 else "refresh_and_retry",
                "reason": str(exc.details.get("reason") or exc.code),
                "retryable": bool(exc.status >= 500 or exc.code == "stale"),
                "message": exc.message,
                "session_revision": int(S.revision),
                "valid_actions": [],
                "closed": False,
            },
        },
    }
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(SCOREMOD.ScoresError)
async def scores_error_handler(request: Request, exc: SCOREMOD.ScoresError):
    body = {
        "schema": SCOREMOD.SCORES_SCHEMA,
        "version": SCOREMOD.SCORES_VERSION,
        "ok": False,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": exc.details,
            "recovery": {
                "action": "fix_request" if exc.status == 400 else "refresh_and_retry",
                "reason": str(exc.details.get("reason") or exc.code),
                "retryable": bool(exc.status >= 500 or exc.code == "stale"),
                "message": exc.message,
                "session_revision": int(S.revision),
                "valid_actions": [],
                "closed": False,
            },
        },
    }
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(MIXMOD.MixError)
async def mix_error_handler(request: Request, exc: MIXMOD.MixError):
    body = {
        "schema": MIXMOD.MIX_SCHEMA,
        "version": MIXMOD.MIX_VERSION,
        "ok": False,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": exc.details,
            "recovery": {
                "action": "fix_request" if exc.status == 400 else "refresh_and_retry",
                "reason": str(exc.details.get("reason") or exc.code),
                "retryable": bool(exc.status >= 500 or exc.code == "stale"),
                "message": exc.message,
                "session_revision": int(S.revision),
                "valid_actions": [],
                "closed": False,
            },
        },
    }
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(MLPMOD.MlpError)
async def mlp_error_handler(request: Request, exc: MLPMOD.MlpError):
    body = {
        "schema": MLPMOD.MLP_SCHEMA,
        "version": MLPMOD.MLP_VERSION,
        "ok": False,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": exc.details,
            "recovery": {
                "action": "fix_request" if exc.status == 400 else "refresh_and_retry",
                "reason": str(exc.details.get("reason") or exc.code),
                "retryable": bool(exc.status >= 500 or exc.code == "stale"),
                "message": exc.message,
                "session_revision": int(S.revision),
                "valid_actions": [],
                "closed": False,
            },
        },
    }
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(READOUTMOD.ReadoutError)
async def readout_error_handler(request: Request, exc: READOUTMOD.ReadoutError):
    body = {
        "schema": READOUTMOD.READOUT_SCHEMA,
        "version": READOUTMOD.READOUT_VERSION,
        "ok": False,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": exc.details,
            "recovery": {
                "action": "fix_request" if exc.status == 400 else "refresh_and_retry",
                "reason": str(exc.details.get("reason") or exc.code),
                "retryable": bool(exc.status >= 500 or exc.code == "stale"),
                "message": exc.message,
                "session_revision": int(S.revision),
                "valid_actions": [],
                "closed": False,
            },
        },
    }
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(SAMPLINGMOD.SamplingError)
async def sampling_error_handler(request: Request, exc: SAMPLINGMOD.SamplingError):
    body = {
        "schema": SAMPLINGMOD.SAMPLING_SCHEMA,
        "version": SAMPLINGMOD.SAMPLING_VERSION,
        "ok": False,
        "detail": exc.message,
        "error": {
            "code": exc.code,
            "message": exc.message,
            "status": int(exc.status),
            "details": exc.details,
            "recovery": {
                "action": "fix_request" if exc.status == 400 else "refresh_and_retry",
                "reason": str(exc.details.get("reason") or exc.code),
                "retryable": bool(exc.status >= 500 or exc.code == "stale"),
                "message": exc.message,
                "session_revision": int(S.revision),
                "valid_actions": [],
                "closed": False,
            },
        },
    }
    return JSONResponse(status_code=exc.status, content=body)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    details = []
    for err in exc.errors():
        details.append({
            "loc": [str(x) for x in err.get("loc", [])],
            "msg": str(err.get("msg", "")),
            "type": str(err.get("type", "")),
        })
    message = "invalid request: " + "; ".join(d["msg"] for d in details[:4])
    recovery = {
        "action": "fix_request",
        "reason": "validation_failed",
        "retryable": False,
        "message": message,
        "state": None,
        "revision": None,
        "session_revision": S.revision,
        "cursor": None,
        "boundary": None,
        "valid_actions": [],
        "closed": False,
    }
    return JSONResponse(
        status_code=422,
        content={
            "ok": False,
            "detail": message,
            "error": {
                "code": "invalid_request",
                "message": message,
                "status": 422,
                "details": details,
                "recovery": recovery,
            },
        },
    )


def locked(fn):
    """Read-only access to the section of committed state under the session lock."""
    with S.lock:
        return fn()


def v1_mutation(fn):
    """Serialize an old v1 mutation and reject it while a live control owns the session."""
    return ctl.run_v1_mutation(fn)


class GuardedStreamingResponse(StreamingResponse):
    """StreamingResponse that always releases its v1 generation guard (including disconnect)."""

    def __init__(self, content, *, release, **kwargs):
        super().__init__(content, **kwargs)
        self._release = release
        self._released = False

    def _release_once(self):
        if not self._released:
            self._released = True
            try:
                self._release()
            except Exception:
                pass

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._release_once()


def control_result(result: ControlResult):
    return JSONResponse(status_code=result.status, content=result.body)


# ------------------------------------------------------------ workspaces/files
def _workspace_payload(ws: WorkspaceState) -> dict[str, Any]:
    info = _workspace_info(ws)
    info["workspace"] = {
        "id": ws.id,
        "legacy": bool(ws.legacy),
        "created_at": ws.created_at,
        "last_used": ws.last_used,
    }
    info["model_revision"] = int(ws.runtime.model_revision)
    info["model"] = _runtime_model_public(ws.runtime)
    return info


def _parse_expected_model_revision(body: Mapping[str, Any]) -> int | None:
    val = body.get("expected_model_revision")
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise REGMOD.RegistryError(
            "invalid_request", "expected_model_revision must be a non-negative integer",
            status=400, reason="invalid_model_revision",
        )
    return int(val)


@app.get("/api/model/status")
def model_status():
    ws = current_workspace()
    return _model_status_payload(ws)


@app.get("/api/models")
def models_list():
    ws = current_workspace()
    return _catalog_payload(ws)


def _swap_workspace_model(ws: WorkspaceState, model_id: str, *, expected: int | None = None,
                          swap_id: str | None = None,
                          loader_fn: Any = None) -> dict[str, Any]:
    """Atomic workspace model swap shared by /api/model/swap and the builder.

    The target is fully validated and loaded off to the side; the active runtime,
    session, cache, edits and model revision are only replaced after successful
    activation.  Any cancellation or failure preserves the current model state.
    """
    with ws.model_lock:
        cur = ws.runtime
        if expected is not None and expected != int(cur.model_revision):
            raise REGMOD.RegistryError(
                "stale", f"expected model revision {expected} does not match active revision {int(cur.model_revision)}",
                status=409, reason="model_revision_changed", current_model_revision=int(cur.model_revision),
                expected_model_revision=expected,
            )
        if ws.model_swap is not None:
            raise REGMOD.RegistryError(
                "busy", "another model swap is already in progress in this workspace",
                status=409, reason="swap_in_progress", swap=_swap_public(ws.model_swap),
            )
        sid = swap_id or f"swap-{secrets.token_hex(6)}"
        swap_rec = {
            "swap_id": sid,
            "target_model_id": model_id,
            "started_at": time.time(),
            "cancel_event": threading.Event(),
            "cancelled": False,
            "base_revision": int(cur.model_revision),
        }
        with _MODEL_DELETE_LOCK:
            ws.model_swap = swap_rec

    def _clear(rec: dict[str, Any]) -> None:
        with ws.model_lock:
            if ws.model_swap is rec:
                ws.model_swap = None

    def _reject(exc: REGMOD.RegistryError, rec: dict[str, Any]) -> None:
        _clear(rec)
        with ws.model_lock:
            active_rev = int(ws.runtime.model_revision)
            cancelled = exc.code == "cancelled"
            ws.last_model_recovery = {
                "action": "swap_cancelled" if cancelled else "swap_rejected",
                "target_model_id": model_id,
                "reason": str(exc.details.get("reason") or exc.code),
                "message": exc.message,
                "active_model_revision": active_rev,
                "active_preserved": True,
                "at": time.time(),
            }

    loader = loader_fn or (lambda ev: _load_model_from_workspace_dir(ws.workspace_dir, model_id, cancel_event=ev))
    try:
        m, t, info = loader(swap_rec["cancel_event"])
    except REGMOD.RegistryError as exc:
        _reject(exc, swap_rec)
        raise
    except BUILDERMOD.BuilderError as exc:
        err = REGMOD.RegistryError(exc.code, exc.message, status=exc.status,
                                   reason=str(exc.details.get("reason") or exc.code), **{
                                       k: v for k, v in exc.details.items() if k != "reason"
                                   })
        _reject(err, swap_rec)
        raise err
    except Exception as exc:
        err = REGMOD.RegistryError("load_failed", f"model swap failed before activation: {type(exc).__name__}: {exc}",
                                   status=409, reason="load_failed", target_model_id=model_id)
        _reject(err, swap_rec)
        raise err

    try:
        with ws.model_lock:
            if ws.closed:
                raise REGMOD.RegistryError("not_found", "workspace closed during model swap", status=404, reason="workspace_closed")
            if swap_rec["cancel_event"].is_set() or swap_rec.get("cancelled"):
                raise REGMOD.RegistryError("cancelled", "model swap was cancelled before activation", status=409, reason="swap_cancelled")
            if ws.model_swap is not swap_rec or ws.runtime is not cur:
                raise REGMOD.RegistryError("busy", "workspace changed while loading the model", status=409, reason="swap_superseded")
            new_rev = int(cur.model_revision) + 1
            new_rt = _runtime_loaded(
                ws.id, workspace_dir=ws.workspace_dir, model=m, tok=t,
                model_info=info, model_revision=new_rev,
            )
            old = cur
            old.superseded = True
            _backward_release_ws(ws, "model_swapped")
            ws.runtime = new_rt
            _replace_default_runtime(old, new_rt)
            ws.model_swap = None
            ws.last_model_recovery = None
            persisted = _write_model_selection(
                ws.workspace_dir, model_id=model_id, unloaded=False, model_revision=new_rev,
            )
            now = time.time()
            ws.model_revision_log.append({
                "at": now, "action": "swap", "model_revision": int(new_rev),
                "previous_model_revision": int(old.model_revision),
                "model_id": model_id, "unloaded": False,
            })
            ws.touch(now)
            payload = _model_status_payload(ws)
            previous_rev = int(old.model_revision)
    except REGMOD.RegistryError as exc:
        _reject(exc, swap_rec)
        raise
    except Exception as exc:
        err = REGMOD.RegistryError("load_failed", f"model swap failed during activation: {type(exc).__name__}: {exc}",
                                   status=409, reason="load_failed", target_model_id=model_id)
        _reject(err, swap_rec)
        raise err
    try:
        old.shutdown()
    except Exception:
        pass
    TRIMMER.released()
    return {
        **payload,
        "ok": True,
        "swapped": True,
        "previous_model_revision": previous_rev,
        "selection_persisted": bool(persisted),
    }


@app.get("/api/models/{model_id}")
def models_inspect(model_id: str):
    if not isinstance(model_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", model_id) or ".." in model_id:
        raise REGMOD.RegistryError("invalid_request", "model id is not a safe local catalog id", status=400, reason="invalid_model_id")
    ws = current_workspace()
    info = _inspect_model_from_workspace_dir(ws.workspace_dir, model_id)
    if info is None:
        raise REGMOD.RegistryError("not_found", f"local model {model_id!r} is not in the configured model roots",
                                   status=404, reason="unknown_model", model_id=model_id)
    return {
        **info,
        "schema": REGMOD.REGISTRY_SCHEMA,
        "version": REGMOD.REGISTRY_VERSION,
        "active": _runtime_model_public(ws.runtime),
        "model_revision": int(ws.runtime.model_revision),
        "offline": True,
    }


@app.post("/api/model/swap")
def model_swap(body: dict = Body(default={})):
    body = body or {}
    if not isinstance(body, dict):
        raise REGMOD.RegistryError("invalid_request", "swap request must be a JSON object", status=400, reason="invalid_request")
    model_id = body.get("model_id")
    if not isinstance(model_id, str) or not model_id:
        raise REGMOD.RegistryError("invalid_request", "model_id is required", status=400, reason="invalid_model_id")
    expected = _parse_expected_model_revision(body)
    swap_id = body.get("swap_id")
    if swap_id is not None:
        if not isinstance(swap_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", swap_id):
            raise REGMOD.RegistryError("invalid_request", "swap_id must be a short safe opaque id", status=400, reason="invalid_swap_id")
    ws = current_workspace()
    return _swap_workspace_model(ws, model_id, expected=expected, swap_id=swap_id)


@app.get("/api/builder/schema")
def builder_schema():
    ws = current_workspace()
    out = BUILDERMOD.builder_schema()
    out["workspace_id"] = ws.id
    out["model_revision"] = int(ws.runtime.model_revision)
    out["active"] = _runtime_model_public(ws.runtime)
    out["models"] = _workspace_builder_store(ws.workspace_dir).list_models()
    return out


@app.post("/api/builder/preview")
def builder_preview(body: dict = Body(default={})):
    ws = current_workspace()
    out = BUILDERMOD.preview_request(body if isinstance(body, Mapping) else {})
    out["workspace_id"] = ws.id
    out["model_revision"] = int(ws.runtime.model_revision)
    out["labels"] = {
        **(out.get("labels") or {}),
        "revision": "preview is derived from the submitted specification and bound to the workspace's current model_revision",
    }
    return out


@app.get("/api/builder/models")
def builder_models():
    ws = current_workspace()
    store = _workspace_builder_store(ws.workspace_dir)
    return {
        "ok": True,
        "schema": BUILDERMOD.BUILDER_SCHEMA,
        "version": BUILDERMOD.BUILDER_VERSION,
        "workspace_id": ws.id,
        "model_revision": int(ws.runtime.model_revision),
        "active": _runtime_model_public(ws.runtime),
        "models": store.list_models(),
        "labels": {
            "isolation": "built checkpoints are stored only in this owner-private workspace directory; other owners and default registry roots cannot see them",
            "training": "models built here start untrained; models trained from scratch record their training details",
            "reload": "use /api/model/swap with the built model id to reload it at a new model revision",
        },
    }


@app.get("/api/builder/models/{model_id}")
def builder_model_detail(model_id: str):
    ws = current_workspace()
    store = _workspace_builder_store(ws.workspace_dir)
    path = store.path_for(model_id)
    info = MODEL_REGISTRY.inspect_path(path, model_id=model_id)
    info = _attach_builder_metadata(dict(info), store, model_id)
    return {
        **info,
        "schema": BUILDERMOD.BUILDER_SCHEMA,
        "version": BUILDERMOD.BUILDER_VERSION,
        "files": store.files_manifest(model_id),
        "active": _runtime_model_public(ws.runtime),
        "model_revision": int(ws.runtime.model_revision),
    }


@app.delete("/api/builder/models/{model_id}")
def builder_model_delete(model_id: str):
    """Remove one built model of this owner. A model that is open in any of the owner's tabs stays."""
    ws = current_workspace()
    store = _workspace_builder_store(ws.workspace_dir)
    store.path_for(model_id)
    # A load publishes its target before opening the files. It installs the runtime before clearing the target.
    with _MODEL_DELETE_LOCK:
        # Listed inside the lock, or a tab opened a moment ago could be missed.
        with _WORKSPACES_LOCK:
            mine = [w for w in _WORKSPACES.values() if str(w.workspace_dir) == str(ws.workspace_dir)]
        if any((w.model_swap or {}).get("target_model_id") == model_id or
               (w.runtime.model_id == model_id and w.runtime.model_state != "unloaded") for w in mine):
            raise BUILDERMOD.BuilderError("busy", "this model is open or loading", status=409,
                                          details={"reason": "model_in_use", "model_id": model_id})
        store.delete(model_id)
    return {"ok": True, "deleted": True, "model_id": model_id}


@app.get("/api/builder/models/{model_id}/export")
def builder_model_export(model_id: str, manifest: int = 0):
    ws = current_workspace()
    store = _workspace_builder_store(ws.workspace_dir)
    model_id = store.validate_id(model_id)
    if manifest:
        return store.export_manifest(model_id)
    data = store.export_zip(model_id)
    return Response(
        content=data,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{model_id}.zip"',
            "X-Lab-Export-Sha256": hashlib.sha256(data).hexdigest(),
        },
    )


@app.post("/api/builder/models/{model_id}/snapshot")
def builder_snapshot(model_id: str, body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise BUILDERMOD.BuilderError("invalid_request", "snapshot request must be a JSON object", status=400,
                                      details={"reason": "invalid_request"})
    allowed = {"expected_model_revision", "name"}
    for key in body.keys():
        if str(key) not in allowed:
            raise BUILDERMOD.BuilderError("invalid_request", f"unknown snapshot field {key!r}", status=400,
                                          details={"reason": "invalid_request", "field": str(key), "allowed": sorted(allowed)})
    expected = _parse_expected_model_revision(body)
    name = body.get("name")
    if name is not None and not isinstance(name, str):
        raise BUILDERMOD.BuilderError("invalid_request", "name must be a string", status=400,
                                      details={"reason": "invalid_request", "field": "name"})
    ws = current_workspace()
    store = _workspace_builder_store(ws.workspace_dir)
    model_id = store.validate_id(model_id)
    with ws.model_lock:
        rt = ws.runtime
        if expected is not None and expected != int(rt.model_revision):
            raise REGMOD.RegistryError(
                "stale", f"expected model revision {expected} does not match active revision {int(rt.model_revision)}",
                status=409, reason="model_revision_changed", current_model_revision=int(rt.model_revision),
                expected_model_revision=expected,
            )
        if ws.model_swap is not None:
            raise REGMOD.RegistryError(
                "busy", "another model swap is already in progress in this workspace",
                status=409, reason="swap_in_progress", swap=_swap_public(ws.model_swap),
            )
        if rt.model is None or rt.model_state != "loaded" or rt.S is None:
            raise BUILDERMOD.BuilderError("not_active", "no live model is loaded in this workspace", status=409,
                                          details={"reason": "model_unloaded"})
        if str(rt.model_id) != model_id:
            raise BUILDERMOD.BuilderError(
                "not_active",
                f"only the active built model can be snapshotted; active is {rt.model_id!r}, requested {model_id!r}",
                status=409, reason="not_active_model", active_model_id=rt.model_id, requested_model_id=model_id,
            )
        with rt.S.lock:
            snap = BUILDERMOD.create_edited_snapshot(store, rt.model, model_id, name=name)
        snap_prov = (snap.get("saved") or {}).get("provenance") or {}
        out = {
            "ok": True,
            "schema": BUILDERMOD.BUILDER_SCHEMA,
            "version": BUILDERMOD.BUILDER_VERSION,
            "created": True,
            "model_id": snap["saved"]["model_id"],
            "saved": snap["saved"],
            "distributions": snap["distributions"],
            "edited_tensors": snap["edited_tensors"],
            "snapshot_of": snap["snapshot_of"],
            "activated": False,
            "active": _runtime_model_public(rt),
            "model_revision": int(rt.model_revision),
            "labels": {
                "snapshot": "saved a new immutable owner-private checkpoint from the active built model's current weights (including workspace edits); the live model revision and original checkpoint are unchanged",
                "reload": "use /api/model/swap or the Reload button with the new model id to load the edited snapshot",
                "training": (
                    snap_prov["labels"]["training"]
                    if snap_prov.get("trained") and (snap_prov.get("labels") or {}).get("training")
                    else "still untrained: randomly initialized from scratch plus workspace edits; no training performed"
                ),
            },
        }
        return out


@app.post("/api/builder/create")
def builder_create(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise BUILDERMOD.BuilderError("invalid_request", "builder create request must be a JSON object",
                                      status=400, details={"reason": "invalid_request"})
    body = dict(body)
    ws = current_workspace()
    expected = _parse_expected_model_revision(body)
    activate = body.get("activate", True)
    if not isinstance(activate, bool):
        raise BUILDERMOD.BuilderError("invalid_request", "activate must be a boolean", status=400,
                                      details={"reason": "invalid_request", "field": "activate"})
    swap_id = body.get("swap_id")
    if swap_id is not None and (not isinstance(swap_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", swap_id)):
        raise BUILDERMOD.BuilderError("invalid_request", "swap_id must be a short safe opaque id", status=400,
                                      details={"reason": "invalid_swap_id", "field": "swap_id"})
    if expected is not None:
        with ws.model_lock:
            if expected != int(ws.runtime.model_revision):
                raise REGMOD.RegistryError(
                    "stale", f"expected model revision {expected} does not match active revision {int(ws.runtime.model_revision)}",
                    status=409, reason="model_revision_changed", current_model_revision=int(ws.runtime.model_revision),
                    expected_model_revision=expected,
                )
            if activate and ws.model_swap is not None:
                raise REGMOD.RegistryError(
                    "busy", "another model swap is already in progress in this workspace",
                    status=409, reason="swap_in_progress", swap=_swap_public(ws.model_swap),
                )
    elif activate:
        with ws.model_lock:
            if ws.model_swap is not None:
                raise REGMOD.RegistryError(
                    "busy", "another model swap is already in progress in this workspace",
                    status=409, reason="swap_in_progress", swap=_swap_public(ws.model_swap),
                )
    store = _workspace_builder_store(ws.workspace_dir)
    vocab_req = body.pop("vocab_binding", None)
    vocab_export: dict[str, Any] | None = None
    vocab_policy: str | None = None
    row_remap_args: tuple[Any, ...] | None = None
    if vocab_req is not None:
        if not isinstance(vocab_req, Mapping):
            raise BUILDERMOD.BuilderError("invalid_request", "vocab_binding must be a JSON object", status=400,
                                          details={"reason": "invalid_request", "field": "vocab_binding"})
        unknown_vb = sorted(str(k) for k in vocab_req.keys()
                            if str(k) not in {"export_id", "fingerprint", "weights_policy"})
        if unknown_vb:
            raise BUILDERMOD.BuilderError(
                "invalid_request", f"unknown vocab_binding field(s): {', '.join(unknown_vb)}", status=400,
                details={"reason": "invalid_request", "fields": unknown_vb,
                         "allowed": ["export_id", "fingerprint", "weights_policy"]},
            )
        if "export_id" not in vocab_req:
            raise BUILDERMOD.BuilderError("invalid_request", "vocab_binding.export_id is required", status=400,
                                          details={"reason": "invalid_request", "field": "vocab_binding.export_id"})
        vocab_export = _load_vocab_export(ws, vocab_req.get("export_id"))
        req_fp = vocab_req.get("fingerprint")
        if req_fp is not None and str(req_fp) != str(vocab_export.get("fingerprint")):
            raise BUILDERMOD.BuilderError(
                "incompatible_tokenizer",
                f"expected vocab export fingerprint {req_fp} does not match stored export fingerprint {vocab_export.get('fingerprint')}",
                status=409, details={"reason": "export_fingerprint_mismatch",
                                     "expected_fingerprint": req_fp,
                                     "stored_fingerprint": vocab_export.get("fingerprint")},
            )
        vocab_policy = vocab_req.get("weights_policy")
        rt_active = ws.runtime
        active_loaded = rt_active.model is not None and rt_active.tok is not None
        if vocab_policy is None:
            active_fp = None
            if active_loaded:
                active_fp = getattr(rt_active.tok, "vocab_fingerprint", None)
                if not isinstance(active_fp, str):
                    raw_active = getattr(rt_active.tok, "_raw_json", None)
                    active_fp = (VOCABMOD.tokenizer_structural_fingerprint(raw_active)
                                 if isinstance(raw_active, Mapping) else None)
            raise BUILDERMOD.BuilderError(
                "weights_policy_required",
                "binding a trained vocabulary requires an explicit weights_policy: choose 'reinitialize' (fresh random weights) or 'row_remap' (preserve matching rows from the active built model)",
                status=409,
                details={
                    "reason": "weights_policy_required",
                    "choices": ["reinitialize", "row_remap"],
                    "active_loaded": bool(active_loaded),
                    "active_model_id": rt_active.model_id if active_loaded else None,
                    "active_vocab_size": int(getattr(rt_active.model, "V", 0) or 0) if active_loaded else 0,
                    "active_tokenizer_fingerprint": active_fp,
                    "export_effective_vocab": int(vocab_export.get("effective_vocab") or 0),
                    "export_fingerprint": vocab_export.get("fingerprint"),
                    "weights_compatible": bool(active_fp is not None and active_fp == vocab_export.get("fingerprint")),
                },
            )
        if vocab_policy not in ("reinitialize", "row_remap"):
            raise BUILDERMOD.BuilderError(
                "invalid_request", "vocab_binding.weights_policy must be 'reinitialize' or 'row_remap'",
                status=400, details={"reason": "invalid_request", "field": "vocab_binding.weights_policy",
                                     "value": vocab_policy, "choices": ["reinitialize", "row_remap"]},
            )
        if vocab_policy == "row_remap":
            with ws.model_lock:
                rt_active = ws.runtime
                if rt_active.model is None or rt_active.tok is None or rt_active.model_state != "loaded":
                    raise BUILDERMOD.BuilderError(
                        "no_source_weights",
                        "row_remap requires a loaded active model; load a built model first or choose reinitialize",
                        status=409, details={"reason": "no_source_weights",
                                             "active_model_revision": int(rt_active.model_revision),
                                             "choices": ["reinitialize"]},
                    )
                active_id = rt_active.model_id
                meta = store._read_meta(active_id) if active_id and store.exists(active_id) else None
                old_spec = meta.get("spec") if isinstance(meta, Mapping) else None
                old_resolved = meta.get("resolved") if isinstance(meta, Mapping) else None
                if not isinstance(old_spec, Mapping) or not isinstance(old_resolved, Mapping):
                    raise BUILDERMOD.BuilderError(
                        "requires_builder",
                        "row_remap requires the active model to be a workspace-built checkpoint with stored builder metadata; choose reinitialize instead",
                        status=409, details={"reason": "not_builder_model", "active_model_id": active_id,
                                             "choices": ["reinitialize"]},
                    )
                old_tensors = {str(k): v.detach().to("cpu", torch.float32).clone()
                               for k, v in rt_active.model.W.items()}
                old_pieces = list(getattr(rt_active.tok, "_pieces", []) or [])
                old_fp = getattr(rt_active.tok, "vocab_fingerprint", None)
                if not isinstance(old_fp, str):
                    raw_active = getattr(rt_active.tok, "_raw_json", None)
                    old_fp = (VOCABMOD.tokenizer_structural_fingerprint(raw_active)
                              if isinstance(raw_active, Mapping) else None)
            req_spec = body.get("spec") if isinstance(body.get("spec"), Mapping) else {}
            requested_name = req_spec.get("name") if isinstance(req_spec.get("name"), str) else body.get("name")
            row_remap_args = (old_spec, old_resolved, old_tensors, old_pieces, old_fp, active_id, requested_name)
    if vocab_export is None:
        result = BUILDERMOD.create_from_request(store, body)
    elif vocab_policy == "reinitialize":
        result = BUILDERMOD.create_from_request(store, body, vocab_export=vocab_export)
    else:
        assert row_remap_args is not None
        old_spec, old_resolved, old_tensors, old_pieces, old_fp, active_id, requested_name = row_remap_args
        result = BUILDERMOD.create_from_existing_remap(
            store, vocab_export, old_spec, old_resolved, old_tensors, old_pieces,
            old_fp, active_id, name=requested_name,
        )
    model_id = str(result["model_id"])
    if activate:
        try:
            activation = _swap_workspace_model(ws, model_id, expected=expected, swap_id=swap_id)
        except Exception:
            # Saving is additive; activation failure leaves the previous model untouched
            # and rolls back the newly created checkpoint so no partial artifact remains.
            store.remove_checkpoint(model_id)
            raise
        result["activated"] = True
        result["model_status"] = activation
        result["active"] = activation.get("active")
        result["model_revision"] = activation.get("model_revision")
        result["previous_model_revision"] = activation.get("previous_model_revision")
        result["swapped"] = True
        result["selection_persisted"] = activation.get("selection_persisted")
        if ws.runtime.S is not None:
            try:
                result["state"] = ws.runtime.S.state()
            except Exception:
                pass
        result["labels"] = {
            **(result.get("labels") or {}),
            "activation": "activated through the same atomic validate-before-swap path as the model registry; failure preserves the previous model",
        }
    else:
        result["activated"] = False
        result["model_revision"] = int(ws.runtime.model_revision)
        result["active"] = _runtime_model_public(ws.runtime)
        result["labels"] = {
            **(result.get("labels") or {}),
            "activation": "saved only; activate later with /api/model/swap using this model id",
        }
    return result


# ------------------------------------------------------- mixture-of-experts
_MOE_ROUTE_FIELDS = {
    "text", "top_k", "capacity_factor", "forced_expert", "aux_weight",
    "router_coefficients", "overflow_policy", "renormalize",
    "expected_model_revision", "expected_state_revision",
}
_MOE_REPLAY_FIELDS = set(_MOE_ROUTE_FIELDS) | {"expected_digest"}
_MOE_RESET_FIELDS = {"text", "expected_model_revision", "expected_state_revision"}


def _moe_check_body(body: Any, allowed: set[str]) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise MOEMOD.MoeError("invalid_request", "MoE request body must be a JSON object",
                              status=400, details={"reason": "invalid_request"})
    unknown = sorted(str(k) for k in body.keys() if str(k) not in allowed)
    if unknown:
        raise MOEMOD.MoeError(
            "invalid_request", f"unknown MoE request field(s): {', '.join(unknown)}",
            status=400, details={"reason": "invalid_request", "fields": unknown, "allowed": sorted(allowed)},
        )
    for key in ("expected_model_revision", "expected_state_revision"):
        if key in body and body[key] is not None:
            val = body[key]
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise MOEMOD.MoeError("invalid_request", f"{key} must be a non-negative integer or null",
                                      status=400, details={"reason": "invalid_request", "field": key, "value": val})
    return body


def _moe_runtime_loaded(ws: WorkspaceState) -> Runtime:
    rt = ws.runtime
    if rt.model is None or rt.tok is None or rt.S is None or rt.model_state != "loaded":
        raise MOEMOD.MoeError(
            "unloaded", "no local model is loaded in this workspace; load a compatible model first",
            status=409, details={"reason": "model_unloaded", "model_revision": int(rt.model_revision)},
        )
    return rt


def _moe_check_expected(ws: WorkspaceState, rt: Runtime, body: Mapping[str, Any]) -> None:
    exp_model = body.get("expected_model_revision")
    if exp_model is not None and int(exp_model) != int(rt.model_revision):
        raise MOEMOD.MoeError(
            "stale",
            f"expected model revision {int(exp_model)} does not match active revision {int(rt.model_revision)}",
            status=409,
            details={"reason": "model_revision_changed", "current_model_revision": int(rt.model_revision),
                     "expected_model_revision": int(exp_model), "state_revision": int(rt.S.revision)},
        )
    exp_state = body.get("expected_state_revision")
    if exp_state is not None and int(exp_state) != int(rt.S.revision):
        raise MOEMOD.MoeError(
            "stale",
            f"expected state revision {int(exp_state)} does not match active state revision {int(rt.S.revision)}",
            status=409,
            details={"reason": "state_revision_changed", "current_state_revision": int(rt.S.revision),
                     "expected_state_revision": int(exp_state), "model_revision": int(rt.model_revision)},
        )


@app.get("/api/moe/state")
def moe_state():
    ws = current_workspace()
    with ws.model_lock:
        rt = ws.runtime
        with rt.S.lock:
            if rt.model is None or rt.tok is None or rt.S is None or rt.model_state != "loaded":
                out = {
                    "ok": True, "schema": MOEMOD.MOE_SCHEMA, "version": MOEMOD.MOE_VERSION,
                    "available": False, "loaded": False,
                    "workspace_id": ws.id,
                    "model_id": getattr(rt, "model_id", None),
                    "model_revision": int(rt.model_revision),
                    "state_revision": 0, "compute_revision": 0, "model_version": 0,
                    "reason": "model_unloaded",
                    "config": None, "params": None, "knobs": {}, "default_knobs": {},
                    "labels": {
                        "source": "no live model is loaded; MoE workbench unavailable",
                        "revision": "bound to model_revision",
                    },
                }
                return out
            out = MOEMOD.state_payload(rt.model, rt.tok, rt.S, model_revision=int(rt.model_revision))
            out["workspace_id"] = ws.id
            active = _runtime_model_public(rt)
            out["untrained"] = bool(active.get("untrained", False))
            out["model"] = {
                "model_id": rt.model_id,
                "name": getattr(rt.model, "name", None),
                "untrained": bool(active.get("untrained", False)),
                "training_status": active.get("training_status"),
                "builder": active.get("builder"),
            }
            out["labels"] = {
                **(out.get("labels") or {}),
                "untrained": (
                    "active built model is randomly initialized and untrained; routing/gradients are real math but language output is not meaningful"
                    if out["untrained"] else "active model is not marked as built-from-scratch untrained"
                ),
            }
            return out


@app.post("/api/moe/route")
def moe_route(body: dict = Body(default={})):
    body = _moe_check_body(body, _MOE_ROUTE_FIELDS)
    ws = current_workspace()
    with ws.model_lock:
        rt = _moe_runtime_loaded(ws)
        with rt.S.lock:
            _moe_check_expected(ws, rt, body)
            out = MOEMOD.route_payload(
                rt.model, rt.tok, rt.S, body,
                model_revision=int(rt.model_revision), state_revision=int(rt.S.revision), preview=True,
            )
            out["workspace_id"] = ws.id
            out["untrained"] = bool(_runtime_model_public(rt).get("untrained", False))
            return out


@app.post("/api/moe/apply")
def moe_apply(body: dict = Body(default={})):
    body = _moe_check_body(body, _MOE_ROUTE_FIELDS)
    ws = current_workspace()
    with ws.model_lock:
        rt = _moe_runtime_loaded(ws)
        with rt.S.lock:
            _moe_check_expected(ws, rt, body)
            old_knobs = copy.deepcopy(dict(rt.model.knobs))
            applied = MOEMOD.apply_knobs(rt.model, body)
            rt.S.weights_changed()
            try:
                out = MOEMOD.route_payload(
                    rt.model, rt.tok, rt.S, body,
                    model_revision=int(rt.model_revision), state_revision=int(rt.S.revision), preview=False,
                )
            except Exception:
                rt.model.knobs = old_knobs
                rt.S.weights_changed()
                raise
            out["workspace_id"] = ws.id
            out["untrained"] = bool(_runtime_model_public(rt).get("untrained", False))
            out["applied"] = applied
            out["state_revision"] = int(rt.S.revision)
            out["labels"] = {
                **(out.get("labels") or {}),
                "apply": "editable routing knobs were validated and applied to the live workspace model knobs; cache, trace and pending passes were invalidated",
            }
            return out


@app.post("/api/moe/reset")
def moe_reset(body: dict = Body(default={})):
    body = _moe_check_body(body, _MOE_RESET_FIELDS)
    ws = current_workspace()
    with ws.model_lock:
        rt = _moe_runtime_loaded(ws)
        with rt.S.lock:
            _moe_check_expected(ws, rt, body)
            old_knobs = copy.deepcopy(dict(rt.model.knobs))
            reset_info = MOEMOD.reset_knobs(rt.model)
            rt.S.weights_changed()
            try:
                out = MOEMOD.route_payload(
                    rt.model, rt.tok, rt.S, {"text": body.get("text")},
                    model_revision=int(rt.model_revision), state_revision=int(rt.S.revision), preview=False,
                )
            except Exception:
                rt.model.knobs = old_knobs
                rt.S.weights_changed()
                raise
            out["workspace_id"] = ws.id
            out["untrained"] = bool(_runtime_model_public(rt).get("untrained", False))
            out["reset"] = reset_info
            out["labels"] = {
                **(out.get("labels") or {}),
                "reset": "routing knobs were reset to the checkpoint's configured MoE defaults; cache/traces invalidated",
            }
            return out


@app.post("/api/moe/gradients")
def moe_gradients(body: dict = Body(default={})):
    body = _moe_check_body(body, _MOE_ROUTE_FIELDS)
    ws = current_workspace()
    with ws.model_lock:
        rt = _moe_runtime_loaded(ws)
        with rt.S.lock:
            _moe_check_expected(ws, rt, body)
            out = MOEMOD.gradients_payload(
                rt.model, rt.tok, rt.S, body,
                model_revision=int(rt.model_revision), state_revision=int(rt.S.revision),
            )
            out["workspace_id"] = ws.id
            out["untrained"] = bool(_runtime_model_public(rt).get("untrained", False))
            return out


@app.post("/api/moe/replay")
def moe_replay(body: dict = Body(default={})):
    body = _moe_check_body(body, _MOE_REPLAY_FIELDS)
    ws = current_workspace()
    with ws.model_lock:
        rt = _moe_runtime_loaded(ws)
        with rt.S.lock:
            _moe_check_expected(ws, rt, body)
            out = MOEMOD.replay_payload(
                rt.model, rt.tok, rt.S, body,
                model_revision=int(rt.model_revision), state_revision=int(rt.S.revision),
            )
            out["workspace_id"] = ws.id
            out["untrained"] = bool(_runtime_model_public(rt).get("untrained", False))
            return out


# ------------------------------------------------ encoder / cross-attention
_CROSS_ALLOWED_FIELDS = {
    "source_text", "source_ids", "source_pad_tokens", "pad_tokens", "source_pad_positions",
    "source_positions", "source_span", "source_mask_span", "source_hidden_positions",
    "mask_positions", "loss_selection", "loss_mode", "loss_positions", "loss_span", "loss_mask",
    "cross_scale", "cross_head_mask", "disabled_cross_heads", "disabled_heads",
    "use_applied_interventions", "attn_layer", "attn_head", "self_layer", "cross_layer",
    "target_query", "query_position", "query", "text", "target", "target_text", "target_ids",
    "target_input_ids", "target_labels", "target_pad_positions", "target_positions",
    "target_visible", "expected_model_revision", "expected_state_revision",
    "test_source_change", "invalidate_source_test", "test_mask_change",
    "action", "step_metrics", "max_new_tokens", "max_tokens", "prompt_text", "prompt_ids",
}


def _cross_check_body(body: Any, *, allowed: set[str] | None = None) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise CROSSMOD.CrossError("invalid_request", "cross request body must be a JSON object",
                                  status=400, details={"reason": "invalid_request"})
    allow = set(_CROSS_ALLOWED_FIELDS)
    if allowed:
        allow |= set(allowed)
    unknown = sorted(str(k) for k in body.keys() if str(k) not in allow)
    if unknown:
        raise CROSSMOD.CrossError(
            "invalid_request", f"unknown cross request field(s): {', '.join(unknown)}",
            status=400, details={"reason": "invalid_request", "fields": unknown, "allowed": sorted(allow)},
        )
    for key in ("expected_model_revision", "expected_state_revision"):
        if key in body and body[key] is not None:
            val = body[key]
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise CROSSMOD.CrossError(
                    "invalid_request", f"{key} must be a non-negative integer or null", status=400,
                    details={"reason": "invalid_request", "field": key, "value": val},
                )
    return body


def _cross_engine_for(rt: Runtime) -> CROSSMOD.CrossEngine:
    m = rt.model
    if m is None or rt.tok is None or rt.S is None or rt.model_state != "loaded":
        raise CROSSMOD.CrossError(
            "unloaded", "no local model is loaded in this workspace; load a compatible model first",
            status=409, details={"reason": "model_unloaded", "model_revision": int(rt.model_revision)},
        )
    if not isinstance(m, CROSSMOD.CrossModel) or getattr(m, "arch_mode", "decoder") not in ("encoder", "encoder_decoder"):
        raise CROSSMOD.CrossError(
            "not_cross_model",
            "active model is a causal decoder without encoder/cross-attention architecture",
            status=409, details={"reason": "not_cross_model", "model_revision": int(rt.model_revision),
                                 "arch_mode": "decoder"},
        )
    eng = getattr(rt, "cross_engine", None)
    if eng is None or eng.model is not m or eng.tok is not rt.tok:
        if eng is not None:
            try:
                eng.close()
            except Exception:
                pass
        eng = CROSSMOD.CrossEngine(m, rt.tok)
        rt.cross_engine = eng
    eng._model_revision = int(rt.model_revision)
    eng._state_revision = int(rt.S.revision)
    eng._compute_revision = int(rt.S.compute_revision)
    return eng


def _cross_check_expected(rt: Runtime, body: Mapping[str, Any]) -> None:
    exp_model = body.get("expected_model_revision")
    if exp_model is not None and int(exp_model) != int(rt.model_revision):
        raise CROSSMOD.CrossError(
            "stale",
            f"expected model revision {int(exp_model)} does not match active revision {int(rt.model_revision)}",
            status=409, details={"reason": "model_revision_changed",
                                 "current_model_revision": int(rt.model_revision),
                                 "expected_model_revision": int(exp_model),
                                 "current_state_revision": int(rt.S.revision)},
        )
    exp_state = body.get("expected_state_revision")
    if exp_state is not None and int(exp_state) != int(rt.S.revision):
        raise CROSSMOD.CrossError(
            "stale",
            f"expected state revision {int(exp_state)} does not match active state revision {int(rt.S.revision)}",
            status=409, details={"reason": "state_revision_changed",
                                 "current_state_revision": int(rt.S.revision),
                                 "expected_state_revision": int(exp_state),
                                 "current_model_revision": int(rt.model_revision)},
        )


def _cross_attach(out: dict[str, Any], ws: WorkspaceState, rt: Runtime, eng: CROSSMOD.CrossEngine) -> dict[str, Any]:
    pub = _runtime_model_public(rt)
    untrained = bool(pub.get("untrained", False))
    out.update({
        "workspace_id": ws.id,
        "model_id": rt.model_id,
        "model_revision": int(rt.model_revision),
        "state_revision": int(rt.S.revision),
        "compute_revision": int(rt.S.compute_revision),
        "model_version": int(rt.model.version),
        "mode": getattr(eng.model, "arch_mode", out.get("mode")),
        "untrained": untrained,
    })
    labels = dict(out.get("labels") or {})
    labels.update({
        "revision": "every cross result is bound to model_revision, state_revision, compute_revision and model_version",
        "untrained": (
            "active built model is randomly initialized and untrained; forward passes, losses, caches and interventions are real math, not useful language"
            if untrained else "active model is not marked as built-from-scratch untrained"
        ),
        "authoritative": "all model math, masked losses, cross-attention and cache invalidation are computed in Python/PyTorch",
    })
    out["labels"] = labels
    return out


def _cross_require_loaded_rt() -> tuple[WorkspaceState, Runtime]:
    ws = current_workspace()
    rt = ws.runtime
    return ws, rt


@app.get("/api/cross/state")
def cross_state():
    ws = current_workspace()
    rt = ws.runtime
    if rt.model is None or rt.tok is None or rt.S is None or rt.model_state != "loaded":
        return {
            "ok": True, "schema": CROSSMOD.CROSS_SCHEMA, "version": CROSSMOD.CROSS_VERSION,
            "available": False, "loaded": False, "reason": "model_unloaded", "workspace_id": ws.id,
            "model_revision": int(rt.model_revision), "state_revision": 0, "mode": None,
            "capabilities": None, "interventions": None, "caches": None, "stepping": None,
            "labels": {"source": "no live model is loaded in this workspace"},
        }
    if not isinstance(rt.model, CROSSMOD.CrossModel) or getattr(rt.model, "arch_mode", "decoder") not in ("encoder", "encoder_decoder"):
        return {
            "ok": True, "schema": CROSSMOD.CROSS_SCHEMA, "version": CROSSMOD.CROSS_VERSION,
            "available": False, "loaded": True, "reason": "not_cross_model", "workspace_id": ws.id,
            "model_id": rt.model_id, "model_revision": int(rt.model_revision),
            "state_revision": int(rt.S.revision), "mode": "decoder",
            "hint": "Create or reload an encoder-only or encoder-decoder tiny model with the Model builder to use this workbench.",
            "labels": {"source": "active model is a causal decoder; cross-attention workbench is inactive and preserves v1/v2 behavior"},
        }
    with ws.model_lock:
        with rt.S.lock:
            eng = _cross_engine_for(rt)
            out = eng.state_payload()
            untrained = bool(_runtime_model_public(rt).get("untrained", False))
            if untrained:
                out["labels"]["untrained"] = "active built model is randomly initialized and untrained; outputs and losses are real math, not useful language"
            return _cross_attach(out, ws, rt, eng)


@app.post("/api/cross/inspect")
def cross_inspect(body: dict = Body(default={})):
    body = _cross_check_body(body)
    ws = current_workspace()
    with ws.model_lock:
        rt = ws.runtime
        with rt.S.lock:
            eng = _cross_engine_for(rt)
            _cross_check_expected(rt, body)
            out = eng.inspect(body)
            return _cross_attach(out, ws, rt, eng)


@app.post("/api/cross/compare")
def cross_compare(body: dict = Body(default={})):
    body = _cross_check_body(body)
    ws = current_workspace()
    with ws.model_lock:
        rt = ws.runtime
        with rt.S.lock:
            eng = _cross_engine_for(rt)
            _cross_check_expected(rt, body)
            out = eng.compare(body)
            out["revision"] = {
                "model_revision": int(rt.model_revision), "state_revision": int(rt.S.revision),
                "compute_revision": int(rt.S.compute_revision), "model_version": int(rt.model.version),
            }
            return _cross_attach(out, ws, rt, eng)


@app.post("/api/cross/apply")
def cross_apply(body: dict = Body(default={})):
    body = _cross_check_body(body)
    ws = current_workspace()
    with ws.model_lock:
        rt = ws.runtime
        with rt.S.lock:
            eng = _cross_engine_for(rt)
            _cross_check_expected(rt, body)
            out = eng.apply_interventions(body)
            if out.get("changed"):
                rt.S.weights_changed()
            out["state"] = rt.S.state()
            return _cross_attach(out, ws, rt, eng)


@app.post("/api/cross/reset")
def cross_reset(body: dict = Body(default={})):
    body = _cross_check_body(body)
    ws = current_workspace()
    with ws.model_lock:
        rt = ws.runtime
        with rt.S.lock:
            eng = _cross_engine_for(rt)
            _cross_check_expected(rt, body)
            out = eng.reset_interventions()
            if out.get("changed"):
                rt.S.weights_changed()
            out["state"] = rt.S.state()
            return _cross_attach(out, ws, rt, eng)


@app.post("/api/cross/caches/clear")
def cross_caches_clear(body: dict = Body(default={})):
    body = _cross_check_body(body)
    ws = current_workspace()
    with ws.model_lock:
        rt = ws.runtime
        with rt.S.lock:
            eng = _cross_engine_for(rt)
            _cross_check_expected(rt, body)
            out = eng.clear_caches(reason="user_clear")
            out["ok"] = True
            out["schema"] = CROSSMOD.CROSS_SCHEMA
            out["version"] = CROSSMOD.CROSS_VERSION
            out["mode"] = eng.model.arch_mode
            return _cross_attach(out, ws, rt, eng)


@app.post("/api/cross/parity")
def cross_parity(body: dict = Body(default={})):
    body = _cross_check_body(body)
    ws = current_workspace()
    with ws.model_lock:
        rt = ws.runtime
        with rt.S.lock:
            eng = _cross_engine_for(rt)
            _cross_check_expected(rt, body)
            out = eng.parity(body)
            return _cross_attach(out, ws, rt, eng)


@app.post("/api/cross/generate")
def cross_generate(body: dict = Body(default={})):
    body = _cross_check_body(body)
    ws = current_workspace()
    with ws.model_lock:
        rt = ws.runtime
        with rt.S.lock:
            eng = _cross_engine_for(rt)
            _cross_check_expected(rt, body)
            out = eng.generate(body)
            return _cross_attach(out, ws, rt, eng)


@app.post("/api/cross/step")
def cross_step(body: dict = Body(default={})):
    body = _cross_check_body(body)
    action = body.get("action", "next")
    if action not in ("start", "next", "cancel", "finish"):
        raise CROSSMOD.CrossError(
            "invalid_request", "action must be one of start, next, cancel, finish", status=400,
            details={"reason": "invalid_action", "field": "action", "value": action,
                     "allowed": ["start", "next", "cancel", "finish"]},
        )
    ws = current_workspace()
    with ws.model_lock:
        rt = ws.runtime
        with rt.S.lock:
            eng = _cross_engine_for(rt)
            _cross_check_expected(rt, body)
            if action == "start":
                out = eng.start_step(body)
            elif action == "next":
                out = eng.step_next()
            elif action == "finish":
                out = eng.finish_step()
            else:
                out = eng.cancel_step(reason="user_cancel")
            out["segments"] = out.get("trace") or []
            return _cross_attach(out, ws, rt, eng)


# ------------------------------------------------ selective state-space / hybrid
_STATE_ALLOWED_FIELDS = {
    "text", "ids", "token_ids", "labels", "labels_text", "loss_positions",
    "channels", "max_channels", "inspect_layer", "inspect_token", "inspect_channel",
    "attn_layer", "attn_head", "decay_scale", "layer_decay_scales", "state_edits",
    "use_applied_interventions", "chunk_size", "scan", "action", "step_metrics",
    "name", "expected_model_revision", "expected_state_revision",
}


def _state_check_body(body: Any, *, allowed: set[str] | None = None) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise STATEMOD.StateError("invalid_request", "state request body must be a JSON object",
                                  status=400, details={"reason": "invalid_request"})
    allow = set(_STATE_ALLOWED_FIELDS)
    if allowed:
        allow |= set(allowed)
    unknown = sorted(str(k) for k in body.keys() if str(k) not in allow)
    if unknown:
        raise STATEMOD.StateError(
            "invalid_request", f"unknown state request field(s): {', '.join(unknown)}",
            status=400, details={"reason": "invalid_request", "fields": unknown, "allowed": sorted(allow)},
        )
    for key in ("expected_model_revision", "expected_state_revision"):
        if key in body and body[key] is not None:
            val = body[key]
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise STATEMOD.StateError(
                    "invalid_request", f"{key} must be a non-negative integer or null", status=400,
                    details={"reason": "invalid_request", "field": key, "value": val},
                )
    return body


def _state_engine_for(rt: Runtime) -> STATEMOD.StateEngine:
    m = rt.model
    if m is None or rt.tok is None or rt.S is None or rt.model_state != "loaded":
        raise STATEMOD.StateError(
            "unloaded", "no local model is loaded in this workspace; load a compatible model first",
            status=409, details={"reason": "model_unloaded", "model_revision": int(rt.model_revision)},
        )
    if not isinstance(m, STATEMOD.StateModel):
        raise STATEMOD.StateError(
            "not_state_model",
            "active model is not a selective state-space / hybrid model",
            status=409, details={"reason": "not_state_model", "model_revision": int(rt.model_revision),
                                 "arch_mode": "decoder"},
        )
    eng = getattr(rt, "state_engine", None)
    if eng is None or eng.model is not m or eng.tok is not rt.tok:
        if eng is not None:
            try:
                eng.close()
            except Exception:
                pass
        eng = STATEMOD.StateEngine(m, rt.tok)
        rt.state_engine = eng
    eng._model_revision = int(rt.model_revision)
    eng._state_revision = int(rt.S.revision)
    eng._compute_revision = int(rt.S.compute_revision)
    return eng


def _state_check_expected(rt: Runtime, body: Mapping[str, Any]) -> None:
    exp_model = body.get("expected_model_revision")
    if exp_model is not None and int(exp_model) != int(rt.model_revision):
        raise STATEMOD.StateError(
            "stale",
            f"expected model revision {int(exp_model)} does not match active revision {int(rt.model_revision)}",
            status=409, details={"reason": "model_revision_changed",
                                 "current_model_revision": int(rt.model_revision),
                                 "expected_model_revision": int(exp_model),
                                 "current_state_revision": int(rt.S.revision)},
        )
    exp_state = body.get("expected_state_revision")
    if exp_state is not None and int(exp_state) != int(rt.S.revision):
        raise STATEMOD.StateError(
            "stale",
            f"expected state revision {int(exp_state)} does not match active state revision {int(rt.S.revision)}",
            status=409, details={"reason": "state_revision_changed",
                                 "current_state_revision": int(rt.S.revision),
                                 "expected_state_revision": int(exp_state),
                                 "current_model_revision": int(rt.model_revision)},
        )


def _state_attach(out: dict[str, Any], ws: WorkspaceState, rt: Runtime, eng: STATEMOD.StateEngine) -> dict[str, Any]:
    pub = _runtime_model_public(rt)
    untrained = bool(pub.get("untrained", False))
    out.update({
        "workspace_id": ws.id,
        "model_id": rt.model_id,
        "model_revision": int(rt.model_revision),
        "state_revision": int(rt.S.revision),
        "compute_revision": int(rt.S.compute_revision),
        "model_version": int(rt.model.version),
        "mode": getattr(eng.model, "arch_mode", out.get("mode")),
        "untrained": untrained,
    })
    labels = dict(out.get("labels") or {})
    labels.update({
        "revision": "every state result is bound to model_revision, state_revision, compute_revision and model_version",
        "untrained": (
            "active built model is randomly initialized and untrained; recurrent states, losses, gradients and interventions are real math, not useful language"
            if untrained else "active model is not marked as built-from-scratch untrained"
        ),
        "authoritative": "all recurrence, discretization, state updates, gradients and edits are computed in Python/PyTorch",
        "recurrent_memory": "recurrent state + conv buffer is fixed-size per SSM layer and kept distinct from attention KV; unavailable attention tools are rejected explicitly",
    })
    out["labels"] = labels
    return out


@app.get("/api/state/state")
def state_workbench_state():
    ws = current_workspace()
    rt = ws.runtime
    if rt.model is None or rt.tok is None or rt.S is None or rt.model_state != "loaded":
        return {
            "ok": True, "schema": STATEMOD.STATE_SCHEMA, "version": STATEMOD.STATE_VERSION,
            "available": False, "loaded": False, "reason": "model_unloaded", "workspace_id": ws.id,
            "model_revision": int(rt.model_revision), "state_revision": 0, "mode": None,
            "capabilities": None, "interventions": None, "caches": None, "stepping": None,
            "labels": {"source": "no live model is loaded in this workspace"},
        }
    if not isinstance(rt.model, STATEMOD.StateModel):
        return {
            "ok": True, "schema": STATEMOD.STATE_SCHEMA, "version": STATEMOD.STATE_VERSION,
            "available": False, "loaded": True, "reason": "not_state_model", "workspace_id": ws.id,
            "model_id": rt.model_id, "model_revision": int(rt.model_revision),
            "state_revision": int(rt.S.revision), "mode": "decoder",
            "hint": "Create or reload a selective state-space (ssm) or hybrid model with the Model builder to use this workbench.",
            "labels": {"source": "active model is not a selective state-space model; recurrent-memory workbench is inactive and preserves v1/v2 behavior"},
        }
    with ws.model_lock:
        with rt.S.lock:
            eng = _state_engine_for(rt)
            out = eng.state_payload()
            untrained = bool(_runtime_model_public(rt).get("untrained", False))
            if untrained:
                out["labels"]["untrained"] = "active built model is randomly initialized and untrained; outputs and gradients are real math, not useful language"
            return _state_attach(out, ws, rt, eng)


@app.post("/api/state/inspect")
def state_inspect(body: dict = Body(default={})):
    body = _state_check_body(body)
    ws = current_workspace()
    with ws.model_lock:
        rt = ws.runtime
        with rt.S.lock:
            eng = _state_engine_for(rt)
            _state_check_expected(rt, body)
            return _state_attach(eng.inspect(body), ws, rt, eng)


@app.post("/api/state/compare")
def state_compare(body: dict = Body(default={})):
    body = _state_check_body(body)
    ws = current_workspace()
    with ws.model_lock:
        rt = ws.runtime
        with rt.S.lock:
            eng = _state_engine_for(rt)
            _state_check_expected(rt, body)
            out = eng.compare(body)
            out["revision"] = {
                "model_revision": int(rt.model_revision), "state_revision": int(rt.S.revision),
                "compute_revision": int(rt.S.compute_revision), "model_version": int(rt.model.version),
            }
            return _state_attach(out, ws, rt, eng)


@app.post("/api/state/apply")
def state_apply(body: dict = Body(default={})):
    body = _state_check_body(body)
    ws = current_workspace()
    with ws.model_lock:
        rt = ws.runtime
        with rt.S.lock:
            eng = _state_engine_for(rt)
            _state_check_expected(rt, body)
            out = eng.apply_interventions(body)
            if out.get("changed"):
                rt.S.weights_changed()
            out["state"] = rt.S.state()
            return _state_attach(out, ws, rt, eng)


@app.post("/api/state/reset")
def state_reset(body: dict = Body(default={})):
    body = _state_check_body(body)
    ws = current_workspace()
    with ws.model_lock:
        rt = ws.runtime
        with rt.S.lock:
            eng = _state_engine_for(rt)
            _state_check_expected(rt, body)
            out = eng.reset_interventions()
            if out.get("changed"):
                rt.S.weights_changed()
            out["state"] = rt.S.state()
            return _state_attach(out, ws, rt, eng)


@app.post("/api/state/caches/clear")
def state_caches_clear(body: dict = Body(default={})):
    body = _state_check_body(body)
    ws = current_workspace()
    with ws.model_lock:
        rt = ws.runtime
        with rt.S.lock:
            eng = _state_engine_for(rt)
            _state_check_expected(rt, body)
            out = eng.clear_caches(reason="user_clear")
            out["ok"] = True
            out["schema"] = STATEMOD.STATE_SCHEMA
            out["version"] = STATEMOD.STATE_VERSION
            out["mode"] = eng.model.arch_mode
            return _state_attach(out, ws, rt, eng)


@app.post("/api/state/parity")
def state_parity(body: dict = Body(default={})):
    body = _state_check_body(body)
    ws = current_workspace()
    with ws.model_lock:
        rt = ws.runtime
        with rt.S.lock:
            eng = _state_engine_for(rt)
            _state_check_expected(rt, body)
            return _state_attach(eng.parity(body), ws, rt, eng)


@app.post("/api/state/gradients")
def state_gradients(body: dict = Body(default={})):
    body = _state_check_body(body)
    ws = current_workspace()
    with ws.model_lock:
        rt = ws.runtime
        with rt.S.lock:
            eng = _state_engine_for(rt)
            _state_check_expected(rt, body)
            return _state_attach(eng.gradients(body), ws, rt, eng)


@app.post("/api/state/replay")
def state_replay(body: dict = Body(default={})):
    body = _state_check_body(body)
    ws = current_workspace()
    with ws.model_lock:
        rt = ws.runtime
        with rt.S.lock:
            eng = _state_engine_for(rt)
            _state_check_expected(rt, body)
            return _state_attach(eng.replay(body), ws, rt, eng)


@app.post("/api/state/step")
def state_step(body: dict = Body(default={})):
    body = _state_check_body(body)
    action = body.get("action", "next")
    if action not in ("start", "next", "cancel", "finish"):
        raise STATEMOD.StateError(
            "invalid_request", "action must be one of start, next, cancel, finish", status=400,
            details={"reason": "invalid_action", "field": "action", "value": action,
                     "allowed": ["start", "next", "cancel", "finish"]},
        )
    ws = current_workspace()
    with ws.model_lock:
        rt = ws.runtime
        with rt.S.lock:
            eng = _state_engine_for(rt)
            _state_check_expected(rt, body)
            if action == "start":
                out = eng.start_step(body)
            elif action == "next":
                out = eng.step_next()
            elif action == "finish":
                out = eng.finish_step()
            else:
                out = eng.cancel_step(reason="user_cancel")
            out["segments"] = out.get("trace") or []
            return _state_attach(out, ws, rt, eng)


@app.post("/api/state/checkpoint")
def state_checkpoint(body: dict = Body(default={})):
    body = _state_check_body(body)
    ws = current_workspace()
    with ws.model_lock:
        rt = ws.runtime
        with rt.S.lock:
            eng = _state_engine_for(rt)
            _state_check_expected(rt, body)
            if not isinstance(rt.model, STATEMOD.StateModel):
                raise STATEMOD.StateError("not_state_model", "active model is not a state-space model",
                                          status=409, reason="not_state_model")
            model_id = rt.model_id
            if not isinstance(model_id, str) or not model_id.startswith("built-"):
                raise STATEMOD.StateError(
                    "not_built_checkpoint",
                    "checkpoint snapshots are available only for active models created by the workspace builder",
                    status=409, reason="not_built_checkpoint", model_id=model_id,
                    capability="recurrent_memory.checkpoint",
                )
            store = _workspace_builder_store(ws.workspace_dir)
            try:
                snap = BUILDERMOD.create_edited_snapshot(store, rt.model, model_id, name=body.get("name"))
            except BUILDERMOD.BuilderError as exc:
                raise STATEMOD.StateError(exc.code, exc.message, status=exc.status,
                                          details={**dict(exc.details), "capability": "recurrent_memory.checkpoint"})
            out = {
                "ok": True, "schema": STATEMOD.STATE_SCHEMA, "version": STATEMOD.STATE_VERSION,
                "created": True, "routed_via": "recurrent_memory.checkpoint",
                "saved_model_id": snap["saved"]["model_id"],
                "saved": snap["saved"], "distributions": snap["distributions"],
                "edited_tensors": snap["edited_tensors"], "snapshot_of": snap["snapshot_of"],
                "activated": False,
                "labels": {
                    "snapshot": "saved a new immutable owner-private checkpoint from the active state model's live weights (including workspace weight edits); live model revision and original checkpoint are unchanged",
                    "reload": "use /api/model/swap or the builder Reload button with the new model id to load the snapshot",
                    "training": "still untrained: randomly initialized from scratch plus workspace edits; no training performed",
                },
            }
            return _state_attach(out, ws, rt, eng)


# ------------------------------------------------ model comparison (ticket 39)
def _compare_store(ws: WorkspaceState) -> COMPAREMOD.CompareRunStore:
    return COMPAREMOD.CompareRunStore(ws.workspace_dir)


def _corpus_store(ws: WorkspaceState) -> CORPUSMOD.CorpusStore:
    return CORPUSMOD.CorpusStore(ws.workspace_dir)


def _corpus_bind(ws: WorkspaceState, out: dict[str, Any]) -> dict[str, Any]:
    rt = ws.runtime
    out["workspace_id"] = ws.id
    out["model_revision"] = int(rt.model_revision)
    out["state_revision"] = int(rt.S.revision) if rt.S is not None else 0
    out["active_model_id"] = rt.model_id
    out["binding"] = {
        "workspace_id": ws.id,
        "model_revision": int(rt.model_revision),
        "state_revision": int(rt.S.revision) if rt.S is not None else 0,
        "active_model_id": rt.model_id,
        "dataset_revision": out.get("dataset_revision"),
        "dataset_fingerprint": out.get("dataset_fingerprint"),
    }
    return out


def _compare_check_expected(rt: Runtime, body: Any) -> None:
    if isinstance(body, Mapping) and body.get("expected_model_revision") is not None:
        exp = body.get("expected_model_revision")
        if isinstance(exp, bool) or not isinstance(exp, int) or int(exp) < 0:
            raise COMPAREMOD.CompareError(
                "invalid_request", "expected_model_revision must be a non-negative integer",
                status=400, details={"reason": "invalid_request", "field": "expected_model_revision", "value": exp},
            )
        if int(exp) != int(rt.model_revision):
            raise COMPAREMOD.CompareError(
                "stale",
                f"expected model revision {int(exp)} does not match active revision {int(rt.model_revision)}",
                status=409,
                details={"reason": "model_revision_changed",
                         "current_model_revision": int(rt.model_revision),
                         "expected_model_revision": int(exp),
                         "current_state_revision": int(rt.S.revision) if rt.S is not None else 0},
            )


def _compare_inspector(ws: WorkspaceState):
    def inspect(model_id: str):
        return _inspect_model_from_workspace_dir(ws.workspace_dir, model_id)
    return inspect


def _compare_loader(ws: WorkspaceState):
    def load(model_id: str):
        return _load_model_from_workspace_dir(ws.workspace_dir, model_id)
    return load


def _compare_body_check(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise COMPAREMOD.CompareError("invalid_request", "compare request body must be a JSON object",
                                      status=400, details={"reason": "invalid_request"})
    return body


@app.get("/api/compare/state")
def compare_state():
    ws = current_workspace()
    rt = ws.runtime
    try:
        models = _catalog_payload(ws).get("models") or []
    except Exception:
        models = []
    store = _compare_store(ws)
    try:
        saved = store.list_runs()
    except Exception:
        saved = {"runs": [], "count": 0}
    return {
        "ok": True,
        "schema": COMPAREMOD.COMPARE_SCHEMA,
        "version": COMPAREMOD.COMPARE_VERSION,
        "workspace_id": ws.id,
        "model_revision": int(rt.model_revision),
        "active_model_id": rt.model_id,
        "active": _runtime_model_public(rt),
        "models": models,
        "default_memory_budget_bytes": int(COMPAREMOD.default_memory_budget()),
        "max_input_tokens": int(COMPAREMOD.MAX_INPUT_TOKENS),
        "max_new_tokens": 8,
        "max_new_tokens_limit": int(COMPAREMOD.MAX_NEW_TOKENS),
        "synchronize_options": ["semantic_boundary", "normalized_depth"],
        "hidden_methods": ["linear_cka", "cosine_pooled", "raw_difference", "none"],
        "saved_runs": saved.get("runs") or [],
        "saved_run_count": int(saved.get("count") or 0),
        "reopen_supported": True,
        "labels": {
            "source": "local registry + this workspace's owner-private builder checkpoints; compare loads fresh models sequentially and never mutates the live model/session/cache",
            "memory": "memory estimates are derived from local checkpoint metadata before loading; default budget is per sequentially resident model",
            "tokenization": "token offsets/source spans come from the existing Python tokenizer/rendering modules; token IDs are vocabulary-local and never subtracted across vocabularies",
            "inputs": "use raw text (no template) or template-aware chat messages rendered with each model's own template",
            "reopen": "every saved comparison keeps both model runs reopenable in owner-private storage",
        },
    }


@app.post("/api/compare/run")
def compare_run(body: dict = Body(default={})):
    body = _compare_body_check(body)
    ws = current_workspace()
    rt = ws.runtime
    _compare_check_expected(rt, body)
    captured_rev = int(rt.model_revision)
    captured_state_rev = int(rt.S.revision) if rt.S is not None else 0
    captured_active_id = rt.model_id
    before = (
        id(rt.model), int(rt.model_revision),
        int(rt.S.revision) if rt.S is not None else None,
        int(rt.S.compute_revision) if rt.S is not None else None,
        len(rt.S.ctx) if rt.S is not None else None,
    )
    out = COMPAREMOD.run_comparison(
        body,
        inspector=_compare_inspector(ws),
        loader=_compare_loader(ws),
        workspace_id=ws.id,
        active_model_revision=captured_rev,
        active_model_id=captured_active_id,
        active_state_revision=captured_state_rev,
    )
    after = (
        id(rt.model), int(rt.model_revision),
        int(rt.S.revision) if rt.S is not None else None,
        int(rt.S.compute_revision) if rt.S is not None else None,
        len(rt.S.ctx) if rt.S is not None else None,
    )
    preserved = bool(before == after and ws.runtime is rt)
    out.setdefault("binding", {})["live_state_preserved"] = preserved
    if not preserved:
        out["binding"]["live_state_note"] = (
            "another concurrent request changed the live workspace during this comparison; the comparison itself only loaded "
            "fresh local models sequentially and never mutated live state"
        )
    store = _compare_store(ws)
    saved = store.save_comparison(out, name=out.get("name"))
    out["run_id"] = saved["run_id"]
    out["saved"] = saved
    out["reopenable"] = True
    out["digest"] = COMPAREMOD._json_digest({k: v for k, v in out.items() if k != "digest"})
    return out


@app.get("/api/compare/runs")
def compare_runs_list():
    ws = current_workspace()
    rt = ws.runtime
    out = _compare_store(ws).list_runs()
    out["workspace_id"] = ws.id
    out["model_revision"] = int(rt.model_revision)
    out["active_model_id"] = rt.model_id
    return out


@app.post("/api/compare/runs/save")
def compare_runs_save(body: dict = Body(default={})):
    body = _compare_body_check(body)
    allowed = {"name", "comparison", "result", "run_id", "expected_model_revision"}
    unknown = sorted(str(k) for k in body.keys() if str(k) not in allowed)
    if unknown:
        raise COMPAREMOD.CompareError("invalid_request", f"unknown compare run save field(s): {', '.join(unknown)}",
                                      status=400, details={"reason": "invalid_request", "fields": unknown,
                                                           "allowed": sorted(allowed)})
    ws = current_workspace()
    rt = ws.runtime
    _compare_check_expected(rt, body)
    store = _compare_store(ws)
    name = body.get("name")
    if name is not None and (not isinstance(name, str) or not name.strip() or len(name) > 120):
        raise COMPAREMOD.CompareError("invalid_request", "name must be a short non-empty string", status=400,
                                      details={"reason": "invalid_request", "field": "name"})
    comp = body.get("comparison", body.get("result"))
    if comp is None and body.get("run_id") is not None:
        previous = store.reopen_run(body.get("run_id"), current_model_revision=int(rt.model_revision),
                                    current_active_model_id=rt.model_id)
        comp = previous.get("comparison")
    if not isinstance(comp, Mapping):
        raise COMPAREMOD.CompareError("invalid_request", "save requires a comparison/result object or an existing run_id",
                                      status=400, details={"reason": "invalid_request", "field": "comparison"})
    saved = store.save_comparison(comp, name=name if isinstance(name, str) else None)
    return {
        "ok": True, "schema": COMPAREMOD.COMPARE_RUN_SCHEMA, "version": COMPAREMOD.COMPARE_RUN_VERSION,
        "workspace_id": ws.id, "model_revision": int(rt.model_revision),
        "run_id": saved["run_id"], "saved": saved, "reopenable": True,
        "labels": {"reopen": "new saved comparison record keeps both runs reopenable in this owner-private workspace"},
    }


@app.post("/api/compare/runs/reopen")
def compare_runs_reopen(body: dict = Body(default={})):
    body = _compare_body_check(body)
    allowed = {"run_id", "include_prompt", "expected_model_revision"}
    unknown = sorted(str(k) for k in body.keys() if str(k) not in allowed)
    if unknown:
        raise COMPAREMOD.CompareError("invalid_request", f"unknown compare run reopen field(s): {', '.join(unknown)}",
                                      status=400, details={"reason": "invalid_request", "fields": unknown,
                                                           "allowed": sorted(allowed)})
    ws = current_workspace()
    rt = ws.runtime
    _compare_check_expected(rt, body)
    out = _compare_store(ws).reopen_run(body.get("run_id"), current_model_revision=int(rt.model_revision),
                                        current_active_model_id=rt.model_id)
    out["workspace_id"] = ws.id
    out["model_revision"] = int(rt.model_revision)
    return out


@app.post("/api/compare/runs/delete")
def compare_runs_delete(body: dict = Body(default={})):
    body = _compare_body_check(body)
    allowed = {"run_id", "expected_model_revision"}
    unknown = sorted(str(k) for k in body.keys() if str(k) not in allowed)
    if unknown:
        raise COMPAREMOD.CompareError("invalid_request", f"unknown compare run delete field(s): {', '.join(unknown)}",
                                      status=400, details={"reason": "invalid_request", "fields": unknown,
                                                           "allowed": sorted(allowed)})
    ws = current_workspace()
    rt = ws.runtime
    _compare_check_expected(rt, body)
    out = _compare_store(ws).delete_run(body.get("run_id"))
    out["workspace_id"] = ws.id
    out["model_revision"] = int(rt.model_revision)
    return out


# -------------------------------------------- ticket 40 local corpus curation
@app.get("/api/corpus/state")
def corpus_state():
    ws = current_workspace()
    return _corpus_bind(ws, _corpus_store(ws).state())


@app.post("/api/corpus/datasets")
def corpus_dataset_create(body: dict = Body(default={})):
    ws = current_workspace()
    return _corpus_bind(ws, _corpus_store(ws).create_dataset(body))


@app.get("/api/corpus/datasets/{dataset_id}")
def corpus_dataset_detail(dataset_id: str, offset: int = 0, limit: int = 25,
                          include_excluded: bool = True, split: str | None = None,
                          source_id: str | None = None):
    ws = current_workspace()
    out = _corpus_store(ws).detail(dataset_id, offset=offset, limit=limit,
                                   include_excluded=include_excluded, split=split, source_id=source_id)
    return _corpus_bind(ws, out)


@app.get("/api/corpus/datasets/{dataset_id}/rows")
def corpus_dataset_rows(dataset_id: str, offset: int = 0, limit: int = 25,
                        include_excluded: bool = True, split: str | None = None,
                        source_id: str | None = None):
    ws = current_workspace()
    out = _corpus_store(ws).detail(dataset_id, offset=offset, limit=limit,
                                   include_excluded=include_excluded, split=split, source_id=source_id)
    return _corpus_bind(ws, out)


@app.post("/api/corpus/datasets/{dataset_id}/import")
def corpus_dataset_import(dataset_id: str, body: dict = Body(default={})):
    ws = current_workspace()
    return _corpus_bind(ws, _corpus_store(ws).import_source(dataset_id, body))


@app.post("/api/corpus/datasets/{dataset_id}/transforms")
def corpus_dataset_transforms(dataset_id: str, body: dict = Body(default={})):
    ws = current_workspace()
    return _corpus_bind(ws, _corpus_store(ws).transforms_action(dataset_id, body))


@app.post("/api/corpus/datasets/{dataset_id}/filters")
def corpus_dataset_filters(dataset_id: str, body: dict = Body(default={})):
    ws = current_workspace()
    return _corpus_bind(ws, _corpus_store(ws).filters_action(dataset_id, body))


@app.post("/api/corpus/datasets/{dataset_id}/row_exclusions")
def corpus_dataset_row_exclusions(dataset_id: str, body: dict = Body(default={})):
    ws = current_workspace()
    return _corpus_bind(ws, _corpus_store(ws).row_exclusions(dataset_id, body))


@app.post("/api/corpus/datasets/{dataset_id}/weights")
def corpus_dataset_weights(dataset_id: str, body: dict = Body(default={})):
    ws = current_workspace()
    return _corpus_bind(ws, _corpus_store(ws).set_weights(dataset_id, body))


@app.post("/api/corpus/datasets/{dataset_id}/duplicates")
def corpus_dataset_duplicates(dataset_id: str, body: dict = Body(default={})):
    ws = current_workspace()
    return _corpus_bind(ws, _corpus_store(ws).analyze_duplicates(dataset_id, body))


@app.post("/api/corpus/datasets/{dataset_id}/split")
def corpus_dataset_split(dataset_id: str, body: dict = Body(default={})):
    ws = current_workspace()
    return _corpus_bind(ws, _corpus_store(ws).make_split(dataset_id, body))


@app.post("/api/corpus/datasets/{dataset_id}/train_rows")
def corpus_dataset_train_rows(dataset_id: str, body: dict = Body(default={})):
    ws = current_workspace()
    return _corpus_bind(ws, _corpus_store(ws).train_rows(dataset_id, body))


@app.post("/api/corpus/datasets/{dataset_id}/undo")
def corpus_dataset_undo(dataset_id: str, body: dict = Body(default={})):
    ws = current_workspace()
    return _corpus_bind(ws, _corpus_store(ws).undo(dataset_id, body))


@app.post("/api/corpus/datasets/{dataset_id}/sources/delete")
def corpus_dataset_source_delete(dataset_id: str, body: dict = Body(default={})):
    ws = current_workspace()
    return _corpus_bind(ws, _corpus_store(ws).delete_source(dataset_id, body))


@app.post("/api/corpus/datasets/{dataset_id}/delete")
def corpus_dataset_delete(dataset_id: str):
    ws = current_workspace()
    return _corpus_bind(ws, _corpus_store(ws).delete_dataset(dataset_id))


# -------------------------------------------- ticket 41 vocab training
def _vocab_store(ws: WorkspaceState) -> VOCABMOD.VocabStore:
    return VOCABMOD.VocabStore(ws.workspace_dir)


def _vocab_bind(ws: WorkspaceState, out: dict[str, Any]) -> dict[str, Any]:
    rt = ws.runtime
    out["workspace_id"] = ws.id
    out["model_revision"] = int(rt.model_revision)
    out["state_revision"] = int(rt.S.revision) if rt.S is not None else 0
    out["active_model_id"] = rt.model_id
    out["binding"] = {
        "workspace_id": ws.id,
        "model_revision": int(rt.model_revision),
        "state_revision": int(rt.S.revision) if rt.S is not None else 0,
        "active_model_id": rt.model_id,
        "dataset_revision": (out.get("run") or out).get("binding", {}).get("dataset_revision")
        if isinstance((out.get("run") or out).get("binding"), Mapping) else None,
        "dataset_fingerprint": (out.get("run") or out).get("binding", {}).get("dataset_fingerprint")
        if isinstance((out.get("run") or out).get("binding"), Mapping) else None,
    }
    return out


def _load_vocab_export(ws: WorkspaceState, export_id: Any) -> dict[str, Any]:
    store = _vocab_store(ws)
    export_id = store._validate_export_id(export_id)
    exp = store._load_export(export_id)
    if not isinstance(exp.get("tokenizer_json"), Mapping):
        raise VOCABMOD.VocabError("corrupt_export", "vocab export has no tokenizer_json", status=409,
                                  details={"reason": "corrupt_export", "export_id": export_id})
    return exp


def _vocab_export_specials(tok_json: Mapping[str, Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in tok_json.get("added_tokens", []) if isinstance(tok_json, Mapping) else []:
        if isinstance(item, Mapping) and item.get("special") and isinstance(item.get("content"), str) \
                and isinstance(item.get("id"), int) and not isinstance(item.get("id"), bool):
            out[str(item["content"])] = int(item["id"])
    return out


@app.get("/api/vocab/state")
def vocab_state():
    ws = current_workspace()
    out = _vocab_store(ws).state(_corpus_store(ws))
    return _vocab_bind(ws, out)


@app.post("/api/vocab/runs")
def vocab_run_create(body: dict = Body(default={})):
    ws = current_workspace()
    out = _vocab_store(ws).create_run(_corpus_store(ws), body)
    return _vocab_bind(ws, out)


@app.get("/api/vocab/runs/{run_id}")
def vocab_run_detail(run_id: str):
    ws = current_workspace()
    return _vocab_bind(ws, _vocab_store(ws).get_run(run_id, _corpus_store(ws)))


@app.post("/api/vocab/runs/{run_id}/step")
def vocab_run_step(run_id: str, body: dict = Body(default={})):
    ws = current_workspace()
    return _vocab_bind(ws, _vocab_store(ws).step_run(run_id, body, _corpus_store(ws)))


@app.post("/api/vocab/runs/{run_id}/pause")
def vocab_run_pause(run_id: str, body: dict = Body(default={})):
    ws = current_workspace()
    return _vocab_bind(ws, _vocab_store(ws).pause_run(run_id, body, _corpus_store(ws)))


@app.post("/api/vocab/runs/{run_id}/resume")
def vocab_run_resume(run_id: str, body: dict = Body(default={})):
    ws = current_workspace()
    return _vocab_bind(ws, _vocab_store(ws).resume_run(run_id, body, _corpus_store(ws)))


@app.post("/api/vocab/runs/{run_id}/undo")
def vocab_run_undo(run_id: str, body: dict = Body(default={})):
    ws = current_workspace()
    return _vocab_bind(ws, _vocab_store(ws).undo_run(run_id, body, _corpus_store(ws)))


@app.post("/api/vocab/runs/{run_id}/compare")
def vocab_run_compare(run_id: str, body: dict = Body(default={})):
    ws = current_workspace()
    return _vocab_bind(ws, _vocab_store(ws).compare_run(run_id, body, _corpus_store(ws)))


@app.post("/api/vocab/runs/{run_id}/export")
def vocab_run_export(run_id: str, body: dict = Body(default={})):
    ws = current_workspace()
    out = _vocab_store(ws).export_run(run_id, body, _corpus_store(ws))
    return _vocab_bind(ws, out)


@app.get("/api/vocab/exports")
def vocab_exports_list():
    ws = current_workspace()
    return _vocab_bind(ws, _vocab_store(ws).list_exports())


@app.get("/api/vocab/exports/{export_id}")
def vocab_export_detail(export_id: str):
    ws = current_workspace()
    return _vocab_bind(ws, _vocab_store(ws).get_export(export_id))


@app.get("/api/vocab/exports/{export_id}/binding")
def vocab_export_binding(export_id: str):
    ws = current_workspace()
    exp = _load_vocab_export(ws, export_id)
    tok_json = exp["tokenizer_json"]
    specials = _vocab_export_specials(tok_json)
    effective_vocab = int(exp.get("effective_vocab") or 0)
    by_family: dict[str, list[str]] = {}
    for fam, templates in BUILDERMOD.FAMILY_TEMPLATES.items():
        compat = []
        for template in templates:
            expected = {content: int(tid) for content, tid, _special in BUILDERMOD.TEMPLATE_SPECIALS.get(template, [])}
            if expected == specials:
                compat.append(template)
        by_family[fam] = compat
    rt = ws.runtime
    active: dict[str, Any]
    if rt.model is not None and rt.tok is not None:
        raw = getattr(rt.tok, "_raw_json", None)
        fp = getattr(rt.tok, "vocab_fingerprint", None)
        if not isinstance(fp, str):
            fp = VOCABMOD.tokenizer_structural_fingerprint(raw) if isinstance(raw, Mapping) else None
        builder_meta = rt.model_info.get("builder") if isinstance(rt.model_info, Mapping) else None
        spec = builder_meta.get("spec") if isinstance(builder_meta, Mapping) else None
        active = {
            "loaded": True,
            "model_id": rt.model_id,
            "model_revision": int(rt.model_revision),
            "family": getattr(rt.model, "family", None),
            "vocab_size": int(getattr(rt.model, "V", 0) or 0),
            "tokenizer_size": int(getattr(rt.tok, "size", 0) or 0),
            "tokenizer_fingerprint": fp,
            "matches_export_tokenizer": bool(fp is not None and fp == exp.get("fingerprint")),
            "has_builder_spec": bool(isinstance(spec, Mapping)),
            "builder_spec_family": spec.get("family") if isinstance(spec, Mapping) else None,
            "can_row_remap": bool(isinstance(spec, Mapping) and rt.model is not None),
        }
    else:
        active = {
            "loaded": False, "model_id": None, "model_revision": int(rt.model_revision),
            "vocab_size": 0, "tokenizer_size": 0, "tokenizer_fingerprint": None,
            "matches_export_tokenizer": False, "has_builder_spec": False,
            "builder_spec_family": None, "can_row_remap": False,
        }
    recommended: dict[str, Any] = {}
    if active.get("has_builder_spec"):
        fam = str(active.get("builder_spec_family") or "")
        templates = by_family.get(fam) or []
        recommended = {
            "family": fam,
            "vocab_size": max(int(active.get("vocab_size") or 0), effective_vocab),
            "required_vocab_size": effective_vocab,
            "tokenizer_template": templates[0] if templates else None,
            "compatible_templates": templates,
        }
    return _vocab_bind(ws, {
        "ok": True,
        "schema": VOCABMOD.VOCAB_SCHEMA,
        "version": VOCABMOD.VOCAB_VERSION,
        "export_id": exp["export_id"],
        "fingerprint": exp.get("fingerprint"),
        "export_fingerprint": exp.get("export_fingerprint"),
        "effective_vocab": effective_vocab,
        "merge_count": exp.get("merge_count"),
        "special_ids": specials,
        "reserved_symbols": copy.deepcopy(exp.get("reserved_symbols")),
        "required_vocab_size": effective_vocab,
        "compatible_templates_by_family": by_family,
        "compatible_families": [fam for fam, ts in by_family.items() if ts],
        "active": active,
        "recommended": recommended,
        "weights_policies": [
            {"value": "reinitialize", "label": "Reinitialize weights from scratch for the bound vocabulary"},
            {"value": "row_remap", "label": "Preserve active built-model weights by explicit token-row remap"},
        ],
        "labels": {
            "binding": "binding info is derived from the saved export and active workspace model; explicit reinitialize or row_remap is required when creating a model with vocab_binding",
            "compatibility": "matching tokenizer fingerprint means same trained tokenizer; piece identity is used for row remap even when vocabularies differ",
            "special_tokens": "the trained tokenizer special IDs must match a supported builder template for the chosen family",
        },
    })




# -------------------------------------------- ticket 42 training batches
def _batch_store(ws: WorkspaceState) -> BATCHMOD.BatchStore:
    return BATCHMOD.BatchStore(ws.workspace_dir)


def _batch_active_context(ws: WorkspaceState) -> dict[str, Any] | None:
    rt = ws.runtime
    if rt.model is None or rt.tok is None or rt.model_state != "loaded":
        return None
    info = rt.model_info if isinstance(rt.model_info, Mapping) else {}
    return {
        "tok": rt.tok,
        "model_id": rt.model_id,
        "model_revision": int(rt.model_revision),
        "model_vocab_size": int(getattr(rt.model, "V", 0) or 0),
        "model_info": info,
    }


def _batch_bind(ws: WorkspaceState, out: dict[str, Any]) -> dict[str, Any]:
    rt = ws.runtime
    out["workspace_id"] = ws.id
    out["model_revision"] = int(rt.model_revision)
    out["state_revision"] = int(rt.S.revision) if rt.S is not None else 0
    out["active_model_id"] = rt.model_id
    return out


@app.get("/api/batch/state")
def batch_state():
    ws = current_workspace()
    out = _batch_store(ws).state(_batch_active_context(ws), _vocab_store(ws))
    return _batch_bind(ws, out)


@app.post("/api/batch/plans")
def batch_plan_create(body: dict = Body(default={})):
    ws = current_workspace()
    out = _batch_store(ws).create_plan(_corpus_store(ws), _vocab_store(ws), body, _batch_active_context(ws))
    return _batch_bind(ws, out)


@app.get("/api/batch/plans/{plan_id}")
def batch_plan_detail(plan_id: str):
    ws = current_workspace()
    out = _batch_store(ws).view_plan(plan_id, _corpus_store(ws), _vocab_store(ws), _batch_active_context(ws))
    return _batch_bind(ws, out)


@app.get("/api/batch/plans/{plan_id}/state")
def batch_plan_state(plan_id: str):
    ws = current_workspace()
    return _batch_bind(ws, _batch_store(ws).state_json(plan_id))


@app.post("/api/batch/plans/{plan_id}/step")
def batch_plan_step(plan_id: str, body: dict = Body(default={})):
    ws = current_workspace()
    out = _batch_store(ws).step_plan(plan_id, body, _corpus_store(ws), _vocab_store(ws), _batch_active_context(ws))
    out["plan"] = _batch_bind(ws, out.get("plan") or {})
    return _batch_bind(ws, out)


@app.post("/api/batch/plans/{plan_id}/pin")
def batch_plan_pin(plan_id: str, body: dict = Body(default={})):
    ws = current_workspace()
    out = _batch_store(ws).pin_plan(plan_id, body, _corpus_store(ws), _vocab_store(ws), _batch_active_context(ws))
    return _batch_bind(ws, out)


# -------------------------------------------- ticket 43 loss trace & recompute
def _loss_engine(ws: WorkspaceState) -> LOSSMOD.LossEngine:
    rt = ws.runtime
    if rt.model is None or rt.tok is None or rt.model_state != "loaded":
        raise LOSSMOD.LossError("model_unloaded",
                                "load a model and tokenizer before tracing loss",
                                status=409, details={"reason": "model_unloaded",
                                                      "model_revision": int(rt.model_revision)})
    return LOSSMOD.LossEngine(
        model=rt.model, tok=rt.tok, model_revision=int(rt.model_revision),
        model_id=rt.model_id, model_info=rt.model_info if isinstance(rt.model_info, Mapping) else {},
        corpus_store=_corpus_store(ws), vocab_store=_vocab_store(ws),
        batch_store=_batch_store(ws),
        state_revision=int(rt.S.revision) if rt.S is not None else 0,
    )


def _loss_bind(ws: WorkspaceState, out: dict[str, Any]) -> dict[str, Any]:
    rt = ws.runtime
    out["workspace_id"] = ws.id
    out["model_revision"] = int(rt.model_revision)
    out["state_revision"] = int(rt.S.revision) if rt.S is not None else 0
    out["active_model_id"] = rt.model_id
    out["active_model"] = _runtime_model_public(rt)
    return out


@app.get("/api/loss/state")
def loss_state():
    ws = current_workspace()
    rt = ws.runtime
    if rt.model is None or rt.tok is None or rt.model_state != "loaded":
        bstate = _batch_store(ws).state(_batch_active_context(ws), _vocab_store(ws))
        return _loss_bind(ws, {
            "ok": True, "schema": LOSSMOD.LOSS_SCHEMA, "version": LOSSMOD.LOSS_VERSION,
            "available": False, "reason": "model_unloaded",
            "model": None, "tokenizer": None,
            "plans": bstate.get("plans") or [],
            "objectives": {"supported": [], "default": None, "modes": list(LOSSMOD.MODES),
                           "empty_batch_policy": "main loss is null when no included target token has positive weight"},
            "binding": {"model_revision": int(rt.model_revision),
                        "state_revision": int(rt.S.revision) if rt.S is not None else 0},
            "labels": {"authoritative": "loss calculations are performed in Python/PyTorch when a model is loaded",
                       "non_consuming": "state lists BatchStore plans read-only"},
        })
    with ws.model_lock:
        eng = _loss_engine(ws)
        out = eng.state()
    out["available"] = True
    return _loss_bind(ws, out)


@app.post("/api/loss/trace")
def loss_trace(body: dict = Body(default={})):
    ws = current_workspace()
    with ws.model_lock:
        out = _loss_engine(ws).trace(body)
    return _loss_bind(ws, out)


@app.post("/api/loss/recompute")
def loss_recompute(body: dict = Body(default={})):
    ws = current_workspace()
    with ws.model_lock:
        out = _loss_engine(ws).recompute(body)
    return _loss_bind(ws, out)


@app.post("/api/loss/evaluate")
def loss_evaluate(body: dict = Body(default={})):
    ws = current_workspace()
    with ws.model_lock:
        out = _loss_engine(ws).evaluate(body)
    out = _loss_bind(ws, out)
    out["consumes_training_rng"] = False
    return out


@app.post("/api/loss/heldout")
def loss_heldout(body: dict = Body(default={})):
    return loss_evaluate(body)


@app.post("/api/loss/eval")
def loss_eval_alias(body: dict = Body(default={})):
    return loss_evaluate(body)


@app.post("/api/loss/gradients")
def loss_gradients(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise LOSSMOD.LossError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    body = dict(body)
    body.setdefault("include_gradients", True)
    ws = current_workspace()
    with ws.model_lock:
        out = _loss_engine(ws).trace(body)
    return _loss_bind(ws, out)


# -------------------------------------------- ticket 44 reverse computation
def _backward_manager(ws: WorkspaceState) -> BACKMOD.BackwardManager:
    mgr = getattr(ws, "backward_manager", None)
    if mgr is None:
        mgr = BACKMOD.BackwardManager(
            ttl_seconds=float(os.environ.get("LAB_BACKWARD_TTL", str(BACKMOD.SESSION_TTL_SECONDS))),
            max_sessions=int(os.environ.get("LAB_BACKWARD_MAX_SESSIONS", str(BACKMOD.MAX_SESSIONS))),
        )
        ws.backward_manager = mgr
    return mgr


def _backward_bind(ws: WorkspaceState, out: dict[str, Any]) -> dict[str, Any]:
    rt = ws.runtime
    out["workspace_id"] = ws.id
    out["model_revision"] = int(rt.model_revision)
    out["state_revision"] = int(rt.S.revision) if rt.S is not None else 0
    out["active_model_id"] = rt.model_id
    out["active_model"] = _runtime_model_public(rt)
    out["optimizer_applied"] = False
    return out


def _backward_binding_problem(ws: WorkspaceState, sess: "BACKMOD.BackwardSession") -> str | None:
    rt = ws.runtime
    if rt.model is None or rt.tok is None or rt.model_state != "loaded":
        return "model_unloaded"
    if int(rt.model_revision) != int(sess.model_revision):
        return "model_revision_changed"
    if int(getattr(rt.model, "version", 0) or 0) != int(sess.model_version):
        return "model_weights_changed"
    try:
        fp = BATCHMOD._active_tokenizer_fingerprint(rt.tok)[0]
    except Exception:
        fp = None
    if str(fp) != str(sess.tokenizer_fingerprint):
        return "tokenizer_changed"
    plan_id = sess.binding.get("plan_id")
    if plan_id and sess.binding.get("plan_revision") is not None:
        try:
            plan = _batch_store(ws).view_plan(
                str(plan_id), _corpus_store(ws), _vocab_store(ws), _batch_active_context(ws),
            )
        except Exception:
            return "plan_unavailable"
        if int(plan.get("revision", 0)) != int(sess.binding.get("plan_revision") or 0):
            return "plan_revision_changed"
        if str(plan.get("binding_fingerprint")) != str(sess.binding.get("binding_fingerprint")):
            return "binding_fingerprint_changed"
        if plan.get("stale"):
            return "plan_stale"
    return None


def _backward_guard(ws: WorkspaceState, trace_id: Any, *, for_status: bool = False):
    mgr = _backward_manager(ws)
    sess = mgr.get(trace_id)
    if sess._cleared or sess.status in ("cancelled", "expired", "failed"):
        return sess
    problem = _backward_binding_problem(ws, sess)
    if problem is not None:
        sess.expire(problem)
        if for_status:
            return sess
        raise BACKMOD.BackwardError(
            "stale", f"backward trace is stale: {problem}; its graph and tensors were released",
            status=409, reason=problem, trace_id=str(trace_id),
            binding=copy.deepcopy(sess.binding),
        )
    return sess


@app.get("/api/backward/state")
def backward_state():
    ws = current_workspace()
    rt = ws.runtime
    with ws.model_lock:
        env = BACKMOD.environment_state(
            model=rt.model if rt.model_state == "loaded" else None,
            tok=rt.tok if rt.model_state == "loaded" else None,
            model_revision=int(rt.model_revision), model_id=rt.model_id,
            model_info=rt.model_info if isinstance(rt.model_info, Mapping) else {},
            corpus_store=_corpus_store(ws), vocab_store=_vocab_store(ws),
            batch_store=_batch_store(ws),
            state_revision=int(rt.S.revision) if rt.S is not None else 0,
        )
        env["sessions"] = _backward_manager(ws).sessions_public()
        env["optimizer_applied"] = False
    return _backward_bind(ws, env)


@app.post("/api/backward/start")
def backward_start(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise BACKMOD.BackwardError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    with ws.model_lock:
        rt = ws.runtime
        out = _backward_manager(ws).start(
            body, model=rt.model if rt.model_state == "loaded" else None,
            tok=rt.tok if rt.model_state == "loaded" else None,
            model_revision=int(rt.model_revision), model_id=rt.model_id,
            model_info=rt.model_info if isinstance(rt.model_info, Mapping) else {},
            corpus_store=_corpus_store(ws), vocab_store=_vocab_store(ws),
            batch_store=_batch_store(ws),
            state_revision=int(rt.S.revision) if rt.S is not None else 0,
        )
    out["live_weights_unchanged"] = True
    return _backward_bind(ws, out)


@app.post("/api/backward/status")
def backward_status(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise BACKMOD.BackwardError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    with ws.model_lock:
        sess = _backward_guard(ws, body.get("trace_id"), for_status=True)
        return _backward_bind(ws, {
            "ok": True, "schema": BACKMOD.BACKWARD_SCHEMA, "version": BACKMOD.BACKWARD_VERSION,
            "session": sess.state_payload(), "optimizer_applied": False,
        })


@app.post("/api/backward/step")
def backward_step(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise BACKMOD.BackwardError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    with ws.model_lock:
        sess = _backward_guard(ws, body.get("trace_id"))
        out = sess.step(body.get("count", 1))
    return _backward_bind(ws, out)


@app.post("/api/backward/cancel")
def backward_cancel(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise BACKMOD.BackwardError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    with ws.model_lock:
        sess = _backward_guard(ws, body.get("trace_id"), for_status=True)
        reason = body.get("reason", "user_cancel") if isinstance(body.get("reason", "user_cancel"), str) else "user_cancel"
        out = sess.cancel(reason)
    out["live_weights_unchanged"] = True
    return _backward_bind(ws, out)


@app.post("/api/backward/close")
def backward_close(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise BACKMOD.BackwardError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    with ws.model_lock:
        sess = _backward_guard(ws, body.get("trace_id"), for_status=True)
        out = _backward_manager(ws).close({"trace_id": sess.trace_id})
    return _backward_bind(ws, out)


@app.post("/api/backward/edit/preview")
def backward_edit_preview(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise BACKMOD.BackwardError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    with ws.model_lock:
        sess = _backward_guard(ws, body.get("trace_id"))
        out = sess.preview_edit({k: v for k, v in body.items() if k != "trace_id"})
    return _backward_bind(ws, out)


@app.post("/api/backward/edit/apply")
def backward_edit_apply(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise BACKMOD.BackwardError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    with ws.model_lock:
        sess = _backward_guard(ws, body.get("trace_id"))
        out = sess.apply_edit({k: v for k, v in body.items() if k != "trace_id"})
    out["live_weights_unchanged"] = True
    return _backward_bind(ws, out)


@app.post("/api/backward/edit/rollback")
def backward_edit_rollback(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise BACKMOD.BackwardError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    with ws.model_lock:
        sess = _backward_guard(ws, body.get("trace_id"))
        out = sess.rollback_edit(body.get("edit_id"))
    out["live_weights_unchanged"] = True
    return _backward_bind(ws, out)


@app.post("/api/backward/edit/cancel")
def backward_edit_cancel(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise BACKMOD.BackwardError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    with ws.model_lock:
        sess = _backward_guard(ws, body.get("trace_id"))
        out = sess.cancel_edit()
    out["live_weights_unchanged"] = True
    return _backward_bind(ws, out)


# -------------------------------------------- ticket 45 optimizer inspector
def _optimizer_manager(ws: WorkspaceState) -> OPTMOD.OptimizerManager:
    mgr = getattr(ws, "optimizer_manager", None)
    if mgr is None:
        mgr = OPTMOD.OptimizerManager(
            ttl_seconds=float(os.environ.get("LAB_OPTIMIZER_TTL", str(OPTMOD.SESSION_TTL_SECONDS))),
            max_sessions=int(os.environ.get("LAB_OPTIMIZER_MAX_SESSIONS", str(OPTMOD.MAX_SESSIONS))),
        )
        ws.optimizer_manager = mgr
    return mgr


def _optimizer_bind(ws: WorkspaceState, out: dict[str, Any]) -> dict[str, Any]:
    rt = ws.runtime
    out["workspace_id"] = ws.id
    out["model_revision"] = int(rt.model_revision)
    out["state_revision"] = int(rt.S.revision) if rt.S is not None else 0
    out["active_model_id"] = rt.model_id
    out["active_model"] = _runtime_model_public(rt)
    if rt.model is not None and rt.model_state == "loaded":
        out.setdefault("model_version", int(getattr(rt.model, "version", 0) or 0))
    return out


def _optimizer_binding_problem(ws: WorkspaceState, sess: "OPTMOD.OptimizerSession") -> str | None:
    rt = ws.runtime
    if rt.model is None or rt.tok is None or rt.model_state != "loaded":
        return "model_unloaded"
    if int(rt.model_revision) != int(sess.binding.get("model_revision", -1)):
        return "model_revision_changed"
    if int(getattr(rt.model, "version", 0) or 0) != int(sess.live_version):
        return "model_weights_changed"
    try:
        fp = BACKMOD._live_weights_fingerprint(rt.model)
    except Exception:
        fp = None
    if fp != str(sess.live_fingerprint):
        return "model_weights_changed"
    try:
        tok_fp = BACKMOD.BATCHMOD._active_tokenizer_fingerprint(rt.tok)[0]
    except Exception:
        tok_fp = None
    bound_tok = sess.binding.get("tokenizer_fingerprint")
    if bound_tok is not None and str(tok_fp) != str(bound_tok):
        return "tokenizer_changed"
    return None


def _optimizer_guard(ws: WorkspaceState, session_id: Any, *, for_status: bool = False):
    mgr = _optimizer_manager(ws)
    sess = mgr.get(session_id)
    if sess._released or sess.status in ("cancelled", "expired"):
        return sess
    problem = _optimizer_binding_problem(ws, sess)
    if problem is not None:
        sess.expire(problem)
        if for_status:
            return sess
        raise OPTMOD.OptimizerError(
            "stale", f"optimizer session is stale: {problem}; its weights, moments and buffers were released",
            status=409, reason=problem, session_id=str(session_id),
            binding=copy.deepcopy(sess.binding),
            current_model_version=int(getattr(ws.runtime.model, "version", 0) or 0) if ws.runtime.model is not None else None,
        )
    return sess


@app.get("/api/optimizer/state")
def optimizer_state():
    ws = current_workspace()
    rt = ws.runtime
    with ws.model_lock:
        loaded = rt.model_state == "loaded" and rt.model is not None and rt.tok is not None
        env = OPTMOD.environment_state(
            model=rt.model if loaded else None,
            tok=rt.tok if loaded else None,
            model_revision=int(rt.model_revision), model_id=rt.model_id,
            model_info=rt.model_info if isinstance(rt.model_info, Mapping) else {},
            backward_manager=_backward_manager(ws),
            optimizer_manager=_optimizer_manager(ws),
        )
        env["sessions"] = _optimizer_manager(ws).sessions_public()
    return _optimizer_bind(ws, env)


@app.post("/api/optimizer/start")
def optimizer_start(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise OPTMOD.OptimizerError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    with ws.model_lock:
        rt = ws.runtime
        if rt.model_state != "loaded" or rt.model is None or rt.tok is None:
            raise OPTMOD.OptimizerError("model_unloaded", "load a model and tokenizer before starting an optimizer session",
                                        status=409, reason="model_unloaded")
        out = _optimizer_manager(ws).start(
            body, backward_manager=_backward_manager(ws), model=rt.model, tok=rt.tok,
            model_revision=int(rt.model_revision), model_id=rt.model_id,
            model_info=rt.model_info if isinstance(rt.model_info, Mapping) else {},
            live_session=rt.S,
        )
    out["live_weights_changed"] = False
    return _optimizer_bind(ws, out)


@app.post("/api/optimizer/handoff")
def optimizer_handoff(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise OPTMOD.OptimizerError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    with ws.model_lock:
        rt = ws.runtime
        sess = _optimizer_guard(ws, body.get("session_id"))
        out = _optimizer_manager(ws).handoff(body, backward_manager=_backward_manager(ws), model=rt.model, tok=rt.tok)
    out["live_weights_changed"] = False
    return _optimizer_bind(ws, out)


@app.post("/api/optimizer/status")
def optimizer_status(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise OPTMOD.OptimizerError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    with ws.model_lock:
        sess = _optimizer_guard(ws, body.get("session_id"), for_status=True)
        return _optimizer_bind(ws, {
            "ok": True, "schema": OPTMOD.OPTIMIZER_SCHEMA, "version": OPTMOD.OPTIMIZER_VERSION,
            "session": sess.state_payload(include_update=True),
        })


@app.post("/api/optimizer/step")
def optimizer_step(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise OPTMOD.OptimizerError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    with ws.model_lock:
        _optimizer_guard(ws, body.get("session_id"))
        out = _optimizer_manager(ws).step(body)
    out["live_weights_changed"] = False
    return _optimizer_bind(ws, out)


@app.post("/api/optimizer/commit")
def optimizer_commit(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise OPTMOD.OptimizerError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    with ws.model_lock:
        rt = ws.runtime
        _optimizer_guard(ws, body.get("session_id"))
        out = _optimizer_manager(ws).commit(body, model=rt.model, live_session=rt.S)
    out["live_weights_changed"] = True
    return _optimizer_bind(ws, out)


@app.post("/api/optimizer/discard")
def optimizer_discard(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise OPTMOD.OptimizerError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    with ws.model_lock:
        _optimizer_guard(ws, body.get("session_id"))
        out = _optimizer_manager(ws).discard(body)
    out["live_weights_changed"] = False
    return _optimizer_bind(ws, out)


@app.post("/api/optimizer/fork")
def optimizer_fork(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise OPTMOD.OptimizerError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    with ws.model_lock:
        _optimizer_guard(ws, body.get("session_id"))
        out = _optimizer_manager(ws).fork(body)
    out["live_weights_changed"] = False
    return _optimizer_bind(ws, out)


@app.post("/api/optimizer/config")
def optimizer_config(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise OPTMOD.OptimizerError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    with ws.model_lock:
        _optimizer_guard(ws, body.get("session_id"))
        out = _optimizer_manager(ws).update_config(body)
    out["live_weights_changed"] = False
    return _optimizer_bind(ws, out)


@app.post("/api/optimizer/group")
def optimizer_group(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise OPTMOD.OptimizerError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    with ws.model_lock:
        _optimizer_guard(ws, body.get("session_id"))
        out = _optimizer_manager(ws).update_group(body)
    out["live_weights_changed"] = False
    return _optimizer_bind(ws, out)


@app.post("/api/optimizer/reset_moments")
def optimizer_reset_moments(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise OPTMOD.OptimizerError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    with ws.model_lock:
        _optimizer_guard(ws, body.get("session_id"))
        out = _optimizer_manager(ws).reset_moments(body)
    out["live_weights_changed"] = False
    return _optimizer_bind(ws, out)


@app.post("/api/optimizer/moments/edit")
def optimizer_moments_edit(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise OPTMOD.OptimizerError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    with ws.model_lock:
        _optimizer_guard(ws, body.get("session_id"))
        out = _optimizer_manager(ws).edit_moments(body)
    out["live_weights_changed"] = False
    return _optimizer_bind(ws, out)


@app.post("/api/optimizer/param")
def optimizer_param(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise OPTMOD.OptimizerError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    with ws.model_lock:
        _optimizer_guard(ws, body.get("session_id"))
        out = _optimizer_manager(ws).param_detail(body)
    return _optimizer_bind(ws, out)


@app.post("/api/optimizer/cancel")
def optimizer_cancel(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise OPTMOD.OptimizerError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    with ws.model_lock:
        _optimizer_guard(ws, body.get("session_id"), for_status=True)
        out = _optimizer_manager(ws).cancel(body)
    out["live_weights_unchanged"] = True
    return _optimizer_bind(ws, out)


@app.post("/api/optimizer/close")
def optimizer_close(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise OPTMOD.OptimizerError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    with ws.model_lock:
        _optimizer_guard(ws, body.get("session_id"), for_status=True)
        out = _optimizer_manager(ws).close(body)
    out["live_weights_unchanged"] = True
    return _optimizer_bind(ws, out)


# ------------------------------------------ fast training from scratch routes
def _scratch_delete_if_unused(ws: WorkspaceState, model_id: str) -> bool:
    store = _workspace_builder_store(ws.workspace_dir)
    with _MODEL_DELETE_LOCK:
        with _WORKSPACES_LOCK:
            mine = [w for w in _WORKSPACES.values() if str(w.workspace_dir) == str(ws.workspace_dir)]
        if any((w.model_swap or {}).get("target_model_id") == model_id or
               (w.runtime.model_id == model_id and w.runtime.model_state != "unloaded") for w in mine):
            return False
        return store.remove_checkpoint(model_id)


def _scratch_manager(ws: WorkspaceState) -> SCRATCHMOD.ScratchManager:
    mgr = getattr(ws, "scratch_manager", None)
    if mgr is None:
        mgr = SCRATCHMOD.ScratchManager(
            ws.workspace_dir,
            delete_if_unused=lambda mid: _scratch_delete_if_unused(ws, mid),
        )
        ws.scratch_manager = mgr
    return mgr


def _scratch_model_display_name(
    info: Mapping[str, Any] | None,
    model_obj: Any,
    model_id: str,
) -> str:
    if isinstance(info, Mapping):
        for container_key in ("provenance", "builder"):
            sub = info.get(container_key)
            if isinstance(sub, Mapping):
                n = sub.get("name")
                if isinstance(n, str) and n.strip():
                    return n.strip()
        for key in ("display_name", "name"):
            n = info.get(key)
            if isinstance(n, str) and n.strip() and n.strip() != model_id:
                return n.strip()
    n = getattr(model_obj, "name", None)
    if isinstance(n, str) and n.strip():
        return n.strip()
    return model_id


def _is_scratch_trained_runtime(rt: Runtime) -> bool:
    if rt.model is None or rt.model_state != "loaded":
        return False
    info = rt.model_info if isinstance(rt.model_info, Mapping) else {}
    lt = info.get("local_training")
    if isinstance(lt, Mapping) and lt.get("source") == "scratch_training":
        return True
    for container_key in ("provenance", "builder"):
        sub = info.get(container_key)
        if isinstance(sub, Mapping) and sub.get("source") == "scratch_training" and sub.get("trained"):
            return True
    return False


def _scratch_default_model_public(ws: WorkspaceState) -> dict[str, str] | None:
    def_id = MODEL_REGISTRY.default_id()
    if not def_id:
        return None
    try:
        info = _inspect_model_from_workspace_dir(ws.workspace_dir, def_id)
    except Exception:
        info = None
    if info is None or not info.get("compatible", True) or not info.get("loadable", True):
        return None
    return {"id": str(def_id), "name": _scratch_model_display_name(info, None, str(def_id))}


def _scratch_filter_previous(ws: WorkspaceState, run_pub: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(run_pub, dict):
        return run_pub
    prev = run_pub.get("previous_model")
    if isinstance(prev, Mapping) and prev.get("id"):
        pid = str(prev["id"])
        try:
            info = _inspect_model_from_workspace_dir(ws.workspace_dir, pid)
        except Exception:
            info = None
        run_pub = dict(run_pub)
        if info is None or not info.get("compatible", True) or not info.get("loadable", True):
            run_pub["previous_model"] = None
        else:
            run_pub["previous_model"] = {
                "id": pid,
                "name": _scratch_model_display_name(info, None, pid),
            }
    return run_pub


def _scratch_meta(ws: WorkspaceState) -> dict[str, Any]:
    rt = ws.runtime
    return {
        "model_revision": int(rt.model_revision),
        "active": _runtime_model_public(rt),
        "default_model": _scratch_default_model_public(ws),
    }


@app.get("/api/scratch")
def scratch_get():
    ws = current_workspace()
    out = _scratch_manager(ws).overview()
    out["run"] = _scratch_filter_previous(ws, out.get("run"))
    out.update(_scratch_meta(ws))
    return out


@app.post("/api/scratch/start")
def scratch_start(body: dict = Body(default={})):
    ws = current_workspace()
    with ws.model_lock:
        rt_before = ws.runtime
        active_is_scratch = _is_scratch_trained_runtime(rt_before)
        active_id = str(rt_before.model_id) if (rt_before.model is not None and rt_before.model_state == "loaded" and rt_before.model_id) else None
    default_model = _scratch_default_model_public(ws) if active_is_scratch else None
    fallback_prev = (
        default_model
        if (active_is_scratch and default_model is not None and default_model["id"] != active_id)
        else None
    )
    run = _scratch_filter_previous(
        ws,
        _scratch_manager(ws).start(
            body if isinstance(body, dict) else {},
            inherit_previous=active_is_scratch,
            fallback_previous_model=fallback_prev,
        ),
    )
    return {"ok": True, "run": run, **_scratch_meta(ws)}


@app.post("/api/scratch/pause")
def scratch_pause():
    ws = current_workspace()
    changed, run = _scratch_manager(ws).pause()
    return {"ok": True, "changed": bool(changed), "run": _scratch_filter_previous(ws, run), **_scratch_meta(ws)}


@app.post("/api/scratch/resume")
def scratch_resume():
    ws = current_workspace()
    changed, run = _scratch_manager(ws).resume()
    return {"ok": True, "changed": bool(changed), "run": _scratch_filter_previous(ws, run), **_scratch_meta(ws)}


@app.post("/api/scratch/stop")
def scratch_stop():
    ws = current_workspace()
    changed, run = _scratch_manager(ws).stop()
    return {"ok": True, "changed": bool(changed), "run": _scratch_filter_previous(ws, run), **_scratch_meta(ws)}


@app.post("/api/scratch/more")
def scratch_more():
    ws = current_workspace()
    run = _scratch_filter_previous(ws, _scratch_manager(ws).more())
    return {"ok": True, "run": run, **_scratch_meta(ws)}


@app.post("/api/scratch/write")
def scratch_write(body: dict = Body(default={})):
    ws = current_workspace()
    return _scratch_manager(ws).write(body if isinstance(body, dict) else {})


@app.post("/api/scratch/use")
def scratch_use(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise SCRATCHMOD.ScratchError("invalid_request", "Request body must be a JSON object.", status=400)
    ws = current_workspace()
    run = _scratch_manager(ws).require_run()
    pub = run.public()
    model_id = pub.get("model_id")
    if pub["status"] not in ("finished", "failed") or not model_id:
        raise SCRATCHMOD.ScratchError("invalid_state", "Wait for training to finish or stop it first.", status=409)
    expected = _parse_expected_model_revision(body)
    swap_id = body.get("swap_id")
    if swap_id is not None and (not isinstance(swap_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", swap_id)):
        raise SCRATCHMOD.ScratchError("invalid_request", "swap_id must be a short safe opaque id", status=400)
    with ws.model_lock:
        rt_before = ws.runtime
        prev_model = (
            {
                "id": str(rt_before.model_id),
                "name": _scratch_model_display_name(rt_before.model_info, rt_before.model, str(rt_before.model_id)),
            }
            if rt_before.model is not None and rt_before.model_state == "loaded" and rt_before.model_id
            else None
        )
        prev_compose = (
            copy.deepcopy(rt_before.S.compose)
            if rt_before.S is not None and isinstance(getattr(rt_before.S, "compose", None), Mapping)
            else None
        )
    activation = _swap_workspace_model(ws, str(model_id), expected=expected, swap_id=swap_id)
    if prev_model is None or prev_model["id"] != str(model_id):
        run.record_previous(prev_model, prev_compose)
    run.mark_used(str(model_id))
    run.cleanup_stale_models(keep_id=str(model_id))
    out: dict[str, Any] = {
        "ok": True,
        "swapped": True,
        "model_id": str(model_id),
        "model_revision": activation.get("model_revision"),
        "previous_model_revision": activation.get("previous_model_revision"),
        "selection_persisted": activation.get("selection_persisted"),
        "active": activation.get("active"),
        "run": _scratch_filter_previous(ws, run.public()),
    }
    if ws.runtime.S is not None:
        try:
            out["state"] = ws.runtime.S.state()
        except Exception:
            pass
    return out


# -------------------------------------------- ticket 46 controllable fit jobs
def _fit_manager(ws: WorkspaceState) -> FITMOD.FitManager:
    mgr = getattr(ws, "fit_manager", None)
    if mgr is None:
        mgr = FITMOD.FitManager(max_jobs=int(os.environ.get("LAB_FIT_MAX_JOBS", str(FITMOD.MAX_JOBS))))
        ws.fit_manager = mgr
    return mgr


def _fit_bind(ws: WorkspaceState, out: dict[str, Any]) -> dict[str, Any]:
    rt = ws.runtime
    out["workspace_id"] = ws.id
    out["model_revision"] = int(rt.model_revision)
    out["state_revision"] = int(rt.S.revision) if rt.S is not None else 0
    out["active_model_id"] = rt.model_id
    out["active_model"] = _runtime_model_public(rt)
    if rt.model is not None and rt.model_state == "loaded":
        out.setdefault("model_version", int(getattr(rt.model, "version", 0) or 0))
    return out


def _fit_job(ws: WorkspaceState, body: Mapping[str, Any]):
    job_id = body.get("job_id") if isinstance(body, Mapping) else None
    return _fit_manager(ws).get(job_id)


@app.get("/api/fit/state")
def fit_state():
    ws = current_workspace()
    rt = ws.runtime
    with ws.model_lock:
        loaded = rt.model_state == "loaded" and rt.model is not None and rt.tok is not None
        env = FITMOD.environment_state(
            model=rt.model if loaded else None,
            tok=rt.tok if loaded else None,
            model_revision=int(rt.model_revision), model_id=rt.model_id,
            model_info=rt.model_info if isinstance(rt.model_info, Mapping) else {},
            corpus_store=_corpus_store(ws), vocab_store=_vocab_store(ws),
            batch_store=_batch_store(ws), fit_manager=_fit_manager(ws),
            optimizer_manager=_optimizer_manager(ws),
        )
        env["jobs"] = _fit_manager(ws).jobs_public()
    return _fit_bind(ws, env)


@app.post("/api/fit/start")
def fit_start(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise FITMOD.FitError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    with ws.model_lock:
        rt = ws.runtime
        if rt.model_state != "loaded" or rt.model is None or rt.tok is None:
            raise FITMOD.FitError("model_unloaded", "load a model and tokenizer before starting a training job",
                                  status=409, reason="model_unloaded")
        out = _fit_manager(ws).start(
            body, model=rt.model, tok=rt.tok, live_session=rt.S,
            model_revision=int(rt.model_revision), model_id=rt.model_id,
            model_info=rt.model_info if isinstance(rt.model_info, Mapping) else {},
            corpus_store=_corpus_store(ws), vocab_store=_vocab_store(ws),
            batch_store=_batch_store(ws), optimizer_manager=_optimizer_manager(ws),
            runtime=rt, model_lock=ws.model_lock,
        )
    return _fit_bind(ws, out)


@app.post("/api/fit/status")
def fit_status(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise FITMOD.FitError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    job = _fit_job(ws, body)
    return _fit_bind(ws, {"ok": True, "schema": FITMOD.FIT_SCHEMA, "version": FITMOD.FIT_VERSION,
                          "job_id": job.job_id, "state": job.state_payload()})


@app.post("/api/fit/step/batch")
def fit_step_batch(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise FITMOD.FitError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    job = _fit_job(ws, body)
    out = job.step_batch()
    return _fit_bind(ws, out)


@app.post("/api/fit/step/update")
def fit_step_update(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise FITMOD.FitError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    job = _fit_job(ws, body)
    out = job.step_update(allow_partial=bool(body.get("allow_partial", False)))
    return _fit_bind(ws, out)


@app.post("/api/fit/train")
def fit_train(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise FITMOD.FitError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    job = _fit_job(ws, body)
    out = job.train(count=body.get("count"))
    return _fit_bind(ws, out)


@app.post("/api/fit/resume")
def fit_resume(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise FITMOD.FitError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    job = _fit_job(ws, body)
    out = job.train(count=body.get("count"), resume=True)
    return _fit_bind(ws, out)


@app.post("/api/fit/pause")
def fit_pause(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise FITMOD.FitError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    job = _fit_job(ws, body)
    out = job.pause()
    return _fit_bind(ws, out)


@app.post("/api/fit/cancel")
def fit_cancel(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise FITMOD.FitError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    job = _fit_job(ws, body)
    reason = body.get("reason", "user_cancel") if isinstance(body.get("reason", "user_cancel"), str) else "user_cancel"
    out = job.cancel(reason)
    return _fit_bind(ws, out)


@app.post("/api/fit/edit")
def fit_edit(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise FITMOD.FitError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    job = _fit_job(ws, body)
    action = body.get("action", "config")
    if action == "config":
        out = job.edit_config(body)
    elif action == "group":
        out = job.edit_group(body)
    elif action == "reset_moments":
        out = job.edit_moments(body, action="reset_moments")
    elif action == "edit_moments":
        out = job.edit_moments(body, action="edit_moments")
    elif action == "reset":
        out = job.reset(body.get("choice"),
                        **{k: v for k, v in body.items() if k not in ("job_id", "action", "choice")})
    else:
        raise FITMOD.FitError("invalid_request", "unknown fit edit action", reason="invalid_action",
                              field="action", value=action,
                              allowed=["config", "group", "reset_moments", "edit_moments", "reset"])
    return _fit_bind(ws, out)


@app.post("/api/fit/config")
def fit_config(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise FITMOD.FitError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    job = _fit_job(ws, body)
    return _fit_bind(ws, job.edit_config(body))


@app.post("/api/fit/group")
def fit_group(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise FITMOD.FitError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    job = _fit_job(ws, body)
    return _fit_bind(ws, job.edit_group(body))


@app.post("/api/fit/moments/reset")
def fit_moments_reset(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise FITMOD.FitError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    job = _fit_job(ws, body)
    return _fit_bind(ws, job.edit_moments(body, action="reset_moments"))


@app.post("/api/fit/moments/edit")
def fit_moments_edit(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise FITMOD.FitError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    job = _fit_job(ws, body)
    return _fit_bind(ws, job.edit_moments(body, action="edit_moments"))


@app.post("/api/fit/reset")
def fit_reset(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise FITMOD.FitError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    job = _fit_job(ws, body)
    extra = {k: v for k, v in body.items() if k not in ("job_id", "choice")}
    return _fit_bind(ws, job.reset(body.get("choice"), **extra))


@app.post("/api/fit/pin")
def fit_pin(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise FITMOD.FitError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    job = _fit_job(ws, body)
    out = job.pin(label=body.get("label"), name=body.get("name"))
    return _fit_bind(ws, out)


@app.post("/api/fit/pin/delete")
def fit_pin_delete(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise FITMOD.FitError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    job = _fit_job(ws, body)
    out = job.delete_pin(body.get("pin_id"))
    return _fit_bind(ws, out)


@app.post("/api/fit/pins/compare")
def fit_pins_compare(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise FITMOD.FitError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    job = _fit_job(ws, body)
    out = job.compare_pins()
    return _fit_bind(ws, out)


@app.post("/api/fit/serializable")
def fit_serializable(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise FITMOD.FitError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    job = _fit_job(ws, body)
    include = body.get("include_tensor_data", False)
    if not isinstance(include, bool):
        raise FITMOD.FitError("invalid_request", "include_tensor_data must be a boolean",
                              reason="invalid_request", field="include_tensor_data")
    out = job.serializable_state(include_tensor_data=include)
    return _fit_bind(ws, out)


# --------------------------------------- ticket 47 durable checkpoints & weights
def _checkpoint_store(ws: WorkspaceState) -> CHECKPOINTMOD.CheckpointStore:
    return CHECKPOINTMOD.CheckpointStore(ws.workspace_dir)


def _checkpoint_revision_bump(ws: WorkspaceState, action: str, checkpoint_id: str | None,
                              *, revision: int | None = None) -> int:
    rt = ws.runtime
    new_rev = int(revision) if revision is not None else int(rt.model_revision) + 1
    old_rev = int(rt.model_revision)
    rt.model_revision = int(new_rev)
    if rt.model is not None:
        try:
            setattr(rt.model, "model_revision", int(new_rev))
        except Exception:
            pass
    if rt.S is not None:
        try:
            setattr(rt.S, "model_revision", int(new_rev))
        except Exception:
            pass
    persisted = _write_model_selection(
        ws.workspace_dir, model_id=rt.model_id, unloaded=rt.model_state == "unloaded",
        model_revision=int(new_rev),
    )
    now = time.time()
    ws.model_revision_log.append({
        "at": now, "action": str(action), "model_revision": int(new_rev),
        "previous_model_revision": old_rev, "model_id": rt.model_id,
        "unloaded": rt.model_state == "unloaded", "checkpoint_id": checkpoint_id,
        "selection_persisted": bool(persisted),
    })
    ws.touch(now)
    return int(new_rev)


def _checkpoint_next_estimate(ws: WorkspaceState) -> int | None:
    try:
        jobs = list(_fit_manager(ws).jobs.values())
        active = [j for j in jobs if j.status in ("paused", "running")]
        if active:
            job = active[0]
            sess = job.opt_session
            opt_bytes = int(sess._state_bytes()) if sess is not None else 0
            initial_bytes = int(job.initial_snapshot_bytes if job.initial_weights is not None else 0)
            pins = int(sum(int(p.get("weights_bytes", 0)) for p in job.pins))
            return int(job.weights_bytes + opt_bytes + initial_bytes + pins + 2 * 1024 * 1024)
    except Exception:
        pass
    return None


def _checkpoint_state_payload(ws: WorkspaceState) -> dict[str, Any]:
    state = _checkpoint_store(ws).list_state(next_estimate_bytes=_checkpoint_next_estimate(ws))
    state["jobs"] = _fit_manager(ws).jobs_public()
    state["active_models_loaded"] = bool(ws.runtime.model_state == "loaded" and ws.runtime.model is not None)
    state["schema"] = CHECKPOINTMOD.CHECKPOINT_SCHEMA
    state["version"] = CHECKPOINTMOD.CHECKPOINT_VERSION
    state["labels"] = copy.deepcopy(CHECKPOINTMOD.LABELS)
    return state


@app.get("/api/checkpoints/state")
def checkpoints_state():
    ws = current_workspace()
    return _fit_bind(ws, _checkpoint_state_payload(ws))


@app.post("/api/checkpoints/save")
def checkpoints_save(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise CHECKPOINTMOD.CheckpointError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    job = _fit_job(ws, body)
    out = _checkpoint_store(ws).save_job(job, name=body.get("name"))
    out["state"] = job.state_payload()
    out["checkpoints"] = _checkpoint_state_payload(ws)
    return _fit_bind(ws, out)


@app.post("/api/checkpoints/resume")
def checkpoints_resume(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise CHECKPOINTMOD.CheckpointError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    out = CHECKPOINTMOD.restore_training_job(
        ws=ws, store=_checkpoint_store(ws), manager=_fit_manager(ws),
        snapshot_id=body.get("checkpoint_id"), which=body.get("which"), fork=False,
        corpus_store=_corpus_store(ws), vocab_store=_vocab_store(ws),
        batch_store=_batch_store(ws), optimizer_manager=_optimizer_manager(ws),
        revision_bump=_checkpoint_revision_bump, name=body.get("name"),
    )
    out["checkpoints"] = _checkpoint_state_payload(ws)
    return _fit_bind(ws, out)


@app.post("/api/checkpoints/fork")
def checkpoints_fork(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise CHECKPOINTMOD.CheckpointError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    out = CHECKPOINTMOD.restore_training_job(
        ws=ws, store=_checkpoint_store(ws), manager=_fit_manager(ws),
        snapshot_id=body.get("checkpoint_id"), which=body.get("which"), fork=True,
        corpus_store=_corpus_store(ws), vocab_store=_vocab_store(ws),
        batch_store=_batch_store(ws), optimizer_manager=_optimizer_manager(ws),
        revision_bump=_checkpoint_revision_bump, name=body.get("name"),
    )
    out["checkpoints"] = _checkpoint_state_payload(ws)
    return _fit_bind(ws, out)


@app.post("/api/checkpoints/retention")
def checkpoints_retention(body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise CHECKPOINTMOD.CheckpointError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    out = _checkpoint_store(ws).set_retention(body.get("max_snapshots"))
    out["checkpoints"] = _checkpoint_state_payload(ws)
    return _fit_bind(ws, out)


@app.post("/api/checkpoints/import-weights")
async def checkpoints_import_weights(request: Request):
    ws = current_workspace()
    ctype = str(request.headers.get("content-type") or "").lower()
    max_raw = min(MAX_REQUEST_BYTES, CHECKPOINTMOD.MAX_ZIP_BYTES)
    if ctype.startswith("application/json"):
        raw_body = await _read_request_bounded(request, max_raw)
        try:
            body = json.loads(raw_body.decode("utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite")))
        except WSMOD.WorkspaceError:
            raise
        except Exception:
            raise CHECKPOINTMOD.CheckpointError("invalid_request", "import body must be valid JSON", reason="invalid_json")
        if not isinstance(body, dict) or not isinstance(body.get("content_b64"), str):
            raise CHECKPOINTMOD.CheckpointError("invalid_request", "provide content_b64 for portable weights zip",
                                                reason="invalid_upload")
        try:
            data = base64.b64decode(body["content_b64"].encode("ascii"), validate=True)
        except Exception:
            raise CHECKPOINTMOD.CheckpointError("invalid_request", "content_b64 is not valid base64", reason="invalid_content")
    elif ctype.startswith("multipart/form-data"):
        raw_body = await _read_request_bounded(request, max_raw)
        _name, data, _ct = _parse_multipart_upload(raw_body, str(request.headers.get("content-type") or ""))
    else:
        data = await _read_request_bounded(request, max_raw)
    out = CHECKPOINTMOD.import_portable_weights(
        ws=ws, store=_checkpoint_store(ws), raw=data,
        revision_bump=_checkpoint_revision_bump, fit_manager=_fit_manager(ws),
    )
    out["active"] = _runtime_model_public(ws.runtime)
    out["model_status"] = _model_status_payload(ws)
    out["checkpoints"] = _checkpoint_state_payload(ws)
    return _fit_bind(ws, out)


@app.get("/api/checkpoints/{checkpoint_id}/export")
def checkpoints_export(checkpoint_id: str, manifest: int = 0):
    ws = current_workspace()
    store = _checkpoint_store(ws)
    cid = store.validate_id(checkpoint_id)
    if manifest:
        return _fit_bind(ws, store.export_manifest(cid))
    data = store.export_zip(cid)
    return Response(
        content=data,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{cid}-weights.zip"',
            "Cache-Control": "no-store",
        },
    )


@app.post("/api/checkpoints/{checkpoint_id}/reopen")
def checkpoints_reopen(checkpoint_id: str, body: dict = Body(default={})):
    if not isinstance(body, dict):
        raise CHECKPOINTMOD.CheckpointError("invalid_request", "request body must be a JSON object", reason="invalid_request")
    ws = current_workspace()
    out = CHECKPOINTMOD.reopen_checkpoint_in_active(
        ws=ws, store=_checkpoint_store(ws), checkpoint_id=checkpoint_id,
        revision_bump=_checkpoint_revision_bump, fit_manager=_fit_manager(ws),
    )
    out["active"] = _runtime_model_public(ws.runtime)
    out["model_status"] = _model_status_payload(ws)
    out["checkpoints"] = _checkpoint_state_payload(ws)
    return _fit_bind(ws, out)


@app.post("/api/checkpoints/{checkpoint_id}/delete")
def checkpoints_delete(checkpoint_id: str):
    ws = current_workspace()
    out = _checkpoint_store(ws).delete(checkpoint_id)
    out["checkpoints"] = _checkpoint_state_payload(ws)
    return _fit_bind(ws, out)


@app.delete("/api/checkpoints/{checkpoint_id}")
def checkpoints_delete_del(checkpoint_id: str):
    return checkpoints_delete(checkpoint_id)


@app.get("/api/checkpoints/{checkpoint_id}")
def checkpoints_detail(checkpoint_id: str):
    ws = current_workspace()
    out = _checkpoint_store(ws).get_public(checkpoint_id)
    return _fit_bind(ws, out)


# --------------------------------------- ticket 48 evaluation & checkpoint comparison
def _eval_store(ws: WorkspaceState) -> EVALMOD.EvalStore:
    return EVALMOD.EvalStore(ws.workspace_dir)


def _eval_bind(ws: WorkspaceState, out: dict[str, Any]) -> dict[str, Any]:
    rt = ws.runtime
    out["workspace_id"] = ws.id
    out["model_revision"] = int(rt.model_revision)
    out["state_revision"] = int(rt.S.revision) if rt.S is not None else 0
    out["active_model_id"] = rt.model_id
    out["active_model"] = _runtime_model_public(rt)
    if rt.model is not None and rt.model_state == "loaded":
        out.setdefault("model_version", int(getattr(rt.model, "version", 0) or 0))
    return out


def _eval_live_snapshot(ws: WorkspaceState) -> dict[str, Any]:
    rt = ws.runtime
    return {
        "model_revision": int(rt.model_revision),
        "model_version": int(getattr(rt.model, "version", 0) or 0) if rt.model is not None else None,
        "state_revision": int(rt.S.revision) if rt.S is not None else 0,
        "active_model_id": rt.model_id,
        "model_state": rt.model_state,
    }


@app.get("/api/eval/state")
def eval_state():
    ws = current_workspace()
    payload = EVALMOD.eval_state_payload(
        workspace_dir=ws.workspace_dir, store=_checkpoint_store(ws),
        corpus_store=_corpus_store(ws), eval_store=_eval_store(ws),
    )
    return _eval_bind(ws, payload)


@app.post("/api/eval/run")
def eval_run(body: dict = Body(default={})):
    ws = current_workspace()
    rt = ws.runtime
    before = _eval_live_snapshot(ws)
    rng_before = torch.get_rng_state().clone()
    out = EVALMOD.run_evaluation(
        body, workspace_dir=ws.workspace_dir, store=_checkpoint_store(ws),
        corpus_store=_corpus_store(ws), vocab_store=_vocab_store(ws),
        batch_store=_batch_store(ws), eval_store=_eval_store(ws),
        workspace_id=ws.id, active_model_revision=int(rt.model_revision),
    )
    after = _eval_live_snapshot(ws)
    rng_after = torch.get_rng_state()
    out["live_state_safety"] = {
        "rng_unchanged": bool(torch.equal(rng_before, rng_after)),
        "active_model_revision_unchanged": before["model_revision"] == after["model_revision"],
        "active_model_version_unchanged": before["model_version"] == after["model_version"],
        "active_state_revision_unchanged": before["state_revision"] == after["state_revision"],
        "live_weights_unchanged": before["model_version"] == after["model_version"],
        "before": before, "after": after,
        "note": "evaluation reads saved checkpoints and corpus rows only; active model/session/optimizer/plan state is not modified",
    }
    return _eval_bind(ws, out)


@app.post("/api/eval/compare")
def eval_compare(body: dict = Body(default={})):
    ws = current_workspace()
    rt = ws.runtime
    before = _eval_live_snapshot(ws)
    rng_before = torch.get_rng_state().clone()
    out = EVALMOD.compare_checkpoints(
        body, workspace_dir=ws.workspace_dir, store=_checkpoint_store(ws),
        corpus_store=_corpus_store(ws), vocab_store=_vocab_store(ws),
        batch_store=_batch_store(ws), eval_store=_eval_store(ws),
        workspace_id=ws.id, active_model_revision=int(rt.model_revision),
    )
    after = _eval_live_snapshot(ws)
    rng_after = torch.get_rng_state()
    out["live_state_safety"] = {
        "rng_unchanged": bool(torch.equal(rng_before, rng_after)),
        "active_model_revision_unchanged": before["model_revision"] == after["model_revision"],
        "active_model_version_unchanged": before["model_version"] == after["model_version"],
        "active_state_revision_unchanged": before["state_revision"] == after["state_revision"],
        "live_weights_unchanged": before["model_version"] == after["model_version"],
        "before": before, "after": after,
    }
    return _eval_bind(ws, out)


@app.post("/api/eval/drilldown")
def eval_drilldown(body: dict = Body(default={})):
    ws = current_workspace()
    rt = ws.runtime
    before = _eval_live_snapshot(ws)
    rng_before = torch.get_rng_state().clone()
    out = EVALMOD.drilldown_request(
        body, workspace_dir=ws.workspace_dir, store=_checkpoint_store(ws),
        corpus_store=_corpus_store(ws), vocab_store=_vocab_store(ws),
        batch_store=_batch_store(ws), workspace_id=ws.id,
        active_model_revision=int(rt.model_revision),
    )
    after = _eval_live_snapshot(ws)
    rng_after = torch.get_rng_state()
    out["live_state_safety"] = {
        "rng_unchanged": bool(torch.equal(rng_before, rng_after)),
        "active_model_revision_unchanged": before["model_revision"] == after["model_revision"],
        "active_model_version_unchanged": before["model_version"] == after["model_version"],
        "active_state_revision_unchanged": before["state_revision"] == after["state_revision"],
        "live_weights_unchanged": before["model_version"] == after["model_version"],
        "before": before, "after": after,
    }
    return _eval_bind(ws, out)


@app.get("/api/eval/definitions")
def eval_definitions(download: int = 0):
    payload = EVALMOD.metric_definitions()
    if download:
        headers = {
            "Content-Disposition": 'attachment; filename="glassbox-v2-eval-metric-definitions.json"',
            "Cache-Control": "no-store",
        }
        return JSONResponse(payload, headers=headers)
    return payload


@app.get("/api/eval/runs")
def eval_runs():
    ws = current_workspace()
    out = _eval_store(ws).list_runs()
    return _eval_bind(ws, out)


@app.get("/api/eval/runs/{run_id}")
def eval_run_detail(run_id: str):
    ws = current_workspace()
    out = _eval_store(ws).get_run(run_id)
    return _eval_bind(ws, out)


@app.post("/api/eval/runs/{run_id}/delete")
def eval_run_delete(run_id: str):
    ws = current_workspace()
    out = _eval_store(ws).delete_run(run_id)
    out["runs"] = _eval_store(ws).list_runs()
    return _eval_bind(ws, out)


@app.delete("/api/eval/runs/{run_id}")
def eval_run_delete_del(run_id: str):
    return eval_run_delete(run_id)


# --------------------------------------- ticket 49 selective fine-tuning & LoRA
def _adapt_bind(ws: WorkspaceState, out: dict[str, Any]) -> dict[str, Any]:
    rt = ws.runtime
    out["workspace_id"] = ws.id
    out["model_revision"] = int(rt.model_revision)
    out["state_revision"] = int(rt.S.revision) if rt.S is not None else 0
    out["active_model_id"] = rt.model_id
    out["active_model"] = _runtime_model_public(rt)
    if rt.model is not None and rt.model_state == "loaded":
        out.setdefault("model_version", int(getattr(rt.model, "version", 0) or 0))
    return out


def _adapt_dict(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise ADAPTMOD.AdaptError("invalid_request", "request body must be a JSON object",
                                  status=400, reason="invalid_request")
    return body


@app.get("/api/adapt/state")
def adapt_state():
    ws = current_workspace()
    with ws.model_lock:
        out = ADAPTMOD.state_payload(ws)
    return _adapt_bind(ws, out)


@app.get("/api/adapt/definitions")
def adapt_definitions(download: int = 0):
    payload = ADAPTMOD.definitions_payload()
    if download:
        return JSONResponse(payload, headers={
            "Content-Disposition": 'attachment; filename="glassbox-v2-adaptation-definitions.json"',
            "Cache-Control": "no-store",
        })
    return payload


@app.post("/api/adapt/selective/preview")
def adapt_selective_preview(body: dict = Body(default={})):
    body = _adapt_dict(body)
    ws = current_workspace()
    rt = ws.runtime
    model = getattr(rt, "model", None)
    if getattr(rt, "model_state", "unloaded") != "loaded" or model is None or getattr(rt, "tok", None) is None:
        raise ADAPTMOD.AdaptError("model_unloaded", "load a compatible model first", status=409, reason="model_unloaded")
    with ws.model_lock:
        ADAPTMOD._require_compatible(model, rt.tok)
        spec = ADAPTMOD.resolve_trainable_spec(model, body, include_legacy_scope=True)
        counts = spec.get("counts") or {}
        return _adapt_bind(ws, {
            "ok": True, "schema": ADAPTMOD.ADAPT_SCHEMA, "version": ADAPTMOD.ADAPT_VERSION,
            "spec": spec, "counts": counts,
            "memory": ADAPTMOD.memory_for(ADAPTMOD._manager(ws), model, mode="selective", spec=spec)
            if ADAPTMOD._manager(ws).base_key else {"label": "bind base by opening adapt state first"},
            "labels": copy.deepcopy(ADAPTMOD.LABELS),
        })


@app.post("/api/adapt/mask/preview")
def adapt_mask_preview(body: dict = Body(default={})):
    body = _adapt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = ADAPTMOD.mask_preview(ws, body, _corpus_store(ws), _vocab_store(ws), _batch_store(ws))
    return _adapt_bind(ws, out)


@app.post("/api/adapt/adapter/create")
@app.post("/api/adapt/lora/create")
def adapt_adapter_create(body: dict = Body(default={})):
    body = _adapt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = ADAPTMOD.create_adapter(ws, body)
    return _adapt_bind(ws, out)


@app.post("/api/adapt/train")
@app.post("/api/adapt/selective/train")
@app.post("/api/adapt/lora/train")
def adapt_train(body: dict = Body(default={})):
    body = _adapt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = ADAPTMOD.train_request(ws, body, _corpus_store(ws), _vocab_store(ws), _batch_store(ws))
    return _adapt_bind(ws, out)


@app.post("/api/adapt/adapter/enable")
def adapt_adapter_enable(body: dict = Body(default={})):
    body = _adapt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = ADAPTMOD.enable_adapter(ws, body, enabled=True)
    return _adapt_bind(ws, out)


@app.post("/api/adapt/adapter/disable")
def adapt_adapter_disable(body: dict = Body(default={})):
    body = _adapt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = ADAPTMOD.enable_adapter(ws, body, enabled=False)
    return _adapt_bind(ws, out)


@app.post("/api/adapt/adapter/delete")
@app.delete("/api/adapt/adapters/{adapter_id}")
def adapt_adapter_delete(adapter_id: str | None = None, body: dict = Body(default={})):
    body = _adapt_dict(body) if isinstance(body, dict) else {}
    if adapter_id is not None:
        body = {**body, "adapter_id": adapter_id}
    ws = current_workspace()
    with ws.model_lock:
        out = ADAPTMOD.delete_adapter(ws, body)
    return _adapt_bind(ws, out)


@app.post("/api/adapt/restore-base")
def adapt_restore_base(body: dict = Body(default={})):
    body = _adapt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = ADAPTMOD.restore_base(ws, body)
    return _adapt_bind(ws, out)


@app.post("/api/adapt/delta")
def adapt_delta(body: dict = Body(default={})):
    body = _adapt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = ADAPTMOD.adapter_delta(ws, body)
    return _adapt_bind(ws, out)


@app.post("/api/adapt/merge")
def adapt_merge(body: dict = Body(default={})):
    body = _adapt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = ADAPTMOD.merge_copy(ws, body)
    return _adapt_bind(ws, out)


@app.post("/api/adapt/evaluate")
def adapt_evaluate(body: dict = Body(default={})):
    body = _adapt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = ADAPTMOD.evaluate_drift(ws, body, _corpus_store(ws), _vocab_store(ws), _batch_store(ws))
    return _adapt_bind(ws, out)


@app.get("/api/adapt/adapters/{adapter_id}/export")
def adapt_adapter_export(adapter_id: str, manifest: int = 0):
    ws = current_workspace()
    aid = ADAPTMOD.validate_adapter_id(adapter_id)
    out = ADAPTMOD.export_adapter(ws, aid)
    if manifest:
        return {**out["manifest"], "adapter_id": aid,
                "reload_endpoint": "/api/adapt/adapters/import",
                "labels": {**(out["manifest"].get("labels") or {}),
                           "archive": "download the zip or submit archive_b64 to /api/adapt/adapters/import"}}
    data = out["archive"]
    return Response(
        content=data, media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{aid}.zip"',
            "X-Lab-Export-Sha256": hashlib.sha256(data).hexdigest(),
            "Cache-Control": "no-store",
        },
    )


@app.post("/api/adapt/adapters/import")
async def adapt_adapter_import(request: Request):
    raw = await request.body()
    ct = str(request.headers.get("content-type") or "").lower()
    name_override = None
    archive = raw
    if "application/json" in ct:
        try:
            obj = json.loads(raw.decode("utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite")))
        except Exception:
            raise ADAPTMOD.AdaptError("invalid_request", "import JSON body is not valid", status=400,
                                      reason="invalid_request")
        if not isinstance(obj, dict):
            raise ADAPTMOD.AdaptError("invalid_request", "import body must be a JSON object", status=400,
                                      reason="invalid_request")
        name_override = obj.get("name")
        b64 = obj.get("archive_b64", obj.get("archive"))
        if not isinstance(b64, str) or not b64.strip():
            raise ADAPTMOD.AdaptError("invalid_request", "archive_b64 is required", status=400,
                                      reason="missing_field", field="archive_b64")
        try:
            archive = base64.b64decode(b64, validate=True)
        except Exception:
            raise ADAPTMOD.AdaptError("invalid_request", "archive_b64 is not valid base64", status=400,
                                      reason="invalid_archive_encoding")
    ws = current_workspace()
    with ws.model_lock:
        out = ADAPTMOD.import_adapter(ws, archive, name_override=name_override)
    return _adapt_bind(ws, out)


@app.post("/api/adapt/adapters/reload")
def adapt_adapters_reload(body: dict = Body(default={})):
    body = _adapt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = ADAPTMOD.reload_adapter(ws, body)
    return _adapt_bind(ws, out)


@app.post("/api/adapt/adapters/{adapter_id}/reload")
def adapt_adapter_reload(adapter_id: str, body: dict = Body(default={})):
    body = _adapt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = ADAPTMOD.reload_adapter(ws, body, adapter_id=adapter_id)
    return _adapt_bind(ws, out)


@app.get("/api/adapt/copies/{copy_id}/export")
def adapt_copy_export(copy_id: str):
    ws = current_workspace()
    cid = ADAPTMOD.validate_copy_id(copy_id)
    data = ADAPTMOD.export_copy_zip(ws, cid)
    return Response(
        content=data, media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{cid}.zip"',
            "X-Lab-Export-Sha256": hashlib.sha256(data).hexdigest(),
            "Cache-Control": "no-store",
        },
    )


# ------------------------------------- ticket 50 preference learning & rewards
def _pref_bind(ws: WorkspaceState, out: dict[str, Any]) -> dict[str, Any]:
    rt = ws.runtime
    out["workspace_id"] = ws.id
    out["model_revision"] = int(rt.model_revision)
    out["state_revision"] = int(rt.S.revision) if rt.S is not None else 0
    out["active_model_id"] = rt.model_id
    out["active_model"] = _runtime_model_public(rt)
    if rt.model is not None and rt.model_state == "loaded":
        out.setdefault("model_version", int(getattr(rt.model, "version", 0) or 0))
    return out


def _pref_dict(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise PREFMOD.PreferenceError("invalid_request", "request body must be a JSON object",
                                      status=400, reason="invalid_request")
    return body


@app.get("/api/preference/state")
def preference_state():
    ws = current_workspace()
    with ws.model_lock:
        out = PREFMOD.state_payload(ws)
    return _pref_bind(ws, out)


@app.get("/api/preference/definitions")
def preference_definitions(download: int = 0):
    payload = PREFMOD.definitions_payload()
    if download:
        return JSONResponse(payload, headers={
            "Content-Disposition": 'attachment; filename="glassbox-v2-preference-definitions.json"',
            "Cache-Control": "no-store",
        })
    return payload


@app.post("/api/preference/preview")
def preference_preview(body: dict = Body(default={})):
    body = _pref_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = PREFMOD.preview(ws, body, _corpus_store(ws))
    return _pref_bind(ws, out)


@app.post("/api/preference/reference")
@app.post("/api/preference/reference/freeze")
def preference_reference(body: dict = Body(default={})):
    body = _pref_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = PREFMOD.freeze_reference(ws, body)
    return _pref_bind(ws, out)


@app.post("/api/preference/train")
def preference_train(body: dict = Body(default={})):
    body = _pref_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = PREFMOD.train_dpo(ws, body, _corpus_store(ws))
    return _pref_bind(ws, out)


@app.post("/api/preference/evaluate")
def preference_evaluate(body: dict = Body(default={})):
    body = _pref_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = PREFMOD.evaluate_preference(ws, body, _corpus_store(ws))
    return _pref_bind(ws, out)


@app.post("/api/preference/reward/reset")
def preference_reward_reset(body: dict = Body(default={})):
    body = _pref_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = PREFMOD.reset_reward_head(ws, body)
    return _pref_bind(ws, out)


@app.post("/api/preference/reward/train")
def preference_reward_train(body: dict = Body(default={})):
    body = _pref_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = PREFMOD.train_reward_head(ws, body, _corpus_store(ws))
    return _pref_bind(ws, out)


@app.post("/api/preference/reward/evaluate")
def preference_reward_evaluate(body: dict = Body(default={})):
    body = _pref_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = PREFMOD.evaluate_reward_head(ws, body, _corpus_store(ws))
    return _pref_bind(ws, out)


@app.post("/api/preference/onpolicy")
def preference_onpolicy(body: dict = Body(default={})):
    body = _pref_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = PREFMOD.on_policy_demo(ws, body, _corpus_store(ws))
    return _pref_bind(ws, out)


# ------------------------------------- ticket 51 distillation teacher -> student
def _dist_bind(ws: WorkspaceState, out: dict[str, Any]) -> dict[str, Any]:
    rt = ws.runtime
    out["workspace_id"] = ws.id
    out["model_revision"] = int(rt.model_revision)
    out["state_revision"] = int(rt.S.revision) if rt.S is not None else 0
    out["active_model_id"] = rt.model_id
    out["active_model"] = _runtime_model_public(rt)
    if rt.model is not None and rt.model_state == "loaded":
        out.setdefault("model_version", int(getattr(rt.model, "version", 0) or 0))
    return out


def _dist_dict(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise DISTMOD.DistillError("invalid_request", "request body must be a JSON object",
                                   status=400, reason="invalid_request")
    return body


@app.get("/api/distill/state")
def distill_state():
    ws = current_workspace()
    with ws.model_lock:
        out = DISTMOD.state_payload(ws)
    return _dist_bind(ws, out)


@app.get("/api/distill/definitions")
def distill_definitions(download: int = 0):
    payload = DISTMOD.definitions_payload()
    if download:
        return JSONResponse(payload, headers={
            "Content-Disposition": 'attachment; filename="glassbox-v2-distill-definitions.json"',
            "Cache-Control": "no-store",
        })
    return payload


@app.post("/api/distill/teacher")
@app.post("/api/distill/teacher/freeze")
def distill_teacher_freeze(body: dict = Body(default={})):
    body = _dist_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = DISTMOD.freeze_teacher(ws, body)
    return _dist_bind(ws, out)


@app.post("/api/distill/preview")
def distill_preview(body: dict = Body(default={})):
    body = _dist_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = DISTMOD.preview(ws, body, _corpus_store(ws))
    return _dist_bind(ws, out)


@app.post("/api/distill/step")
def distill_step(body: dict = Body(default={})):
    body = _dist_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = DISTMOD.train(ws, body, _corpus_store(ws), single_step=True)
    return _dist_bind(ws, out)


@app.post("/api/distill/train")
def distill_train(body: dict = Body(default={})):
    body = _dist_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = DISTMOD.train(ws, body, _corpus_store(ws), single_step=False)
    return _dist_bind(ws, out)


@app.post("/api/distill/control")
def distill_control(body: dict = Body(default={})):
    body = _dist_dict(body)
    ws = current_workspace()
    out = DISTMOD.control(ws, body)
    return _dist_bind(ws, out)


@app.post("/api/distill/evaluate")
def distill_evaluate(body: dict = Body(default={})):
    body = _dist_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = DISTMOD.evaluate_heldout(ws, body, _corpus_store(ws))
    return _dist_bind(ws, out)


@app.post("/api/distill/export")
def distill_export(body: dict = Body(default={})):
    body = _dist_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = DISTMOD.export_student(ws, body)
    return _dist_bind(ws, out)


@app.get("/api/distill/exports/{export_id}/download")
@app.get("/api/distill/export/{export_id}/download")
def distill_export_download(export_id: str):
    ws = current_workspace()
    cid = DISTMOD._EXPORT_ID_RE
    if not isinstance(export_id, str) or not cid.match(export_id):
        raise DISTMOD.DistillError("invalid_request", "export id is invalid", status=400, reason="invalid_export_id")
    data = DISTMOD.DistillStore(ws.workspace_dir).export_zip(export_id)
    return Response(
        content=data, media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{export_id}-student.zip"',
            "X-Lab-Export-Sha256": hashlib.sha256(data).hexdigest(),
            "Cache-Control": "no-store",
        },
    )


@app.post("/api/model/swap/cancel")
def model_swap_cancel(body: dict = Body(default={})):
    body = body or {}
    if not isinstance(body, dict):
        raise REGMOD.RegistryError("invalid_request", "cancel request must be a JSON object", status=400, reason="invalid_request")
    swap_id = body.get("swap_id")
    ws = current_workspace()
    with ws.model_lock:
        swap = ws.model_swap
        if swap is None:
            return {"ok": True, "cancelling": False, "cancelled": False, "model_revision": int(ws.runtime.model_revision),
                    "active": _runtime_model_public(ws.runtime)}
        if swap_id is not None and str(swap_id) != str(swap.get("swap_id")):
            return {"ok": True, "cancelling": False, "cancelled": False, "swap_id": swap.get("swap_id"),
                    "model_revision": int(ws.runtime.model_revision),
                    "note": "another swap is in progress; this request did not match its swap_id"}
        swap["cancelled"] = True
        swap["cancel_event"].set()
        return {
            "ok": True, "cancelling": True, "cancelled": False,
            "swap_id": swap.get("swap_id"), "target_model_id": swap.get("target_model_id"),
            "model_revision": int(ws.runtime.model_revision),
            "active": _runtime_model_public(ws.runtime),
            "labels": {"isolation": "cancellation requests stop the pending local load; the active runtime remains untouched until the new revision is complete"},
        }


@app.post("/api/model/unload")
def model_unload(body: dict = Body(default={})):
    body = body or {}
    if not isinstance(body, dict):
        raise REGMOD.RegistryError("invalid_request", "unload request must be a JSON object", status=400, reason="invalid_request")
    expected = _parse_expected_model_revision(body)
    ws = current_workspace()
    with ws.model_lock:
        cur = ws.runtime
        if expected is not None and expected != int(cur.model_revision):
            raise REGMOD.RegistryError(
                "stale", f"expected model revision {expected} does not match active revision {int(cur.model_revision)}",
                status=409, reason="model_revision_changed", current_model_revision=int(cur.model_revision),
                expected_model_revision=expected,
            )
        if ws.model_swap is not None:
            raise REGMOD.RegistryError(
                "busy", "a model swap is in progress; cancel it before unloading",
                status=409, reason="swap_in_progress", swap=_swap_public(ws.model_swap),
            )
        if cur.model_state == "unloaded" or cur.model is None:
            return {**_model_status_payload(ws), "unloaded": True, "already_unloaded": True}
        new_rev = int(cur.model_revision) + 1
        new_rt = _make_unloaded_runtime(
            ws.id, workspace_dir=ws.workspace_dir, model_revision=new_rev,
            model_id=cur.model_id,
        )
        old = cur
        old.superseded = True
        _backward_release_ws(ws, "model_unloaded")
        ws.runtime = new_rt
        _replace_default_runtime(old, new_rt)
        persisted = _write_model_selection(
            ws.workspace_dir, model_id=cur.model_id, unloaded=True, model_revision=new_rev,
        )
        now = time.time()
        ws.model_revision_log.append({
            "at": now, "action": "unload", "model_revision": int(new_rev),
            "previous_model_revision": int(old.model_revision),
            "model_id": cur.model_id, "unloaded": True,
        })
        ws.touch(now)
        payload = _model_status_payload(ws)
        previous_rev = int(old.model_revision)
    try:
        old.shutdown()
    except Exception:
        pass
    TRIMMER.released()
    return {
        **payload,
        "ok": True,
        "unloaded": True,
        "previous_model_revision": previous_rev,
        "selection_persisted": bool(persisted),
        "labels": {
            "dormant": "live model/tokenizer/session/cache/controls/jobs were released; saved notebook records and files remain in this workspace's durable owner store",
            "recovery": "load a compatible local model to resume; durable data stays bound to the same owner/workspace",
        },
    }


@app.get("/api/workspace")
def workspace_get():
    return _workspace_payload(current_workspace())


@app.post("/api/workspace/leave")
def workspace_leave(request: Request):
    """A page said goodbye on pagehide. Never opens a workspace; a later request cancels the goodbye."""
    raw = request.headers.get(WORKSPACE_HEADER)
    token = raw.strip() if raw else ""
    if not WSMOD.WORKSPACE_ID_RE.match(token):
        return {"ok": True, "leaving": False}
    ws = _WORKSPACES.get(token)
    if ws is None or ws.closed:
        return {"ok": True, "leaving": False}
    owner_token = request.cookies.get(OWNER_COOKIE)
    owner_valid = bool(owner_token and WSMOD.OWNER_CAPABILITY_RE.match(owner_token) and _owner_exists(owner_token))
    if not owner_valid or ws.owner_hash != WSMOD.owner_storage_id(owner_token):
        raise WSMOD.WorkspaceError(
            "forbidden", "workspace does not belong to this owner capability",
            status=403, reason="owner_mismatch",
        )
    leaving = ws.say_goodbye()
    return {"ok": True, "leaving": leaving}


@app.post("/api/workspace/open")
def workspace_open(request: Request, body: dict = Body(default={})):
    if _legacy_globals_patched():
        ws = _patched_workspace()
        ws.touch()
        resp = JSONResponse(content=_workspace_payload(ws))
        resp.set_cookie(WORKSPACE_COOKIE, ws.id, httponly=True, samesite="strict", path="/", max_age=604800)
        return resp
    owner_cookie = request.cookies.get(OWNER_COOKIE)
    if owner_cookie and WSMOD.OWNER_CAPABILITY_RE.match(owner_cookie) and _owner_exists(owner_cookie):
        owner_token = owner_cookie
        owner_dir = _owner_dir(owner_token)
        owner_hash = WSMOD.owner_storage_id(owner_token)
        force_new = str(request.headers.get("x-lab-new-workspace", "")).strip().lower() in ("1", "true", "yes")
        reuse_token: str | None = None
        if not force_new:
            cookie_tok = request.cookies.get(WORKSPACE_COOKIE)
            if cookie_tok and _workspace_dir_token_ok(owner_dir, cookie_tok):
                reuse_token = cookie_tok
            else:
                reuse_token = _latest_owner_workspace_token(owner_dir)
        existing = _WORKSPACES.get(reuse_token) if reuse_token else None
        if existing is not None and not existing.closed and existing.owner_hash == owner_hash:
            ws = existing
        else:
            ws = _create_workspace(owner_hash, owner_dir, workspace_id=reuse_token)
    else:
        ws, owner_token = _create_first_workspace()
    ws.touch()
    resp = JSONResponse(content=_workspace_payload(ws))
    resp.set_cookie(OWNER_COOKIE, owner_token, httponly=True, samesite="strict", path="/", max_age=OWNER_COOKIE_MAX_AGE)
    resp.set_cookie(WORKSPACE_COOKIE, ws.id, httponly=True, samesite="strict", path="/", max_age=604800)
    return resp


@app.post("/api/workspace/delete")
def workspace_delete():
    ws = current_workspace()
    with _WORKSPACES_LOCK, ws.use_lock:
        already = ws.closed
        ws.closed = True
        # A late second request to close must not take away what the same page has opened since.
        if _WORKSPACES.get(ws.id) is ws:
            _WORKSPACES.pop(ws.id)
        if not already:
            TRIMMER.released(functools.partial(_cleanup_workspace, ws))
    resp = JSONResponse(content={
        "ok": True, "deleted": True, "workspace_id": ws.id, "legacy": False,
        "persistent_saved_data_deleted": False,
        "note": "Live workspace runtime was closed; saved notebook records/files remain in your owner store until explicitly deleted.",
    })
    try:
        resp.delete_cookie(WORKSPACE_COOKIE, path="/")
    except Exception:
        pass
    return resp


async def _read_request_bounded(request: Request, limit: int) -> bytes:
    buf = bytearray()
    try:
        async for chunk in request.stream():
            if chunk:
                buf.extend(chunk)
                if len(buf) > limit:
                    raise WSMOD.WorkspaceError(
                        "oversized", f"upload is {len(buf)} bytes; limit is {limit}", status=413,
                        reason="file_too_large", max_bytes=int(limit),
                    )
    except WSMOD.WorkspaceError:
        raise
    except Exception as exc:
        raise WSMOD.WorkspaceError(
            "interrupted", f"upload interrupted before completion: {type(exc).__name__}",
            status=400, reason="interrupted_upload",
        )
    return bytes(buf)


def _parse_optional_ttl(value: Any) -> tuple[Any, bool]:
    if value is None:
        return None, False
    if isinstance(value, str):
        if value.strip() == "":
            return None, False
        try:
            value = float(value)
        except Exception:
            raise WSMOD.WorkspaceError("invalid_request", "ttl_seconds must be a number",
                                       reason="invalid_retention")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WSMOD.WorkspaceError("invalid_request", "ttl_seconds must be a number",
                                   reason="invalid_retention")
    return float(value), True


def _parse_multipart_upload(raw: bytes, content_type: str) -> tuple[Any, bytes, Any]:
    m = re.search(r'boundary="?([^";]+)"?', content_type)
    if not m:
        raise WSMOD.WorkspaceError("invalid_request", "multipart upload is missing a boundary", reason="invalid_upload")
    boundary = m.group(1).strip().encode("latin-1")
    delim = b"--" + boundary
    for part in raw.split(delim):
        if not part or part.startswith(b"--"):
            continue
        if part.startswith(b"\r\n"):
            part = part[2:]
        if part.endswith(b"\r\n"):
            part = part[:-2]
        if b"\r\n\r\n" not in part:
            continue
        head, body = part.split(b"\r\n\r\n", 1)
        head_s = head.decode("utf-8", "replace")
        if "content-disposition" not in head_s.lower() or "filename" not in head_s.lower():
            continue
        fm = re.search(r'filename\*?=(?:UTF-8\'\')?"([^"]*)"', head_s, re.I)
        if fm is None:
            fm = re.search(r"filename\*?=(?:UTF-8''|\")([^\";\r\n]+)", head_s, re.I)
        name = unquote(fm.group(1)) if fm else None
        ct = re.search(r"Content-Type:\s*([^\r\n;]+)", head_s, re.I)
        return name, body, (ct.group(1).strip() if ct else None)
    raise WSMOD.WorkspaceError("invalid_request", "multipart upload has no file part", reason="invalid_upload")


@app.get("/api/workspace/files")
@app.get("/api/files")
def files_list():
    return current_runtime().files.list_files()


@app.post("/api/workspace/files/upload")
@app.post("/api/workspace/files")
@app.post("/api/files")
async def files_upload(request: Request):
    store = current_runtime().files
    ctype = str(request.headers.get("content-type") or "").lower()
    if ctype.startswith("application/json"):
        limit = min(MAX_REQUEST_BYTES, store.max_file_bytes * 2 + 65536)
        raw_body = await _read_request_bounded(request, limit)
        try:
            body = json.loads(raw_body.decode("utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite")))
        except WSMOD.WorkspaceError:
            raise
        except Exception:
            raise WSMOD.WorkspaceError("invalid_request", "upload body must be valid JSON", reason="invalid_json")
        if not isinstance(body, dict):
            raise WSMOD.WorkspaceError("invalid_request", "upload body must be an object", reason="invalid_request")
        name = body.get("name")
        if "content_b64" in body:
            val = body.get("content_b64")
            if not isinstance(val, str):
                raise WSMOD.WorkspaceError("invalid_request", "content_b64 must be a base64 string", reason="invalid_content")
            try:
                data = base64.b64decode(val.encode("ascii"), validate=True)
            except Exception:
                raise WSMOD.WorkspaceError("invalid_request", "content_b64 is not valid base64", reason="invalid_content")
        elif "content_text" in body:
            val = body.get("content_text")
            if not isinstance(val, str):
                raise WSMOD.WorkspaceError("invalid_request", "content_text must be a string", reason="invalid_content")
            data = val.encode("utf-8")
        elif "content" in body:
            val = body.get("content")
            if not isinstance(val, str):
                raise WSMOD.WorkspaceError("invalid_request", "content must be a string; use content_b64 for binary", reason="invalid_content")
            data = val.encode("utf-8")
        else:
            raise WSMOD.WorkspaceError("invalid_request", "provide content, content_text or content_b64", reason="invalid_content")
        ttl_key = "ttl_seconds" if "ttl_seconds" in body else ("retention_seconds" if "retention_seconds" in body else None)
        if ttl_key is not None:
            ttl_val, _ = _parse_optional_ttl(body.get(ttl_key))
            ttl_provided = True
        else:
            ttl_val, ttl_provided = None, False
        expires_at_arg = body.get("expires_at")
        if "expires_at" in body and expires_at_arg is None:
            ttl_val, ttl_provided = None, True
        meta = store.upload(
            name, data,
            content_type=body.get("content_type"),
            ttl_seconds=ttl_val,
            ttl_provided=ttl_provided,
            expires_at=expires_at_arg,
        )
        return meta
    if ctype.startswith("multipart/form-data"):
        raw_body = await _read_request_bounded(request, min(MAX_REQUEST_BYTES, store.max_file_bytes + 65536))
        name, data, part_ctype = _parse_multipart_upload(raw_body, str(request.headers.get("content-type") or ""))
        meta = store.upload(name, data, content_type=part_ctype)
        return meta
    # Raw upload: ?name=... or X-File-Name header.  Never infer a path from headers.
    name = request.query_params.get("name")
    if name is None:
        raw_name = request.headers.get("x-file-name")
        name = unquote(raw_name) if raw_name else None
    if name is None:
        raise WSMOD.WorkspaceError("invalid_request", "provide a filename via ?name= or X-File-Name", reason="invalid_filename")
    cl = request.headers.get("content-length")
    if cl is not None:
        try:
            if int(cl) > store.max_file_bytes:
                raise WSMOD.WorkspaceError(
                    "oversized", f"file is {int(cl)} bytes; limit is {store.max_file_bytes}",
                    status=413, reason="file_too_large", bytes=int(cl), max_bytes=store.max_file_bytes,
                )
        except ValueError:
            pass
    data = await _read_request_bounded(request, store.max_file_bytes)
    ttl_provided = request.query_params.get("ttl_seconds") is not None
    ttl_val = request.query_params.get("ttl_seconds")
    if ttl_provided:
        ttl_val, ttl_provided = _parse_optional_ttl(ttl_val)
    meta = store.upload(
        name, data,
        content_type=request.headers.get("content-type"),
        ttl_seconds=ttl_val,
        ttl_provided=ttl_provided,
    )
    return meta


@app.post("/api/workspace/files/delete")
@app.post("/api/files/delete")
def files_delete_body(body: dict = Body(...)):
    return current_runtime().files.delete_file(body.get("file_id") if isinstance(body, dict) else None)


@app.post("/api/workspace/files/prune")
@app.post("/api/files/prune")
def files_prune():
    return current_runtime().files.prune()


@app.post("/api/workspace/files/{file_id}/retention")
@app.post("/api/files/{file_id}/retention")
def files_retention(file_id: str, body: dict = Body(default={})):
    return current_runtime().files.set_retention(file_id, body or {})


@app.get("/api/workspace/files/{file_id}/export")
@app.get("/api/files/{file_id}/export")
@app.post("/api/workspace/files/{file_id}/export")
@app.post("/api/files/{file_id}/export")
def files_export(file_id: str):
    return current_runtime().files.export_file(file_id)


@app.get("/api/workspace/files/{file_id}/download")
@app.get("/api/files/{file_id}/download")
def files_download(file_id: str):
    meta, raw = current_runtime().files.read_file(file_id)
    filename = meta["name"]
    headers = {
        "Content-Disposition": f'attachment; filename="{filename}"',
        "Content-Length": str(len(raw)),
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer",
    }
    return Response(content=raw, media_type="application/octet-stream", headers=headers)


@app.get("/api/workspace/files/{file_id}")
@app.get("/api/files/{file_id}")
def files_get(file_id: str):
    meta, _raw = current_runtime().files.read_file(file_id)
    return meta


@app.delete("/api/workspace/files/{file_id}")
@app.delete("/api/files/{file_id}")
def files_delete(file_id: str):
    return current_runtime().files.delete_file(file_id)


@app.api_route("/api/workspace/files/{bad_path:path}", methods=["GET", "POST", "DELETE"])
@app.api_route("/api/files/{bad_path:path}", methods=["GET", "POST", "DELETE"])
def files_bad_path(bad_path: str):
    raise WSMOD.WorkspaceError(
        "unsafe_path", "invalid or unsafe file path", status=400, reason="unsafe_path",
    )


# ------------------------------------------------------------------ basics
def _unloaded_state_payload(rt: Runtime) -> dict[str, Any]:
    ws = current_workspace()
    return {
        "revision": 0,
        "run_id": "run-unloaded",
        "model_revision": int(rt.model_revision),
        "model_id": rt.model_id,
        "model_state": "unloaded",
        "tokens": [],
        "text": "",
        "traced": False,
        "cache": {"slots": 0, "ghost": 0, "stale": 0, "disabled": 0, "edited": 0,
                  "bytes": 0, "hits": 0, "misses": 0, "policy": "truncate"},
        "interventions": [],
        "vectors": [],
        "sampler": copy.deepcopy(DEFAULT_SAMPLER),
        "knobs": {},
        "default_knobs": {},
        "modified_weights": [],
        "compose": {
            "mode": "chat",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Write one short sentence about the ocean."},
            ],
            "raw": "Once upon a time, in a small village by the sea,",
        },
        "prompt": {"holds": False, "length": 0, "text": "", "messages": None, "own": None, "marks": 0},
        "pos_offset": 0,
        "branches": [],
        "branch": None,
        "workspace_id": ws.id,
        "labels": {
            "state": "derived empty placeholder: no live model/session is loaded; durable records/files remain",
        },
    }


@app.get("/api/state")
def state():
    rt = current_runtime()
    if rt.model is None or rt.S is None:
        return _unloaded_state_payload(rt)
    out = rt.S.state()
    out["model_revision"] = int(rt.model_revision)
    out["model_id"] = rt.model_id
    out["model_state"] = "loaded"
    return out


@app.get("/api/info")
def info():
    ws = current_workspace()
    rt = ws.runtime
    if rt.model is None or rt.tok is None:
        return {
            "arch": None, "activations": list(ACTIVATIONS), "stages": STAGES,
            "default_sampler": DEFAULT_SAMPLER, "special": {}, "eos": 0,
            "threads": torch.get_num_threads(), "template": {},
            "model_revision": int(rt.model_revision),
            "model_state": "unloaded",
            "model": _runtime_model_public(rt),
            "labels": {
                "derived": "empty encoder/architecture metadata because no model is loaded",
            },
        }
    return {
        "arch": rt.model.architecture(), "activations": list(ACTIVATIONS), "stages": STAGES,
        "default_sampler": DEFAULT_SAMPLER, "special": rt.tok.special, "eos": rt.tok.eos_id,
        "tokenizer": {
            "merges": int(rt.tok.n_merges),
            "byte_only": bool(int(rt.tok.n_merges) == 0 and int(rt.tok.size) - len(rt.tok.special) == 256),
        },
        "threads": torch.get_num_threads(), "template": rt.tok.template,
        "model_revision": int(rt.model_revision),
        "model_state": "loaded",
        "model": _runtime_model_public(rt),
        "labels": {
            "source": "architecture and tokenizer metadata from the active validated local checkpoint",
            "authoritative": "model logits, hooks, cache, edits and gradients are computed in Python",
            "revision": "displayed model data is bound to model_revision",
        },
    }


@app.post("/api/trace")
def trace():
    rt = current_runtime()
    if isinstance(rt.model, STATEMOD.StateModel):
        raise STATEMOD.StateError(
            "unsupported_action",
            "legacy causal trace is unavailable for selective state-space / hybrid models; use /api/state/inspect and /api/state/step",
            status=409, details={"reason": "state_model_use_state_workbench", "mode": rt.model.arch_mode,
                                 "valid_endpoints": ["/api/state/inspect", "/api/state/step", "/api/state/replay",
                                                     "/api/state/gradients", "/api/state/parity"]},
        )
    if isinstance(rt.model, CROSSMOD.CrossModel):
        raise CROSSMOD.CrossError(
            "unsupported_action",
            "legacy causal trace is unavailable for encoder / encoder-decoder models; use /api/cross/inspect and /api/cross/step",
            status=409, details={"reason": "cross_model_use_cross_workbench", "mode": rt.model.arch_mode,
                                 "valid_endpoints": ["/api/cross/inspect", "/api/cross/step", "/api/cross/parity"]},
        )
    def go():
        tr = rt.S.ensure_trace()
        return {"ms": tr.ms if tr else 0}
    res = locked(go)
    state_obj = rt.S.state()
    state_obj["model_revision"] = int(rt.model_revision)
    state_obj["model_id"] = rt.model_id
    return {
        **res, "state": state_obj,
        "model_revision": int(rt.model_revision),
        "model_id": rt.model_id,
        "sequence": rt.S.sequence_fingerprint(),
        "labels": {"scope": "trace and metadata belong to this workspace's model_revision; a swap invalidates the old session/trace"},
    }


# ----------------------------------------------------------------- context
@app.post("/api/compose")
def compose(body: dict = Body(...)):
    def go():
        before = dict(S.compose)
        S.compose.update({k: v for k, v in body.items() if k in ("mode", "messages", "raw", "template")})
        try:
            S.apply_compose()
        except ValueError as exc:
            # Too long for this model, for example. Say so, and keep the text that is still in use.
            limit, n = getattr(model, "effective_position_limit", None), len(tok.encode(S.render_compose()))
            S.compose.clear()
            S.compose.update(before)
            if limit is not None and n > int(limit):
                raise HTTPException(400, f"This text is {n:,} tokens long, and this model can read {int(limit):,} at most.") from exc
            raise HTTPException(400, str(exc)) from exc
        return S.state()
    return v1_mutation(go)


@app.post("/api/compose/preview")
def compose_preview(body: dict = Body(...)):
    c = {**S.compose, **body}
    text = c["raw"] if c["mode"] == "raw" else tok.render_chat(c["messages"], c.get("template"))
    ids = tok.encode(text)
    try:
        with S.lock:
            insp = T.inspect_compose(
                tok, c, model_vocab_size=int(model.V),
                special_policy=body.get("special_policy", "installed"),
                merge_overrides=body.get("merge_overrides"),
                token_overrides=body.get("token_overrides"),
            )
            baseline = T.inspect_compose(tok, S.compose, model_vocab_size=int(model.V))
            matches = [int(t["id"]) for t in S.ctx] == [int(x) for x in baseline["ids"]]
            preview = T.build_preview(baseline=baseline, candidate=insp, session=S, session_matches_baseline=matches)
            session_meta = {
                "session_revision": int(S.revision), "run_id": S.run_id, "branch": S.branch,
                "sequence": S.sequence_fingerprint(), "cache_version": int(S.cache.version),
            }
        return {
            "text": text, "tokens": [tok.info(i) for i in ids], "ids": ids,
            "rendered_text": insp["rendered_text"], "tracks": insp["tracks"],
            "inspection": insp, "preview": preview, "profile": tok.profile(),
            "session": session_meta, "labels": insp["labels"],
        }
    except T.TextError:
        return {"text": text, "tokens": [tok.info(i) for i in ids]}


@app.post("/api/context")
def context_op(body: dict = Body(...)):
    def go():
        S.context_op(body)
        return S.state()
    try:
        return v1_mutation(go)
    except (ValueError, IndexError, KeyError) as e:
        msg = str(e)
        limit = getattr(model, "effective_position_limit", None)
        if limit is not None and "exceeds the configured absolute context limit" in msg:
            raise HTTPException(400, f"This model can read {int(limit):,} tokens at most, so nothing was added.") from e
        raise HTTPException(400, msg)


@app.post("/api/policy")
def set_policy(body: dict = Body(...)):
    def go():
        S.set_policy(body["policy"])
        return S.state()
    return v1_mutation(go)


@app.post("/api/branch/fork")
def fork(body: dict = Body(...)):
    def go():
        S.fork(int(body["at"]), body.get("name"))
        return S.state()
    return v1_mutation(go)


@app.post("/api/branch/checkout")
def checkout(body: dict = Body(...)):
    def go():
        S.checkout(int(body["id"]))
        return S.state()
    return v1_mutation(go)


@app.post("/api/branch/rename")
def rename(body: dict = Body(...)):
    def go():
        S.branches[int(body["id"])]["name"] = body["name"]
        return S.state()
    return v1_mutation(go)


@app.post("/api/branch/delete")
def delete_branch(body: dict = Body(...)):
    def go():
        bid = int(body["id"])
        if bid != S.branch and len(S.branches) > 1:
            S.branches.pop(bid, None)
        return S.state()
    return v1_mutation(go)


# --------------------------------------------------------------- tokenizer
@app.get("/api/text/profile")
def text_profile():
    return tok.profile()


@app.post("/api/tokenize")
def tokenize(body: dict = Body(...)):
    text = body.get("text", "")
    if not isinstance(text, str):
        raise HTTPException(400, "text must be a string")
    try:
        with S.lock:
            insp = T.inspect_compose(
                tok, {"mode": "raw", "raw": text}, model_vocab_size=int(model.V),
                special_policy=body.get("special_policy", "installed"),
                merge_overrides=body.get("merge_overrides"),
                token_overrides=body.get("token_overrides"),
            )
            session_meta = {
                "session_revision": int(S.revision), "run_id": S.run_id, "branch": S.branch,
                "sequence": S.sequence_fingerprint(), "cache_version": int(S.cache.version),
            }
        ids = insp["ids"]
        return {
            "tokens": [tok.info(i) for i in ids], "chars": len(text), "ids": ids,
            "rendered_text": insp["rendered_text"], "tracks": insp["tracks"],
            "inspection": insp, "profile": tok.profile(), "session": session_meta,
            "labels": insp["labels"], "byte_fallback_tokens": insp["byte_fallback_tokens"],
            "special_policy": insp["special_policy"],
        }
    except T.TextError as exc:
        raise HTTPException(exc.status, {"code": exc.code, "message": exc.message, "details": exc.details})


@app.post("/api/text/inspect")
def text_inspect(body: dict = Body(default={})):
    body = body or {}
    if isinstance(body.get("compose"), dict):
        compose = body["compose"]
    elif "text" in body:
        compose = {"mode": "raw", "raw": str(body.get("text", ""))}
    elif "prompt" in body:
        mode = body.get("prompt_mode") or "raw"
        if mode == "chat":
            compose = {"mode": "chat", "messages": [{"role": "user", "content": str(body.get("prompt", ""))}], "template": body.get("template")}
        else:
            compose = {"mode": "raw", "raw": str(body.get("prompt", ""))}
    else:
        with S.lock:
            compose = {k: v for k, v in S.compose.items() if k in ("mode", "messages", "raw", "template")}
    with S.lock:
        candidate = T.inspect_compose(
            tok, compose, model_vocab_size=int(model.V),
            special_policy=body.get("special_policy", "installed"),
            merge_overrides=body.get("merge_overrides"),
            token_overrides=body.get("token_overrides"),
        )
        baseline_compose = body.get("baseline_compose") if isinstance(body.get("baseline_compose"), dict) else S.compose
        baseline = T.inspect_compose(tok, baseline_compose, model_vocab_size=int(model.V))
        matches = [int(t["id"]) for t in S.ctx] == [int(x) for x in baseline["ids"]]
        edit_region = body.get("edit_region") if isinstance(body.get("edit_region"), dict) else None
        preview = T.build_preview(
            baseline=baseline, candidate=candidate, session=S,
            edit_region=edit_region, session_matches_baseline=matches,
        )
        session_meta = {
            "session_revision": int(S.revision), "run_id": S.run_id, "branch": S.branch,
            "sequence": S.sequence_fingerprint(), "cache_version": int(S.cache.version),
            "context_length": len(S.ctx), "baseline_matches_session": bool(matches),
        }
    return {
        **candidate,
        "session": session_meta,
        "preview": preview,
        "profile": tok.profile(),
    }


@app.get("/api/text/workspace")
def text_workspace(workspace_id: str | None = None):
    return TXT.state(workspace_id)


@app.post("/api/text/workspace/preview")
def text_workspace_preview(body: dict = Body(...)):
    op = str(body.get("op") or "")
    params = body.get("params") if isinstance(body.get("params"), dict) else body
    with S.lock:
        expected_revision = body.get("expected_revision")
        if expected_revision is not None:
            ws = TXT._ws_for_id(body.get("workspace_id"))
            if int(expected_revision) != int(ws.revision):
                raise T._err("stale", "expected workspace revision does not match current revision", status=409,
                             reason="workspace_revision_mismatch", workspace_revision=int(ws.revision),
                             expected_revision=expected_revision)
            pv = TXT.preview(op, params, workspace_id=ws.workspace_id)
        else:
            pv = TXT.preview(op, params, workspace_id=body.get("workspace_id"))
    return pv


@app.post("/api/text/workspace/command")
def text_workspace_command(body: dict = Body(...)):
    op = str(body.get("op") or "").strip().lower()
    if op == "apply_to_context":
        return v1_mutation(lambda: TXT.command(body))
    return TXT.command(body)


@app.post("/api/text/workspace/reset_to_session")
def text_workspace_reset_to_session(body: dict = Body(default={})):
    body = body or {}
    return TXT.reset_from_session(str(body.get("command_id") or ""))


@app.post("/api/bpe")
def bpe(request: Request, body: dict = Body(...)):
    return _versioned_read(request, lambda: tok.bpe_trace(body.get("text", "")))


@app.get("/api/vocab")
def vocab(q: str = "", limit: int = 60, start: int | None = None):
    if start is not None:
        return {"tokens": [tok.info(i) for i in range(start, min(tok.size, start + limit))], "size": tok.size}
    return {"tokens": tok.search(q, limit), "size": tok.size}


# -------------------------------------------------------------- generation
@app.post("/api/generate")
def generate(body: dict = Body(...)):
    n = int(body.get("n", 32))
    rt = current_runtime()
    if isinstance(rt.model, STATEMOD.StateModel):
        raise STATEMOD.StateError(
            "unsupported_action",
            "legacy causal generation is disabled for selective state-space / hybrid models; use explicit recurrent-memory inspect/step/replay endpoints",
            status=409,
            details={"reason": "state_generation_use_state_workbench", "mode": rt.model.arch_mode,
                     "valid_endpoints": ["/api/state/inspect", "/api/state/step", "/api/state/replay"],
                     "routed_via": "recurrent_memory"},
        )
    if isinstance(rt.model, CROSSMOD.CrossModel):
        mode = rt.model.arch_mode
        raise CROSSMOD.CrossError(
            "unsupported_action",
            ("encoder-only models are bidirectional and do not support causal generation" if mode == "encoder" else
             "legacy causal generation cannot supply source memory; use /api/cross/generate for encoder-decoder models"),
            status=409,
            details={"reason": "causal_generation_disabled" if mode == "encoder" else "legacy_generation_use_cross_generate",
                     "mode": mode,
                     "disabled_actions": [] if mode == "encoder_decoder" else ["generate", "causal_target_decode", "causal_generation"],
                     "valid_actions": ["cross_inspect", "cross_generate" if mode == "encoder_decoder" else "cross_inspect"]},
        )
    s_obj = rt.S
    ctl_obj = rt.ctl
    guard = ctl_obj.begin_v1_generation()
    try:
        if body.get("reseed", True):
            with s_obj.lock:
                s_obj.sampler.reseed()
    except BaseException:
        ctl_obj.end_v1_generation(guard)
        raise

    ws_obj = current_workspace()

    def stream():
        for rec in s_obj.generate(n, continues=bool(body.get("continues"))):
            if rt.superseded or ws_obj.runtime is not rt:
                # The workspace swapped models while this old stream was running.
                yield json.dumps({"type": "error", "code": "stale", "reason": "model_revision_changed",
                                  "message": "generation stream ended because the workspace model revision changed"}) + "\n"
                break
            yield json.dumps(rec) + "\n"

    return GuardedStreamingResponse(
        stream(),
        media_type="application/x-ndjson",
        release=lambda: ctl_obj.end_v1_generation(guard),
    )


@app.get("/api/last_step")
def last_step():
    return locked(lambda: {"step": S.last_step, "log": S.gen_log[-120:]})


@app.post("/api/stop")
def stop():
    def go():
        S.stop_flag = True
        return {"ok": True}
    return v1_mutation(go)


@app.post("/api/peek")
def peek():
    return v1_mutation(lambda: S.peek())


@app.get("/api/peek")
def peek_read():
    return ctl.read_route(lambda _live: S.peek())


@app.post("/api/pick")
def pick(body: dict = Body(...)):
    def go():
        S.append_token(int(body["id"]), "manual")
        return S.state()
    try:
        return v1_mutation(go)
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/sampler")
def sampler(body: dict = Body(...)):
    def go():
        S.sampler.cfg.update(body)
        if "seed" in body or "mirostat_tau" in body:
            S.sampler.reseed()
        return S.state()
    return v1_mutation(go)


@app.post("/api/sampler/reset")
def sampler_reset():
    def go():
        S.sampler.cfg = dict(DEFAULT_SAMPLER)
        S.sampler.cfg["order"] = list(STAGES)
        S.sampler.reseed()
        return S.state()
    return v1_mutation(go)


@app.post("/api/samples")
def samples(body: dict = Body(...)):
    return locked(lambda: A.samples(int(body.get("n", 6)), int(body.get("length", 24))))


@app.post("/api/beam")
def beam(body: dict = Body(...)):
    return locked(lambda: A.beam(int(body.get("beams", 3)), int(body.get("depth", 6))))


# ----------------------------------------------------------- interventions
@app.post("/api/interventions")
def add_iv(body: dict = Body(...)):
    def go():
        iv = S.add_intervention(body)
        return {"state": S.state(), "created": iv}
    try:
        return v1_mutation(go)
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/interventions/{iid}")
def update_iv(iid: int, body: dict = Body(...)):
    def go():
        S.update_intervention(iid, body)
        return S.state()
    try:
        return v1_mutation(go)
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, str(exc))


@app.delete("/api/interventions/{iid}")
def delete_iv(iid: int):
    def go():
        S.remove_intervention(iid)
        return S.state()
    return v1_mutation(go)


@app.post("/api/interventions_clear")
def clear_iv():
    def go():
        S.interventions = []
        S._iv_changed()
        return S.state()
    return v1_mutation(go)


@app.post("/api/vectors")
def make_vector(body: dict = Body(...)):
    def go():
        v = A.make_vector(body)
        return {"vector": v, "state": S.state()}
    return v1_mutation(go)


@app.delete("/api/vectors/{name}")
def delete_vector(name: str):
    def go():
        S.vectors.pop(name, None)
        return S.state()
    return v1_mutation(go)


@app.post("/api/knobs")
def knobs(body: dict = Body(...)):
    rt = current_runtime()
    if isinstance(rt.model, STATEMOD.StateModel):
        allowed = {
            "rope_theta", "rope_scale", "use_rope", "rms_eps", "attn_scale", "act_fn",
            "final_norm", "layer_norms", "embed_scale", "unembed_scale",
        }
        unknown = sorted(str(k) for k in body.keys() if str(k) not in allowed)
        if unknown:
            raise STATEMOD.StateError(
                "unsupported_knob", f"knob(s) {', '.join(unknown)} are not supported by state-space models",
                status=400, details={"reason": "unsupported_state_knob", "fields": unknown, "allowed": sorted(allowed),
                                     "note": "decay/state interventions use /api/state/apply; legacy layer-order/attention surgery controls are disabled"},
            )
        for k, v in body.items():
            if k in ("rope_theta", "rope_scale", "attn_scale", "embed_scale", "unembed_scale"):
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) <= 0:
                    raise STATEMOD.StateError("invalid_request", f"{k} must be a finite positive number", status=400,
                                              details={"reason": "invalid_knob", "field": k, "value": v})
            elif k == "rms_eps":
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) <= 0 or float(v) > 1:
                    raise STATEMOD.StateError("invalid_request", "rms_eps must be a finite number in (0, 1]", status=400,
                                              details={"reason": "invalid_knob", "field": k, "value": v})
            elif k in ("use_rope", "final_norm", "layer_norms"):
                if not isinstance(v, bool):
                    raise STATEMOD.StateError("invalid_request", f"{k} must be a boolean", status=400,
                                              details={"reason": "invalid_knob", "field": k, "value": v})
            elif k == "act_fn":
                if not isinstance(v, str) or v not in STATEMOD._ACTIVATIONS:
                    raise STATEMOD.StateError("invalid_request", "act_fn is not supported", status=400,
                                              details={"reason": "invalid_knob", "field": k, "value": v,
                                                       "supported": list(STATEMOD._ACTIVATIONS.keys())})

        def go_state_knobs():
            for k, v in body.items():
                rt.model.knobs[k] = v
            eng = getattr(rt, "state_engine", None)
            if eng is not None:
                eng.cancel_step("knobs_changed")
            rt.S.weights_changed()
            return rt.S.state()
        return v1_mutation(go_state_knobs)
    if isinstance(rt.model, CROSSMOD.CrossModel):
        allowed = {
            "rope_theta", "rope_scale", "use_rope", "rms_eps", "attn_scale", "act_fn",
            "final_norm", "layer_norms", "embed_scale", "unembed_scale",
        }
        unknown = sorted(str(k) for k in body.keys() if str(k) not in allowed)
        if unknown:
            raise CROSSMOD.CrossError(
                "unsupported_knob", f"knob(s) {', '.join(unknown)} are not supported by encoder/cross models",
                status=400, details={"reason": "unsupported_cross_knob", "fields": unknown, "allowed": sorted(allowed),
                                     "note": "encoder bidirectional and target causal masks are fixed; cross interventions use /api/cross/apply"},
            )
        for k, v in body.items():
            if k in ("rope_theta", "rope_scale", "attn_scale", "embed_scale", "unembed_scale"):
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) <= 0:
                    raise CROSSMOD.CrossError("invalid_request", f"{k} must be a finite positive number", status=400,
                                              details={"reason": "invalid_knob", "field": k, "value": v})
            elif k == "rms_eps":
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) <= 0 or float(v) > 1:
                    raise CROSSMOD.CrossError("invalid_request", "rms_eps must be a finite number in (0, 1]", status=400,
                                              details={"reason": "invalid_knob", "field": k, "value": v})
            elif k in ("use_rope", "final_norm", "layer_norms"):
                if not isinstance(v, bool):
                    raise CROSSMOD.CrossError("invalid_request", f"{k} must be a boolean", status=400,
                                              details={"reason": "invalid_knob", "field": k, "value": v})
            elif k == "act_fn":
                if not isinstance(v, str) or v not in CROSSMOD._ACTIVATIONS:
                    raise CROSSMOD.CrossError("invalid_request", "act_fn is not supported", status=400,
                                              details={"reason": "invalid_knob", "field": k, "value": v,
                                                       "supported": list(CROSSMOD._ACTIVATIONS.keys())})
        def go():
            for k, v in body.items():
                rt.model.knobs[k] = v
            eng = getattr(rt, "cross_engine", None)
            if eng is not None:
                eng.cancel_step("knobs_changed")
            rt.S.weights_changed()
            return rt.S.state()
        return v1_mutation(go)
    if any(str(k).startswith("moe_") for k in body.keys()):
        if not getattr(model, "moe_cfg", None):
            raise MOEMOD.MoeError(
                "not_moe_model",
                "this model has no mixture-of-experts block; MoE routing knobs are unavailable and were not applied",
                status=409, details={"reason": "not_moe_model", "fields": sorted(str(k) for k in body if str(k).startswith("moe_"))},
            )
        candidate = dict(getattr(model, "knobs", {}) or {})
        changed = []
        for k, v in body.items():
            if k in candidate:
                candidate[k] = v
                changed.append(str(k))
        try:
            MOEMOD.moe_knob_effective(candidate, model.moe_cfg)
        except ValueError as exc:
            raise MOEMOD.MoeError(
                "invalid_override", str(exc), status=400,
                details={"reason": "invalid_moe_override", "fields": changed},
            )
    if "mlp_formula" in body:
        formula = body["mlp_formula"]
        if formula not in (None, "auto", "gated", "plain"):
            raise HTTPException(400, "mlp_formula must be auto, gated or plain")
        if formula == "gated" and not all(f"model.layers.{li}.mlp.gate_proj.weight" in model.W for li in range(model.L)):
            raise HTTPException(400, "mlp_formula gated needs a gate table in every layer, and this model has none")
    if "layer_order" in body and body["layer_order"] is not None:
        lo = body["layer_order"]
        if not isinstance(lo, list) or len(lo) == 0:
            raise HTTPException(400, "layer_order must be a non-empty list of layer indices (or null for default)")
        if any(not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= model.L for i in lo):
            raise HTTPException(400, f"layer_order entries must be integers in 0..{model.L - 1}")
    context_layer_windows = ...
    if "layer_windows" in body:
        raw_lw = body.get("layer_windows")
        context_layer_windows = None if raw_lw is None else CONTEXTMOD._normalize_layer_windows(model, raw_lw)
    context_cache_window = ...
    if "cache_window" in body:
        context_cache_window = CONTEXTMOD._normalize_cache_window(body.get("cache_window"))
    context_prompt_policy = None
    if "prompt_truncation_policy" in body:
        context_prompt_policy = CONTEXTMOD._normalize_prompt_policy(body.get("prompt_truncation_policy"))

    if getattr(model, "supports_rope", True) is False:
        bad_rope = [str(k) for k in body.keys() if k in ("rope_theta", "rope_scale", "use_rope")]
        if bad_rope:
            detail = str(getattr(model, "rope_disabled_reason", "") or "this model uses learned absolute position embeddings")
            raise SURGERYMOD.SurgeryError(
                "unsupported_model_policy",
                "RoPE controls are disabled: " + detail,
                status=400,
                details={"reason": "rope_controls_disabled", "fields": bad_rope, "detail": detail},
            )
    if getattr(model, "supports_gate", True) is False:
        bad_gate = [str(k) for k in body.keys() if k in ("gate_proj", "mlp_gate", "gate_scale")]
        if bad_gate:
            detail = str(getattr(model, "gate_disabled_reason", "") or "GPT-2 plain MLP has no gate projection")
            raise SURGERYMOD.SurgeryError(
                "unsupported_model_policy",
                "Gate controls are disabled: " + detail,
                status=400,
                details={"reason": "gate_controls_disabled", "fields": bad_gate, "detail": detail},
            )

    def go():
        altered = False
        for k, v in body.items():
            if k in model.knobs and k != "graph":
                altered = altered or model.knobs[k] != v
                model.knobs[k] = v
        if "mlp_formula" in body:
            # Not in the list of defaults: no entry means that the stored tables decide.
            old = model.knobs.pop("mlp_formula", None) or "auto"
            new = body["mlp_formula"] or "auto"
            if new != "auto":
                model.knobs["mlp_formula"] = new
            altered = altered or old != new
        if context_layer_windows is not ...:
            if context_layer_windows is None:
                model.knobs.pop("layer_windows", None)
            else:
                model.knobs["layer_windows"] = list(context_layer_windows)
        if context_prompt_policy is not None:
            model.prompt_truncation_policy = context_prompt_policy
        if context_cache_window is not ...:
            S.set_cache_window(context_cache_window)
        if "layer_order" in body and model.knobs.get("graph") is not None:
            model.knobs["graph"] = None
            SURGERYMOD.clear_graph_branch_state(S)
        # Any changed setting makes the captured numbers out of date, just as a reset does.
        if altered or context_layer_windows is not ... or "layer_order" in body or context_prompt_policy is not None:
            S.weights_changed()
        return S.state()
    return v1_mutation(go)


@app.post("/api/knobs/reset")
def knobs_reset():
    rt = current_runtime()
    if isinstance(rt.model, STATEMOD.StateModel):
        def go_state_reset():
            rt.model.knobs = dict(rt.model.default_knobs)
            eng = getattr(rt, "state_engine", None)
            if eng is not None:
                eng.cancel_step("knobs_reset")
            rt.S.weights_changed()
            return rt.S.state()
        return v1_mutation(go_state_reset)
    if isinstance(rt.model, CROSSMOD.CrossModel):
        def go_cross():
            rt.model.knobs = dict(rt.model.default_knobs)
            eng = getattr(rt, "cross_engine", None)
            if eng is not None:
                eng.cancel_step("knobs_reset")
            rt.S.weights_changed()
            return rt.S.state()
        return v1_mutation(go_cross)
    def go():
        model.knobs = dict(model.default_knobs)
        SURGERYMOD.clear_graph_branch_state(S)
        S.weights_changed()
        return S.state()
    return v1_mutation(go)


@app.post("/api/compare")
def compare(body: dict = Body(...)):
    return locked(lambda: A.compare(body.get("exclude", ["interventions", "knobs", "weights"]), int(body.get("n", 24))))


@app.get("/api/next/effect")
def next_effect(request: Request, of: str):
    """The next token's chances before and after the reader's Surgery switches or weight edits. Only reads."""
    if isinstance(current_runtime().model, (STATEMOD.StateModel, CROSSMOD.CrossModel)):
        raise HTTPException(409, "This view needs an ordinary text model that predicts the next token.")
    return _flow_detail(request, lambda: A.next_effect(of))


@app.get("/api/next/without")
def next_without(request: Request, first: int, last: int):
    """The next token's chances with one token of the text hidden, for each token in the range. Only reads."""
    if isinstance(current_runtime().model, (STATEMOD.StateModel, CROSSMOD.CrossModel)):
        raise HTTPException(409, "This view needs an ordinary text model that predicts the next token.")
    return _flow_detail(request, lambda: A.next_without(first, last))


# ---------------------------------------------------------------- analysis
@app.get("/api/flow")
def flow():
    rt = current_runtime()
    if isinstance(rt.model, STATEMOD.StateModel):
        raise STATEMOD.StateError(
            "unsupported_action",
            "legacy token-flow trace is unavailable for selective state-space / hybrid models; use /api/state/inspect and /api/state/step",
            status=409, details={"reason": "state_model_use_state_workbench", "mode": rt.model.arch_mode,
                                 "valid_endpoints": ["/api/state/inspect", "/api/state/step", "/api/state/replay",
                                                     "/api/state/gradients", "/api/state/parity"]},
        )
    return ctl.read_route(lambda live: {**A.flow(read_only=live), "version": _flow_version()})


def _flow_version():
    return {"revision": S.revision, "workspace_id": current_workspace().id,
            "model_revision": current_runtime().model_revision}


def _check_flow_version(request: Request):
    # Compare under the same session lock that protects the read.
    raw = request.headers.get("X-Flow-Version")
    if raw is None:
        return
    try:
        expected = json.loads(raw)
    except ValueError as exc:
        raise HTTPException(400, "Invalid Flow version") from exc
    if current_runtime().superseded or expected != _flow_version():
        raise HTTPException(409, "The text or model changed.")


def _versioned_read(request: Request, fn):
    with S.lock:
        _check_flow_version(request)
        return fn()


def _flow_detail(request: Request, fn, wants_live: bool = False):
    """Read-only Flow detail route: same state-model guard as /api/flow, bad indices are a 400."""
    if isinstance(current_runtime().model, STATEMOD.StateModel):
        raise STATEMOD.StateError(
            "unsupported_action", "token-flow details are unavailable for selective state-space / hybrid models",
            status=409, details={"reason": "state_model_use_state_workbench"},
        )
    try:
        def read(live):
            _check_flow_version(request)
            return fn(live) if wants_live else fn()
        return ctl.read_route(read)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/flow/inside")
def flow_inside(request: Request, slot: int | None = None, head: int | None = None):
    """One layer opened up for the Flow page: norm, q/k/v, position, scores, heads, MLP and both additions."""
    return _flow_detail(request, lambda: A.flow_inside(slot, head))


@app.get("/api/flow/match")
def flow_match(request: Request, slot: int, head: int, i: int):
    """One token's query, key and value in one head, and how its score for the last token adds up."""
    return _flow_detail(request, lambda: A.flow_match(slot, head, i))


@app.get("/api/flow/walk")
def flow_walk(request: Request, slot: int | None = None, head: int | None = None, n: int | None = None):
    """What the step-by-step path shows of attention: sizes, likeness, one number worked out, and lists as directions."""
    return _flow_detail(request, lambda: A.flow_walk(slot, head, n))


@app.get("/api/flow/space")
def flow_space(request: Request, i: int | None = None, also: str | None = None):
    """A token's place among other words, in three dimensions. `also`: more places in the text, separated by commas."""
    return _flow_detail(request, lambda: A.flow_space(i, [int(a) for a in also.split(",") if a.strip()] if also else None))


@app.get("/api/flow/mlp")
def flow_mlp(request: Request, slot: int, n: int | None = None):
    """Every neuron of one layer for the last token, and one neuron from its gate to what it writes."""
    return _flow_detail(request, lambda: A.flow_mlp(slot, n))


@app.get("/api/flow/token")
def flow_token(request: Request, i: int | None = None, id: int | None = None):
    """One context token, or any row by its token id: bytes, embedding row and nearest rows in the table."""
    return _flow_detail(request, lambda: A.flow_token(i, id))


@app.get("/api/flow/out")
def flow_out(request: Request, id: int | None = None):
    """The way out: the final norm, and how one word's score adds up from the finished list."""
    return _flow_detail(request, lambda live: A.flow_out(id, read_only=live), wants_live=True)


@app.get("/api/flow/word")
def flow_word(request: Request, i: int):
    """The word a context token was cut from, replayed merge by merge."""
    return _flow_detail(request, lambda: A.flow_word(i))


@app.get("/api/norms")
def norms(request: Request):
    return _versioned_read(request, A.norms)


@app.get("/api/lens")
def lens(start: int | None = None, end: int | None = None, k: int = 3):
    return locked(lambda: A.lens(start, end, k))


@app.get("/api/attention")
def attention(request: Request, slot: int, head: int | None = None, start: int | None = None, size: int | None = None,
              row: int | None = None, rows: int | None = None, col: int | None = None, cols: int | None = None):
    return _flow_detail(request, lambda: A.attention(slot, head, start, size, row, rows, col, cols))


@app.get("/api/heads")
def heads(request: Request):
    return _versioned_read(request, A.head_stats)


@app.post("/api/induction")
def induction(request: Request, body: dict = Body(default={})):
    return _versioned_read(request, lambda: A.induction_test(int(body.get("n", 24)), int(body.get("seed", 0))))


@app.get("/api/qk")
def qk(slot: int, head: int, pos: int):
    return locked(lambda: A.qk_detail(slot, head, pos))


@app.get("/api/dla")
def dla(pos: int, target: int | None = None, alt: int | None = None):
    return locked(lambda: A.dla(pos, target, alt))


@app.get("/api/pca")
def pca(normalize: bool = True, skip_first: bool = True):
    return locked(lambda: A.pca3d(normalize, skip_first))


@app.get("/api/neurons")
def neurons(slot: int, pos: int, k: int = 24):
    return locked(lambda: A.neurons_top(slot, pos, k))


@app.get("/api/neuron")
def neuron(layer: int, n: int):
    return locked(lambda: A.neuron(layer, n))


# ------------------------------------------- v1 embedding inspector/workspace
@app.get("/api/embeddings/workspace")
def embeddings_workspace(workspace_id: str | None = None):
    with S.lock:
        return EMB.state(workspace_id)


@app.post("/api/embeddings/inspect")
def embeddings_inspect(body: dict = Body(default={})):
    with S.lock:
        return EMB.inspect(body or {})


@app.post("/api/embeddings/neighbors")
def embeddings_neighbors(body: dict = Body(...)):
    with S.lock:
        return EMB.neighbors(body)


@app.post("/api/embeddings/values")
def embeddings_values(body: dict = Body(...)):
    with S.lock:
        return EMB.values(body)


@app.post("/api/embeddings/workspace/preview")
def embeddings_workspace_preview(body: dict = Body(...)):
    with S.lock:
        return EMB.preview(body)


@app.post("/api/embeddings/workspace/command")
def embeddings_workspace_command(body: dict = Body(...)):
    def go():
        out = EMB.command(body)
        out["state"] = S.state()
        return out
    return v1_mutation(go)


# ------------------------------------------------ v1 norm inspector/workspace
@app.get("/api/norms/workspace")
def norms_workspace(workspace_id: str | None = None):
    with S.lock:
        return NORM.state(workspace_id)


@app.post("/api/norms/inspect")
def norms_inspect(body: dict = Body(default={})):
    with S.lock:
        return NORM.inspect(body or {})


@app.post("/api/norms/workspace/preview")
def norms_workspace_preview(body: dict = Body(...)):
    with S.lock:
        return NORM.preview(body)


@app.post("/api/norms/workspace/command")
def norms_workspace_command(body: dict = Body(...)):
    def go():
        out = NORM.command(body)
        out["state"] = S.state()
        return out
    return v1_mutation(go)


# ------------------------------------------------- v1 qkv inspector/workspace
@app.get("/api/qkv/workspace")
def qkv_workspace(workspace_id: str | None = None):
    with S.lock:
        return QKV.state(workspace_id)


@app.post("/api/qkv/inspect")
def qkv_inspect(body: dict = Body(default={})):
    with S.lock:
        return QKV.inspect(body or {})


@app.post("/api/qkv/workspace/preview")
def qkv_workspace_preview(body: dict = Body(...)):
    with S.lock:
        return QKV.preview(body)


@app.post("/api/qkv/workspace/command")
def qkv_workspace_command(body: dict = Body(...)):
    def go():
        out = QKV.command(body)
        out["state"] = S.state()
        return out
    return v1_mutation(go)


# -------------------------------------------------- v1 position/RoPE workspace
@app.get("/api/positions/workspace")
def positions_workspace(workspace_id: str | None = None):
    with S.lock:
        return POS.state(workspace_id)


@app.post("/api/positions/inspect")
def positions_inspect(body: dict = Body(default={})):
    with S.lock:
        return POS.inspect(body or {})


@app.post("/api/positions/table")
def positions_table(body: dict = Body(default={})):
    with S.lock:
        return POS.position_table(body or {})


@app.post("/api/positions/workspace/preview")
def positions_workspace_preview(body: dict = Body(...)):
    with S.lock:
        return POS.preview(body)


@app.post("/api/positions/workspace/command")
def positions_workspace_command(body: dict = Body(...)):
    def go():
        out = POS.command(body)
        out["state"] = S.state()
        return out
    return v1_mutation(go)


# -------------------------------------------- v1 scores/mask/softmax workspace
@app.get("/api/scores/workspace")
def scores_workspace(workspace_id: str | None = None):
    with S.lock:
        return SCORES.state(workspace_id)


@app.post("/api/scores/inspect")
def scores_inspect(body: dict = Body(default={})):
    with S.lock:
        return SCORES.inspect(body or {})


@app.post("/api/scores/workspace/preview")
def scores_workspace_preview(body: dict = Body(...)):
    with S.lock:
        return SCORES.preview(body)


@app.post("/api/scores/workspace/command")
def scores_workspace_command(body: dict = Body(...)):
    def go():
        out = SCORES.command(body)
        out["state"] = S.state()
        return out
    return v1_mutation(go)


# -------------------------------------------- v1 mix/value-transport workspace
@app.get("/api/mix/workspace")
def mix_workspace(workspace_id: str | None = None):
    with S.lock:
        return MIX.state(workspace_id)


@app.post("/api/mix/inspect")
def mix_inspect(body: dict = Body(default={})):
    with S.lock:
        return MIX.inspect(body or {})


@app.post("/api/mix/workspace/preview")
def mix_workspace_preview(body: dict = Body(...)):
    with S.lock:
        return MIX.preview(body)


@app.post("/api/mix/workspace/command")
def mix_workspace_command(body: dict = Body(...)):
    def go():
        out = MIX.command(body)
        out["state"] = S.state()
        return out
    return v1_mutation(go)


# -------------------------------------------- v1 MLP/neuron workspace
@app.get("/api/mlp/workspace")
def mlp_workspace(workspace_id: str | None = None):
    with S.lock:
        return MLP.state(workspace_id)


@app.post("/api/mlp/inspect")
def mlp_inspect(body: dict = Body(default={})):
    with S.lock:
        return MLP.inspect(body or {})


@app.post("/api/mlp/workspace/preview")
def mlp_workspace_preview(body: dict = Body(...)):
    with S.lock:
        return MLP.preview(body)


@app.post("/api/mlp/workspace/command")
def mlp_workspace_command(body: dict = Body(...)):
    def go():
        out = MLP.command(body)
        out["state"] = S.state()
        return out
    return v1_mutation(go)


# -------------------------------------------- v1 readout workspace (18)
@app.get("/api/readout/workspace")
def readout_workspace(workspace_id: str | None = None):
    with S.lock:
        return READOUT.state(workspace_id)


@app.post("/api/readout/inspect")
def readout_inspect(body: dict = Body(default={})):
    with S.lock:
        return READOUT.inspect(body or {})


@app.post("/api/readout/workspace/preview")
def readout_workspace_preview(body: dict = Body(...)):
    with S.lock:
        return READOUT.preview(body)


@app.post("/api/readout/workspace/command")
def readout_workspace_command(body: dict = Body(...)):
    def go():
        out = READOUT.command(body)
        out["state"] = S.state()
        return out
    return v1_mutation(go)


# -------------------------------------------- v1 sampling workspace (19)
@app.get("/api/sampling/workspace")
def sampling_workspace(workspace_id: str | None = None):
    with S.lock:
        return SAMPLING.state(workspace_id)


@app.post("/api/sampling/inspect")
def sampling_inspect(body: dict = Body(default={})):
    with S.lock:
        return SAMPLING.inspect(body or {})


@app.post("/api/sampling/workspace/preview")
def sampling_workspace_preview(body: dict = Body(...)):
    with S.lock:
        return SAMPLING.preview(body)


@app.post("/api/sampling/workspace/command")
def sampling_workspace_command(body: dict = Body(...)):
    def go():
        out = SAMPLING.command(body)
        out["state"] = S.state()
        return out
    return v1_mutation(go)


@app.get("/api/embeddings")
def embeddings(n: int = 2500):
    return locked(lambda: A.embeddings3d(n))


@app.post("/api/neighbors")
def neighbors(body: dict = Body(...)):
    return locked(lambda: A.neighbors(body["expr"], int(body.get("k", 20))))


@app.post("/api/attribution")
def attribution(body: dict = Body(...)):
    return locked(lambda: A.attribution(body.get("target"), body.get("method", "grad")))


@app.post("/api/patching")
def patching(body: dict = Body(...)):
    return locked(lambda: A.patching(body["clean"], body["corrupt"], body["answer"], body["wrong"], body.get("what", "resid")))


@app.get("/api/rope")
def rope(positions: int = 64):
    inv = model.inv_freq()
    p = torch.arange(positions).float() / model.knobs["rope_scale"]
    ang = p[:, None] * inv[None]
    return {"freqs": inv.tolist(), "angles": ang.tolist(), "theta": model.knobs["rope_theta"], "scale": model.knobs["rope_scale"]}


# --------------------------------------------------------- long context (34)
@app.get("/api/context/long")
def context_long(query: int | None = None):
    def go():
        out = CONTEXTMOD.LongContextManager(S, model, tok).status(query)
        rt = current_runtime()
        out["model_revision"] = int(rt.model_revision)
        out["model_id"] = rt.model_id
        out["session_revision"] = int(S.revision)
        out["revision"] = int(S.revision)
        return out
    return locked(go)


@app.post("/api/context/long/window")
def context_long_window(body: dict = Body(default={})):
    body = body if isinstance(body, dict) else {}

    def go():
        mgr = CONTEXTMOD.LongContextManager(S, model, tok)
        out = mgr.apply(body)
        rt = current_runtime()
        out["model_revision"] = int(rt.model_revision)
        out["model_id"] = rt.model_id
        return out
    return v1_mutation(go)


@app.post("/api/context/long/simulate")
def context_long_simulate(body: dict = Body(default={})):
    body = body if isinstance(body, dict) else {}

    def go():
        out = CONTEXTMOD.LongContextManager(S, model, tok).simulate(body)
        rt = current_runtime()
        out["model_revision"] = int(rt.model_revision)
        out["model_id"] = rt.model_id
        return out
    return locked(go)


# ------------------------------------------------------------------- cache
@app.get("/api/cache/workspace")
def cache_workspace():
    with S.lock:
        return CACHE.state()


@app.post("/api/cache/inspect")
def cache_inspect(body: dict = Body(default={})):
    with S.lock:
        return CACHE.inspect(body or {})


@app.post("/api/cache/workspace/preview")
def cache_workspace_preview(body: dict = Body(...)):
    with S.lock:
        return CACHE.preview(body)


@app.post("/api/cache/workspace/command")
def cache_workspace_command(body: dict = Body(...)):
    def go():
        out = CACHE.command(body)
        out["state"] = S.state()
        return out
    return v1_mutation(go)


@app.get("/api/cache")
def cache(request: Request):
    return _versioned_read(request, A.cache_view)


@app.get("/api/cache/cell")
def cache_cell(slot: int, layer: int, head: int):
    return locked(lambda: A.cache_cell(slot, layer, head))


@app.get("/api/cache/diff")
def cache_diff():
    return locked(A.cache_diff)


@app.post("/api/cache/edit")
def cache_edit(body: dict = Body(...)):
    def go():
        return {"cache": A.cache_edit(body), "state": S.state()}
    return v1_mutation(go)


@app.post("/api/cache/process")
def cache_process():
    def go():
        S.process_pending()
        return S.state()
    return v1_mutation(go)


# --------------------------------------------------------------- surgery (22)
@app.get("/api/surgery")
@app.get("/api/surgery/state")
def surgery_state():
    return locked(lambda: SURGERY.state())


@app.post("/api/surgery/inspect")
def surgery_inspect(body: dict = Body(default={})):
    return locked(lambda: SURGERY.state(body or {}))


@app.post("/api/surgery/preview")
def surgery_preview(body: dict = Body(default={})):
    return locked(lambda: SURGERY.preview(body or {}))


@app.post("/api/surgery/apply")
@app.post("/api/surgery/workspace/preview")
@app.post("/api/surgery/workspace/command")
@app.post("/api/surgery/command")
def surgery_command(body: dict = Body(...)):
    if body.get("op") == "preview" or body.get("_preview"):
        return locked(lambda: SURGERY.preview(body))
    def go():
        out = SURGERY.command(body)
        out["state"] = S.state()
        return out
    return v1_mutation(go)


# ----------------------------------------------------------------- weights
@app.get("/api/weights")
def weights_list(request: Request):
    return _versioned_read(request, lambda: {"tensors": Wt.list()})


@app.get("/api/weights/workspace")
def weights_workspace(name: str | None = None):
    with S.lock:
        return Wt.workspace_state({"name": name} if name else {})


@app.post("/api/weights/inspect")
def weights_inspect(body: dict = Body(default={})):
    with S.lock:
        out = Wt.inspect(body or {})
        out["workspace"] = Wt.workspace_summary()
        out["workspace_revision"] = int(Wt.workspace_summary()["revision"])
        out["session_revision"] = int(S.revision)
        out["session_sequence"] = S.sequence_fingerprint()
        out["cache_version"] = int(S.cache.version)
        out["model_version"] = int(model.version)
        return out


@app.post("/api/weights/workspace/preview")
def weights_workspace_preview(body: dict = Body(...)):
    with S.lock:
        return Wt.workspace_preview(body)


@app.post("/api/weights/workspace/command")
def weights_workspace_command(body: dict = Body(...)):
    def go():
        out = Wt.workspace_command(body)
        out["state"] = S.state()
        return out
    return v1_mutation(go)


@app.get("/api/weights/stats")
def weights_stats(name: str):
    return locked(lambda: Wt.stats(name))


@app.get("/api/weights/view")
def weights_view(name: str, mode: str = "overview", r0: int = 0, c0: int = 0, rows: int = 32, cols: int = 32, diff: bool = False):
    return locked(lambda: Wt.view(name, r0, c0, rows, cols, mode=mode, diff=diff))


@app.get("/api/weights/svd")
def weights_svd(name: str):
    return locked(lambda: Wt.svd(name))


@app.post("/api/weights/edit")
def weights_edit(body: dict = Body(...)):
    def go():
        res = Wt.edit(body)
        return {**res, "state": S.state()}
    return v1_mutation(go)


@app.post("/api/train")
def train(body: dict = Body(...)):
    rt = current_runtime()
    if isinstance(rt.model, STATEMOD.StateModel):
        raise STATEMOD.StateError(
            "unsupported_action",
            "legacy causal training is not enabled for state-space / hybrid models; use /api/state/gradients for real autograd probes and /api/state/checkpoint for snapshots",
            status=409, details={"reason": "state_training_not_enabled", "mode": rt.model.arch_mode,
                                 "valid_endpoints": ["/api/state/gradients", "/api/state/checkpoint"]},
        )
    if isinstance(rt.model, CROSSMOD.CrossModel):
        raise CROSSMOD.CrossError(
            "unsupported_action", "legacy causal training is not enabled for encoder / cross models in this ticket",
            status=409, details={"reason": "cross_training_not_enabled", "mode": rt.model.arch_mode,
                                 "valid_endpoints": ["/api/cross/inspect", "/api/cross/compare"]},
        )
    def go():
        res = Wt.train(
            body["text"], int(body.get("steps", 10)), float(body.get("lr", 1e-4)), body.get("scope", "all"),
            body.get("layer"), body.get("optimizer", "adam"), bool(body.get("only_last", False)), body.get("prompt"),
            guess=bool(body.get("guess", False)), trainable_groups=body.get("trainable_groups"), targets=body.get("targets"),
            groups=body.get("groups"), layer_rates=body.get("layer_rates"),
            layer_lr_multipliers=body.get("layer_lr_multipliers"), lora=body.get("lora"),
            adapter_name=body.get("adapter_name"), exclude=body.get("exclude"),
            clip_norm=body.get("clip_norm"), weight_decay=body.get("weight_decay", 0.0),
        )
        return {**res, "state": S.state()}
    return v1_mutation(go)


@app.post("/api/loss")
def loss(body: dict = Body(...)):
    rt = current_runtime()
    if isinstance(rt.model, STATEMOD.StateModel):
        if not isinstance(body, dict):
            raise STATEMOD.StateError("invalid_request", "loss request body must be a JSON object", status=400,
                                      details={"reason": "invalid_request"})
        ws = current_workspace()
        payload = {k: v for k, v in body.items() if k in _STATE_ALLOWED_FIELDS}
        with ws.model_lock:
            with rt.S.lock:
                eng = _state_engine_for(rt)
                out = eng.inspect(payload)
        loss_obj = out.get("loss")
        if loss_obj is None:
            return {"error": "need at least 2 tokens", "result": out,
                    "model_revision": int(rt.model_revision), "state_revision": int(rt.S.revision)}
        losses = [p["loss"] for p in loss_obj["per_position"]]
        return {
            "ok": True, "schema": STATEMOD.STATE_SCHEMA, "version": STATEMOD.STATE_VERSION,
            "mode": out["mode"], "tokens": [t.get("text", "") for t in out["tokens"]],
            "losses": losses, "mean": loss_obj["mean"],
            "selected_positions": loss_obj["selection"]["selected_positions"],
            "selected_count": loss_obj["selection"]["selected_count"],
            "loss_detail": loss_obj, "result": out,
            "model_revision": int(rt.model_revision), "state_revision": int(rt.S.revision),
            "labels": {
                "loss": "causal next-token or explicit-label loss computed in Python/PyTorch from state-space logits",
                "selection": "selected positions are explicit via loss_positions",
            },
        }
    if isinstance(rt.model, CROSSMOD.CrossModel):
        if not isinstance(body, dict):
            raise CROSSMOD.CrossError("invalid_request", "loss request body must be a JSON object", status=400,
                                      details={"reason": "invalid_request"})
        ws = current_workspace()
        payload = dict(body)
        if "source_text" not in payload and "source_ids" not in payload:
            payload["source_text"] = payload.get("text", "")
        with ws.model_lock:
            with rt.S.lock:
                eng = _cross_engine_for(rt)
                out = eng.inspect(payload)
        loss_obj = out["loss"]
        token_src = out["source"]["tokens"] if (out.get("target") is None or out["mode"] == "encoder") else out["target"]["tokens"]
        losses = [p["loss"] for p in loss_obj["per_position"]]
        return {
            "ok": True, "schema": CROSSMOD.CROSS_SCHEMA, "version": CROSSMOD.CROSS_VERSION,
            "mode": out["mode"], "tokens": [t.get("text", "") for t in token_src],
            "losses": losses, "mean": loss_obj["mean"],
            "selected_positions": loss_obj["selection"]["selected_positions"],
            "selected_count": loss_obj["selection"]["selected_count"],
            "loss_detail": loss_obj, "result": out,
            "model_revision": int(rt.model_revision), "state_revision": int(rt.S.revision),
            "labels": {
                "loss": "masked loss uses only selected positions; computed in Python/PyTorch",
                "selection": "selected positions are explicit; use loss_selection/loss_positions in /api/cross/inspect",
            },
        }
    ids = tok.encode(body["text"])
    if len(ids) < 2:
        return {"error": "need at least 2 tokens"}
    l = locked(lambda: Wt.token_losses(ids))
    return {"tokens": [tok.text(i) for i in ids], "losses": l, "mean": sum(l) / len(l)}


# ------------------------------------------------------------ v2 live control
@app.post("/api/control/start")
def control_start(req: StartRequest):
    rt = current_runtime()
    if isinstance(rt.model, STATEMOD.StateModel):
        raise STATEMOD.StateError(
            "unsupported_action",
            "legacy causal control is unavailable for state-space / hybrid models; use /api/state/step for explicit recurrent-memory stepping",
            status=409,
            details={"reason": "use_state_step", "mode": rt.model.arch_mode,
                     "valid_endpoints": ["/api/state/step", "/api/state/inspect", "/api/state/replay"],
                     "routed_via": "recurrent_memory.stepping"},
        )
    if isinstance(rt.model, CROSSMOD.CrossModel):
        mode = rt.model.arch_mode
        raise CROSSMOD.CrossError(
            "unsupported_action",
            ("encoder-only models are bidirectional and do not support causal generation or decoder stepping" if mode == "encoder"
             else "use /api/cross/step for encoder-decoder operations; legacy causal generation cannot supply source memory"),
            status=409, details={"reason": "causal_generation_disabled" if mode == "encoder" else "use_cross_step",
                                 "mode": mode, "valid_endpoints": ["/api/cross/step", "/api/cross/inspect"]},
        )
    return control_result(ctl.start(req))


@app.post("/api/control/status")
def control_status(req: StatusRequest):
    return control_result(ctl.status(req))


@app.post("/api/control/step")
def control_step(req: StepRequest):
    return control_result(ctl.step(req))


@app.post("/api/control/pause")
def control_pause(req: PauseRequest):
    return control_result(ctl.pause(req))


@app.post("/api/control/cancel")
def control_cancel(req: CancelRequest):
    return control_result(ctl.cancel(req))


@app.post("/api/control/close")
def control_close(req: CloseRequest):
    return control_result(ctl.close(req))


@app.post("/api/control/history")
def control_history(req: HistoryRequest):
    return control_result(ctl.history(req))


async def _control_read_async(req, request: Request, worker_fn):
    """Run a read-only tensor inspection in a worker; cancel on disconnect."""
    loop = asyncio.get_running_loop()
    fut: asyncio.Future = loop.create_future()
    cancel_event = threading.Event()

    def worker():
        try:
            res = worker_fn(req, cancel_event)
        except BaseException as exc:  # pragma: no cover - defensive bridge
            try:
                loop.call_soon_threadsafe(_resolve_future, fut, None, exc)
            except RuntimeError:
                pass
        else:
            try:
                loop.call_soon_threadsafe(_resolve_future, fut, res)
            except RuntimeError:
                pass

    ctx = contextvars.copy_context()
    thread = threading.Thread(target=ctx.run, args=(worker,), name="control-tensor-read", daemon=True)
    thread.start()
    disconnected = False
    while not fut.done():
        if not disconnected:
            try:
                gone = await request.is_disconnected()
            except Exception:
                gone = False
            if gone:
                disconnected = True
                cancel_event.set()
        if fut.done():
            break
        await asyncio.sleep(0.01)
    if disconnected:
        try:
            await asyncio.wait_for(asyncio.shield(fut), timeout=2.0)
        except Exception:
            pass
        message = "tensor inspection client disconnected; isolated recapture cancelled"
        recovery = {
            "action": "retry", "reason": "client_disconnected", "retryable": True, "message": message,
            "state": None, "revision": None, "session_revision": S.revision,
            "cursor": None, "boundary": None, "valid_actions": [], "closed": False,
        }
        return JSONResponse(
            status_code=499,
            content=control_error_body(499, "cancelled", message, recovery),
        )
    exc = fut.exception()
    if exc is not None:
        if isinstance(exc, ControlError):
            return JSONResponse(status_code=exc.status_code, content=exc.body())
        message = f"tensor inspection failed: {type(exc).__name__}: {exc}"
        recovery = {
            "action": "retry", "reason": "internal_error", "retryable": True, "message": message,
            "state": None, "revision": None, "session_revision": S.revision,
            "cursor": None, "boundary": None, "valid_actions": [],
        }
        return JSONResponse(
            status_code=500,
            content=control_error_body(500, "failed", message, recovery),
        )
    return control_result(fut.result())


@app.post("/api/control/tensor/describe")
async def control_tensor_describe(req: TensorDescribeRequest, request: Request):
    return await _control_read_async(req, request, lambda r, _cancel: ctl.tensor_describe(r))


@app.post("/api/control/tensor/slice")
async def control_tensor_slice(req: TensorSliceRequest, request: Request):
    return await _control_read_async(req, request, lambda r, cancel: ctl.tensor_slice(r, cancel_event=cancel))


@app.post("/api/control/tensor/chart")
async def control_tensor_chart(req: TensorChartRequest, request: Request):
    return await _control_read_async(req, request, lambda r, cancel: ctl.tensor_chart(r, cancel_event=cancel))


@app.post("/api/control/volume")
def control_volume(req: VolumeRequest):
    return control_result(ctl.volume(req))


@app.post("/api/control/volume/graph")
def control_volume_graph(req: VolumeGraphRequest):
    return control_result(ctl.volume_graph(req))


@app.post("/api/control/volume/scalar")
def control_volume_scalar(req: VolumeScalarRequest):
    return control_result(ctl.volume_scalar(req))


@app.post("/api/control/volume/compare")
def control_volume_compare(req: VolumeCompareRequest):
    return control_result(ctl.volume_compare(req))


@app.post("/api/control/attention3d")
def control_attention3d(req: Attention3DRequest):
    return control_result(ctl.attention3d(req))


@app.post("/api/control/geometry3d")
def control_geometry3d(req: Geometry3DRequest):
    return control_result(ctl.geometry3d(req))


@app.post("/api/control/geometry3d/basis")
def control_geometry3d_basis(req: Geometry3DBasisRequest):
    return control_result(ctl.geometry3d_basis(req))


@app.post("/api/control/geometry3d/neighbors")
def control_geometry3d_neighbors(req: Geometry3DNeighborsRequest):
    return control_result(ctl.geometry3d_neighbors(req))


@app.post("/api/control/geometry3d/distance")
def control_geometry3d_distance(req: Geometry3DDistanceRequest):
    return control_result(ctl.geometry3d_distance(req))


@app.post("/api/control/geometry3d/search")
def control_geometry3d_search(req: Geometry3DSearchRequest):
    return control_result(ctl.geometry3d_search(req))


@app.post("/api/control/geometry3d/edit/preview")
def control_geometry3d_edit_preview(req: Geometry3DEditPreviewRequest):
    return control_result(ctl.geometry3d_edit_preview(req))


@app.post("/api/control/geometry3d/edit/apply")
def control_geometry3d_edit_apply(req: Geometry3DEditApplyRequest):
    return control_result(ctl.geometry3d_edit_apply(req))


# ------------------------------------- 3D cache and parameter storage (27)
@app.post("/api/control/memory3d")
def control_memory3d(req: Memory3DRequest):
    return control_result(ctl.memory3d(req))


# ---------------------- explicit patching / attribution experiments (28)
@app.post("/api/control/circuits/start")
def control_circuits_start(req: CircuitJobStartRequest):
    return control_result(ctl.circuits_start(req))


@app.post("/api/control/circuits/status")
def control_circuits_status(req: CircuitJobRequest):
    return control_result(ctl.circuits_status(req))


@app.post("/api/control/circuits/cancel")
def control_circuits_cancel(req: CircuitJobRequest):
    return control_result(ctl.circuits_cancel(req))


@app.post("/api/control/circuits/resume")
def control_circuits_resume(req: CircuitJobResumeRequest):
    return control_result(ctl.circuits_resume(req))


# ------------------------------------------- stepped branch search (ticket 29)
@app.post("/api/control/search/start")
def control_search_start(req: SearchJobStartRequest):
    return control_result(ctl.search_start(req))


@app.post("/api/control/search/status")
def control_search_status(req: SearchJobRequest):
    return control_result(ctl.search_status(req))


@app.post("/api/control/search/step")
def control_search_step(req: SearchStepRequest):
    return control_result(ctl.search_step(req))


@app.post("/api/control/search/phase")
def control_search_phase(req: SearchPhaseRequest):
    return control_result(ctl.search_phase(req))


@app.post("/api/control/search/configure")
def control_search_configure(req: SearchConfigureRequest):
    return control_result(ctl.search_configure(req))


@app.post("/api/control/search/restore")
def control_search_restore(req: SearchRestoreRequest):
    return control_result(ctl.search_restore(req))


@app.post("/api/control/search/fork")
def control_search_fork(req: SearchForkRequest):
    return control_result(ctl.search_fork(req))


# ---------------------------------- local experiment records & sweeps (ticket 30)
@app.get("/api/notebook/records")
def notebook_records_list():
    return notebook_manager().list_records()


@app.post("/api/notebook/records/save")
def notebook_records_save(body: dict = Body(...)):
    return notebook_manager().save_record(body)


@app.post("/api/notebook/records/reopen")
def notebook_records_reopen(body: dict = Body(...)):
    return notebook_manager().reopen_record(body)


@app.post("/api/notebook/records/export")
def notebook_records_export(body: dict = Body(...)):
    return notebook_manager().export_manifest(body)


@app.get("/api/notebook/records/{record_id}/manifest")
def notebook_record_manifest(record_id: str, include_prompt: bool = False, include_weights: bool = False):
    out = notebook_manager().export_manifest({
        "record_id": record_id, "include_prompt": bool(include_prompt), "include_weights": bool(include_weights),
    })
    return Response(
        content=out["json_text"],
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{out["filename"]}"'},
    )


@app.post("/api/notebook/records/import")
def notebook_records_import(body: dict = Body(...)):
    return notebook_manager().import_manifest(body)


@app.post("/api/notebook/records/delete")
def notebook_records_delete(body: dict = Body(...)):
    return notebook_manager().delete_record(body)


@app.post("/api/notebook/sweeps/preview")
def notebook_sweeps_preview(body: dict = Body(...)):
    return notebook_manager().sweep_preview(body)


@app.post("/api/notebook/sweeps/start")
def notebook_sweeps_start(body: dict = Body(...)):
    return notebook_manager().sweep_start(body)


@app.post("/api/notebook/sweeps/status")
def notebook_sweeps_status(body: dict = Body(...)):
    return notebook_manager().sweep_status(body)


@app.post("/api/notebook/sweeps/cancel")
def notebook_sweeps_cancel(body: dict = Body(...)):
    return notebook_manager().sweep_cancel(body)


@app.post("/api/notebook/sweeps/resume")
def notebook_sweeps_resume(body: dict = Body(...)):
    return notebook_manager().sweep_resume(body)


@app.post("/api/notebook/sweeps/results")
def notebook_sweeps_results(body: dict = Body(...)):
    return notebook_manager().sweep_results(body)


@app.post("/api/control/edit/preview")
def control_edit_preview(req: EditPreviewRequest):
    return control_result(ctl.edit_preview(req))


@app.post("/api/control/edit/apply")
def control_edit_apply(req: EditApplyRequest):
    return control_result(ctl.edit_apply(req))


@app.post("/api/control/edit/undo")
def control_edit_undo(req: EditUndoRequest):
    return control_result(ctl.edit_undo(req))


@app.post("/api/control/edit/redo")
def control_edit_redo(req: EditRedoRequest):
    return control_result(ctl.edit_redo(req))


@app.post("/api/control/edit/reset")
def control_edit_reset(req: EditResetRequest):
    return control_result(ctl.edit_reset(req))


@app.post("/api/control/edit/step")
def control_edit_step(req: EditStepRequest):
    return control_result(ctl.edit_step(req))


@app.post("/api/control/edit/run")
def control_edit_run(req: EditRunRequest):
    return control_result(ctl.edit_run(req))


@app.post("/api/control/text/preview")
def control_text_preview(req: TextPreviewRequest):
    return control_result(ctl.text_preview(req))


@app.post("/api/control/text/apply")
def control_text_apply(req: TextApplyRequest):
    return control_result(ctl.text_apply(req))


@app.post("/api/control/embedding/preview")
def control_embedding_preview(req: EmbeddingPreviewRequest):
    return control_result(ctl.embedding_preview(req))


@app.post("/api/control/embedding/apply")
def control_embedding_apply(req: EmbeddingApplyRequest):
    return control_result(ctl.embedding_apply(req))


@app.post("/api/control/norm/preview")
def control_norm_preview(req: NormPreviewRequest):
    return control_result(ctl.norm_preview(req))


@app.post("/api/control/norm/apply")
def control_norm_apply(req: NormApplyRequest):
    return control_result(ctl.norm_apply(req))


@app.post("/api/control/qkv/preview")
def control_qkv_preview(req: QkvPreviewRequest):
    return control_result(ctl.qkv_preview(req))


@app.post("/api/control/qkv/apply")
def control_qkv_apply(req: QkvApplyRequest):
    return control_result(ctl.qkv_apply(req))


@app.post("/api/control/position/preview")
def control_position_preview(req: PositionPreviewRequest):
    return control_result(ctl.position_preview(req))


@app.post("/api/control/position/apply")
def control_position_apply(req: PositionApplyRequest):
    return control_result(ctl.position_apply(req))


@app.post("/api/control/scores/preview")
def control_scores_preview(req: ScoresPreviewRequest):
    return control_result(ctl.scores_preview(req))


@app.post("/api/control/scores/apply")
def control_scores_apply(req: ScoresApplyRequest):
    return control_result(ctl.scores_apply(req))


@app.post("/api/control/mix/preview")
def control_mix_preview(req: MixPreviewRequest):
    return control_result(ctl.mix_preview(req))


@app.post("/api/control/mix/apply")
def control_mix_apply(req: MixApplyRequest):
    return control_result(ctl.mix_apply(req))


@app.post("/api/control/mlp/preview")
def control_mlp_preview(req: MlpPreviewRequest):
    return control_result(ctl.mlp_preview(req))


@app.post("/api/control/mlp/apply")
def control_mlp_apply(req: MlpApplyRequest):
    return control_result(ctl.mlp_apply(req))


@app.post("/api/control/readout/preview")
def control_readout_preview(req: ReadoutPreviewRequest):
    return control_result(ctl.readout_preview(req))


@app.post("/api/control/readout/apply")
def control_readout_apply(req: ReadoutApplyRequest):
    return control_result(ctl.readout_apply(req))


@app.post("/api/control/sampling/preview")
def control_sampling_preview(req: SamplingPreviewRequest):
    return control_result(ctl.sampling_preview(req))


@app.post("/api/control/sampling/apply")
def control_sampling_apply(req: SamplingApplyRequest):
    return control_result(ctl.sampling_apply(req))


@app.post("/api/control/sampling/apply-next")
def control_sampling_apply_next(req: SamplingApplyNextRequest):
    return control_result(ctl.sampling_apply_next(req))


@app.post("/api/control/sampling/restore-live")
def control_sampling_restore_live(req: SamplingRestoreLiveRequest):
    return control_result(ctl.sampling_restore_live(req))


@app.post("/api/control/cache/preview")
def control_cache_preview(req: CachePreviewRequest):
    return control_result(ctl.cache_preview(req))


@app.post("/api/control/cache/apply")
def control_cache_apply(req: CacheApplyRequest):
    return control_result(ctl.cache_apply(req))


@app.post("/api/control/weights/preview")
def control_weights_preview(req: WeightsPreviewRequest):
    return control_result(ctl.weights_preview(req))


@app.post("/api/control/weights/apply")
def control_weights_apply(req: WeightsApplyRequest):
    return control_result(ctl.weights_apply(req))


@app.post("/api/control/surgery/preview")
def control_surgery_preview(req: SurgeryPreviewRequest):
    return control_result(ctl.surgery_preview(req))


@app.post("/api/control/surgery/apply")
def control_surgery_apply(req: SurgeryApplyRequest):
    return control_result(ctl.surgery_apply(req))


@app.post("/api/control/bookmark")
def control_bookmark(req: BookmarkRequest):
    return control_result(ctl.bookmark(req))


@app.post("/api/control/breakpoint")
def control_breakpoint(req: BreakpointRequest):
    return control_result(ctl.breakpoint(req))


@app.post("/api/control/branch")
def control_branch(req: BranchRequest):
    return control_result(ctl.branch(req))


@app.post("/api/control/branch/resume")
def control_branch_resume(req: BranchResumeRequest):
    return control_result(ctl.resume_branch(req))


def _resolve_future(fut: asyncio.Future, value=None, exc: BaseException | None = None):
    if fut.done():
        return
    if exc is not None:
        fut.set_exception(exc)
    else:
        fut.set_result(value)


@app.post("/api/control/run-until")
async def control_run_until(req: RunUntilRequest, request: Request):
    loop = asyncio.get_running_loop()
    fut: asyncio.Future = loop.create_future()

    def worker():
        try:
            res = ctl.run_until(req)
        except BaseException as exc:  # pragma: no cover - defensive bridge
            try:
                loop.call_soon_threadsafe(_resolve_future, fut, None, exc)
            except RuntimeError:
                pass
        else:
            try:
                loop.call_soon_threadsafe(_resolve_future, fut, res)
            except RuntimeError:
                pass

    ctx = contextvars.copy_context()
    thread = threading.Thread(target=ctx.run, args=(worker,), name="control-run-until", daemon=True)
    thread.start()
    disconnected = False
    while not fut.done():
        if not disconnected:
            try:
                gone = await request.is_disconnected()
            except Exception:
                gone = False
            if gone:
                disconnected = True
                try:
                    ctl.disconnect_command(req.control_id, req.owner_capability, req.command_id)
                except Exception:
                    pass
        if fut.done():
            break
        await asyncio.sleep(0.01)
    if fut.done():
        exc = fut.exception()
        if exc is not None:
            if isinstance(exc, ControlError):
                return JSONResponse(status_code=exc.status_code, content=exc.body())
            message = f"control run-until failed: {type(exc).__name__}: {exc}"
            recovery = {
                "action": "retry", "reason": "internal_error", "retryable": True, "message": message,
                "state": None, "revision": None, "session_revision": S.revision,
                "cursor": None, "boundary": None, "valid_actions": [],
            }
            return JSONResponse(
                status_code=500,
                content={"ok": False, "detail": message, "error": {"code": "failed", "message": message, "status": 500, "recovery": recovery}},
            )
        return control_result(fut.result())
    # Client gone: disconnect_command cancelled and cleaned up; let the worker exit.
    try:
        await asyncio.wait_for(asyncio.shield(fut), timeout=2.0)
    except Exception:
        pass
    message = "run-until client disconnected; control cleaned up"
    recovery = {
        "action": "start_new", "reason": "client_disconnected", "retryable": False, "message": message,
        "state": None, "revision": None, "session_revision": S.revision,
        "cursor": None, "boundary": None, "valid_actions": [],
    }
    return JSONResponse(
        status_code=499,
        content={"ok": False, "detail": message, "error": {"code": "cancelled", "message": message, "status": 499, "recovery": recovery}},
    )


@app.post("/api/control/seek")
async def control_seek(req: SeekRequest, request: Request):
    loop = asyncio.get_running_loop()
    fut: asyncio.Future = loop.create_future()

    def worker():
        try:
            res = ctl.seek(req)
        except BaseException as exc:  # pragma: no cover - defensive bridge
            try:
                loop.call_soon_threadsafe(_resolve_future, fut, None, exc)
            except RuntimeError:
                pass
        else:
            try:
                loop.call_soon_threadsafe(_resolve_future, fut, res)
            except RuntimeError:
                pass

    ctx = contextvars.copy_context()
    thread = threading.Thread(target=ctx.run, args=(worker,), name="control-seek", daemon=True)
    thread.start()
    disconnected = False
    while not fut.done():
        if not disconnected:
            try:
                gone = await request.is_disconnected()
            except Exception:
                gone = False
            if gone:
                disconnected = True
                try:
                    ctl.disconnect_command(req.control_id, req.owner_capability, req.command_id)
                except Exception:
                    pass
        if fut.done():
            break
        await asyncio.sleep(0.01)
    if fut.done():
        exc = fut.exception()
        if exc is not None:
            if isinstance(exc, ControlError):
                return JSONResponse(status_code=exc.status_code, content=exc.body())
            message = f"control seek failed: {type(exc).__name__}: {exc}"
            recovery = {
                "action": "retry", "reason": "internal_error", "retryable": True, "message": message,
                "state": None, "revision": None, "session_revision": S.revision,
                "cursor": None, "boundary": None, "valid_actions": [],
            }
            return JSONResponse(
                status_code=500,
                content=control_error_body(500, "failed", message, recovery),
            )
        return control_result(fut.result())
    try:
        await asyncio.wait_for(asyncio.shield(fut), timeout=2.0)
    except Exception:
        pass
    message = "seek client disconnected; replay discarded and control cancelled"
    recovery = {
        "action": "start_new", "reason": "client_disconnected", "retryable": False, "message": message,
        "state": None, "revision": None, "session_revision": S.revision,
        "cursor": None, "boundary": None, "valid_actions": [],
    }
    return JSONResponse(
        status_code=499,
        content=control_error_body(499, "cancelled", message, recovery),
    )


# ------------------------------------- ticket 52 speculative decoding
def _spec_bind(ws: WorkspaceState, out: dict[str, Any]) -> dict[str, Any]:
    rt = ws.runtime
    out["workspace_id"] = ws.id
    out["model_revision"] = int(getattr(rt, "model_revision", 0) or 0)
    out["model_id"] = getattr(rt, "model_id", None)
    return out


def _spec_catalog(ws: WorkspaceState) -> list[dict[str, Any]]:
    try:
        return list(_catalog_payload(ws).get("models") or [])
    except Exception:
        return []


def _spec_loader(ws: WorkspaceState):
    return lambda model_id: _load_model_from_workspace_dir(ws.workspace_dir, model_id)


def _spec_dict(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise SPECMOD.SpeculateError("invalid_request", "request body must be a JSON object",
                                     status=400, reason="invalid_request")
    return body


@app.get("/api/speculate/state")
def speculate_state():
    ws = current_workspace()
    with ws.model_lock:
        catalog = _spec_catalog(ws)
        out = SPECMOD.get_manager(ws).state(ws, catalog=catalog)
    return _spec_bind(ws, out)


@app.get("/api/speculate/definitions")
def speculate_definitions(download: int = 0):
    payload = SPECMOD.definitions_payload()
    if download:
        return JSONResponse(payload, headers={
            "Content-Disposition": 'attachment; filename="glassbox-v2-speculate-definitions.json"',
            "Cache-Control": "no-store",
        })
    return payload


@app.post("/api/speculate/start")
def speculate_start(body: dict = Body(default={})):
    body = _spec_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        catalog = _spec_catalog(ws)
        mgr = SPECMOD.get_manager(ws)
        started = mgr.start(ws, body, catalog=catalog, loader=_spec_loader(ws))
        out = mgr.state(ws, catalog=catalog)
        out["started"] = True
        out["draft_load"] = copy.deepcopy(started.get("draft_load"))
        out["engine"] = started
    return _spec_bind(ws, out)


@app.post("/api/speculate/step")
def speculate_step(body: dict = Body(default={})):
    body = _spec_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        catalog = _spec_catalog(ws)
        mgr = SPECMOD.get_manager(ws)
        step_out = mgr.step(ws, body)
        out = mgr.state(ws, catalog=catalog)
        out["engine"] = step_out
        out["step_result"] = copy.deepcopy(step_out.get("step_result"))
    return _spec_bind(ws, out)


@app.post("/api/speculate/run")
def speculate_run(body: dict = Body(default={})):
    body = _spec_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        catalog = _spec_catalog(ws)
        mgr = SPECMOD.get_manager(ws)
        run_out = mgr.run(ws, body)
        out = mgr.state(ws, catalog=catalog)
        out["engine"] = run_out
        out["run"] = copy.deepcopy(run_out.get("run"))
    return _spec_bind(ws, out)


@app.post("/api/speculate/cancel")
def speculate_cancel(body: dict = Body(default={})):
    body = _spec_dict(body)
    ws = current_workspace()
    mgr = getattr(ws, "speculate_manager", None)
    if mgr is None:
        out = {"cancelled": False, "running": False,
               "note": "no speculative engine is active in this workspace"}
    else:
        out = mgr.request_cancel()
    out["ok"] = True
    return _spec_bind(ws, out)


@app.post("/api/speculate/reset")
def speculate_reset(body: dict = Body(default={})):
    body = _spec_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        catalog = _spec_catalog(ws)
        mgr = SPECMOD.get_manager(ws)
        reset_out = mgr.reset(ws, body)
        out = mgr.state(ws, catalog=catalog)
        out["reset_result"] = copy.deepcopy(reset_out)
    return _spec_bind(ws, out)


@app.post("/api/speculate/parity")
def speculate_parity(body: dict = Body(default={})):
    body = _spec_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        catalog = _spec_catalog(ws)
        mgr = SPECMOD.get_manager(ws)
        parity_out = mgr.parity(ws)
        out = mgr.state(ws, catalog=catalog)
        out["parity"] = copy.deepcopy(parity_out.get("parity"))
        out["engine"] = parity_out.get("engine")
    return _spec_bind(ws, out)


# ------------------------------- ticket 53 constrained decoding + tool exchange
def _struct_bind(ws: WorkspaceState, out: dict[str, Any]) -> dict[str, Any]:
    rt = ws.runtime
    out["workspace_id"] = ws.id
    out["model_revision"] = int(getattr(rt, "model_revision", 0) or 0)
    out["model_id"] = getattr(rt, "model_id", None)
    return out


def _struct_dict(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise STRUCTMOD.StructuredError("invalid_request", "request body must be a JSON object",
                                        status=400, reason="invalid_request")
    return body


@app.get("/api/structured/state")
def structured_state():
    ws = current_workspace()
    with ws.model_lock:
        out = STRUCTMOD.get_manager(ws).state(ws)
    return _struct_bind(ws, out)


@app.get("/api/structured/definitions")
def structured_definitions(download: int = 0):
    payload = STRUCTMOD.definitions_payload()
    if download:
        return JSONResponse(payload, headers={
            "Content-Disposition": 'attachment; filename="glassbox-v2-structured-definitions.json"',
            "Cache-Control": "no-store",
        })
    return payload


@app.post("/api/structured/validate")
def structured_validate(body: dict = Body(default={})):
    body = _struct_dict(body)
    ws = current_workspace()
    out = STRUCTMOD.validate_constraint_payload(body)
    return _struct_bind(ws, out)


@app.post("/api/structured/start")
def structured_start(body: dict = Body(default={})):
    body = _struct_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = STRUCTMOD.get_manager(ws)
        started = mgr.start(ws, body)
        out = mgr.state(ws)
        out["started"] = True
        out["engine"] = started
    return _struct_bind(ws, out)


@app.post("/api/structured/step")
def structured_step(body: dict = Body(default={})):
    body = _struct_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = STRUCTMOD.get_manager(ws)
        step_out = mgr.step(ws, body)
        out = mgr.state(ws)
        out["engine"] = step_out
        out["step_result"] = copy.deepcopy(step_out.get("step_result"))
    return _struct_bind(ws, out)


@app.post("/api/structured/run")
def structured_run(body: dict = Body(default={})):
    body = _struct_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = STRUCTMOD.get_manager(ws)
        run_out = mgr.run(ws, body)
        out = mgr.state(ws)
        out["engine"] = run_out
        out["run"] = copy.deepcopy(run_out.get("run"))
    return _struct_bind(ws, out)


@app.post("/api/structured/undo")
def structured_undo(body: dict = Body(default={})):
    body = _struct_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = STRUCTMOD.get_manager(ws)
        undo_out = mgr.undo(ws, body)
        out = mgr.state(ws)
        out["engine"] = undo_out
        out["undo_result"] = copy.deepcopy(undo_out.get("undo_result"))
    return _struct_bind(ws, out)


@app.post("/api/structured/reset")
def structured_reset(body: dict = Body(default={})):
    body = _struct_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = STRUCTMOD.get_manager(ws)
        reset_out = mgr.reset(ws, body)
        out = mgr.state(ws)
        out["reset_result"] = copy.deepcopy(reset_out)
    return _struct_bind(ws, out)


@app.post("/api/structured/compare")
def structured_compare(body: dict = Body(default={})):
    body = _struct_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = STRUCTMOD.get_manager(ws)
        comp_out = mgr.compare_unconstrained(ws, body)
        out = mgr.state(ws)
        out["comparison"] = copy.deepcopy(comp_out)
    return _struct_bind(ws, out)


@app.get("/api/structured/tool/state")
def structured_tool_state():
    ws = current_workspace()
    with ws.model_lock:
        mgr = STRUCTMOD.get_manager(ws)
        out = mgr.state(ws)
    return _struct_bind(ws, out)


@app.post("/api/structured/tool/start")
def structured_tool_start(body: dict = Body(default={})):
    body = _struct_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = STRUCTMOD.get_manager(ws)
        started = mgr.tool_start(ws, body)
        out = mgr.state(ws)
        out["started"] = True
        out["exchange"] = started
    return _struct_bind(ws, out)


@app.post("/api/structured/tool/step")
def structured_tool_step(body: dict = Body(default={})):
    body = _struct_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = STRUCTMOD.get_manager(ws)
        res = mgr.tool_step(ws, body)
        out = mgr.state(ws)
        out["tool_result"] = copy.deepcopy(res)
        out["step_result"] = copy.deepcopy(res.get("step_result"))
    return _struct_bind(ws, out)


@app.post("/api/structured/tool/run")
def structured_tool_run(body: dict = Body(default={})):
    body = _struct_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = STRUCTMOD.get_manager(ws)
        res = mgr.tool_run(ws, body)
        out = mgr.state(ws)
        out["tool_result"] = copy.deepcopy(res)
        out["run"] = copy.deepcopy(res.get("run"))
    return _struct_bind(ws, out)


@app.post("/api/structured/tool/define")
def structured_tool_define(body: dict = Body(default={})):
    body = _struct_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = STRUCTMOD.get_manager(ws)
        res = mgr.tool_define(ws, body)
        out = mgr.state(ws)
        out["tool_result"] = copy.deepcopy(res)
    return _struct_bind(ws, out)


@app.post("/api/structured/tool/arguments")
def structured_tool_arguments(body: dict = Body(default={})):
    body = _struct_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = STRUCTMOD.get_manager(ws)
        res = mgr.tool_arguments(ws, body)
        out = mgr.state(ws)
        out["tool_result"] = copy.deepcopy(res)
    return _struct_bind(ws, out)


@app.post("/api/structured/tool/serialize_call")
def structured_tool_serialize_call(body: dict = Body(default={})):
    body = _struct_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = STRUCTMOD.get_manager(ws)
        res = mgr.tool_serialize_call(ws, body)
        out = mgr.state(ws)
        out["tool_result"] = copy.deepcopy(res)
    return _struct_bind(ws, out)


@app.post("/api/structured/tool/result")
def structured_tool_result(body: dict = Body(default={})):
    body = _struct_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = STRUCTMOD.get_manager(ws)
        res = mgr.tool_result(ws, body)
        out = mgr.state(ws)
        out["tool_result"] = copy.deepcopy(res)
    return _struct_bind(ws, out)


@app.post("/api/structured/tool/continue")
def structured_tool_continue(body: dict = Body(default={})):
    body = _struct_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = STRUCTMOD.get_manager(ws)
        res = mgr.tool_continue(ws, body)
        out = mgr.state(ws)
        out["tool_result"] = copy.deepcopy(res)
    return _struct_bind(ws, out)


@app.post("/api/structured/tool/undo")
def structured_tool_undo(body: dict = Body(default={})):
    body = _struct_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = STRUCTMOD.get_manager(ws)
        res = mgr.tool_undo(ws, body)
        out = mgr.state(ws)
        out["tool_result"] = copy.deepcopy(res)
    return _struct_bind(ws, out)


@app.post("/api/structured/tool/reset")
def structured_tool_reset(body: dict = Body(default={})):
    body = _struct_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = STRUCTMOD.get_manager(ws)
        res = mgr.tool_reset(ws, body)
        out = mgr.state(ws)
        out["tool_result"] = copy.deepcopy(res)
    return _struct_bind(ws, out)


# ------------------------------- ticket 54 local document retrieval + prompts
def _retr_bind(ws: WorkspaceState, out: dict[str, Any]) -> dict[str, Any]:
    rt = ws.runtime
    out["workspace_id"] = ws.id
    out["model_revision"] = int(getattr(rt, "model_revision", 0) or 0)
    out["model_id"] = getattr(rt, "model_id", None)
    return out


def _retr_dict(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise RETRIEVALMOD.RetrievalError("invalid_request", "request body must be a JSON object",
                                          status=400, reason="invalid_request")
    return body


@app.get("/api/retrieval/state")
def retrieval_state():
    ws = current_workspace()
    with ws.model_lock:
        out = RETRIEVALMOD.get_manager(ws).state(ws)
    return _retr_bind(ws, out)


@app.get("/api/retrieval/definitions")
def retrieval_definitions(download: int = 0):
    payload = RETRIEVALMOD.definitions_payload()
    if download:
        return JSONResponse(payload, headers={
            "Content-Disposition": 'attachment; filename="glassbox-v2-retrieval-definitions.json"',
            "Cache-Control": "no-store",
        })
    return payload


@app.post("/api/retrieval/index")
def retrieval_index(body: dict = Body(default={})):
    body = _retr_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = RETRIEVALMOD.get_manager(ws)
        res = mgr.index_documents(ws, body)
        out = mgr.state(ws)
        out["built_index"] = copy.deepcopy(out.get("index") or res.get("index"))
    return _retr_bind(ws, out)


@app.post("/api/retrieval/retrieve")
def retrieval_retrieve(body: dict = Body(default={})):
    body = _retr_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = RETRIEVALMOD.get_manager(ws)
        res = mgr.retrieve(ws, body)
        out = mgr.state(ws)
        out["retrieval_result"] = copy.deepcopy(res.get("retrieval") or out.get("retrieval"))
    return _retr_bind(ws, out)


@app.post("/api/retrieval/prompt")
def retrieval_prompt(body: dict = Body(default={})):
    body = _retr_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = RETRIEVALMOD.get_manager(ws)
        res = mgr.prompt_build(ws, body)
        out = mgr.state(ws)
        out["prompt_result"] = copy.deepcopy(res.get("prompt") or out.get("prompt"))
    return _retr_bind(ws, out)


@app.post("/api/retrieval/generate")
def retrieval_generate(body: dict = Body(default={})):
    body = _retr_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = RETRIEVALMOD.get_manager(ws)
        res = mgr.generate(ws, body)
        out = mgr.state(ws)
        out["generation_result"] = copy.deepcopy(res.get("generation") or out.get("generation"))
    return _retr_bind(ws, out)


@app.post("/api/retrieval/score")
def retrieval_score(body: dict = Body(default={})):
    body = _retr_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = RETRIEVALMOD.get_manager(ws)
        res = mgr.score(ws, body)
        out = mgr.state(ws)
        out["score_result"] = copy.deepcopy(res.get("target_measurement") or out.get("target_measurement"))
    return _retr_bind(ws, out)


@app.post("/api/retrieval/attention")
def retrieval_attention(body: dict = Body(default={})):
    body = _retr_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = RETRIEVALMOD.get_manager(ws)
        res = mgr.attention_links(ws, body)
        out = mgr.state(ws)
        out["attention_result"] = copy.deepcopy(res.get("attention") or out.get("attention"))
    return _retr_bind(ws, out)


@app.post("/api/retrieval/reset")
def retrieval_reset(body: dict = Body(default={})):
    body = _retr_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = RETRIEVALMOD.get_manager(ws)
        res = mgr.reset(ws, body)
        out = mgr.state(ws)
        out["reset_result"] = copy.deepcopy(res)
    return _retr_bind(ws, out)


# ------------------------------- ticket 55 tiny local vision-language adapter
def _mm_bind(ws: WorkspaceState, out: dict[str, Any]) -> dict[str, Any]:
    rt = ws.runtime
    out["workspace_id"] = ws.id
    out["model_revision"] = int(getattr(rt, "model_revision", 0) or 0)
    out["model_id"] = getattr(rt, "model_id", None)
    return out


def _mm_dict(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise MULTIMODALMOD.MultimodalError("invalid_request", "request body must be a JSON object",
                                            status=400, reason="invalid_request")
    return body


@app.get("/api/multimodal/state")
def multimodal_state():
    ws = current_workspace()
    with ws.model_lock:
        out = MULTIMODALMOD.get_manager(ws).state(ws)
    return _mm_bind(ws, out)


@app.get("/api/multimodal/definitions")
def multimodal_definitions(download: int = 0):
    payload = MULTIMODALMOD.definitions_payload()
    if download:
        return JSONResponse(payload, headers={
            "Content-Disposition": 'attachment; filename="glassbox-v2-multimodal-definitions.json"',
            "Cache-Control": "no-store",
        })
    return payload


@app.post("/api/multimodal/image")
def multimodal_image(body: dict = Body(default={})):
    body = _mm_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = MULTIMODALMOD.get_manager(ws)
        out = mgr.load_image(ws, body)
    return _mm_bind(ws, out)


@app.post("/api/multimodal/forward")
def multimodal_forward(body: dict = Body(default={})):
    body = _mm_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = MULTIMODALMOD.get_manager(ws)
        res = mgr.forward(ws, body)
        out = mgr.state(ws)
        out["forward_result"] = copy.deepcopy(res)
    return _mm_bind(ws, out)


@app.post("/api/multimodal/train/start")
def multimodal_train_start(body: dict = Body(default={})):
    body = _mm_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = MULTIMODALMOD.get_manager(ws)
        out = mgr.train_reset(ws, body)
    return _mm_bind(ws, out)


@app.post("/api/multimodal/train/step")
def multimodal_train_step(body: dict = Body(default={})):
    body = _mm_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = MULTIMODALMOD.get_manager(ws)
        out = mgr.train_step(ws, body)
    return _mm_bind(ws, out)


@app.post("/api/multimodal/train/run")
def multimodal_train_run(body: dict = Body(default={})):
    body = _mm_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = MULTIMODALMOD.get_manager(ws)
        out = mgr.train_run(ws, body)
    return _mm_bind(ws, out)


@app.post("/api/multimodal/train/pause")
def multimodal_train_pause(body: dict = Body(default={})):
    body = _mm_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = MULTIMODALMOD.get_manager(ws)
        out = mgr.train_pause(ws, body)
    return _mm_bind(ws, out)


@app.post("/api/multimodal/train/resume")
def multimodal_train_resume(body: dict = Body(default={})):
    body = _mm_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = MULTIMODALMOD.get_manager(ws)
        out = mgr.train_resume(ws, body)
    return _mm_bind(ws, out)


@app.post("/api/multimodal/checkpoints/save")
def multimodal_checkpoint_save(body: dict = Body(default={})):
    body = _mm_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = MULTIMODALMOD.get_manager(ws)
        out = mgr.checkpoint_save(ws, body)
    return _mm_bind(ws, out)


@app.post("/api/multimodal/checkpoints/reload")
def multimodal_checkpoint_reload(body: dict = Body(default={})):
    body = _mm_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = MULTIMODALMOD.get_manager(ws)
        out = mgr.checkpoint_reload(ws, body)
    return _mm_bind(ws, out)


@app.post("/api/multimodal/checkpoints/delete")
def multimodal_checkpoint_delete(body: dict = Body(default={})):
    body = _mm_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = MULTIMODALMOD.get_manager(ws)
        out = mgr.checkpoint_delete(ws, body)
    return _mm_bind(ws, out)


@app.post("/api/multimodal/reset")
def multimodal_reset(body: dict = Body(default={})):
    body = _mm_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        mgr = MULTIMODALMOD.get_manager(ws)
        out = mgr.reset(ws, body)
    return _mm_bind(ws, out)


# ------------------------------- ticket 56 runtime profiling, cost & precision
def _rt_bind(ws: WorkspaceState, out: dict[str, Any]) -> dict[str, Any]:
    rt = ws.runtime
    out["workspace_id"] = ws.id
    out["model_revision"] = int(getattr(rt, "model_revision", 0) or 0)
    out["model_id"] = getattr(rt, "model_id", None)
    return out


def _rt_dict(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise RUNTIMEMOD.RuntimeLabError("invalid_request", "request body must be a JSON object",
                                         status=400, reason="invalid_request")
    return body


@app.get("/api/runtime/state")
def runtime_state():
    ws = current_workspace()
    with ws.model_lock:
        out = RUNTIMEMOD.get_manager(ws).state(ws)
    return _rt_bind(ws, out)


@app.get("/api/runtime/definitions")
def runtime_definitions(download: int = 0):
    payload = RUNTIMEMOD.definitions_payload()
    if download:
        return JSONResponse(payload, headers={
            "Content-Disposition": 'attachment; filename="glassbox-v2-runtime-definitions.json"',
            "Cache-Control": "no-store",
        })
    return payload


@app.post("/api/runtime/profile/start")
def runtime_profile_start(body: dict = Body(default={})):
    body = _rt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = RUNTIMEMOD.get_manager(ws)._profile_start(ws, body)
    return _rt_bind(ws, out)


@app.post("/api/runtime/profile/step")
def runtime_profile_step(body: dict = Body(default={})):
    body = _rt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = RUNTIMEMOD.get_manager(ws)._profile_step(ws, body)
    return _rt_bind(ws, out)


@app.post("/api/runtime/profile/run")
def runtime_profile_run(body: dict = Body(default={})):
    body = _rt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = RUNTIMEMOD.get_manager(ws)._profile_run(ws, body)
    return _rt_bind(ws, out)


@app.post("/api/runtime/profile/pause")
def runtime_profile_pause(body: dict = Body(default={})):
    body = _rt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = RUNTIMEMOD.get_manager(ws)._profile_pause(ws, body)
    return _rt_bind(ws, out)


@app.post("/api/runtime/profile/resume")
def runtime_profile_resume(body: dict = Body(default={})):
    body = _rt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = RUNTIMEMOD.get_manager(ws)._profile_resume(ws, body)
    return _rt_bind(ws, out)


@app.post("/api/runtime/profile/stop")
def runtime_profile_stop(body: dict = Body(default={})):
    body = _rt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = RUNTIMEMOD.get_manager(ws)._profile_stop(ws, body)
    return _rt_bind(ws, out)


@app.post("/api/runtime/profile/reset")
def runtime_profile_reset(body: dict = Body(default={})):
    body = _rt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = RUNTIMEMOD.get_manager(ws)._profile_reset(ws, body)
    return _rt_bind(ws, out)


@app.post("/api/runtime/attention/compare")
def runtime_attention_compare(body: dict = Body(default={})):
    body = _rt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = RUNTIMEMOD.get_manager(ws)._attention_compare(ws, body)
    return _rt_bind(ws, out)


@app.post("/api/runtime/cost")
def runtime_cost(body: dict = Body(default={})):
    body = _rt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = RUNTIMEMOD.get_manager(ws)._cost_chart(ws, body)
    return _rt_bind(ws, out)


@app.post("/api/runtime/precision")
def runtime_precision(body: dict = Body(default={})):
    body = _rt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = RUNTIMEMOD.get_manager(ws)._precision_run(ws, body)
    return _rt_bind(ws, out)


@app.post("/api/runtime/reset")
def runtime_reset(body: dict = Body(default={})):
    body = _rt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = RUNTIMEMOD.get_manager(ws)._reset_all(ws, body)
    return _rt_bind(ws, out)


# ------------------------------------- ticket 57 parallel ranks & continuous batch
@app.get("/api/runtime/parallel/definitions")
def runtime_parallel_definitions(download: int = 0):
    payload = RUNTIMEMOD.PARALLELMOD.definitions_payload()
    if download:
        return JSONResponse(payload, headers={
            "Content-Disposition": 'attachment; filename="glassbox-v2-parallel-definitions.json"',
            "Cache-Control": "no-store",
        })
    return payload


@app.post("/api/runtime/parallel/run")
def runtime_parallel_run(body: dict = Body(default={})):
    body = _rt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = RUNTIMEMOD.get_manager(ws)._parallel_run(ws, body)
    return _rt_bind(ws, out)


@app.post("/api/runtime/batch/reset")
def runtime_batch_reset(body: dict = Body(default={})):
    body = _rt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = RUNTIMEMOD.get_manager(ws)._batch_reset(ws, body)
    return _rt_bind(ws, out)


@app.post("/api/runtime/batch/request")
def runtime_batch_request(body: dict = Body(default={})):
    body = _rt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = RUNTIMEMOD.get_manager(ws)._batch_request(ws, body)
    return _rt_bind(ws, out)


@app.post("/api/runtime/batch/step")
def runtime_batch_step(body: dict = Body(default={})):
    body = _rt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = RUNTIMEMOD.get_manager(ws)._batch_step(ws, body)
    return _rt_bind(ws, out)


@app.post("/api/runtime/batch/run")
def runtime_batch_run(body: dict = Body(default={})):
    body = _rt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = RUNTIMEMOD.get_manager(ws)._batch_run(ws, body)
    return _rt_bind(ws, out)


@app.post("/api/runtime/batch/barrier")
def runtime_batch_barrier(body: dict = Body(default={})):
    body = _rt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = RUNTIMEMOD.get_manager(ws)._batch_barrier(ws, body)
    return _rt_bind(ws, out)


@app.post("/api/runtime/batch/cancel")
def runtime_batch_cancel(body: dict = Body(default={})):
    body = _rt_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = RUNTIMEMOD.get_manager(ws)._batch_cancel(ws, body)
    return _rt_bind(ws, out)


# --------------------------------- ticket 58 sparse features and linear probes
def _features_bind(ws: WorkspaceState, out: dict[str, Any]) -> dict[str, Any]:
    rt = ws.runtime
    out["workspace_id"] = ws.id
    out["model_revision"] = int(getattr(rt, "model_revision", 0) or 0)
    out["model_id"] = getattr(rt, "model_id", None)
    return out


def _features_dict(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise FEATURESMOD.FeatureError("invalid_request", "request body must be a JSON object",
                                       status=400, reason="invalid_request")
    return body


@app.get("/api/features/state")
def features_state():
    ws = current_workspace()
    with ws.model_lock:
        out = FEATURESMOD.get_manager(ws).state(ws)
    return _features_bind(ws, out)


@app.get("/api/features/definitions")
def features_definitions(download: int = 0):
    payload = FEATURESMOD.definitions_payload()
    if download:
        return Response(content=FEATURESMOD._canonical_json(payload), media_type="application/json", headers={
            "Content-Disposition": 'attachment; filename="glassbox-v2-features-definitions.json"',
            "Cache-Control": "no-store",
        })
    return payload


@app.post("/api/features/capture")
def features_capture(body: dict = Body(default={})):
    body = _features_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = FEATURESMOD.get_manager(ws).capture_activation(ws, body)
    return _features_bind(ws, out)


@app.post("/api/features/fit")
def features_fit(body: dict = Body(default={})):
    body = _features_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = FEATURESMOD.get_manager(ws).fit(ws, body)
    return _features_bind(ws, out)


@app.post("/api/features/select")
def features_select(body: dict = Body(default={})):
    body = _features_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = FEATURESMOD.get_manager(ws).select(ws, body)
    return _features_bind(ws, out)


@app.post("/api/features/hypothesis")
def features_hypothesis(body: dict = Body(default={})):
    body = _features_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = FEATURESMOD.get_manager(ws).set_hypothesis(ws, body)
    return _features_bind(ws, out)


@app.post("/api/features/steer")
def features_steer(body: dict = Body(default={})):
    body = _features_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = FEATURESMOD.get_manager(ws).steer(ws, body)
    return _features_bind(ws, out)


@app.post("/api/features/reset")
def features_reset(body: dict = Body(default={})):
    body = _features_dict(body)
    ws = current_workspace()
    with ws.model_lock:
        out = FEATURESMOD.get_manager(ws).reset(ws, body)
    return _features_bind(ws, out)


@app.get("/api/features/export")
def features_export(download: int = 0):
    ws = current_workspace()
    with ws.model_lock:
        payload = FEATURESMOD.get_manager(ws).export_payload(ws)
    headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
    if download:
        headers["Content-Disposition"] = 'attachment; filename="glassbox-v2-features-export.json"'
    return Response(content=FEATURESMOD._canonical_json(payload), media_type="application/json", headers=headers)


# ------------------------------------- ticket 59 teachable lessons / challenges
def _lessons_bind(ws: WorkspaceState, out: dict[str, Any]) -> dict[str, Any]:
    rt = ws.runtime
    out["workspace_id"] = ws.id
    out["model_revision"] = int(getattr(rt, "model_revision", 0) or 0)
    out["model_id"] = getattr(rt, "model_id", None)
    return out


def _lessons_dict(body: Any) -> dict[str, Any]:
    if body is None:
        return {}
    if not isinstance(body, dict):
        raise LESSONSMOD.LessonError("invalid_request", "request body must be a JSON object",
                                     status=400, reason="invalid_request")
    return body


@app.get("/api/lessons/state")
def lessons_state():
    ws = current_workspace()
    def go():
        return LESSONSMOD.get_manager(ws).state(ws)
    # Same lock order as v1_mutation (S.lock first) so concurrent lesson state reads
    # and lesson mutations can never deadlock each other.
    return _lessons_bind(ws, locked(go))


@app.get("/api/lessons/definitions")
def lessons_definitions(download: int = 0):
    payload = LESSONSMOD.definitions_payload()
    if download:
        raw = json.dumps(LESSONSMOD._clean(payload), sort_keys=True, separators=(",", ":"))
        return Response(content=raw, media_type="application/json", headers={
            "Content-Disposition": 'attachment; filename="glassbox-v2-lessons-definitions.json"',
            "Cache-Control": "no-store",
        })
    return payload


@app.post("/api/lessons/start")
def lessons_start(body: dict = Body(default={})):
    body = _lessons_dict(body)
    ws = current_workspace()
    def go():
        out = LESSONSMOD.get_manager(ws).start(ws, body)
        rt = ws.runtime
        if getattr(rt, "S", None) is not None:
            out["state"] = rt.S.state()
        return _lessons_bind(ws, out)
    return v1_mutation(go)


@app.post("/api/lessons/escape")
def lessons_escape(body: dict = Body(default={})):
    body = _lessons_dict(body)
    ws = current_workspace()
    def go():
        out = LESSONSMOD.get_manager(ws).escape(ws, body)
        rt = ws.runtime
        if getattr(rt, "S", None) is not None:
            out["state"] = rt.S.state()
        return _lessons_bind(ws, out)
    return v1_mutation(go)


@app.post("/api/lessons/reset")
def lessons_reset(body: dict = Body(default={})):
    body = _lessons_dict(body)
    ws = current_workspace()
    def go():
        out = LESSONSMOD.get_manager(ws).reset(ws, body)
        rt = ws.runtime
        if getattr(rt, "S", None) is not None:
            out["state"] = rt.S.state()
        return _lessons_bind(ws, out)
    return v1_mutation(go)


@app.post("/api/lessons/skip")
def lessons_skip(body: dict = Body(default={})):
    body = _lessons_dict(body)
    ws = current_workspace()
    def go():
        return _lessons_bind(ws, LESSONSMOD.get_manager(ws).skip(ws, body))
    return v1_mutation(go)


@app.post("/api/lessons/challenge")
def lessons_challenge(body: dict = Body(default={})):
    body = _lessons_dict(body)
    ws = current_workspace()
    def go():
        out = LESSONSMOD.get_manager(ws).challenge(ws, body)
        rt = ws.runtime
        if getattr(rt, "S", None) is not None:
            out["state"] = rt.S.state()
        return _lessons_bind(ws, out)
    return v1_mutation(go)


# ---------------------------------------------------------------- frontend
DIST = Path(os.environ.get("LAB_DIST", str(ROOT / "frontend" / "dist")))


def _dist_file(path: str) -> Path | None:
    """The built frontend file for a URL path, or None.

    ``path`` comes from the URL and may be absolute, contain ".." or name a symlink,
    so it is resolved first and refused unless it is still inside the build.
    """
    try:
        root = DIST.resolve()
        f = (root / path).resolve()
        return f if path and f.is_relative_to(root) and f.is_file() else None
    except (OSError, ValueError):
        return None


if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        # Asset names change with every build, but these names do not. Without this, a browser
        # may keep showing the page from before an update.
        return FileResponse(_dist_file(path) or DIST / "index.html", headers={"Cache-Control": "no-cache"})


def _is_loopback_host(host: str) -> bool:
    h = str(host or "").strip().lower().strip("[]")
    return h in ("localhost", "::1") or h.startswith("127.")


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("LAB_HOST", "127.0.0.1")
    port = int(os.environ.get("LAB_PORT", "8800"))
    if not _is_loopback_host(host) and not ALLOW_LAN:
        print(
            "Refusing to bind to a non-loopback address without explicit opt-in. "
            "Private workspaces default to loopback (127.0.0.1). "
            "For a trusted LAN, set LAB_ALLOW_LAN=1 and LAB_HOST=0.0.0.0 explicitly.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    if not _is_loopback_host(host) and ALLOW_LAN:
        print(
            f"Trusted LAN opt-in active: listening on {host}:{port}. "
            "Same-origin authorization still applies; do not expose beyond a trusted network.",
            file=sys.stderr,
        )
    # Browsers keep an idle connection for up to five minutes. If the server hangs up first, a click sent
    # at that moment is lost ("Failed to fetch"), and browsers do not send a POST a second time.
    uvicorn.run(app, host=host, port=port, timeout_keep_alive=330)
