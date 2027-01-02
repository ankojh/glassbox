// Manual transport controller for the Glassbox v2 Debug workspace.
//
// Every mutation is an explicit command bound to the last acknowledged control
// snapshot (revision + cursor). Commands are idempotent by command_id and keep
// their exact payload so a lost response can be retried without double work.
// Only Run (continuous mode) schedules the next bounded chunk, and only while
// the Debug workspace is mounted and the user has not paused or stopped.
import { api } from "../api";
import { ownText } from "../lib/ownText";
import {
  controlApi,
  type BookmarkRequest,
  type BreakpointPredicate,
  type BreakpointRequest,
  type BranchRequest,
  type BranchResumeRequest,
  type CancelRequest,
  type ControlErrorResponse,
  type ControlHistoryResponse,
  type ControlRecovery,
  type ControlResponse,
  type ControlSnapshot,
  type ControlStartResponse,
  type ControlState,
  type ControlTextApplyResponse,
  type ControlTextPreviewResponse,
  type ControlTextRequest,
  type EditAction,
  type EditApplyRequest,
  type EditCommandResponse,
  type EditComparison,
  type EditPreviewRequest,
  type EditPreviewResponse,
  type EditRedoRequest,
  type EditResetRequest,
  type EditRunRequest,
  type EditScope,
  type EditStepRequest,
  type EditTiming,
  type EditUndoRequest,
  type EditWorkspaceSummary,
  type PauseRequest,
  type RankPredicate,
  type RunUntilRequest,
  type RunUntilTarget,
  type SeekRequest,
  type SliceCell,
  type SliceChartData,
  type SliceChartDrillGroup,
  type SliceChartPoint,
  type SliceChartRequest,
  type SliceChartTraceRequest,
  type SliceReductionOp,
  type StartRequest,
  type StepRequest,
  type StatusRequest,
  type TensorAccessRequest,
  type TensorChartResponse,
  type TensorDescribeRequest,
  type TensorDescribeResponse,
  type TensorReduction,
  type TensorSearch,
  type TensorSelection,
  type TensorSliceRequest,
  type TensorSliceResponse,
  type ThresholdPredicate,
} from "../control";
import {
  EMPTY_DEBUG_EDIT_STATE,
  EMPTY_DEBUG_TEXT_STATE,
  EMPTY_EDIT_DRAFT,
  EMPTY_PREDICATE_DRAFT,
  EMPTY_SLICE_INSPECTOR,
  EMPTY_TENSOR_CHART_STATE,
  EMPTY_TENSOR_TRACE_STATE,
  useLab,
  type ChartBaseline,
  type ChartHistoryTraceGroupBy,
  type ChartHistoryTraceMetric,
  type ChartHistoryTraceSettings,
  type ChartRange,
  type DebugCommandAction,
  type DebugEditDraft,
  type DebugPending,
  type DebugStartConfig,
  type DebugState,
  type LabState,
  type PredicateDraft,
  type SliceAxisDraft,
  type SliceInspectorState,
  type TensorChartState,
  type TensorPin,
  type TensorSelectionScope,
  type TensorTraceState,
} from "../store";

const MAX_HISTORY = 120;
const MAX_LOG = 100;
const ACTIVE_STATES = new Set<ControlState>(["ready", "running", "pause_requested", "paused"]);
const TERMINAL_STATES = new Set<ControlState>(["complete", "cancelled", "failed", "expired"]);

let workspaceMounted = false;
let tickHandle: number | null = null;
let progressInFlight = false;
let statusInFlight = false;
let lastHeartbeatAt = 0;
let restartBusy = false;
let syncInFlight = false;
let v1Epoch = 0;
let cmdSeq = 0;
let historySeq = 0;
let logSeq = 0;
let historyInFlight = false;
let historyPendingRefresh = false;
let historyTimer: number | null = null;
let lastHistoryKey = "";
let sliceDescriptorSeq = 0;
let sliceApplySeq = 0;
let sliceSearchSeq = 0;
let sliceCsvSeq = 0;
let sliceChartSeq = 0;
let sliceChartDrillSeq = 0;
let sliceTraceSeq = 0;
let sliceDescriptorAbort: AbortController | null = null;
let sliceApplyAbort: AbortController | null = null;
let sliceSearchAbort: AbortController | null = null;
let sliceCsvAbort: AbortController | null = null;
let sliceChartAbort: AbortController | null = null;
let sliceChartDrillAbort: AbortController | null = null;
let sliceTraceAbort: AbortController | null = null;
let editPreviewTimer: number | null = null;
let editPreviewSeq = 0;
let editPreviewAbort: AbortController | null = null;

const D = () => useLab.getState().debug;
const setD = (patch: Partial<DebugState> | ((prev: DebugState) => Partial<DebugState>)) =>
  useLab.getState().setDebug(patch);

function newCommandId(prefix: string): string {
  cmdSeq += 1;
  let rand = "";
  try {
    if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
      rand = crypto.randomUUID().replace(/-/g, "").slice(0, 16);
    }
  } catch {}
  if (!rand) rand = `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 10)}`;
  return `${prefix}-${rand}-${cmdSeq.toString(36)}`.slice(0, 120);
}

function logLine(kind: DebugState["log"][number]["kind"], text: string) {
  logSeq += 1;
  useLab.getState().setDebug((d) => ({
    log: [...d.log.slice(-(MAX_LOG - 1)), { id: `log-${logSeq}`, at: Date.now(), kind, text }],
    logSeq: d.logSeq + 1,
  }));
}

function pendingAdd(p: DebugPending) {
  setD((d) => ({ pending: { ...d.pending, [p.id]: p } }));
}

function pendingPatch(id: string, patch: Partial<DebugPending>) {
  setD((d) => (d.pending[id] ? { pending: { ...d.pending, [id]: { ...d.pending[id], ...patch } } } : {}));
}

function pendingRemove(id: string) {
  setD((d) => {
    if (!d.pending[id]) return {};
    const next = { ...d.pending };
    delete next[id];
    return { pending: next };
  });
}

function pendingList(d: DebugState = D()): DebugPending[] {
  return Object.values(d.pending);
}

function hasPendingAction(action: DebugPending["action"], status?: DebugPending["status"], d: DebugState = D()) {
  return pendingList(d).some((p) => p.action === action && (!status || p.status === status));
}

function pendingBlocks(d: DebugState = D()): boolean {
  return pendingList(d).length > 0;
}

function sleep(ms: number) {
  return new Promise<void>((resolve) => window.setTimeout(resolve, ms));
}

// ---------------------------------------------------------------- API calls
type CallError =
  | { kind: "control"; code: string; message: string; status: number; recovery?: ControlRecovery; details?: any }
  | { kind: "transport"; message: string; status?: number };

type CallResult<T> = { ok: true; value: T } | { ok: false; err: CallError };

async function callApi<T>(fn: () => Promise<T>): Promise<CallResult<T>> {
  try {
    const value = await fn();
    const anyVal = value as any;
    if (anyVal && typeof anyVal === "object" && anyVal.ok === false) {
      const err = anyVal.error;
      if (err && typeof err === "object") {
        return {
          ok: false,
          err: {
            kind: "control",
            code: String(err.code || "error"),
            message: String(err.message || anyVal.detail || "control request failed"),
            status: Number(err.status || 0),
            recovery: err.recovery as ControlRecovery | undefined,
            details: err.details,
          },
        };
      }
      return {
        ok: false,
        err: { kind: "control", code: "error", message: String(anyVal.detail || "request failed"), status: 0 },
      };
    }
    return { ok: true, value };
  } catch (e: any) {
    const body = e?.data;
    if (body && typeof body === "object" && body.ok === false && body.error && typeof body.error === "object") {
      const err = body.error;
      return {
        ok: false,
        err: {
          kind: "control",
          code: String(err.code || "error"),
          message: String(err.message || body.detail || e?.message || "control request failed"),
          status: Number(err.status || e?.status || 0),
          recovery: err.recovery as ControlRecovery | undefined,
          details: err.details,
        },
      };
    }
    return {
      ok: false,
      err: {
        kind: "transport",
        message: String(e?.message || e || "network error"),
        status: typeof e?.status === "number" ? e.status : undefined,
      },
    };
  }
}

// ------------------------------------------------------------- snapshot rank
function parseCursor(cursor: string | undefined | null): [number, number] {
  const m = /^v1:c(\d+):r(\d+)$/.exec(cursor || "");
  return m ? [Number(m[1]), Number(m[2])] : [0, 0];
}

function compareSnapshots(a: ControlSnapshot, b: ControlSnapshot): number {
  if (a.control_id !== b.control_id) return 0;
  const [ac, ar] = parseCursor(a.cursor);
  const [bc, br] = parseCursor(b.cursor);
  if (ac !== bc) return ac - bc;
  if (ar !== br) return ar - br;
  const as = a.pass?.steps ?? 0;
  const bs = b.pass?.steps ?? 0;
  if (as !== bs) return as - bs;
  return 0;
}

function sameBoundary(a: ControlSnapshot, b: ControlSnapshot): boolean {
  return (
    a.control_id === b.control_id &&
    a.cursor === b.cursor &&
    a.revision === b.revision &&
    a.state === b.state &&
    (a.pass?.steps ?? 0) === (b.pass?.steps ?? 0)
  );
}

function describeStep(snap: ControlSnapshot): string {
  const b = snap.boundary;
  const op = b?.operation ?? "boundary";
  if (snap.state === "complete") return `Step → ${op} (${snap.stop_reason ?? "done"})`;
  return `Step → ${op}`;
}

function describeRun(snap: ControlSnapshot, autoChain: boolean): string {
  const b = snap.boundary;
  const op = b?.operation ?? "?";
  const steps = snap.pass?.steps ?? 0;
  if (snap.state === "complete") return `Run complete · ${snap.stop_reason ?? "done"} · ${steps} steps`;
  if (snap.state === "cancelled") return `Run stopped · ${snap.stop_reason ?? "cancelled"}`;
  if (snap.state === "failed") return `Run failed · ${snap.stop_reason ?? "failed"}`;
  if (snap.state === "expired") return "Run ended · no contact for too long (lease expired)";
  if (snap.stop_reason === "pause_requested") return `Paused at ${op} · ${steps} steps`;
  if (snap.stop_reason === "breakpoint") {
    const hit = snap.history?.last_break_hit;
    return `Breakpoint hit (${hit?.timing ?? "after"}) at ${op}${hit ? ` · hits ${hit.hits}` : ""} · ${steps} steps`;
  }
  if (snap.stop_reason === "breakpoint_before") {
    const hit = snap.history?.last_break_hit;
    return `Breakpoint before ${hit?.operation ?? op} · paused at inputs · hits ${hit?.hits ?? 0}`;
  }
  if (snap.stop_reason === "step_limit") return `${autoChain ? "Run chunk" : "Target run"} paused at step limit · ${steps} steps`;
  if (snap.stop_reason === "target_reached") return `Target reached at ${op} · ${steps} steps`;
  if (snap.stop_reason === "already_at_target") return `Already at target (${op}) · no operation ran`;
  if (snap.stop_reason === "seek") return `Recomputed to ${op} · ${steps} steps`;
  if (snap.stop_reason === "target_invalid") return "Target span did not map to a prompt token";
  return `Run → ${op} · ${snap.state} · ${steps} steps`;
}

function recoveryHint(err: CallError & { kind: "control" }): string {
  const r = err.recovery;
  if (err.code === "stale") return "The server state moved on; refresh status with the new cursor before retrying.";
  if (err.code === "invalid_transition") {
    const state = r?.state ? ` (state ${r.state})` : "";
    return `That action is not valid right now${state}. Check valid actions and the stop reason.`;
  }
  if (err.code === "expired") return "The run ended because it had no contact for too long (its lease expired). Changes you had not applied were dropped. Start a new run to carry on.";
  if (err.code === "busy") return "The model is busy with another Debug run or with generating text. Wait for it to finish or stop it. A run left alone ends by itself.";
  if (err.code === "command_conflict") return "That command id was already used for a different request. Use a new action.";
  if (err.code === "failed") return "The pass failed and staged work was discarded. Restart to try again.";
  if (err.code === "unauthorized" || err.code === "not_found") return "This tab no longer owns the control.";
  if (err.code === "evicted") return "That history point fell outside the bounded index/checkpoints. Choose an event at or after the replay floor shown in the eviction cost.";
  if (err.code === "event_not_recorded") return "No recorded event with that index exists yet.";
  if (err.code === "incompatible_revision" || err.code === "missing_weights") return "Replay was invalidated because the model weights, knobs or tokenizer changed. Recorded snapshots stay readable; live state was not modified.";
  if (err.code === "replay_mismatch" || err.code === "replay_failed") return "Recomputation diverged from the recorded event fingerprint; live state was left untouched.";
  if (err.code === "invalid_predicate") return "Use only the typed predicate fields (numbers and finite thresholds); expressions are never executed.";
  if (err.code === "not_a_tensor") return "This event is execution metadata, not a tensor; pick a model operation event.";
  if (err.code === "oversized") return "Request exceeds a server byte, element, step or time budget; narrow the axis range/stride or page limit.";
  if (err.code === "timeout") return "Isolated read-only recapture exceeded its time budget; narrow the selection or retry.";
  return r?.message || "";
}

// ------------------------------------------------------------ v1 state sync
function syncV1State(reason: string, controlKey: string) {
  if (syncInFlight) return;
  syncInFlight = true;
  const epoch = v1Epoch;
  api
    .get<LabState>("/state")
    .then((s) => {
      const d = D();
      if (epoch !== v1Epoch || pendingBlocks(d)) return;
      const key = d.snapshot ? `${d.snapshot.control_id}:${d.snapshot.session_revision}` : "";
      if (key !== controlKey) return;
      if (s && typeof s.revision === "number") {
        useLab.getState().setState(s);
        logLine("info", `Live session read again after ${reason} (session revision ${s.revision}).`);
      }
    })
    .catch(() => {})
    .finally(() => {
      syncInFlight = false;
    });
}

// ---------------------------------------------------------- ownership/errors
function setOwnershipLost(message: string, code: string, status: number) {
  const hint = "This tab no longer controls the run. It may have ended, or another run took its place. Forget it here to start a new one.";
  setD({
    ownershipLost: true,
    ownershipMessage: `${code ? `${code}: ` : ""}${message}`,
    transport: "online",
    transportError: null,
    runIntent: false,
    progress: null,
    progressAt: null,
    actionError: {
      code: code || "unauthorized",
      message,
      action: "ownership",
      at: Date.now(),
      hint,
    },
  });
  logLine("error", `Lost ownership of control: ${code || "error"} — ${message}`);
}

function clearPendingForControl(controlId: string | null) {
  setD((d) => {
    if (!controlId) return { pending: {}, progress: null, progressAt: null, runIntent: false };
    return {};
  });
}

function handleStructuredError(err: CallError & { kind: "control" }, action: string, label: string, pendingId?: string) {
  if (pendingId) pendingRemove(pendingId);
  if (err.code === "unauthorized" || err.code === "not_found") {
    setOwnershipLost(err.message, err.code, err.status);
    return;
  }
  const hint = recoveryHint(err);
  setD({
    transport: "online",
    transportError: null,
    actionError: { code: err.code, message: err.message, action, at: Date.now(), recovery: err.recovery, hint, details: err.details },
    notice: null,
    runIntent: false,
    progress: null,
    progressAt: null,
  });
  logLine("error", `${label} rejected (${err.code} ${err.status}): ${err.message}`);
  if (err.code === "stale" || err.code === "expired" || err.code === "invalid_transition") {
    void refreshStatus({ quiet: true, reason: `Recovered after ${err.code}` });
  }
}

function markLost(id: string, message: string, label: string) {
  pendingPatch(id, { status: "lost", error: message });
  setD({
    transport: "lost",
    transportError: message,
    runIntent: false,
    progress: null,
    progressAt: null,
  });
  logLine(
    "error",
    `Transport interrupted during ${label} — response lost (${message}). Command id kept for an idempotent retry.`,
  );
}

// ------------------------------------------------------------ snapshot accept
type AckOptions = {
  action: string;
  commandId?: string;
  label: string;
  replayed?: boolean;
  quiet?: boolean;
  fromStatus?: boolean;
  expectedControlId?: string;
  clearError?: boolean;
  noLog?: boolean;
};

function acceptSnapshot(snap: ControlSnapshot, opts: AckOptions): boolean {
  const d = D();
  if (!snap || !snap.ok) return false;
  if (opts.expectedControlId && snap.control_id !== opts.expectedControlId) return false;
  if (d.snapshot && snap.control_id !== d.snapshot.control_id) {
    logLine("warn", `Ignored snapshot for old control ${snap.control_id}.`);
    return false;
  }
  const cur = d.snapshot;
  if (cur) {
    const cmp = compareSnapshots(snap, cur);
    if (cmp < 0) {
      logLine("warn", `Ignored older acknowledgement (${snap.cursor}, ${snap.pass?.steps ?? 0} steps); keeping ${cur.cursor}.`);
      if (opts.commandId) pendingRemove(opts.commandId);
      return false;
    }
  }
  const same = cur ? sameBoundary(snap, cur) : false;
  let merged: ControlSnapshot = snap;
  if (same && cur) {
    const leaseMs = Math.max(1000, (cur.lease?.seconds || snap.lease?.seconds || 30) * 1000);
    const curRemaining = Math.max(0, (cur.lease?.remaining_ms ?? leaseMs) - Math.max(0, Date.now() - d.leaseSyncedAt));
    const newRemaining = opts.replayed
      ? curRemaining
      : Math.max(0, snap.lease?.remaining_ms ?? curRemaining);
    merged = {
      ...snap,
      lease: {
        seconds: snap.lease?.seconds ?? cur.lease.seconds,
        remaining_ms: Math.min(leaseMs, newRemaining),
      },
    };
  }

  let history = d.history;
  let viewKey = d.viewKey;
  if (!same) {
    historySeq += 1;
    const entry = {
      key: `${snap.control_id}:${snap.cursor}:${snap.pass?.steps ?? 0}:${snap.state}:${historySeq}`,
      action: opts.action,
      label: opts.label,
      snapshot: merged,
      receivedAt: Date.now(),
      replayed: !!opts.replayed,
      commandId: opts.commandId ?? null,
    };
    history = [...history, entry];
    if (history.length > MAX_HISTORY) history = history.slice(-MAX_HISTORY);
    if (viewKey && !history.some((h) => h.key === viewKey)) viewKey = null;
  } else if (history.length > 0) {
    const last = history[history.length - 1];
    if (last && sameBoundary(last.snapshot, merged)) {
      history = [...history.slice(0, -1), { ...last, snapshot: merged, receivedAt: Date.now() }];
    }
  } else if (same) {
    // same snapshot but history is empty (defensive): record it
    historySeq += 1;
    history = [{
      key: `${snap.control_id}:${snap.cursor}:${snap.pass?.steps ?? 0}:${snap.state}:${historySeq}`,
      action: opts.action,
      label: opts.label,
      snapshot: merged,
      receivedAt: Date.now(),
      replayed: !!opts.replayed,
      commandId: opts.commandId ?? null,
    }];
  }

  let pending = d.pending;
  if (opts.commandId) {
    pending = { ...pending };
    delete pending[opts.commandId];
  }
  const remainingPending = Object.keys(pending).length;
  const terminal = TERMINAL_STATES.has(merged.state);

  const patch: Partial<DebugState> = {
    snapshot: merged,
    history,
    viewKey,
    pending,
    transport: "online",
    transportError: null,
    leaseSyncedAt: Date.now(),
    statusSyncedAt: opts.fromStatus ? Date.now() : d.statusSyncedAt,
    ...(merged.history ? { historyMeta: merged.history } : {}),
  };
  if (!opts.quiet) {
    patch.lastAck = {
      action: opts.action,
      at: Date.now(),
      commandId: opts.commandId ?? null,
      replayed: !!opts.replayed,
    };
  }
  if (opts.clearError !== false) {
    patch.actionError = null;
    patch.ownershipLost = false;
    patch.ownershipMessage = null;
  }
  if (opts.fromStatus && opts.clearError !== false) {
    patch.ownershipLost = false;
    patch.ownershipMessage = null;
  }
  if (!opts.fromStatus) {
    patch.progress = null;
    patch.progressAt = null;
  }
  if (terminal) {
    patch.runIntent = false;
    patch.progress = null;
    patch.progressAt = null;
  }
  if (opts.action === "start") {
    patch.runIntent = false;
    patch.runChunks = 0;
    patch.progress = null;
    patch.progressAt = null;
  }
  if (!same && opts.action !== "status") {
    // A fresh command acknowledgement clears any lingering informational notice
    // unless the caller sets a specific one right after.
    patch.notice = null;
  }
  if ((merged as any).edit) {
    const we = (merged as any).edit as EditWorkspaceSummary;
    patch.edit = {
      ...d.edit,
      workspace: we,
      comparison: (we.comparison ?? d.edit.comparison ?? null) as EditComparison | null,
    };
  }
  if ((merged as any).text) {
    patch.text = {
      ...d.text,
      workspace: (merged as any).text,
    };
  }
  setD(patch);
  maybeInvalidateSliceForSnapshot(cur, merged);

  if (!opts.noLog && !opts.quiet) {
    const replayNote = opts.replayed ? " · replayed=true (no new work executed)" : "";
    logLine(terminal ? "ok" : "ok", `${opts.label} · ${merged.state} · rev ${merged.revision} · cursor ${merged.cursor}${replayNote}`);
  }
  if (terminal && !opts.fromStatus) syncV1State(`${merged.state} control`, `${merged.control_id}:${merged.session_revision}`);
  if (merged.history) scheduleHistoryRefresh(merged);
  return true;
}

// ------------------------------------------------------------ event index fetch
function scheduleHistoryRefresh(snap: ControlSnapshot) {
  if (!snap.history) return;
  const key = `${snap.control_id}:${snap.cursor}:${snap.history.events_count}:${snap.history.events_retained}:${snap.history.events_bytes}`;
  if (key === lastHistoryKey) return;
  lastHistoryKey = key;
  if (typeof window === "undefined") return;
  if (historyTimer != null) return;
  historyTimer = window.setTimeout(() => {
    historyTimer = null;
    void refreshEventIndex();
  }, 0);
}

export async function refreshEventIndex(opts?: { manual?: boolean }): Promise<ControlHistoryResponse | null> {
  const d = D();
  const snap = d.snapshot;
  const cap = d.capability;
  if (!snap || !cap || d.ownershipLost) return null;
  if (historyInFlight) {
    historyPendingRefresh = true;
    return null;
  }
  historyInFlight = true;
  const seq = ++historySeq;
  setD({ eventsLoading: true, eventError: null });
  try {
    const req = { control_id: snap.control_id, owner_capability: cap, event_limit: 500 };
    const res = await callApi(() => controlApi.history(req) as Promise<any>);
    if (seq !== historySeq) return null;
    const cur = D();
    if (!cur.snapshot || cur.snapshot.control_id !== snap.control_id) return null;
    if (!res.ok) {
      const err = res.err;
      if (err.kind === "control") {
        if (err.code === "unauthorized" || err.code === "not_found") {
          setOwnershipLost(err.message, err.code, err.status);
          return null;
        }
        setD({
          eventsLoading: false,
          eventError: `${err.code}: ${err.message}`,
          transport: "online",
          ...(opts?.manual
            ? { actionError: { code: err.code, message: err.message, action: "history", at: Date.now(), recovery: err.recovery, hint: recoveryHint(err), details: err.details } }
            : {}),
        });
        logLine("error", `Event index refused (${err.code}): ${err.message}`);
        return null;
      }
      setD({ eventsLoading: false, eventError: `transport: ${err.message}` });
      if (opts?.manual) setD({ transport: "offline", transportError: `Event index failed: ${err.message}` });
      return null;
    }
    const body = res.value as ControlHistoryResponse;
    if (!body || body.ok !== true) {
      setD({ eventsLoading: false, eventError: "malformed history response" });
      return null;
    }
    const events = Array.isArray(body.events) ? body.events : [];
    setD((s) => {
      const prevLast = s.events.length ? s.events[s.events.length - 1].index : null;
      const newLast = events.length ? events[events.length - 1].index : null;
      const followLive = s.selectedEventIndex == null || (prevLast != null && s.selectedEventIndex === prevLast);
      const stillThere = s.selectedEventIndex != null && events.some((e) => e.index === s.selectedEventIndex);
      const selected = followLive ? newLast : stillThere ? s.selectedEventIndex : newLast;
      const patch: Partial<DebugState> = {
        events,
        eventTotal: body.event_total,
        eventFloor: body.event_floor,
        eventEnd: body.event_end,
        eventsLoading: false,
        eventError: null,
        eventFetchedAt: Date.now(),
        historyMeta: body.history ?? s.historyMeta,
        selectedEventIndex: selected,
      };
      if (s.snapshot && s.snapshot.control_id === body.control_id && body.history) {
        patch.snapshot = { ...s.snapshot, history: body.history };
      }
      return patch;
    });
    if (opts?.manual) logLine("ok", `Event index synced · ${events.length} retained event(s) through #${body.event_total - 1} · floor #${body.event_floor}.`);
    return body;
  } finally {
    historyInFlight = false;
    if (historyPendingRefresh) {
      historyPendingRefresh = false;
      if (typeof window !== "undefined") {
        window.setTimeout(() => void refreshEventIndex(), 0);
      }
    }
  }
}

// --------------------------------------------------------------- status sync
export async function refreshStatus(opts?: { manual?: boolean; quiet?: boolean; reason?: string }): Promise<ControlSnapshot | null> {
  const quiet = !!opts?.quiet && !opts?.manual;
  const d = D();
  const snap = d.snapshot;
  const cap = d.capability;
  if (!snap || !cap) {
    if (opts?.manual) setD({ notice: "No live control to sync yet." });
    return null;
  }
  if (statusInFlight) return null;
  statusInFlight = true;
  try {
    const req: StatusRequest = {
      control_id: snap.control_id,
      owner_capability: cap,
      expected_revision: snap.revision,
      cursor: snap.cursor,
      command_id: newCommandId("status"),
    };
    const res = await callApi(() => controlApi.status(req) as Promise<ControlResponse>);
    if (!res.ok) {
      const err = res.err;
      if (err.kind === "control") {
        if (err.code === "unauthorized" || err.code === "not_found") {
          setOwnershipLost(err.message, err.code, err.status);
          return null;
        }
        setD({
          transport: "online",
          transportError: null,
          actionError: opts?.manual
            ? { code: err.code, message: err.message, action: "status", at: Date.now(), recovery: err.recovery, hint: recoveryHint(err) }
            : d.actionError,
        });
        logLine("error", `Status check rejected (${err.code}): ${err.message}`);
        return null;
      }
      if (!quiet) {
        setD({ transport: "offline", transportError: `Status check failed: ${err.message}` });
        logLine("warn", `Status reconnect failed: ${err.message}`);
      }
      return null;
    }
    const body = res.value as ControlSnapshot;
    const accepted = acceptSnapshot(body, {
      action: "status",
      label: opts?.reason || "Status synced",
      quiet,
      fromStatus: true,
      clearError: !quiet || !!opts?.manual,
      noLog: quiet,
    });
    if (accepted && !quiet) {
      const staleNote = body.stale ? " · server reported client cursor was stale and returned the newer snapshot" : "";
      logLine("ok", `Reconnected via status · ${body.state} · rev ${body.revision} · cursor ${body.cursor}${staleNote}`);
    }
    return body;
  } finally {
    statusInFlight = false;
  }
}

export async function reconnectViaStatus() {
  setD({ notice: "Reconnecting via status (read-only; no work is scheduled)…" });
  await refreshStatus({ manual: true, reason: "Reconnect via status" });
}

// ------------------------------------------------------------------ progress
async function pollProgress() {
  if (!workspaceMounted || progressInFlight || statusInFlight) return;
  const d = D();
  const snap = d.snapshot;
  const cap = d.capability;
  if (!snap || !cap || d.ownershipLost) return;
  if (!hasPendingAction("run_until", "inflight", d)) return;
  progressInFlight = true;
  try {
    const res = await callApi(() =>
      controlApi.status({
        control_id: snap.control_id,
        owner_capability: cap,
        expected_revision: snap.revision,
        cursor: snap.cursor,
        command_id: newCommandId("poll"),
      }) as Promise<ControlResponse>,
    );
    if (res.ok) {
      const body = res.value as ControlSnapshot;
      const cur = D();
      if (
        cur.snapshot &&
        body.control_id === cur.snapshot.control_id &&
        hasPendingAction("run_until", "inflight", cur)
      ) {
        setD({ progress: body, progressAt: Date.now() });
      }
    }
  } finally {
    progressInFlight = false;
  }
}

// -------------------------------------------------------------- control base
function controlBase(snap: ControlSnapshot, cap: string) {
  return {
    control_id: snap.control_id,
    owner_capability: cap,
  };
}

function cleanUntil(target: RunUntilTarget): RunUntilTarget {
  const t: any = { ...target };
  for (const k of Object.keys(t)) {
    if (t[k] === null || t[k] === undefined || t[k] === "") delete t[k];
  }
  return t as RunUntilTarget;
}

function clampInt(v: number, min: number, max: number, fallback: number) {
  if (!Number.isFinite(v)) return fallback;
  return Math.max(min, Math.min(max, Math.round(v)));
}

function draftConfig(): DebugStartConfig {
  const d = D();
  return {
    prompt: d.promptDraft,
    promptMode: d.promptMode === "chat" ? "chat" : "raw",
    prefill: d.prefillMode === "serial" ? "serial" : "parallel",
    maxTokens: clampInt(d.maxTokens, 1, 4096, 8),
    maxSteps: clampInt(d.maxSteps, 1, 16384, 2048),
    leaseSeconds: Math.max(1, Math.min(3600, Number.isFinite(d.leaseSeconds) ? d.leaseSeconds : 30)),
  };
}

function configFromSnapshot(snap: ControlSnapshot | null): DebugStartConfig | null {
  if (!snap?.run) return null;
  const compose = snap.run.prompt?.compose as any;
  let prompt = "";
  if (compose?.mode === "raw") prompt = String(compose.raw ?? "");
  else if (compose?.mode === "chat" && Array.isArray(compose.messages)) {
    const user = [...compose.messages].reverse().find((m: any) => m?.role === "user") ?? compose.messages[0];
    prompt = String(user?.content ?? "");
  }
  if (!prompt) return null;
  return {
    prompt,
    promptMode: compose?.mode === "chat" ? "chat" : "raw",
    prefill: snap.run.prefill === "serial" ? "serial" : "parallel",
    maxTokens: clampInt(snap.run.max_tokens ?? 8, 1, 4096, 8),
    maxSteps: clampInt(D().maxSteps, 1, 16384, 2048),
    leaseSeconds: clampInt(snap.lease.seconds ?? D().leaseSeconds, 1, 3600, 30),
  };
}

function beginNewLocal(cfg: DebugStartConfig) {
  historySeq += 1;
  v1Epoch += 1;
  setD({
    snapshot: null,
    capability: null,
    history: [],
    viewKey: null,
    pending: {},
    progress: null,
    progressAt: null,
    ownershipLost: false,
    ownershipMessage: null,
    runIntent: false,
    runChunks: 0,
    actionError: null,
    notice: null,
    lastAck: null,
    statusSyncedAt: null,
    leaseSyncedAt: Date.now(),
    startConfig: cfg,
    promptDraft: cfg.prompt,
    promptMode: cfg.promptMode,
    prefillMode: cfg.prefill,
    maxTokens: cfg.maxTokens,
    maxSteps: cfg.maxSteps,
    leaseSeconds: cfg.leaseSeconds,
    selToken: null,
    selWord: null,
    selOutputToken: null,
    selSamplerStage: null,
    events: [],
    eventTotal: 0,
    eventFloor: 0,
    eventEnd: -1,
    eventsLoading: false,
    eventError: null,
    eventFetchedAt: null,
    historyMeta: null,
    selectedEventIndex: null,
    branchName: "",
    bookmarkLabel: "",
    text: { ...EMPTY_DEBUG_TEXT_STATE },
  });
  lastHistoryKey = "";
  if (historyTimer != null && typeof window !== "undefined") {
    window.clearTimeout(historyTimer);
    historyTimer = null;
  }
  logLine("info", `Preparing control · ${cfg.promptMode} prompt · ${cfg.prefill} prefill · max ${cfg.maxTokens} token(s) · lease ${cfg.leaseSeconds}s.`);
}

// -------------------------------------------------------------- start/restart
async function handleStartSuccess(payload: StartRequest, body: ControlStartResponse) {
  const id = payload.command_id;
  const cfg: DebugStartConfig = {
    prompt: payload.prompt ?? D().promptDraft,
    promptMode: payload.prompt_mode === "chat" ? "chat" : "raw",
    prefill: payload.prefill === "serial" ? "serial" : "parallel",
    maxTokens: clampInt(payload.max_tokens ?? 8, 1, 4096, 8),
    maxSteps: clampInt(D().maxSteps, 1, 16384, 2048),
    leaseSeconds: clampInt(payload.lease_seconds ?? 30, 1, 3600, 30),
  };
  setD({ capability: body.owner_capability, startConfig: cfg, pending: stripPending(D().pending, id) });
  acceptSnapshot(body, {
    action: "start",
    commandId: id,
    label: `Control started · ${cfg.promptMode} · ${cfg.prefill} prefill · max ${cfg.maxTokens} tokens`,
    clearError: true,
  });
  logLine(
    "ok",
    `Start acknowledged · control ${body.control_id} · run ${body.run_id} · revision ${body.revision} · cursor ${body.cursor} · lease ${body.lease.seconds}s.`,
  );
  if (body.command?.replayed) {
    void refreshStatus({ quiet: true, reason: "Confirm replayed start" });
  }
}

function stripPending(map: DebugState["pending"], id: string): DebugState["pending"] {
  if (!map[id]) return map;
  const next = { ...map };
  delete next[id];
  return next;
}

/** With `asIs` the run goes over the text the model holds now, and no prompt is sent that would replace it. */
async function sendStartRequest(cfg: DebugStartConfig, expectedRevision: number, attempt: number, asIs = false): Promise<void> {
  const id = newCommandId("start");
  const payload: StartRequest = {
    command_id: id,
    expected_revision: expectedRevision,
    lease_seconds: cfg.leaseSeconds,
    ...(asIs ? {} : { prompt: cfg.prompt, prompt_mode: cfg.promptMode }),
    generate: true,
    prefill: cfg.prefill,
    max_tokens: cfg.maxTokens,
  };
  pendingAdd({
    id,
    action: "start",
    purpose: `start · ${cfg.promptMode} · ${cfg.prefill} · max ${cfg.maxTokens}`,
    payload: payload as any,
    status: "inflight",
    startedAt: Date.now(),
    attempt,
    baseRevision: expectedRevision,
  });
  setD({ actionError: null, notice: null });
  const res = await callApi(() => controlApi.start(payload) as Promise<ControlResponse>);
  if (res.ok) {
    await handleStartSuccess(payload, res.value as ControlStartResponse);
    return;
  }
  const err = res.err;
  if (err.kind === "transport") {
    markLost(id, err.message, "start");
    return;
  }
  if (err.code === "stale" && attempt < 1) {
    pendingRemove(id);
    logLine("warn", `Start revision ${expectedRevision} was stale; reading the live session again and retrying start.`);
    const sres = await callApi(() => api.get<LabState>("/state"));
    if (!sres.ok) {
      if (sres.err.kind === "transport") {
        setD({ transport: "offline", transportError: `Could not refresh state: ${sres.err.message}` });
        logLine("error", `Start retry aborted: ${sres.err.message}`);
      } else {
        handleStructuredError(sres.err, "start", "refresh state");
      }
      return;
    }
    useLab.getState().setState(sres.value);
    await sendStartRequest(cfg, sres.value.revision, attempt + 1, asIs);
    return;
  }
  handleStructuredError(err, "start", "Start", id);
}

async function startFresh(cfg: DebugStartConfig): Promise<void> {
  if (restartBusy) return;
  if (!cfg.prompt.length) {
    setD({ notice: "Write a text before you start a run." });
    return;
  }
  const startedWithPrevious = !!D().snapshot;
  restartBusy = true;
  try {
    let d = D();
    // 1. Stop an active control first, using its last acknowledged revision/cursor.
    if (d.snapshot && d.capability && ACTIVE_STATES.has(d.snapshot.state) && !d.snapshot.closed) {
      const base = d.snapshot;
      const id = newCommandId("restart-cancel");
      const payload: CancelRequest = {
        ...controlBase(base, d.capability),
        command_id: id,
        expected_revision: base.revision,
        cursor: base.cursor,
      };
      pendingAdd({
        id,
        action: "cancel",
        purpose: "restart · stop current control",
        payload: payload as any,
        status: "inflight",
        startedAt: Date.now(),
        attempt: 0,
        baseRevision: base.revision,
        baseCursor: base.cursor,
      });
      setD({ runIntent: false, actionError: null, notice: null, progress: null, progressAt: null });
      const res = await callApi(() => controlApi.cancel(payload) as Promise<ControlResponse>);
      if (res.ok) {
        const snap = res.value as ControlSnapshot;
        pendingRemove(id);
        acceptSnapshot(snap, {
          action: "cancel",
          commandId: id,
          label: "Stopped current control for restart",
          replayed: !!snap.command?.replayed,
          expectedControlId: payload.control_id,
          quiet: true,
        });
        logLine(
          "info",
          `Stopped current control for restart · ${snap.state} · rev ${snap.revision} · cursor ${snap.cursor}${snap.command?.replayed ? " · replayed=true" : ""}.`,
        );
      } else {
        const err = res.err;
        if (err.kind === "transport") {
          markLost(id, err.message, "restart cancel");
          return;
        }
        if (err.code === "unauthorized" || err.code === "not_found") {
          pendingRemove(id);
          setOwnershipLost(err.message, err.code, err.status);
          return;
        }
        const recState = err.recovery?.state ?? null;
        if (!recState || ACTIVE_STATES.has(recState)) {
          handleStructuredError(err, "cancel", "Stop current control", id);
          return;
        }
        // Control was already terminal/cancelled/expired; safe to continue clearing.
        pendingRemove(id);
        logLine("info", `Current control was already ${recState}; continuing fresh start.`);
      }
    }

    // 2. Clear context and cache so Restart really starts a new pass (old prompt tokens are not reused).
    d = D();
    if (startedWithPrevious && d.snapshot) {
      const clearId = newCommandId("restart-clear");
      pendingAdd({
        id: clearId,
        action: "context_clear",
        purpose: "restart · clear context and cache",
        payload: { op: "clear" },
        status: "inflight",
        startedAt: Date.now(),
        attempt: 0,
      });
      const cres = await callApi(() => api.post<LabState>("/context", { op: "clear" }));
      if (!cres.ok) {
        if (cres.err.kind === "transport") {
          markLost(clearId, cres.err.message, "context clear");
          return;
        }
        handleStructuredError(cres.err, "context_clear", "Clear context", clearId);
        return;
      }
      pendingRemove(clearId);
      v1Epoch += 1;
      useLab.getState().setState(cres.value);
      logLine("info", `Cleared session context and cache for a fresh start (session revision ${cres.value.revision}).`);
    }

    // 3. Fresh session revision for the new control.
    let expected = useLab.getState().state?.revision;
    if (typeof expected !== "number") {
      const sres = await callApi(() => api.get<LabState>("/state"));
      if (!sres.ok) {
        if (sres.err.kind === "transport") {
          setD({ transport: "offline", transportError: `Could not read session revision: ${sres.err.message}` });
          logLine("error", `Start aborted: ${sres.err.message}`);
        } else {
          handleStructuredError(sres.err, "start", "Read session state");
        }
        return;
      }
      useLab.getState().setState(sres.value);
      expected = sres.value.revision;
    }

    // 4. New local control identity; old output is no longer shown as current.
    beginNewLocal(cfg);
    await sendStartRequest(cfg, expected, 0);
  } finally {
    restartBusy = false;
  }
}

// ------------------------------------------------------- search fork -> Debug
export async function adoptControlFromSearchFork(body: any): Promise<boolean> {
  if (!body || !body.control_id || !body.owner_capability) return false;
  const cfg = configFromSnapshot(body as ControlSnapshot) ?? D().startConfig;
  historySeq += 1;
  lastHistoryKey = "";
  if (typeof window !== "undefined" && historyTimer != null) {
    window.clearTimeout(historyTimer);
    historyTimer = null;
  }
  setD((d) => ({
    snapshot: null,
    capability: body.owner_capability as string,
    history: [],
    viewKey: null,
    pending: {},
    progress: null,
    progressAt: null,
    transport: "online",
    transportError: null,
    ownershipLost: false,
    ownershipMessage: null,
    runIntent: false,
    runChunks: 0,
    actionError: null,
    notice: null,
    lastAck: null,
    statusSyncedAt: null,
    leaseSyncedAt: Date.now(),
    startConfig: cfg,
    promptDraft: cfg?.prompt ?? d.promptDraft,
    promptMode: cfg?.promptMode ?? d.promptMode,
    prefillMode: cfg?.prefill ?? d.prefillMode,
    maxTokens: cfg?.maxTokens ?? d.maxTokens,
    maxSteps: cfg?.maxSteps ?? d.maxSteps,
    leaseSeconds: cfg?.leaseSeconds ?? d.leaseSeconds,
    events: [],
    eventTotal: 0,
    eventFloor: 0,
    eventEnd: -1,
    eventsLoading: false,
    eventError: null,
    eventFetchedAt: null,
    historyMeta: null,
    selectedEventIndex: null,
    branchName: "",
    bookmarkLabel: "",
    slice: {
      ...EMPTY_SLICE_INSPECTOR,
      axisDrafts: {},
      order: [],
      reductions: [],
      pins: [],
      chart: {
        ...EMPTY_TENSOR_CHART_STATE,
        trace: { ...EMPTY_TENSOR_TRACE_STATE, fixed: {}, history: { ...EMPTY_TENSOR_TRACE_STATE.history } },
      },
    },
    edit: { ...EMPTY_DEBUG_EDIT_STATE, draft: { ...EMPTY_EDIT_DRAFT } },
    text: { ...EMPTY_DEBUG_TEXT_STATE },
  }));
  const ok = acceptSnapshot(body as ControlSnapshot, {
    action: "search_fork",
    label: `Forked search node ${body.search_fork?.node_id ?? ""} into live Debug`,
    clearError: true,
  });
  if (!ok) return false;
  const meta = body.search_fork || {};
  const liveEvent = body.history?.live_event;
  setD({
    selectedEventIndex: liveEvent != null && liveEvent >= 0 ? liveEvent : null,
    notice: `Forked search node ${meta.node_id ?? "?"} (${(meta.continuation_ids || meta.token_ids || []).length} branch token(s)) into live Debug with isolated cache ${meta.cache_digest ?? "—"} and RNG ${meta.sampler_mode ?? "—"} · ${meta.rng_digest ?? "—"}. The next Step samples/decodes from this branch.`,
  });
  logLine(
    "ok",
    `Search fork adopted · control ${body.control_id} · branch ${body.branch} · node ${meta.node_id ?? "?"} · prompt ${meta.prompt_token_count ?? "?"} tok + branch ${(meta.continuation_ids || meta.token_ids || []).length} tok · rev ${body.revision} · cursor ${body.cursor}${body.command?.replayed ? " · replayed=true" : ""}.`,
  );
  try {
    const sres = await callApi(() => api.get<LabState>("/state"));
    if (sres.ok && sres.value && typeof sres.value.revision === "number") {
      useLab.getState().setState(sres.value);
    }
  } catch {}
  return true;
}

export async function startNewControl() {
  const d = D();
  if (restartBusy || pendingBlocks(d) || d.ownershipLost) return;
  await startFresh(draftConfig());
}

/**
 * For tools outside Debug that look inside a paused run: starts one over the text as it is now, lets the model read
 * all of it, and stops before a token is picked. What the reader set up in Debug stays as it was.
 * Resolves to true once a run is waiting there.
 */
export async function setUpPausedRun(): Promise<boolean> {
  if (restartBusy || pendingBlocks()) return false;
  setD({ settingUp: true });
  try { return await setUp(); } finally { setD({ settingUp: false }); }
}

async function setUp(): Promise<boolean> {
  if (!isControlActiveSnapshot(D().snapshot) || D().ownershipLost) {
    restartBusy = true;
    try {
      const read = await callApi(() => api.get<LabState>("/state"));
      if (!read.ok) {
        setD({ actionError: { code: "transport", message: `Your text could not be read. ${read.err.message}`, action: "start", at: Date.now() } });
        return false;
      }
      useLab.getState().setState(read.value);
      const { compose, revision } = read.value;
      const { promptDraft, promptMode, leaseSeconds } = D();
      const cfg: DebugStartConfig = { ...draftConfig(), prompt: ownText(compose), promptMode: compose.mode === "chat" ? "chat" : "raw", leaseSeconds: Math.max(leaseSeconds, 120) };
      beginNewLocal(cfg);
      setD({ promptDraft, promptMode, leaseSeconds });
      await sendStartRequest(cfg, revision, 0, true);
    } finally {
      restartBusy = false;
    }
  }
  if (!isControlActiveSnapshot(D().snapshot)) return false;
  await sendRunUntil({ kind: "operation", operation: "forward" }, "until the whole text has been read", { autoChain: false });
  return isControlActiveSnapshot(D().snapshot);
}

/** While a tool outside Debug shows a paused run, keep it from ending by itself. Returns a function that stops this. */
export function keepRunAlive(): () => void {
  const timer = window.setInterval(() => {
    const d = D();
    if (document.visibilityState !== "visible" || workspaceMounted || d.ownershipLost || pendingBlocks(d) || !isControlActiveSnapshot(d.snapshot)) return;
    const lease = d.snapshot!.lease, left = (lease?.remaining_ms ?? 0) - (Date.now() - d.leaseSyncedAt);
    if (left < (lease?.seconds ?? 30) * 650) void refreshStatus({ quiet: true, reason: "Lease heartbeat" });
  }, 5000);
  return () => window.clearInterval(timer);
}

export async function restartControl() {
  const d = D();
  if (restartBusy || pendingBlocks(d) || d.ownershipLost || d.viewKey) return;
  const cfg = d.startConfig ?? configFromSnapshot(d.snapshot) ?? draftConfig();
  if (!cfg.prompt.length) {
    setD({ notice: "There is nothing to restart yet. Write a text and press Start." });
    return;
  }
  await startFresh(cfg);
}

// ---------------------------------------------------------------------- step
export async function stepOnce() {
  const d = D();
  const snap = d.snapshot;
  if (!snap || !d.capability || d.ownershipLost || d.viewKey || pendingBlocks(d)) return;
  if (!(snap.state === "ready" || snap.state === "paused") || !snap.valid_actions.includes("step")) return;
  const id = newCommandId("step");
  const payload: StepRequest = {
    ...controlBase(snap, d.capability),
    command_id: id,
    expected_revision: snap.revision,
    cursor: snap.cursor,
  };
  pendingAdd({
    id,
    action: "step",
    purpose: `step · from ${snap.boundary?.operation ?? "ready"}`,
    payload: payload as any,
    status: "inflight",
    startedAt: Date.now(),
    attempt: 0,
    baseRevision: snap.revision,
    baseCursor: snap.cursor,
  });
  setD({ actionError: null, notice: null, transport: d.transport === "offline" ? "online" : d.transport });
  logLine("command", `Step operation → command ${id} at rev ${snap.revision} · cursor ${snap.cursor}.`);
  const res = await callApi(() => controlApi.step(payload) as Promise<ControlResponse>);
  await handleStepResult(id, payload, res);
}

async function handleStepResult(id: string, payload: StepRequest, res: CallResult<ControlResponse>) {
  if (res.ok) {
    const snap = res.value as ControlSnapshot;
    if (snap.control_id !== payload.control_id) {
      pendingRemove(id);
      return;
    }
    const replayed = !!snap.command?.replayed;
    acceptSnapshot(snap, {
      action: "step",
      commandId: id,
      label: describeStep(snap),
      replayed,
      expectedControlId: payload.control_id,
      clearError: true,
    });
    if (replayed) {
      logLine("ok", `Step replay confirmed idempotent · cursor stayed ${snap.cursor} · boundary ${snap.boundary?.operation ?? "?"} (#${snap.pass?.steps ?? 0} steps).`);
    }
    return;
  }
  const err = res.err;
  if (err.kind === "transport") {
    markLost(id, err.message, "step");
    return;
  }
  handleStructuredError(err, "step", "Step operation", id);
}

// ------------------------------------------------------------- run-until/run
async function sendRunUntil(
  until: RunUntilTarget,
  purpose: string,
  opts: { autoChain: boolean; label?: string },
): Promise<void> {
  const d = D();
  const snap = d.snapshot;
  if (!snap || !d.capability || d.ownershipLost || d.viewKey || pendingBlocks(d)) return;
  if (!(snap.state === "ready" || snap.state === "paused") || !snap.valid_actions.includes("run_until")) return;
  const id = newCommandId(opts.autoChain ? "run" : "target");
  const maxSteps = clampInt(d.maxSteps, 1, 16384, 2048);
  const payload: RunUntilRequest = {
    ...controlBase(snap, d.capability),
    command_id: id,
    expected_revision: snap.revision,
    cursor: snap.cursor,
    until: cleanUntil(until),
    max_steps: maxSteps,
  };
  pendingAdd({
    id,
    action: "run_until",
    purpose,
    payload: payload as any,
    status: "inflight",
    startedAt: Date.now(),
    attempt: 0,
    baseRevision: snap.revision,
    baseCursor: snap.cursor,
  });
  setD({
    actionError: null,
    notice: null,
    progress: null,
    progressAt: null,
    ...(opts.autoChain ? { runChunks: d.runChunks + 1 } : {}),
  });
  logLine(
    "command",
    `${opts.autoChain ? "Run" : "Target run"} → command ${id} · until ${JSON.stringify(cleanUntil(until))} · max_steps ${maxSteps} · rev ${snap.revision} · cursor ${snap.cursor}.`,
  );
  const res = await callApi(() => controlApi.runUntil(payload) as Promise<ControlResponse>);
  await handleRunUntilResult(id, payload, res, opts);
}

async function handleRunUntilResult(
  id: string,
  payload: RunUntilRequest,
  res: CallResult<ControlResponse>,
  opts: { autoChain: boolean; label?: string },
) {
  if (res.ok) {
    const snap = res.value as ControlSnapshot;
    if (snap.control_id !== payload.control_id) {
      pendingRemove(id);
      return;
    }
    const replayed = !!snap.command?.replayed;
    const label = describeRun(snap, opts.autoChain);
    const accepted = acceptSnapshot(snap, {
      action: "run_until",
      commandId: id,
      label,
      replayed,
      expectedControlId: payload.control_id,
      clearError: true,
    });
    if (!accepted) return;
    const cur = D();
    if (!cur.snapshot || cur.snapshot.control_id !== snap.control_id) return;
    if (replayed) {
      logLine("ok", `Run-until replay confirmed idempotent · cursor stayed ${snap.cursor}.`);
    }
    if (snap.state === "paused" && (snap.stop_reason === "breakpoint" || snap.stop_reason === "breakpoint_before")) {
      const hit = snap.history?.last_break_hit;
      const rewindErr = hit?.rewind_error;
      const msg = snap.stop_reason === "breakpoint_before"
        ? `Breakpoint “${hit?.label ?? "?"}” matched ${hit?.operation ?? "?"} at event #${hit?.event_index ?? "?"} before execution. Paused at exact inputs (event #${hit?.stopped_event_index ?? "?"}); ${hit?.replayed_steps ?? 0} op(s) recomputed from checkpoint @${hit?.from_checkpoint_event ?? "?"}. Hit count ${hit?.hits ?? 0}.${hit?.skipped_current_once ? " Current event skipped once." : ""}`
        : `Breakpoint “${hit?.label ?? "?"}” hit (${hit?.timing ?? "after"}) at event #${hit?.event_index ?? "?"} ${hit?.operation ?? ""} · hit count ${hit?.hits ?? 0}.${hit?.skipped_current_once ? " Current event skipped once." : ""}${rewindErr ? ` Rewind unavailable (${rewindErr.code}): ${rewindErr.message}` : ""}`;
      setD({ runIntent: false, progress: null, progressAt: null, notice: msg });
      logLine("ok", msg);
      return;
    }
    if (
      snap.state === "paused" &&
      snap.stop_reason === "step_limit" &&
      opts.autoChain &&
      cur.runIntent &&
      workspaceMounted &&
      !cur.ownershipLost &&
      !pendingBlocks(cur)
    ) {
      setD({
        notice: `Bounded run paused at ${cur.snapshot.run?.stats.steps ?? 0} steps (chunk ${cur.runChunks}); continuing Run…`,
      });
      window.setTimeout(() => {
        const dd = D();
        if (
          workspaceMounted &&
          dd.runIntent &&
          !dd.ownershipLost &&
          !pendingBlocks(dd) &&
          dd.snapshot &&
          (dd.snapshot.state === "ready" || dd.snapshot.state === "paused") &&
          dd.snapshot.valid_actions.includes("run_until")
        ) {
          void sendRunUntil({ kind: "complete" }, "Run · bounded chunk", { autoChain: true });
        }
      }, 0);
      return;
    }
    if (snap.state === "paused" && snap.stop_reason === "step_limit") {
      setD({
        runIntent: false,
        notice: `Bounded run paused at the step limit (${snap.pass?.steps ?? 0} total steps). Click Run or the target again to continue from cursor ${snap.cursor}.`,
      });
      return;
    }
    if (snap.state === "paused" && snap.stop_reason === "pause_requested") {
      setD({ runIntent: false, notice: "Paused between two steps. Nothing moves until you press Next step or Run." });
      return;
    }
    if (snap.state === "paused" && snap.stop_reason === "target_reached") {
      const sel = snap.history?.last_selection_hit;
      setD({
        runIntent: false,
        notice: sel && !sel.already_at_target
          ? `Selection reached at event #${sel.event_index} ${sel.operation ?? ""} (${sel.description ?? "typed predicate"}) · cursor ${snap.cursor}.`
          : `Target reached at ${snap.boundary?.operation ?? "boundary"} · cursor ${snap.cursor}.`,
      });
      return;
    }
    if (snap.state === "paused" && snap.stop_reason === "already_at_target") {
      const sel = snap.history?.last_selection_hit;
      setD({
        runIntent: false,
        notice: sel?.already_at_target
          ? `Current event #${sel.event_index} already matches the typed selection. Enable “Skip current once” to run to the next occurrence.`
          : "Already at that target boundary — no operation was executed.",
      });
      return;
    }
    if (TERMINAL_STATES.has(snap.state)) {
      setD({ runIntent: false });
      if (opts.autoChain && snap.state === "complete") {
        logLine(
          "ok",
          `Run finished with stop reason "${snap.stop_reason ?? "complete"}" · ${snap.run?.output?.count ?? 0} generated token(s) · ${snap.run?.output?.text ? JSON.stringify(snap.run.output.text) : "(empty text)"}.`,
        );
      }
    }
    return;
  }
  const err = res.err;
  if (err.kind === "transport") {
    markLost(id, err.message, opts.autoChain ? "Run" : "target run");
    return;
  }
  if (err.code === "unauthorized" || err.code === "not_found") {
    pendingRemove(id);
    setOwnershipLost(err.message, err.code, err.status);
    return;
  }
  // 499 cancelled means the run connection was interrupted and the server cleaned up the pass.
  if (err.status === 499 || err.code === "cancelled") {
    pendingRemove(id);
    setD({
      runIntent: false,
      progress: null,
      progressAt: null,
      actionError: {
        code: err.code || "cancelled",
        message: err.message || "run connection interrupted; staged pass discarded",
        action: "run_until",
        at: Date.now(),
        recovery: err.recovery,
        hint: "The run request disconnected and the server discarded staged work. Refresh status or click Run again.",
      },
    });
    logLine("error", `Run interrupted (${err.code}): ${err.message}. Staged work was discarded.`);
    void refreshStatus({ quiet: true, reason: "Recovered after interrupted run" });
    return;
  }
  setD({ runIntent: false, progress: null, progressAt: null });
  handleStructuredError(err, "run_until", opts.autoChain ? "Run" : "Target run", id);
}

export function runContinuous() {
  const d = D();
  const snap = d.snapshot;
  if (!snap || !d.capability || d.ownershipLost || d.viewKey || pendingBlocks(d)) return;
  if (!(snap.state === "ready" || snap.state === "paused") || !snap.valid_actions.includes("run_until")) return;
  setD({ runIntent: true, runChunks: 0, notice: "Running until you press Pause or Stop, or until the end.", actionError: null });
  void sendRunUntil({ kind: "complete" }, "Run · bounded chunks until pause/complete", { autoChain: true });
}

// -------------------------------------------------------------- layer/token/word
export function computeNextLayer(snap: ControlSnapshot | null, order: number[]): number {
  if (!order.length) return 0;
  const b = snap?.boundary;
  if (!b || b.source_layer == null || b.source_layer < 0) return order[0];
  const idx = order.indexOf(b.source_layer);
  if (idx < 0) return order[0];
  return order[(idx + 1) % order.length];
}

export function resolvedLayerChoice(
  snap: ControlSnapshot | null,
  order: number[],
  choice: DebugState["layerChoice"],
): number {
  if (choice === "auto") return computeNextLayer(snap, order);
  return Number.isFinite(Number(choice)) ? Number(choice) : computeNextLayer(snap, order);
}

export function runToLayer() {
  const d = D();
  const snap = d.snapshot;
  if (!snap || !d.capability || d.ownershipLost || d.viewKey || pendingBlocks(d)) return;
  if (!(snap.state === "ready" || snap.state === "paused") || !snap.valid_actions.includes("run_until")) return;
  const lab = useLab.getState();
  const order: number[] = Array.isArray(lab.state?.knobs?.layer_order)
    ? (lab.state!.knobs.layer_order as number[])
    : Array.from({ length: lab.info?.arch?.n_layers ?? 30 }, (_, i) => i);
  const layer = resolvedLayerChoice(snap, order, d.layerChoice);
  const target: RunUntilTarget = {
    kind: "operation",
    operation: "resid_pre",
    source_layer: layer,
    ...(d.phaseFilter ? { phase: d.phaseFilter } : {}),
    ...(d.stageFilter ? { stage: d.stageFilter } : {}),
  };
  void sendRunUntil(target, `layer · next resid_pre at L${layer}`, {
    autoChain: false,
    label: `layer L${layer}`,
  });
}

function targetSpan(span: [number, number]) {
  return { start: Math.max(0, Math.floor(span[0])), end: Math.max(0, Math.floor(span[1])), source: "rendered" };
}

export function runToToken() {
  const d = D();
  const snap = d.snapshot;
  if (!snap || !d.capability || d.ownershipLost || d.viewKey || pendingBlocks(d)) return;
  if (!(snap.state === "ready" || snap.state === "paused") || !snap.valid_actions.includes("run_until")) return;
  const tokens = snap.run?.prompt?.encoding?.tokens ?? [];
  const idx = d.selToken;
  const tok = idx != null ? tokens[idx] : null;
  if (!tok) {
    setD({ notice: "Choose a token first, in “Your text, token by token”." });
    return;
  }
  const span = targetSpan([tok.rendered_span[0], tok.rendered_span[1]]);
  const target: RunUntilTarget = {
    kind: "word",
    span,
    ...(d.phaseFilter ? { phase: d.phaseFilter } : {}),
    ...(d.stageFilter ? { stage: d.stageFilter } : {}),
  };
  void sendRunUntil(target, `token · #${tok.index + 1} ${JSON.stringify(tok.text)} [${span.start}, ${span.end})`, {
    autoChain: false,
    label: `token #${tok.index + 1}`,
  });
}

export function runToWord() {
  const d = D();
  const snap = d.snapshot;
  if (!snap || !d.capability || d.ownershipLost || d.viewKey || pendingBlocks(d)) return;
  if (!(snap.state === "ready" || snap.state === "paused") || !snap.valid_actions.includes("run_until")) return;
  const units = snap.run?.prompt?.encoding?.source_units ?? [];
  const idx = d.selWord;
  const unit = idx != null ? units[idx] : null;
  if (!unit) {
    setD({ notice: "Choose a word first, in “Your text, token by token”." });
    return;
  }
  if (!unit.token_indices.length) {
    setD({ notice: "That source span overlaps no encoded prompt token; choose another word." });
    return;
  }
  const span = targetSpan([unit.rendered_span[0], unit.rendered_span[1]]);
  const target: RunUntilTarget = {
    kind: "word",
    span,
    ...(d.phaseFilter ? { phase: d.phaseFilter } : {}),
    ...(d.stageFilter ? { stage: d.stageFilter } : {}),
  };
  void sendRunUntil(target, `word · ${JSON.stringify(unit.text)} [${span.start}, ${span.end}) → tokens ${unit.token_indices.join(",")}`, {
    autoChain: false,
    label: `word ${JSON.stringify(unit.text)}`,
  });
}

// ---------------------------------------------- event index / replay actions
function parseDraftInt(raw: string, label: string, min = 0): number | undefined {
  const s = raw.trim();
  if (!s) return undefined;
  if (!/^[+-]?\d+$/.test(s)) throw new Error(`${label} must be a whole number (no expressions)`);
  const n = Number(s);
  if (!Number.isSafeInteger(n) || n < min || n > 10_000_000) throw new Error(`${label} must be an integer >= ${min}`);
  return n;
}

function parseDraftFloat(raw: string, label: string): number | undefined {
  const s = raw.trim();
  if (!s) return undefined;
  if (!/^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(s)) throw new Error(`${label} must be a finite number (no expressions)`);
  const n = Number(s);
  if (!Number.isFinite(n)) throw new Error(`${label} must be finite`);
  return n;
}

export function buildPredicateFromDraft(draft: PredicateDraft): BreakpointPredicate {
  const pred: BreakpointPredicate = {};
  const phase = draft.phase.trim();
  const stage = draft.stage.trim();
  const operation = draft.operation.trim();
  if (phase) pred.phase = phase.slice(0, 64);
  if (stage) pred.stage = stage.slice(0, 64);
  if (operation) pred.operation = operation.slice(0, 128);
  const tokenUid = parseDraftInt(draft.tokenUid, "Token UID", 0);
  if (tokenUid !== undefined) pred.token_uid = tokenUid;
  // source_layer and slot allow -1 for embed/final metadata.
  const sourceLayer = draft.sourceLayer.trim() ? parseDraftInt(draft.sourceLayer, "Source layer", -1) : undefined;
  if (sourceLayer !== undefined) pred.source_layer = sourceLayer;
  const slot = draft.slot.trim() ? parseDraftInt(draft.slot, "Slot", -1) : undefined;
  if (slot !== undefined) pred.slot = slot;
  const head = parseDraftInt(draft.head, "Head", 0);
  if (head !== undefined) pred.head = head;
  const occurrence = parseDraftInt(draft.occurrence, "Occurrence", 0);
  if (occurrence !== undefined) pred.occurrence = occurrence;
  if (draft.nonfinite === "any") pred.nonfinite = true;
  else if (draft.nonfinite === "none") pred.nonfinite = false;
  const metric = draft.thresholdMetric;
  const thRaw = draft.thresholdValue.trim();
  if (metric || thRaw) {
    if (!metric) throw new Error("Choose a threshold metric (min/max/absmax/mean) or clear the threshold value");
    const value = parseDraftFloat(thRaw, "Threshold value");
    if (value === undefined) throw new Error("Enter a finite threshold value or clear the threshold metric");
    const th: ThresholdPredicate = { metric, op: draft.thresholdOp, value };
    pred.threshold = th;
  }
  const rankValueRaw = draft.rankValue.trim();
  const rankTokenRaw = draft.rankTokenId.trim();
  if (draft.rankOp || rankValueRaw || rankTokenRaw) {
    if (!draft.rankOp) throw new Error("Choose a rank comparison or clear rank fields");
    if (!rankValueRaw) throw new Error("Enter a rank value or clear the rank fields");
    const value = parseDraftInt(rankValueRaw, "Rank value", 0);
    if (value === undefined) throw new Error("Enter a rank value or clear the rank fields");
    const rk: RankPredicate = { op: draft.rankOp, value };
    const tid = parseDraftInt(rankTokenRaw, "Rank token id", 0);
    if (tid !== undefined) rk.token_id = tid;
    pred.rank = rk;
  }
  const keys = Object.keys(pred).filter((k) => (pred as any)[k] !== undefined && (pred as any)[k] !== null);
  if (!keys.length) throw new Error("Add at least one typed predicate condition (or click “Fill from selected event”)");
  return pred;
}

export function predicateText(pred: BreakpointPredicate | null | undefined): string {
  if (!pred) return "any";
  const parts: string[] = [];
  if (pred.phase) parts.push(`phase=${pred.phase}`);
  if (pred.stage) parts.push(`stage=${pred.stage}`);
  if (pred.operation) parts.push(`op=${pred.operation}`);
  if (pred.source_layer != null) parts.push(`L${pred.source_layer}`);
  if (pred.slot != null) parts.push(`slot ${pred.slot}`);
  if (pred.head != null) parts.push(`head ${pred.head}`);
  if (pred.occurrence != null) parts.push(`occ ${pred.occurrence}`);
  if (pred.token_uid != null) parts.push(`uid ${pred.token_uid}`);
  if (pred.nonfinite === true) parts.push("nonfinite");
  else if (pred.nonfinite === false) parts.push("all finite");
  if (pred.threshold) parts.push(`${pred.threshold.metric} ${pred.threshold.op} ${pred.threshold.value}`);
  if (pred.rank) parts.push(`rank ${pred.rank.op} ${pred.rank.value}${pred.rank.token_id != null ? ` of token ${pred.rank.token_id}` : ""}`);
  return parts.join(" · ") || "any";
}

function predicateError(message: string) {
  setD({
    actionError: {
      code: "invalid_predicate",
      message,
      action: "predicate",
      at: Date.now(),
      hint: "Only typed fields and finite numbers are accepted; arbitrary expressions are never executed.",
    },
    notice: null,
  });
}

export function updatePredicateDraft(patch: Partial<PredicateDraft>) {
  setD((d) => ({ predicateDraft: { ...d.predicateDraft, ...patch } }));
}

export function selectEvent(index: number | null) {
  setD({ selectedEventIndex: index });
}

export function fillPredicateFromSelected() {
  const d = D();
  const ev = d.selectedEventIndex != null ? d.events.find((e) => e.index === d.selectedEventIndex) : null;
  if (!ev) {
    setD({ notice: "Select a recorded event in the real event index first." });
    return;
  }
  const draft: PredicateDraft = {
    ...EMPTY_PREDICATE_DRAFT,
    phase: ev.phase ?? "",
    stage: ev.stage ?? "",
    operation: ev.operation ?? "",
    tokenUid: ev.token_uids && ev.token_uids.length ? String(ev.token_uids[0]) : "",
    sourceLayer: ev.source_layer != null ? String(ev.source_layer) : "",
    slot: ev.slot != null && ev.slot >= 0 ? String(ev.slot) : "",
    occurrence: ev.occurrence != null ? String(ev.occurrence) : "",
    skipCurrentOnce: d.predicateDraft.skipCurrentOnce,
  };
  setD({ predicateDraft: draft, predicateLabel: `#${ev.index} ${ev.operation}`, notice: `Filled typed predicate from event #${ev.index} ${ev.operation}.` });
}

async function sendHistoryMutation(
  action: "seek" | "bookmark" | "breakpoint" | "branch",
  purpose: string,
  commandPrefix: string,
  payloadBuilder: (id: string) => any,
  call: (payload: any) => Promise<any>,
  labelFn: (snap: ControlSnapshot, payload: any) => string,
): Promise<ControlSnapshot | null> {
  const d = D();
  const snap = d.snapshot;
  const cap = d.capability;
  if (!snap || !cap || d.ownershipLost || pendingBlocks(d)) return null;
  if (!(snap.state === "ready" || snap.state === "paused") || snap.closed) return null;
  const id = newCommandId(commandPrefix);
  const payload = payloadBuilder(id);
  if (editPreviewTimer != null) {
    window.clearTimeout(editPreviewTimer);
    editPreviewTimer = null;
  }
  editPreviewSeq += 1;
  try {
    editPreviewAbort?.abort();
  } catch {}
  editPreviewAbort = null;
  pendingAdd({
    id,
    action,
    purpose,
    payload,
    status: "inflight",
    startedAt: Date.now(),
    attempt: 0,
    baseRevision: snap.revision,
    baseCursor: snap.cursor,
  });
  setD({ actionError: null, notice: null, transport: d.transport === "offline" ? "online" : d.transport });
  logLine("command", `${purpose} → command ${id} at rev ${snap.revision} · cursor ${snap.cursor}.`);
  const res = await callApi(() => call(payload));
  return await handleHistoryMutationResult(action, id, payload, res, labelFn);
}

async function handleHistoryMutationResult(
  action: "seek" | "bookmark" | "breakpoint" | "branch",
  id: string,
  payload: any,
  res: CallResult<any>,
  labelFn: (snap: ControlSnapshot, payload: any) => string,
): Promise<ControlSnapshot | null> {
  if (res.ok) {
    const snap = res.value as ControlSnapshot;
    if (!snap || snap.control_id !== payload.control_id) {
      pendingRemove(id);
      return null;
    }
    const replayed = !!snap.command?.replayed;
    const accepted = acceptSnapshot(snap, {
      action,
      commandId: id,
      label: labelFn(snap, payload),
      replayed,
      expectedControlId: payload.control_id,
      clearError: true,
    });
    if (!accepted) return null;
    afterHistoryAck(action, payload, snap);
    return snap;
  }
  const err = res.err;
  if (err.kind === "transport") {
    markLost(id, err.message, action);
    return null;
  }
  const names: Record<string, string> = { seek: "Seek", bookmark: "Bookmark", breakpoint: "Breakpoint", branch: "Branch" };
  handleStructuredError(err, action, names[action] ?? action, id);
  return null;
}

function afterHistoryAck(action: "seek" | "bookmark" | "breakpoint" | "branch", payload: any, snap: ControlSnapshot) {
  if (action === "seek") {
    const lr = snap.history?.last_replay;
    const notice = lr
      ? `Recomputed to event #${payload.event_index} from checkpoint @ event ${lr.from_checkpoint_event} · ${lr.replayed_steps} replayed op(s) · ${lr.discarded_events ?? 0} future event(s) discarded · ${lr.cache_evictions} cache eviction(s) · ${lr.elapsed_ms} ms. Live control paused here.`
      : `Live control moved to event #${payload.event_index}.`;
    setD({ selectedEventIndex: payload.event_index, viewKey: null, notice });
    logLine("ok", `Seek → event #${payload.event_index} · mode recomputation${lr ? ` · replayed ${lr.replayed_steps} from cp ${lr.from_checkpoint}` : ""}.`);
    return;
  }
  if (action === "bookmark") {
    const msg = payload.op === "add"
      ? `Bookmark saved at event #${payload.event_index}${payload.label ? ` · ${payload.label}` : ""}.`
      : payload.op === "remove"
        ? `Bookmark ${payload.bookmark_id} removed.`
        : `Bookmark ${payload.bookmark_id} renamed.`;
    setD({ notice: msg, ...(payload.op === "add" ? { bookmarkLabel: "" } : {}) });
    logLine("ok", msg);
    return;
  }
  if (action === "breakpoint") {
    const msg = payload.op === "upsert"
      ? `Breakpoint saved (${payload.timing}) · ${predicateText(payload.predicate)} · skip-current-once ${payload.skip_current_once ? "on" : "off"}. It applies on the next Run / Step / selection run.`
      : `Breakpoint ${payload.breakpoint_id}: ${payload.op.replace("_", " ")}.`;
    setD({ notice: msg });
    logLine("ok", msg);
    return;
  }
  if (action === "branch") {
    const created = snap.branch_created;
    const msg = created
      ? `Branch “${created.name}” stored at event #${created.event_index} (parent control/session/cache unchanged · ${created.bytes} bytes). Stop or close the active control before resuming it.`
      : "History branch stored; parent unchanged.";
    setD({ notice: msg, branchName: "" });
    logLine("ok", msg);
  }
}

export async function previousEvent() {
  const d = D();
  const snap = d.snapshot;
  if (!snap || !d.capability || d.ownershipLost || d.viewKey || pendingBlocks(d)) return;
  const live = snap.history?.live_event ?? (d.events.length ? d.events[d.events.length - 1].index : -1);
  if (live <= 0) {
    setD({ notice: "No earlier recorded event to recompute to." });
    return;
  }
  await seekToEvent(live - 1);
}

export async function seekToEvent(index: number) {
  const d = D();
  const snap = d.snapshot;
  const cap = d.capability;
  if (!snap || !cap || d.ownershipLost || pendingBlocks(d)) return;
  if (d.viewKey) {
    setD({ notice: "Return live before recomputing/replaying the control (snapshot browsing is read-only)." });
    return;
  }
  if (!Number.isInteger(index) || index < 0) {
    setD({ notice: "Select a recorded event to seek to." });
    return;
  }
  await sendHistoryMutation(
    "seek",
    `Seek · recompute event #${index}`,
    "seek",
    (id) => {
      const req: SeekRequest = {
        ...controlBase(snap, cap),
        command_id: id,
        expected_revision: snap.revision,
        cursor: snap.cursor,
        event_index: index,
      };
      return req;
    },
    (p) => controlApi.seek(p as SeekRequest),
    (s, p) => `Seek → recomputed event #${p.event_index} (${s.boundary?.operation ?? "initial"})`,
  );
}

export async function addBookmarkSelected() {
  const d = D();
  const snap = d.snapshot;
  const cap = d.capability;
  if (!snap || !cap || d.ownershipLost || pendingBlocks(d)) return;
  const target = d.selectedEventIndex ?? snap.history?.live_event ?? -1;
  if (target < 0) {
    setD({ notice: "Select a recorded event before bookmarking it." });
    return;
  }
  const label = d.bookmarkLabel.trim() || undefined;
  await sendHistoryMutation(
    "bookmark",
    `Bookmark event #${target}`,
    "bm",
    (id) => {
      const req: BookmarkRequest = {
        ...controlBase(snap, cap),
        command_id: id,
        expected_revision: snap.revision,
        cursor: snap.cursor,
        op: "add",
        event_index: target,
        ...(label ? { label } : {}),
      };
      return req;
    },
    (p) => controlApi.bookmark(p as BookmarkRequest),
    (_s, p) => `Bookmark saved at event #${p.event_index}`,
  );
}

export async function removeBookmark(bookmarkId: string) {
  const d = D();
  const snap = d.snapshot;
  const cap = d.capability;
  if (!snap || !cap || d.ownershipLost || pendingBlocks(d)) return;
  await sendHistoryMutation(
    "bookmark",
    `Remove bookmark ${bookmarkId}`,
    "bm",
    (id) => {
      const req: BookmarkRequest = {
        ...controlBase(snap, cap),
        command_id: id,
        expected_revision: snap.revision,
        cursor: snap.cursor,
        op: "remove",
        bookmark_id: bookmarkId,
      };
      return req;
    },
    (p) => controlApi.bookmark(p as BookmarkRequest),
    () => `Bookmark ${bookmarkId} removed`,
  );
}

export async function seekBookmark(bookmarkId: string) {
  const d = D();
  const bm = (d.historyMeta?.bookmarks ?? d.snapshot?.history?.bookmarks ?? []).find((b) => b.id === bookmarkId);
  if (!bm) return;
  if (bm.stale) {
    setD({ notice: `Bookmark ${bm.id} is stale (${bm.stale_reason ?? "its event was evicted or discarded"}).` });
    return;
  }
  await seekToEvent(bm.event_index);
}

export async function saveBreakpoint() {
  const d = D();
  const snap = d.snapshot;
  const cap = d.capability;
  if (!snap || !cap || d.ownershipLost || pendingBlocks(d)) return;
  let pred: BreakpointPredicate;
  try {
    pred = buildPredicateFromDraft(d.predicateDraft);
  } catch (e: any) {
    predicateError(String(e?.message || e));
    return;
  }
  const label = d.predicateLabel.trim() || undefined;
  const timing = d.predicateTiming;
  const skip = !!d.predicateDraft.skipCurrentOnce;
  await sendHistoryMutation(
    "breakpoint",
    `Breakpoint (${timing}) · ${predicateText(pred)}`,
    "bp",
    (id) => {
      const req: BreakpointRequest = {
        ...controlBase(snap, cap),
        command_id: id,
        expected_revision: snap.revision,
        cursor: snap.cursor,
        op: "upsert",
        ...(label ? { label } : {}),
        timing,
        predicate: pred,
        enabled: true,
        skip_current_once: skip,
      };
      return req;
    },
    (p) => controlApi.breakpoint(p as BreakpointRequest),
    (_s, p) => `Breakpoint saved (${p.timing}) · ${predicateText(p.predicate)}`,
  );
}

async function sendBreakpointOp(op: "delete" | "toggle" | "clear_hits" | "skip_current", breakpointId: string) {
  const d = D();
  const snap = d.snapshot;
  const cap = d.capability;
  if (!snap || !cap || d.ownershipLost || pendingBlocks(d)) return;
  await sendHistoryMutation(
    "breakpoint",
    `Breakpoint ${op.replace("_", " ")} · ${breakpointId}`,
    "bp",
    (id) => {
      const req: BreakpointRequest = {
        ...controlBase(snap, cap),
        command_id: id,
        expected_revision: snap.revision,
        cursor: snap.cursor,
        op,
        breakpoint_id: breakpointId,
      };
      return req;
    },
    (p) => controlApi.breakpoint(p as BreakpointRequest),
    (_s, p) => `Breakpoint ${p.breakpoint_id} · ${String(p.op).replace("_", " ")}`,
  );
}

export async function deleteBreakpoint(breakpointId: string) {
  await sendBreakpointOp("delete", breakpointId);
}
export async function toggleBreakpoint(breakpointId: string) {
  await sendBreakpointOp("toggle", breakpointId);
}
export async function clearBreakpointHits(breakpointId: string) {
  await sendBreakpointOp("clear_hits", breakpointId);
}
export async function skipBreakpointCurrent(breakpointId: string) {
  await sendBreakpointOp("skip_current", breakpointId);
}

export function runToSelection() {
  const d = D();
  const snap = d.snapshot;
  if (!snap || !d.capability || d.ownershipLost || pendingBlocks(d)) return;
  if (d.viewKey) {
    setD({ notice: "Return live before running to a selection (recorded snapshot browsing is read-only)." });
    return;
  }
  if (!(snap.state === "ready" || snap.state === "paused") || !snap.valid_actions.includes("run_until")) return;
  let pred: BreakpointPredicate;
  try {
    pred = buildPredicateFromDraft(d.predicateDraft);
  } catch (e: any) {
    predicateError(String(e?.message || e));
    return;
  }
  const target: RunUntilTarget = {
    kind: "predicate",
    predicate: pred,
    skip_current_once: !!d.predicateDraft.skipCurrentOnce,
  };
  const label = `selection · ${predicateText(pred)}${target.skip_current_once ? " · skip current once" : ""}`;
  void sendRunUntil(target, label, { autoChain: false, label: "selection" });
}

export async function branchFromSelectedEvent() {
  const d = D();
  const snap = d.snapshot;
  const cap = d.capability;
  if (!snap || !cap || d.ownershipLost || pendingBlocks(d)) return;
  if (d.viewKey) {
    setD({ notice: "Return live before branching from history." });
    return;
  }
  if (!(snap.state === "ready" || snap.state === "paused") || snap.closed) return;
  const target = d.selectedEventIndex ?? snap.history?.live_event ?? -1;
  if (target < 0) {
    setD({ notice: "Select a recorded event to branch from." });
    return;
  }
  const name = d.branchName.trim() || undefined;
  await sendHistoryMutation(
    "branch",
    `Branch from event #${target}${name ? ` · ${name}` : ""}`,
    "br",
    (id) => {
      const req: BranchRequest = {
        ...controlBase(snap, cap),
        command_id: id,
        expected_revision: snap.revision,
        cursor: snap.cursor,
        event_index: target,
        ...(name ? { name } : {}),
      };
      return req;
    },
    (p) => controlApi.branch(p as BranchRequest),
    (_s, p) => `Branch stored from event #${p.event_index}`,
  );
}

async function handleBranchResumeResult(id: string, payload: BranchResumeRequest, res: CallResult<any>): Promise<void> {
  if (res.ok) {
    const body = res.value as ControlStartResponse;
    if (!body || !body.ok || !body.control_id || !body.owner_capability) {
      pendingRemove(id);
      setD({ actionError: { code: "failed", message: "Malformed branch resume response", action: "branch_resume", at: Date.now() } });
      return;
    }
    const replayed = !!body.command?.replayed;
    const cfg = configFromSnapshot(body) ?? D().startConfig;
    historySeq += 1;
    lastHistoryKey = "";
    if (typeof window !== "undefined" && historyTimer != null) {
      window.clearTimeout(historyTimer);
      historyTimer = null;
    }
    setD((d) => ({
      snapshot: null,
      capability: body.owner_capability as string,
      history: [],
      viewKey: null,
      pending: stripPending(d.pending, id),
      progress: null,
      progressAt: null,
      ownershipLost: false,
      ownershipMessage: null,
      runIntent: false,
      runChunks: 0,
      actionError: null,
      notice: null,
      lastAck: null,
      statusSyncedAt: null,
      leaseSyncedAt: Date.now(),
      startConfig: cfg,
      events: [],
      eventTotal: 0,
      eventFloor: 0,
      eventEnd: -1,
      eventsLoading: false,
      eventError: null,
      eventFetchedAt: null,
      historyMeta: null,
      selectedEventIndex: null,
    }));
    acceptSnapshot(body, {
      action: "branch_resume",
      commandId: id,
      label: `Resumed branch at event #${body.history?.live_event ?? "?"}`,
      replayed,
      clearError: true,
    });
    const liveEvent = body.history?.live_event ?? -1;
    setD({
      selectedEventIndex: liveEvent >= 0 ? liveEvent : null,
      notice: `Resumed history branch into an isolated control at event #${liveEvent} (paused; parent branch not modified). Recompute cost is shown in the history panel.`,
    });
    logLine("ok", `Branch resumed · control ${body.control_id} · branch ${body.branch} · event #${liveEvent} · rev ${body.revision} · cursor ${body.cursor}${replayed ? " · replayed=true" : ""}.`);
    return;
  }
  const err = res.err;
  if (err.kind === "transport") {
    markLost(id, err.message, "branch resume");
    return;
  }
  handleStructuredError(err, "branch_resume", "Resume history branch", id);
}

export async function resumeBranch(branchId: string) {
  const d = D();
  if (!branchId || pendingBlocks(d)) return;
  if (d.ownershipLost) return;
  if (d.snapshot && ["ready", "running", "pause_requested", "paused"].includes(d.snapshot.state) && !d.snapshot.closed) {
    setD({ notice: "Stop or close the active control before resuming a stored history branch (only one live control can own the session)." });
    return;
  }
  const expected = typeof d.snapshot?.session_revision === "number"
    ? d.snapshot.session_revision
    : useLab.getState().state?.revision;
  if (typeof expected !== "number") {
    setD({ notice: "Refresh session state before resuming a branch." });
    return;
  }
  const id = newCommandId("resume");
  const payload: BranchResumeRequest = { branch_id: branchId, command_id: id, expected_revision: expected };
  pendingAdd({
    id,
    action: "branch_resume",
    purpose: `resume branch ${branchId}`,
    payload: payload as any,
    status: "inflight",
    startedAt: Date.now(),
    attempt: 0,
    baseRevision: expected,
  });
  setD({ actionError: null, notice: null, transport: d.transport === "offline" ? "online" : d.transport });
  logLine("command", `Resume history branch ${branchId} → command ${id} at session rev ${expected}.`);
  const res = await callApi(() => controlApi.branchResume(payload) as Promise<any>);
  await handleBranchResumeResult(id, payload, res);
}

// ---------------------------------------------------------------------- pause
function pauseMatchesRunning(d: DebugState): boolean {
  if (!d.snapshot) return false;
  return (
    d.runIntent ||
    hasPendingAction("run_until", "inflight", d) ||
    d.progress?.state === "running" ||
    d.progress?.state === "pause_requested" ||
    d.snapshot.state === "running"
  );
}

export function pauseRun() {
  const d = D();
  if (!d.snapshot || !d.capability || d.ownershipLost || d.viewKey) return;
  if (hasPendingAction("pause")) return;
  const blocking = Object.values(d.pending).some((p) => p.action !== "run_until" && p.action !== "pause");
  if (blocking) return;
  if (!pauseMatchesRunning(d)) return;
  setD({ runIntent: false, actionError: null, notice: null });
  void sendPause(0);
}

async function sendPause(attempt: number) {
  const d = D();
  const snap = d.snapshot;
  if (!snap || !d.capability) return;
  const id = newCommandId("pause");
  const payload: PauseRequest = {
    ...controlBase(snap, d.capability),
    command_id: id,
    expected_revision: snap.revision,
    cursor: snap.cursor,
  };
  pendingAdd({
    id,
    action: "pause",
    purpose: attempt > 0 ? `pause · queued retry ${attempt}` : "pause · at next real boundary",
    payload: payload as any,
    status: "inflight",
    startedAt: Date.now(),
    attempt,
    baseRevision: snap.revision,
    baseCursor: snap.cursor,
  });
  logLine("command", `Pause → command ${id} using last acknowledged rev ${snap.revision} · cursor ${snap.cursor}.`);
  const res = await callApi(() => controlApi.pause(payload) as Promise<ControlResponse>);
  await handlePauseResponse(id, payload, res, attempt);
}

async function handlePauseResponse(
  id: string,
  payload: PauseRequest,
  res: CallResult<ControlResponse>,
  attempt: number,
) {
  if (res.ok) {
    const snap = res.value as ControlSnapshot;
    if (snap.control_id !== payload.control_id) {
      pendingRemove(id);
      return;
    }
    const replayed = !!snap.command?.replayed;
    acceptSnapshot(snap, {
      action: "pause",
      commandId: id,
      label: "Pause acknowledged at boundary",
      replayed,
      expectedControlId: payload.control_id,
      clearError: true,
    });
    setD({ runIntent: false, notice: "Paused between two steps. Nothing moves until you press Next step or Run." });
    return;
  }
  const err = res.err;
  if (err.kind === "transport") {
    markLost(id, err.message, "pause");
    return;
  }
  if (err.code === "unauthorized" || err.code === "not_found") {
    pendingRemove(id);
    setOwnershipLost(err.message, err.code, err.status);
    return;
  }
  if (err.code === "invalid_transition") {
    const recState = err.recovery?.state ?? null;
    const cur = D();
    const stillRunning = hasPendingAction("run_until", "inflight", cur);
    if (
      stillRunning &&
      (recState === "ready" || recState === "paused" || recState === "running" || recState === "pause_requested") &&
      attempt < 30 &&
      workspaceMounted
    ) {
      // Race: pause reached the server before run-until claimed RUNNING (or a
      // duplicate pause is already waiting). Retry while the chunk is in flight.
      pendingRemove(id);
      window.setTimeout(() => {
        const dd = D();
        if (
          workspaceMounted &&
          hasPendingAction("run_until", "inflight", dd) &&
          !hasPendingAction("pause")
        ) {
          void sendPause(attempt + 1);
        }
      }, 25);
      return;
    }
    pendingRemove(id);
    setD({
      runIntent: false,
      notice:
        recState === "complete"
          ? "Pause was not needed: the run completed before pause could be acknowledged."
          : recState === "cancelled" || recState === "expired" || recState === "failed"
            ? `Pause was not needed: the control is already ${recState}.`
            : "Pause was not needed: the control was already paused at a boundary.",
    });
    logLine("info", `Pause request finished without changing state (server state ${recState ?? "unknown"}).`);
    void refreshStatus({ quiet: true, reason: "Reconciled after pause race" });
    return;
  }
  handleStructuredError(err, "pause", "Pause", id);
}

// ----------------------------------------------------------------------- stop
export async function stopControl() {
  const d = D();
  const snap = d.snapshot;
  if (!snap || !d.capability || d.ownershipLost || d.viewKey) return;
  if (!ACTIVE_STATES.has(snap.state) || snap.closed) return;
  if (hasPendingAction("cancel")) return;
  const blocking = pendingList(d).some((p) => !["run_until", "pause"].includes(p.action));
  if (blocking) return;
  const id = newCommandId("cancel");
  const payload: CancelRequest = {
    ...controlBase(snap, d.capability),
    command_id: id,
    expected_revision: snap.revision,
    cursor: snap.cursor,
  };
  pendingAdd({
    id,
    action: "cancel",
    purpose: "stop · discard staged work",
    payload: payload as any,
    status: "inflight",
    startedAt: Date.now(),
    attempt: 0,
    baseRevision: snap.revision,
    baseCursor: snap.cursor,
  });
  setD({ runIntent: false, actionError: null, notice: null, progress: null, progressAt: null });
  logLine("command", `Stop (cancel) → command ${id} at rev ${snap.revision} · cursor ${snap.cursor}.`);
  const res = await callApi(() => controlApi.cancel(payload) as Promise<ControlResponse>);
  await handleCancelResponse(id, payload, res);
}

/**
 * Tools outside Debug offer to set up a run while this is true: there is none, it was stopped, it failed or was left
 * alone, or it is still being set up and cannot be read yet.
 */
export const noRunToRead = ({ snapshot, settingUp }: Pick<DebugState, "snapshot" | "settingUp">) =>
  !snapshot || !!settingUp || snapshot.state === "cancelled" || snapshot.state === "failed" || snapshot.state === "expired";

/** Stops the run, also while it moves: a stop that the moving run overtook is sent again as soon as the run rests. */
export async function stopRun(): Promise<boolean> {
  for (let tries = 0; tries < 4 && isControlActiveSnapshot(D().snapshot); tries++) {
    await stopControl();
    if (!isControlActiveSnapshot(D().snapshot)) break;
    for (let i = 0; i < 100 && pendingList().some((p) => p.status === "inflight"); i++) await sleep(100);
    if (pendingBlocks() || D().viewKey || D().ownershipLost) break;
  }
  return !isControlActiveSnapshot(D().snapshot);
}

async function handleCancelResponse(id: string, payload: CancelRequest, res: CallResult<ControlResponse>) {
  if (res.ok) {
    const snap = res.value as ControlSnapshot;
    if (snap.control_id !== payload.control_id) {
      pendingRemove(id);
      return;
    }
    const replayed = !!snap.command?.replayed;
    acceptSnapshot(snap, {
      action: "cancel",
      commandId: id,
      label: "Stopped — staged pass discarded",
      replayed,
      expectedControlId: payload.control_id,
      clearError: true,
    });
    setD({
      runIntent: false,
      notice: "Stopped. What the unfinished step was doing was dropped. Everything finished before it stays.",
    });
    return;
  }
  const err = res.err;
  if (err.kind === "transport") {
    markLost(id, err.message, "stop");
    return;
  }
  handleStructuredError(err, "cancel", "Stop", id);
}

// ------------------------------------------------------------- retry/dismiss
export async function retryPending(id: string) {
  const d = D();
  const p = d.pending[id];
  if (!p || p.status !== "lost") return;
  if (p.action === "context_clear") {
    // The clear request is idempotent; retry it then ask the user to press Restart again.
    pendingPatch(id, { status: "inflight", error: undefined, startedAt: Date.now() });
    const res = await callApi(() => api.post<LabState>("/context", { op: "clear" }));
    if (res.ok) {
      pendingRemove(id);
      useLab.getState().setState(res.value);
      setD({ transport: "online", transportError: null, notice: "Context clear retried successfully; press Restart to start the new control." });
      logLine("ok", `Context clear retry succeeded · session revision ${res.value.revision}.`);
    } else if (res.err.kind === "transport") {
      pendingPatch(id, { status: "lost", error: res.err.message });
      logLine("error", `Context clear retry failed again: ${res.err.message}`);
    } else {
      handleStructuredError(res.err, "context_clear", "Clear context", id);
    }
    return;
  }
  pendingPatch(id, { status: "inflight", error: undefined, startedAt: Date.now() });
  setD({
    transport: "online",
    transportError: null,
    actionError: null,
    notice: `Retrying ${p.action} with the same command id (${id}); the server replays an already executed command.`,
  });
  logLine("command", `Retrying lost ${p.action} with identical payload · command_id ${id}.`);
  const payload = p.payload as any;
  if (p.action === "seek" || p.action === "bookmark" || p.action === "breakpoint" || p.action === "branch") {
    const action = p.action;
    const call =
      action === "seek" ? controlApi.seek
        : action === "bookmark" ? controlApi.bookmark
          : action === "breakpoint" ? controlApi.breakpoint
            : controlApi.branch;
    const res = await callApi(() => (call as any)(payload));
    const labelFn = (s: ControlSnapshot, pl: any) =>
      action === "seek" ? `Seek → recomputed event #${pl.event_index} (${s.boundary?.operation ?? "initial"})`
        : action === "bookmark" ? `Bookmark ${pl.op} at event #${pl.event_index ?? ""}`
          : action === "breakpoint" ? `Breakpoint ${pl.op}`
            : `Branch stored from event #${pl.event_index}`;
    await handleHistoryMutationResult(action, id, payload, res, labelFn);
    return;
  }
  if (p.action.startsWith("edit_")) {
    const res = await callApi(() => callEditCommand(p.action, payload));
    await handleEditCommandResult(p.action, id, payload, res);
    return;
  }
  if (p.action === "branch_resume") {
    const res = await callApi(() => controlApi.branchResume(payload as BranchResumeRequest));
    await handleBranchResumeResult(id, payload as BranchResumeRequest, res);
    return;
  }
  if (p.action === "text_apply") {
    const res = await callApi(() => controlApi.textApply(payload as ControlTextRequest));
    handleTextApplyResult(id, payload as ControlTextRequest, res);
    return;
  }
  if (p.action === "start") {
    const res = await callApi(() => controlApi.start(payload as StartRequest) as Promise<ControlResponse>);
    if (res.ok) {
      await handleStartSuccess(payload as StartRequest, res.value as ControlStartResponse);
      return;
    }
    const err = res.err;
    if (err.kind === "transport") {
      markLost(id, err.message, "start retry");
      return;
    }
    if (err.code === "stale" && p.attempt < 1) {
      pendingRemove(id);
      logLine("warn", "Start retry found a stale session revision; refreshing state and retrying start once.");
      const sres = await callApi(() => api.get<LabState>("/state"));
      if (sres.ok) {
        useLab.getState().setState(sres.value);
        await sendStartRequest(draftConfig(), sres.value.revision, 1, (payload as StartRequest).prompt === undefined);
      } else if (sres.err.kind === "transport") {
        markLost(id, sres.err.message, "start retry state");
      } else {
        handleStructuredError(sres.err, "start", "Refresh state", id);
      }
      return;
    }
    handleStructuredError(err, "start", "Start retry", id);
    return;
  }
  if (p.action === "step") {
    const res = await callApi(() => controlApi.step(payload as StepRequest) as Promise<ControlResponse>);
    await handleStepResult(id, payload as StepRequest, res);
    return;
  }
  if (p.action === "run_until") {
    const res = await callApi(() => controlApi.runUntil(payload as RunUntilRequest) as Promise<ControlResponse>);
    await handleRunUntilResult(id, payload as RunUntilRequest, res, { autoChain: false });
    return;
  }
  if (p.action === "pause") {
    const res = await callApi(() => controlApi.pause(payload as PauseRequest) as Promise<ControlResponse>);
    await handlePauseResponse(id, payload as PauseRequest, res, p.attempt + 1);
    return;
  }
  if (p.action === "cancel") {
    const res = await callApi(() => controlApi.cancel(payload as CancelRequest) as Promise<ControlResponse>);
    await handleCancelResponse(id, payload as CancelRequest, res);
  }
}

export function canDismissPending(p: DebugPending, d: DebugState = D()): boolean {
  if (p.status !== "lost") return false;
  if (p.action === "start") return !!d.snapshot; // only once a snapshot already exists
  if (p.action === "context_clear") return true;
  return !!d.snapshot && (d.statusSyncedAt ?? 0) > p.startedAt;
}

export function dismissPending(id: string) {
  const d = D();
  const p = d.pending[id];
  if (!p || !canDismissPending(p, d)) return;
  pendingRemove(id);
  logLine("info", `Dismissed lost ${p.action} command ${id} after status sync.`);
  const rest = pendingList(D());
  if (!rest.some((x) => x.status === "lost")) {
    setD({ transport: "online", transportError: null });
  }
}

// ---------------------------------------------------------- recorded history
export function backRecorded() {
  const d = D();
  if (d.history.length < 2) return;
  const curIdx = d.viewKey ? d.history.findIndex((e) => e.key === d.viewKey) : d.history.length - 1;
  if (curIdx <= 0) return;
  setD({ viewKey: d.history[curIdx - 1].key });
}

export function forwardRecorded() {
  const d = D();
  if (!d.viewKey) return;
  const idx = d.history.findIndex((e) => e.key === d.viewKey);
  if (idx < 0 || idx >= d.history.length - 1) {
    setD({ viewKey: null });
    return;
  }
  const next = idx + 1;
  setD({ viewKey: next === d.history.length - 1 ? null : d.history[next].key });
}

export function returnLive() {
  setD({ viewKey: null });
}

export function jumpRecorded(key: string | null) {
  if (!key) {
    setD({ viewKey: null });
    return;
  }
  const d = D();
  if (d.history.some((e) => e.key === key)) setD({ viewKey: key });
}

// ------------------------------------------------ tensor descriptors & slices
type SliceCall<T> =
  | { ok: true; value: T }
  | { ok: false; aborted: true }
  | { ok: false; aborted?: false; err: CallError };

async function callSliceApi<T>(fn: () => Promise<T>, signal: AbortSignal): Promise<SliceCall<T>> {
  if (signal.aborted) return { ok: false, aborted: true };
  try {
    const value = await fn();
    return { ok: true, value };
  } catch (e: any) {
    if (signal.aborted || e?.name === "AbortError") return { ok: false, aborted: true };
    const body = e?.data;
    if (body && typeof body === "object" && body.ok === false && body.error && typeof body.error === "object") {
      const err = body.error;
      return {
        ok: false,
        err: {
          kind: "control",
          code: String(err.code || "error"),
          message: String(err.message || body.detail || e?.message || "slice request failed"),
          status: Number(err.status || e?.status || 0),
          recovery: err.recovery as ControlRecovery | undefined,
          details: err.details,
        },
      };
    }
    return {
      ok: false,
      err: {
        kind: "transport",
        message: String(e?.message || e || "network error"),
        status: typeof e?.status === "number" ? e.status : undefined,
      },
    };
  }
}

function emptyTraceState(): TensorTraceState {
  return {
    ...EMPTY_TENSOR_TRACE_STATE,
    fixed: {},
    history: { ...EMPTY_TENSOR_TRACE_STATE.history },
  };
}

function abortSliceRequests() {
  for (const ac of [sliceDescriptorAbort, sliceApplyAbort, sliceSearchAbort, sliceCsvAbort, sliceChartAbort, sliceChartDrillAbort, sliceTraceAbort]) {
    try {
      ac?.abort();
    } catch {}
  }
  sliceDescriptorAbort = null;
  sliceApplyAbort = null;
  sliceSearchAbort = null;
  sliceCsvAbort = null;
  sliceChartAbort = null;
  sliceChartDrillAbort = null;
  sliceTraceAbort = null;
}

function bumpSliceSequences() {
  sliceDescriptorSeq += 1;
  sliceApplySeq += 1;
  sliceSearchSeq += 1;
  sliceCsvSeq += 1;
  sliceChartSeq += 1;
  sliceChartDrillSeq += 1;
  sliceTraceSeq += 1;
}

function resetChartState(prev?: TensorChartState, keepLock = false, keepBaseline = false): TensorChartState {
  const next: TensorChartState = {
    ...EMPTY_TENSOR_CHART_STATE,
    trace: emptyTraceState(),
  };
  if (prev) {
    next.kind = prev.kind;
    next.bins = prev.bins;
    next.scale = prev.scale;
    next.topN = prev.topN;
    next.order = prev.order;
    if (keepLock) {
      next.lockScale = prev.lockScale;
      next.lockedDomain = prev.lockedDomain ? { ...prev.lockedDomain } : null;
    }
    if (keepBaseline && prev.baseline) {
      next.baseline = prev.baseline;
    }
  }
  return next;
}

function freshSliceState(prev?: SliceInspectorState, keepPins = false): SliceInspectorState {
  const p = prev ?? D().slice;
  return {
    ...EMPTY_SLICE_INSPECTOR,
    axisDrafts: {},
    order: [],
    reductions: [],
    pins: keepPins ? p.pins : [],
    precision: p.precision,
    scientific: p.scientific,
    scope: null,
    chart: resetChartState(undefined, false),
  };
}

function sliceErrorText(err: CallError): string {
  if (err.kind === "control") {
    if (err.code === "unauthorized" || err.code === "not_found") {
      setOwnershipLost(err.message, err.code, err.status);
      return `${err.code}: ${err.message}`;
    }
    const hint = recoveryHint(err);
    const detailBits = err.details && typeof err.details === "object"
      ? Object.entries(err.details)
          .filter(([k]) => k !== "eviction")
          .slice(0, 6)
          .map(([k, v]) => `${k}=${typeof v === "object" ? JSON.stringify(v) : String(v)}`)
      : [];
    return `${err.code}: ${err.message}${detailBits.length ? ` (${detailBits.join(", ")})` : ""}${hint ? ` · ${hint}` : ""}`;
  }
  return `transport: ${err.message}`;
}

function validateSliceBinding(
  body: TensorDescribeResponse,
  snap: ControlSnapshot,
  eventIndex: number,
  fingerprint?: string | null,
): string | null {
  if (!body || body.ok !== true || !body.descriptor) return "malformed slice response";
  if (body.schema !== "glassbox.v2.slice") return "unexpected slice schema";
  if (body.control_id !== snap.control_id) return "response belongs to a different control";
  if (body.revision !== snap.revision || body.cursor !== snap.cursor) {
    return `stale response: binding rev ${body.revision}/${body.cursor} does not match live rev ${snap.revision}/${snap.cursor}`;
  }
  const desc = body.descriptor;
  if (desc.control_id !== snap.control_id || desc.revision !== snap.revision || desc.cursor !== snap.cursor) {
    return "stale descriptor binding";
  }
  if (desc.event.index !== eventIndex) return "response is for a different event";
  if (fingerprint && desc.event.fingerprint !== fingerprint) return "response event fingerprint changed";
  return null;
}

function validateChartBinding(
  body: TensorChartResponse,
  snap: ControlSnapshot,
  eventIndex: number,
  fingerprint?: string | null,
): string | null {
  const base = validateSliceBinding(body, snap, eventIndex, fingerprint);
  if (base) return base;
  if (!body.chart || body.chart.schema !== "glassbox.v2.chart") return "malformed chart response";
  if (
    body.chart.shape.join("x") !== body.selection.shape.join("x") ||
    body.chart.axes.join(",") !== body.selection.axes.join(",")
  ) {
    return "chart response view mismatch";
  }
  return null;
}

function clearSliceForStale(message: string) {
  abortSliceRequests();
  bumpSliceSequences();
  const cur = D().slice;
  setD({
    slice: {
      ...freshSliceState(cur, true),
      eventIndex: cur.eventIndex,
      descriptorError: message,
      notice: "Displayed tensor values were cleared because the control revision moved; refresh status and inspect the event again.",
    },
  });
  logLine("warn", `Cleared stale tensor inspector data: ${message}`);
  void refreshStatus({ quiet: true, reason: "slice stale" });
}

function maybeInvalidateSliceForSnapshot(prev: ControlSnapshot | null, next: ControlSnapshot | null) {
  if (!next) return;
  const cur = D().slice;
  const controlChanged = !prev || prev.control_id !== next.control_id;
  const revChanged = controlChanged || prev.revision !== next.revision || prev.cursor !== next.cursor;
  if (!revChanged) return;
  if (controlChanged) {
    abortSliceRequests();
    bumpSliceSequences();
    if (cur.descriptor || cur.descriptorLoading || cur.page || cur.pageError || cur.view || cur.pins.length || cur.descriptorError || cur.chart.data || cur.chart.error) {
      setD({ slice: freshSliceState(cur, false) });
    }
    return;
  }
  const active = !!(
    cur.descriptor || cur.descriptorLoading || cur.page || cur.pageError || cur.descriptorError || cur.view ||
    cur.searchResult || cur.selectedCell || cur.appliedSelection || cur.chart.data || cur.chart.loading ||
    cur.chart.error || cur.chart.drill || cur.scope
  );
  if (!active) return;
  abortSliceRequests();
  bumpSliceSequences();
  setD({
    slice: {
      ...cur,
      scope: null,
      descriptor: null,
      descriptorLoading: false,
      descriptorError: null,
      descriptorFetchedAt: null,
      eventFingerprint: null,
      appliedSelection: null,
      view: null,
      page: null,
      pageLoading: false,
      pageError: null,
      pageFetchedAt: null,
      searchResult: null,
      searchLoading: false,
      searchError: null,
      selectedCell: null,
      focusRequest: null,
      lastCsv: null,
      chart: resetChartState(cur.chart, false),
      notice: "Live revision changed; inspect the event again to load values bound to the current revision.",
    },
  });
}

function parseSliceInt(raw: string, label: string, min?: number): number | undefined {
  const text = String(raw ?? "").trim();
  if (!text) return undefined;
  if (!/^-?\d+$/.test(text)) throw new Error(`${label} must be an integer`);
  const value = Number(text);
  if (!Number.isSafeInteger(value)) throw new Error(`${label} is outside the safe integer range`);
  if (min !== undefined && value < min) throw new Error(`${label} must be >= ${min}`);
  return value;
}

function buildSliceSelection(slice: SliceInspectorState, desc: TensorDescribeResponse): TensorSelection {
  const axes = desc.descriptor.tensor.axes;
  const specs: TensorSelection["axes"] = [];
  for (const ax of axes) {
    const draft = slice.axisDrafts[ax];
    if (!draft || draft.mode === "all") continue;
    if (draft.mode === "index") {
      const idx = parseSliceInt(draft.index, `${ax} index`);
      if (idx === undefined) throw new Error(`${ax}: enter an index or switch mode to all/range`);
      specs.push({ axis: ax, index: idx });
      continue;
    }
    const spec: { axis: string; start?: number; stop?: number; stride?: number } = { axis: ax };
    const start = parseSliceInt(draft.start, `${ax} start`, 0);
    const stop = parseSliceInt(draft.stop, `${ax} stop`, 0);
    const stride = parseSliceInt(draft.stride, `${ax} stride`, 1);
    if (start !== undefined) spec.start = start;
    if (stop !== undefined) spec.stop = stop;
    if (stride !== undefined) spec.stride = stride;
    specs.push(spec);
  }
  const remaining = axes.filter((ax) => (slice.axisDrafts[ax]?.mode ?? "all") !== "index");
  const ordered = slice.order.filter((ax) => remaining.includes(ax));
  for (const ax of remaining) if (!ordered.includes(ax)) ordered.push(ax);
  const transpose = ordered.some((ax, i) => ax !== remaining[i]) ? ordered : undefined;
  const reductions: TensorReduction[] = [];
  for (const row of slice.reductions) {
    if (!row.op) continue;
    const names = row.axes.split(/[\s,]+/).map((s) => s.trim()).filter(Boolean);
    reductions.push({ op: row.op as SliceReductionOp, axes: names.length ? names : null });
  }
  const selection: TensorSelection = {};
  if (specs.length) selection.axes = specs;
  if (transpose) selection.transpose = transpose;
  if (reductions.length) selection.reductions = reductions;
  return selection;
}

function resetSliceForEvent(eventIndex: number, eventFingerprint: string | null) {
  resetEditPanelForNewSlice();
  abortSliceRequests();
  bumpSliceSequences();
  const cur = D().slice;
  setD({
    slice: {
      ...freshSliceState(cur, true),
      eventIndex,
      eventFingerprint,
      descriptorLoading: true,
      chart: resetChartState(cur.chart, true, true),
    },
  });
}

export function inspectSelectedEvent() {
  const index = D().selectedEventIndex;
  if (index == null) {
    setD((d) => ({ slice: { ...d.slice, notice: "Select a recorded event row first." } }));
    return;
  }
  void inspectTensorEvent(index);
}

export async function inspectTensorEvent(eventIndex: number) {
  const d = D();
  const snap = d.snapshot;
  const cap = d.capability;
  if (!snap || !cap || d.ownershipLost) {
    setD((s) => ({ slice: { ...s.slice, notice: "There is no run to look inside. Press Start first." } }));
    return;
  }
  const eventMeta = d.events.find((e) => e.index === eventIndex) ?? null;
  resetSliceForEvent(eventIndex, eventMeta?.fingerprint ?? null);
  const seq = sliceDescriptorSeq;
  const ac = new AbortController();
  sliceDescriptorAbort = ac;
  const req: TensorDescribeRequest = {
    control_id: snap.control_id,
    owner_capability: cap,
    expected_revision: snap.revision,
    cursor: snap.cursor,
    event_index: eventIndex,
  };
  const res = await callSliceApi(() => controlApi.tensorDescribe(req, { signal: ac.signal }), ac.signal);
  if (seq !== sliceDescriptorSeq) return;
  if (sliceDescriptorAbort === ac) sliceDescriptorAbort = null;
  if (!res.ok) {
    if (res.aborted) return;
    const msg = sliceErrorText(res.err);
    setD((s) => ({ slice: { ...s.slice, descriptorLoading: false, descriptorError: msg } }));
    logLine("error", `Tensor descriptor refused${res.err.kind === "control" ? ` (${res.err.code})` : ""}: ${res.err.message}`);
    return;
  }
  const cur = D();
  const curSnap = cur.snapshot;
  if (!curSnap || curSnap.control_id !== snap.control_id || curSnap.revision !== snap.revision || curSnap.cursor !== snap.cursor) return;
  const body = res.value;
  const bindErr = validateSliceBinding(body, curSnap, eventIndex, eventMeta?.fingerprint ?? null);
  if (bindErr) {
    setD((s) => ({ slice: { ...s.slice, descriptorLoading: false, descriptorError: bindErr } }));
    return;
  }
  const desc = body.descriptor;
  const isTensor = desc.kind === "tensor" && desc.available;
  const axes = isTensor ? desc.tensor.axes : [];
  const drafts: Record<string, SliceAxisDraft> = {};
  for (const ax of axes) drafts[ax] = { mode: "all", index: "", start: "", stop: "", stride: "" };
  const scope: TensorSelectionScope = {
    controlId: body.control_id,
    runId: body.run_id,
    branch: body.branch,
    sequence: body.sequence,
    revision: body.revision,
    cursor: body.cursor,
    eventIndex: desc.event.index,
    eventFingerprint: desc.event.fingerprint,
    axes: axes.slice(),
    shape: desc.tensor.shape.slice(),
  };
  setD((s) => ({
    slice: {
      ...s.slice,
      eventIndex,
      eventFingerprint: desc.event.fingerprint,
      scope,
      descriptor: body,
      descriptorLoading: false,
      descriptorError: null,
      descriptorFetchedAt: Date.now(),
      axisDrafts: drafts,
      order: axes.slice(),
      reductions: [],
      appliedSelection: null,
      view: null,
      page: null,
      pageLoading: false,
      pageError: null,
      pageFetchedAt: null,
      searchQuery: "",
      searchResult: null,
      searchError: null,
      searchLoading: false,
      selectedCell: null,
      focusRequest: null,
      lastCsv: null,
      chart: resetChartState(s.slice.chart, true, true),
      notice: isTensor
        ? `Replay-derived descriptor captured for event #${eventIndex} (${desc.event.operation}); isolated read-only recapture.`
        : "This event is execution metadata; there are no tensor values to slice.",
    },
  }));
  if (isTensor) {
    logLine("ok", `Tensor #${eventIndex} ${desc.event.operation} [${desc.tensor.shape.join("×")}] described · ${desc.value.capture?.mode ?? "read-only"}${desc.value.cache_hit ? " · cache hit" : ""}.`);
    await applySliceSelection();
  }
}

export async function applySliceSelection() {
  const d = D();
  const slice = d.slice;
  const snap = d.snapshot;
  const cap = d.capability;
  const descResp = slice.descriptor;
  if (!snap || !cap || !descResp || d.ownershipLost) return;
  const desc = descResp.descriptor;
  if (desc.kind !== "tensor" || !desc.available) {
    setD((s) => ({ slice: { ...s.slice, notice: "This event is metadata; no tensor slice is available." } }));
    return;
  }
  let selection: TensorSelection;
  try {
    selection = buildSliceSelection(slice, descResp);
  } catch (e: any) {
    setD((s) => ({ slice: { ...s.slice, pageError: String(e?.message || e) } }));
    return;
  }
  try {
    sliceApplyAbort?.abort();
  } catch {}
  const ac = new AbortController();
  sliceApplyAbort = ac;
  const seq = ++sliceApplySeq;
  sliceSearchSeq += 1;
  sliceChartSeq += 1;
  sliceChartDrillSeq += 1;
  sliceTraceSeq += 1;
  try {
    sliceChartAbort?.abort();
    sliceChartDrillAbort?.abort();
    sliceTraceAbort?.abort();
  } catch {}
  sliceChartAbort = null;
  sliceChartDrillAbort = null;
  sliceTraceAbort = null;
  const nextChart: TensorChartState = { ...resetChartState(slice.chart, true, true), loading: true };
  const limit = Math.max(1, Math.min(128, desc.budgets.max_slice_elements));
  const req: TensorSliceRequest = {
    control_id: snap.control_id,
    owner_capability: cap,
    expected_revision: snap.revision,
    cursor: snap.cursor,
    event_index: desc.event.index,
    selection,
    offset: 0,
    limit,
  };
  setD((s) => ({
    slice: {
      ...s.slice,
      pageLoading: true,
      pageError: null,
      searchResult: null,
      searchError: null,
      notice: null,
      chart: nextChart,
    },
  }));
  const res = await callSliceApi(() => controlApi.tensorSlice(req, { signal: ac.signal }), ac.signal);
  if (seq !== sliceApplySeq) return;
  if (sliceApplyAbort === ac) sliceApplyAbort = null;
  if (!res.ok) {
    if (res.aborted) return;
    if (res.err.kind === "control" && res.err.code === "stale") {
      clearSliceForStale(sliceErrorText(res.err));
      return;
    }
    const msg = sliceErrorText(res.err);
    setD((s) => ({ slice: { ...s.slice, pageLoading: false, pageError: msg } }));
    logLine("error", `Tensor slice refused${res.err.kind === "control" ? ` (${res.err.code})` : ""}: ${res.err.message}`);
    return;
  }
  const cur = D();
  const curSnap = cur.snapshot;
  if (!curSnap || curSnap.control_id !== snap.control_id || curSnap.revision !== snap.revision || curSnap.cursor !== snap.cursor) return;
  const body = res.value;
  const bindErr = validateSliceBinding(body, curSnap, desc.event.index, desc.event.fingerprint);
  if (bindErr) {
    setD((s) => ({
      slice: { ...s.slice, pageLoading: false, pageError: bindErr, chart: { ...s.slice.chart, loading: false } },
    }));
    return;
  }
  const viewScope: TensorSelectionScope = {
    controlId: body.control_id,
    runId: body.run_id,
    branch: body.branch,
    sequence: body.sequence,
    revision: body.revision,
    cursor: body.cursor,
    eventIndex: body.descriptor.event.index,
    eventFingerprint: body.descriptor.event.fingerprint,
    axes: body.selection.axes.slice(),
    shape: body.selection.shape.slice(),
  };
  setD((s) => ({
    slice: {
      ...s.slice,
      scope: viewScope,
      descriptor: body,
      eventFingerprint: body.descriptor.event.fingerprint,
      appliedSelection: selection,
      view: body.selection,
      page: body.page,
      pageLoading: false,
      pageError: null,
      pageFetchedAt: Date.now(),
      selectedCell: null,
      focusRequest: null,
      lastCsv: null,
      chart: { ...resetChartState(s.slice.chart, true, true), loading: true },
      notice: `Slice loaded: [${body.selection.shape.join("×") || "scalar"}] · ${body.selection.is_copy ? "derived reduction copy" : "view over detached snapshot"} · ${body.page.returned}/${body.page.total} cell(s) · revision ${body.revision}.`,
    },
  }));
  const curDone = D();
  if (curDone.slice.scope && curDone.snapshot?.revision === snap.revision && curDone.snapshot?.cursor === snap.cursor) {
    void fetchTensorChart();
  }
}

export async function fetchSliceWindow(
  offset: number,
  limit: number,
  signal: AbortSignal,
  search?: TensorSearch,
): Promise<{ ok: true; response: TensorSliceResponse } | { ok: false; aborted?: boolean; stale?: boolean; error?: string }> {
  const d = D();
  const slice = d.slice;
  const snap = d.snapshot;
  const cap = d.capability;
  const descResp = slice.descriptor;
  if (!snap || !cap || !descResp || !slice.appliedSelection || d.ownershipLost || descResp.descriptor.kind !== "tensor") {
    return { ok: false, stale: true, error: "No applied tensor slice" };
  }
  const desc = descResp.descriptor;
  const req: TensorSliceRequest = {
    control_id: snap.control_id,
    owner_capability: cap,
    expected_revision: snap.revision,
    cursor: snap.cursor,
    event_index: desc.event.index,
    selection: slice.appliedSelection,
    offset,
    limit,
    ...(search ? { search } : {}),
  };
  const res = await callSliceApi(() => controlApi.tensorSlice(req, { signal }), signal);
  if (!res.ok) {
    if (res.aborted) return { ok: false, aborted: true };
    if (res.err.kind === "control" && res.err.code === "stale") {
      clearSliceForStale(sliceErrorText(res.err));
      return { ok: false, stale: true, error: sliceErrorText(res.err) };
    }
    if (res.err.kind === "control" && (res.err.code === "unauthorized" || res.err.code === "not_found")) {
      setOwnershipLost(res.err.message, res.err.code, res.err.status);
    }
    return { ok: false, error: sliceErrorText(res.err) };
  }
  const cur = D();
  const curSnap = cur.snapshot;
  if (!curSnap) return { ok: false, stale: true, error: "Live snapshot disappeared" };
  const bindErr = validateSliceBinding(res.value, curSnap, desc.event.index, desc.event.fingerprint);
  if (bindErr) {
    if (curSnap.control_id !== snap.control_id || curSnap.revision !== snap.revision || curSnap.cursor !== snap.cursor) {
      clearSliceForStale(bindErr);
    }
    return { ok: false, stale: true, error: bindErr };
  }
  const curDesc = cur.slice.descriptor?.descriptor;
  if (!curDesc || curDesc.event.fingerprint !== desc.event.fingerprint || curDesc.event.index !== desc.event.index) {
    return { ok: false, stale: true, error: "slice event changed" };
  }
  return { ok: true, response: res.value };
}

// ------------------------------------------------ linked charts (ticket 08)
type ChartBaseRequest = Omit<SliceChartRequest, "drill">;

function currentChartBase(d: DebugState): {
  req: ChartBaseRequest;
  snap: ControlSnapshot;
  desc: TensorDescribeResponse["descriptor"];
} | null {
  const slice = d.slice;
  const snap = d.snapshot;
  const cap = d.capability;
  const descResp = slice.descriptor;
  const scope = slice.scope;
  if (
    !snap || !cap || !descResp || d.ownershipLost || !slice.appliedSelection || !scope ||
    descResp.descriptor.kind !== "tensor" || !descResp.descriptor.available
  ) return null;
  if (
    scope.controlId !== snap.control_id || scope.revision !== snap.revision || scope.cursor !== snap.cursor ||
    scope.eventIndex !== descResp.descriptor.event.index ||
    scope.eventFingerprint !== descResp.descriptor.event.fingerprint
  ) return null;
  const req: ChartBaseRequest = {
    control_id: snap.control_id,
    owner_capability: cap,
    expected_revision: snap.revision,
    cursor: snap.cursor,
    event_index: descResp.descriptor.event.index,
    selection: slice.appliedSelection,
    kind: slice.chart.kind,
    bins: slice.chart.bins,
    scale: slice.chart.scale,
    top_n: slice.chart.topN,
    order: slice.chart.order,
  };
  return { req, snap, desc: descResp.descriptor };
}

function chartSummary(chart: SliceChartData): string {
  if (chart.kind === "histogram") {
    const acct = chart.accounting;
    return `Histogram · ${chart.bins?.length ?? 0} bin(s) · ${acct?.sum_bin_counts ?? 0}/${chart.totals.total_entries} entries binned · ${acct?.excluded_nonfinite ?? 0} nonfinite excluded · ${acct?.out_of_range ?? 0} outside range.`;
  }
  const w = chart.window;
  const returned = w?.returned ?? chart.points?.length ?? chart.cells?.length ?? 0;
  const total = chart.kind === "heatmap" ? (w?.total_cells ?? 0) : (w?.selected_total ?? chart.totals.included_finite);
  return `${chart.kind} · ${returned}/${total} raw cell(s) rendered · ${chart.totals.included_finite} finite · ${chart.totals.excluded.total} nonfinite excluded${w?.truncated ? " · bounded window" : ""}.`;
}

export async function fetchTensorChart(): Promise<void> {
  const d = D();
  const info = currentChartBase(d);
  if (!info) return;
  const { req, snap, desc } = info;
  try {
    sliceChartAbort?.abort();
    sliceChartDrillAbort?.abort();
  } catch {}
  sliceChartSeq += 1;
  sliceChartDrillSeq += 1;
  sliceChartDrillAbort = null;
  const ac = new AbortController();
  sliceChartAbort = ac;
  const seq = sliceChartSeq;
  setD((s) => ({
    slice: {
      ...s.slice,
      chart: {
        ...s.slice.chart,
        loading: true,
        error: null,
        notice: null,
        data: null,
        drill: null,
        drillLoading: false,
        drillError: null,
        selectedBin: null,
        selectedGroup: null,
      },
    },
  }));
  const res = await callSliceApi(() => controlApi.tensorChart(req, { signal: ac.signal }), ac.signal);
  if (seq !== sliceChartSeq) return;
  if (sliceChartAbort === ac) sliceChartAbort = null;
  if (!res.ok) {
    if (res.aborted) return;
    if (res.err.kind === "control" && res.err.code === "stale") {
      clearSliceForStale(sliceErrorText(res.err));
      return;
    }
    if (res.err.kind === "control" && (res.err.code === "unauthorized" || res.err.code === "not_found")) {
      setOwnershipLost(res.err.message, res.err.code, res.err.status);
    }
    const msg = sliceErrorText(res.err);
    setD((s) => ({
      slice: { ...s.slice, chart: { ...s.slice.chart, loading: false, error: msg, data: null, fetchedAt: null } },
    }));
    return;
  }
  const cur = D();
  const curSnap = cur.snapshot;
  if (!curSnap || curSnap.control_id !== snap.control_id || curSnap.revision !== snap.revision || curSnap.cursor !== snap.cursor) return;
  const body = res.value;
  const bindErr = validateChartBinding(body, curSnap, desc.event.index, desc.event.fingerprint);
  if (bindErr) {
    setD((s) => ({
      slice: { ...s.slice, chart: { ...s.slice.chart, loading: false, error: bindErr, data: null } },
    }));
    return;
  }
  const curSlice = cur.slice;
  if (
    !curSlice.descriptor || curSlice.descriptor.descriptor.event.index !== desc.event.index ||
    curSlice.descriptor.descriptor.event.fingerprint !== desc.event.fingerprint ||
    JSON.stringify(curSlice.appliedSelection ?? null) !== JSON.stringify(req.selection ?? null) ||
    curSlice.chart.kind !== req.kind || curSlice.chart.bins !== req.bins || curSlice.chart.scale !== req.scale ||
    curSlice.chart.topN !== req.top_n || curSlice.chart.order !== req.order
  ) {
    return;
  }
  setD((s) => {
    const chart = s.slice.chart;
    let lockedDomain = chart.lockedDomain;
    if (chart.lockScale && !lockedDomain) {
      const axis = body.chart.domains?.axis;
      if (axis && axis.min != null && axis.max != null) lockedDomain = { min: axis.min, max: axis.max };
    }
    return {
      slice: {
        ...s.slice,
        chart: {
          ...chart,
          loading: false,
          error: null,
          data: body.chart,
          fetchedAt: Date.now(),
          lockedDomain,
          notice: chartSummary(body.chart),
        },
      },
    };
  });
}

export type ChartSettingPatch = Partial<
  Pick<
    TensorChartState,
    "kind" | "bins" | "scale" | "topN" | "order" | "lockScale" | "lockedDomain" | "zoomDomain" | "brush"
  >
>;

export function updateChartSettings(patchIn: ChartSettingPatch): void {
  const cur = D().slice.chart;
  const patch: ChartSettingPatch = { ...patchIn };
  if (patch.bins !== undefined) {
    patch.bins = Math.max(1, Math.min(128, Math.round(Number(patch.bins) || 1)));
  }
  if (patch.topN !== undefined) {
    patch.topN = Math.max(0, Math.min(100000, Math.round(Number(patch.topN) || 0)));
  }
  const next: TensorChartState = { ...cur, ...patch };
  if (patch.lockScale === true && !next.lockedDomain) {
    const dom = cur.zoomDomain ?? cur.lockedDomain ?? cur.data?.domains?.axis;
    if (dom && dom.min != null && dom.max != null) {
      next.lockedDomain = { min: dom.min, max: dom.max };
    } else {
      next.lockedDomain = null;
    }
  }
  if (patch.lockScale === false) next.lockedDomain = null;
  if (next.lockedDomain && !(Number.isFinite(next.lockedDomain.min) && Number.isFinite(next.lockedDomain.max))) {
    next.lockedDomain = null;
  }
  if (next.zoomDomain && !(Number.isFinite(next.zoomDomain.min) && Number.isFinite(next.zoomDomain.max))) {
    next.zoomDomain = null;
  }
  if (patch.scale === "log" && next.lockScale && next.lockedDomain && next.lockedDomain.min <= 0) {
    next.lockedDomain = null;
  }
  if (next.brush && !(Number.isFinite(next.brush.min) && Number.isFinite(next.brush.max))) {
    next.brush = null;
  }
  const refetchKeys: (keyof ChartSettingPatch)[] = ["kind", "bins", "scale", "topN", "order"];
  const needsFetch = refetchKeys.some((k) => (patch as any)[k] !== undefined && (patch as any)[k] !== (cur as any)[k]);
  const canFetch = needsFetch && !!currentChartBase(D());
  if (needsFetch) {
    next.data = null;
    next.loading = canFetch;
    next.error = null;
    next.fetchedAt = null;
    next.drill = null;
    next.drillLoading = false;
    next.drillError = null;
    next.selectedBin = null;
    next.selectedGroup = null;
    next.brush = null;
    next.notice = null;
    try {
      sliceChartDrillAbort?.abort();
    } catch {}
    sliceChartDrillSeq += 1;
    sliceChartDrillAbort = null;
  }
  setD((s) => ({ slice: { ...s.slice, chart: next } }));
  if (canFetch) void fetchTensorChart();
}

export function resetChartView(): void {
  const cur = D().slice.chart;
  const next: TensorChartState = {
    ...cur,
    scale: "linear",
    bins: 32,
    topN: 0,
    order: "index",
    lockScale: false,
    lockedDomain: null,
    zoomDomain: null,
    brush: null,
    selectedBin: null,
    selectedGroup: null,
    drill: null,
    drillLoading: false,
    drillError: null,
    notice: null,
  };
  try {
    sliceChartDrillAbort?.abort();
  } catch {}
  sliceChartDrillSeq += 1;
  sliceChartDrillAbort = null;
  const needsFetch = cur.scale !== next.scale || cur.bins !== next.bins || cur.topN !== next.topN ||
    cur.order !== next.order || !cur.data || cur.error != null;
  const canFetch = needsFetch && !!currentChartBase(D());
  if (needsFetch) {
    next.data = null;
    next.loading = canFetch;
    next.error = null;
    next.fetchedAt = null;
  }
  setD((s) => ({ slice: { ...s.slice, chart: next } }));
  if (canFetch) void fetchTensorChart();
}

function jsonClone<T>(value: T): T {
  return JSON.parse(JSON.stringify(value));
}

export function pinChartBaseline(): void {
  const d = D();
  const slice = d.slice;
  const data = slice.chart.data;
  const scope = slice.scope;
  const snap = d.snapshot;
  const desc = slice.descriptor?.descriptor;
  if (!snap || !scope || !data || !desc || d.ownershipLost) {
    setD((s) => ({
      slice: { ...s.slice, chart: { ...s.slice.chart, notice: "Inspect a tensor view before pinning a baseline series." } },
    }));
    return;
  }
  if (
    scope.controlId !== snap.control_id || scope.revision !== snap.revision || scope.cursor !== snap.cursor ||
    scope.eventIndex !== desc.event.index || scope.eventFingerprint !== desc.event.fingerprint ||
    data.axes.join(",") !== scope.axes.join(",") || data.shape.join("x") !== scope.shape.join("x")
  ) {
    setD((s) => ({
      slice: { ...s.slice, chart: { ...s.slice.chart, notice: "Cannot pin baseline: chart scope is stale for the current revision/event/axes." } },
    }));
    return;
  }
  if (data.kind === "histogram" || !data.raw) {
    setD((s) => ({
      slice: {
        ...s.slice,
        chart: {
          ...s.slice.chart,
          notice: "Pin baseline requires a raw series chart (line, scatter, signed bars or heatmap); histogram bins are aggregated.",
        },
      },
    }));
    return;
  }
  const sourcePoints = data.kind === "heatmap" ? (data.cells ?? []) : (data.points ?? []);
  if (!sourcePoints.length) {
    setD((s) => ({
      slice: { ...s.slice, chart: { ...s.slice.chart, notice: "No raw cells or points are available to pin as a baseline series." } },
    }));
    return;
  }
  const returned = sourcePoints.length;
  const totalPoints = data.kind === "heatmap"
    ? (data.window?.total_cells ?? data.layout?.total_cells ?? returned)
    : (data.window?.matched_total ?? data.window?.total_points ?? returned);
  const truncated = !!(data.window?.truncated || data.ranking?.truncated_by_top_n || data.layout?.truncated);
  const baseline: ChartBaseline = {
    id: `baseline-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`,
    pinnedAt: Date.now(),
    controlId: scope.controlId,
    runId: scope.runId,
    branch: scope.branch,
    sequence: scope.sequence,
    revision: scope.revision,
    cursor: scope.cursor,
    eventIndex: desc.event.index,
    eventFingerprint: desc.event.fingerprint,
    operation: desc.event.operation,
    axes: data.axes.slice(),
    shape: data.shape.slice(),
    dtype: data.dtype,
    units: data.units,
    selection: slice.appliedSelection ? jsonClone(slice.appliedSelection) : null,
    kind: data.kind,
    scale: jsonClone(data.scale),
    domains: jsonClone(data.domains),
    points: sourcePoints.map((p) => ({ ...p, coord: p.coord.slice() })),
    returnedPoints: returned,
    totalPoints,
    truncated,
    sourceLabel:
      `Pinned ${data.kind} series · event #${desc.event.index} ${desc.event.operation} · rev ${scope.revision} · run ${scope.runId} · ` +
      `axes ${data.axes.join(", ") || "scalar"} · shape [${data.shape.join("×") || "scalar"}] · ${returned} raw cell(s)` +
      `${truncated ? ` of ${totalPoints} (bounded subset)` : ""}`,
  };
  setD((s) => ({
    slice: {
      ...s.slice,
      chart: {
        ...s.slice.chart,
        baseline,
        notice: `Pinned series baseline from event #${desc.event.index} (${data.kind}, rev ${scope.revision}); overlay uses the shared value scale with origin labelled.`,
      },
    },
  }));
}

export function clearChartBaseline(): void {
  setD((s) => ({
    slice: {
      ...s.slice,
      chart: {
        ...s.slice.chart,
        baseline: null,
        notice: "Cleared pinned baseline series.",
      },
    },
  }));
}

function traceAxes(d: DebugState): string[] {
  const view = d.slice.view;
  if (view) return view.axes.slice();
  return (d.slice.descriptor?.descriptor.tensor.axes ?? []).slice();
}

function defaultTraceAxis(d: DebugState): string {
  const axes = traceAxes(d);
  if (!axes.length) return "";
  for (const preferred of ["token", "query", "key"]) {
    if (axes.includes(preferred)) return preferred;
  }
  return axes[axes.length - 1];
}

function defaultTraceFixed(d: DebugState, axis: string): Record<string, string> {
  const view = d.slice.view;
  const axes = view?.axes ?? traceAxes(d);
  const shape = view?.shape ?? d.slice.descriptor?.descriptor.tensor.shape ?? [];
  const selected = d.slice.selectedCell;
  const fixed: Record<string, string> = {};
  axes.forEach((ax, i) => {
    if (ax === axis) return;
    let value = 0;
    if (selected && selected.coord.length === axes.length) {
      const c = selected.coord[i];
      const dim = Math.max(1, shape[i] ?? 1);
      if (Number.isInteger(c) && c >= 0 && c < dim) value = c;
    }
    fixed[ax] = String(value);
  });
  return fixed;
}

export function openTraceMode(mode: "off" | "axis" | "history"): void {
  const d = D();
  const cur = d.slice.chart.trace;
  if (mode === "off") {
    try {
      sliceTraceAbort?.abort();
    } catch {}
    sliceTraceSeq += 1;
    sliceTraceAbort = null;
    setD((s) => ({
      slice: {
        ...s.slice,
        chart: {
          ...s.slice.chart,
          trace: { ...s.slice.chart.trace, mode: "off", loading: false, error: null, notice: null },
        },
      },
    }));
    return;
  }
  if (mode === "axis") {
    const axes = traceAxes(d);
    const axis = cur.axis && axes.includes(cur.axis) ? cur.axis : defaultTraceAxis(d);
    const fixed = cur.axis === axis && Object.keys(cur.fixed).length ? cur.fixed : defaultTraceFixed(d, axis);
    setD((s) => ({
      slice: {
        ...s.slice,
        chart: {
          ...s.slice.chart,
          trace: {
            ...s.slice.chart.trace,
            mode: "axis",
            axis,
            fixed,
            data: null,
            loading: false,
            error: axis ? null : "No named axes available to trace.",
            notice: null,
          },
        },
      },
    }));
    if (axis) void fetchAxisTrace();
    return;
  }
  // history mode: pick a sensible default operation from bounded history metrics
  const ops: string[] = [];
  for (const ev of d.events) {
    if (ev.metrics && typeof ev.metrics === "object" && !ops.includes(ev.operation)) ops.push(ev.operation);
  }
  let operation = cur.history.operation;
  if (!operation || !ops.includes(operation)) {
    operation = ["scores", "logits", "softmax", "mask_apply", "embed"].find((o) => ops.includes(o)) ?? ops[0] ?? "";
  }
  setD((s) => ({
    slice: {
      ...s.slice,
      chart: {
        ...s.slice.chart,
        trace: {
          ...s.slice.chart.trace,
          mode: "history",
          data: null,
          loading: false,
          error: null,
          notice: null,
          history: { ...s.slice.chart.trace.history, operation },
        },
      },
    },
  }));
}

export function updateTraceAxisConfig(patch: { axis?: string; fixed?: Record<string, string> }): void {
  const d = D();
  const cur = d.slice.chart.trace;
  const nextAxis = patch.axis !== undefined ? patch.axis : cur.axis;
  const nextFixed = patch.fixed !== undefined
    ? { ...patch.fixed }
    : (patch.axis !== undefined && patch.axis !== cur.axis ? defaultTraceFixed(d, nextAxis) : { ...cur.fixed });
  try {
    sliceTraceAbort?.abort();
  } catch {}
  sliceTraceSeq += 1;
  sliceTraceAbort = null;
  setD((s) => ({
    slice: {
      ...s.slice,
      chart: {
        ...s.slice.chart,
        trace: {
          ...s.slice.chart.trace,
          axis: nextAxis,
          fixed: nextFixed,
          data: null,
          loading: false,
          error: null,
          notice: null,
        },
      },
    },
  }));
}

export function updateTraceHistorySettings(patch: Partial<ChartHistoryTraceSettings>): void {
  setD((s) => ({
    slice: {
      ...s.slice,
      chart: {
        ...s.slice.chart,
        trace: {
          ...s.slice.chart.trace,
          history: { ...s.slice.chart.trace.history, ...patch },
          error: null,
          notice: null,
        },
      },
    },
  }));
}

export async function fetchAxisTrace(): Promise<void> {
  const d = D();
  const info = currentChartBase(d);
  const trace = d.slice.chart.trace;
  const fail = (message: string) => {
    setD((s) => ({
      slice: {
        ...s.slice,
        chart: {
          ...s.slice.chart,
          trace: { ...s.slice.chart.trace, loading: false, error: message, data: null },
        },
      },
    }));
  };
  if (!info) {
    fail("No applied tensor view is bound to the current revision; apply a slice selection first.");
    return;
  }
  const axes = d.slice.view?.axes ?? [];
  const shape = d.slice.view?.shape ?? [];
  const axis = trace.axis;
  if (!axes.length) {
    fail("Scalar view has no named axis to trace.");
    return;
  }
  if (!axis || !axes.includes(axis)) {
    fail(`Choose a named trace axis from the current view (${axes.join(", ")}).`);
    return;
  }
  const fixedNums: Record<string, number> = {};
  for (const ax of axes) {
    if (ax === axis) continue;
    const raw = String(trace.fixed[ax] ?? "0").trim();
    if (!/^-?\d+$/.test(raw)) {
      fail(`Fixed coordinate for ${ax} must be an integer.`);
      return;
    }
    const value = Number(raw);
    const dim = Math.max(1, shape[axes.indexOf(ax)] ?? 1);
    if (!Number.isSafeInteger(value) || value < 0 || value >= dim) {
      fail(`Fixed coordinate ${ax}=${raw} must be within 0..${dim - 1}.`);
      return;
    }
    fixedNums[ax] = value;
  }
  try {
    sliceTraceAbort?.abort();
  } catch {}
  sliceTraceSeq += 1;
  const seq = sliceTraceSeq;
  const ac = new AbortController();
  sliceTraceAbort = ac;
  const req: SliceChartRequest = {
    ...info.req,
    kind: "line",
    scale: "linear",
    top_n: 0,
    order: "index",
    offset: 0,
    trace: { mode: "axis", axis, fixed: fixedNums },
  };
  delete (req as { limit?: number | null }).limit;
  delete (req as { bins?: number }).bins;
  delete (req as { drill?: unknown }).drill;
  setD((s) => ({
    slice: {
      ...s.slice,
      chart: {
        ...s.slice.chart,
        trace: { ...s.slice.chart.trace, loading: true, error: null, notice: null, data: null },
      },
    },
  }));
  const res = await callSliceApi(() => controlApi.tensorChart(req, { signal: ac.signal }), ac.signal);
  if (seq !== sliceTraceSeq) return;
  if (sliceTraceAbort === ac) sliceTraceAbort = null;
  if (!res.ok) {
    if (res.aborted) return;
    if (res.err.kind === "control" && res.err.code === "stale") {
      clearSliceForStale(sliceErrorText(res.err));
      return;
    }
    if (res.err.kind === "control" && (res.err.code === "unauthorized" || res.err.code === "not_found")) {
      setOwnershipLost(res.err.message, res.err.code, res.err.status);
    }
    fail(sliceErrorText(res.err));
    return;
  }
  const cur = D();
  const curSnap = cur.snapshot;
  if (!curSnap || curSnap.control_id !== info.snap.control_id || curSnap.revision !== info.snap.revision || curSnap.cursor !== info.snap.cursor) return;
  const body = res.value;
  const bindErr = validateChartBinding(body, curSnap, info.desc.event.index, info.desc.event.fingerprint);
  if (bindErr) {
    fail(bindErr);
    return;
  }
  const curSlice = cur.slice;
  if (
    !curSlice.descriptor || curSlice.descriptor.descriptor.event.index !== info.desc.event.index ||
    curSlice.descriptor.descriptor.event.fingerprint !== info.desc.event.fingerprint ||
    JSON.stringify(curSlice.appliedSelection ?? null) !== JSON.stringify(info.req.selection ?? null) ||
    curSlice.chart.trace.axis !== axis || curSlice.chart.trace.mode !== "axis"
  ) {
    return;
  }
  const tr = body.chart.trace;
  if (!tr || tr.mode !== "axis" || tr.axis !== axis) {
    fail("Malformed named-axis trace response.");
    return;
  }
  const summary = `Trace along ${tr.axis} · fixed ${Object.entries(tr.fixed_resolved ?? tr.fixed).map(([k, v]) => `${k}=${v}`).join(", ") || "none"} · ${tr.finite_positions}/${tr.total_positions} finite position(s) · ${tr.gaps_total} gap(s)${tr.token_uids_matched ? " · token UIDs mapped" : ""}${body.chart.window?.truncated ? " · bounded window" : ""}.`;
  setD((s) => ({
    slice: {
      ...s.slice,
      chart: {
        ...s.slice.chart,
        trace: {
          ...s.slice.chart.trace,
          loading: false,
          error: null,
          data: body.chart,
          fetchedAt: Date.now(),
          notice: summary,
        },
      },
    },
  }));
}

export function linkHistoryTraceEvent(eventIndex: number): void {
  if (!Number.isFinite(eventIndex)) return;
  selectEvent(eventIndex);
  setD((s) => ({
    slice: {
      ...s.slice,
      chart: {
        ...s.slice.chart,
        trace: {
          ...s.slice.chart.trace,
          notice: `Linked history trace point to event #${eventIndex} (selected in the bounded event index).`,
        },
      },
    },
  }));
  try {
    if (typeof document !== "undefined") {
      const el = document.querySelector<HTMLElement>(`[data-dbg-focus="dbg-event-${eventIndex}"]`);
      el?.scrollIntoView({ block: "center" });
    }
  } catch {}
}

async function loadChartDrill(
  drillReq: { bin_index?: number; group?: SliceChartDrillGroup; offset: number; limit: number },
  selected: { binIndex: number | null; group: SliceChartDrillGroup | null },
  append = false,
): Promise<void> {
  const d = D();
  const info = currentChartBase(d);
  if (!info || d.slice.chart.kind !== "histogram") return;
  const { snap, desc } = info;
  try {
    sliceChartDrillAbort?.abort();
  } catch {}
  const ac = new AbortController();
  sliceChartDrillAbort = ac;
  sliceChartDrillSeq += 1;
  const seq = sliceChartDrillSeq;
  const req: SliceChartRequest = { ...info.req, drill: drillReq };
  setD((s) => ({
    slice: {
      ...s.slice,
      chart: {
        ...s.slice.chart,
        selectedBin: selected.binIndex,
        selectedGroup: selected.group,
        drillLoading: true,
        drillError: null,
        drill: append ? s.slice.chart.drill : null,
        notice: null,
      },
    },
  }));
  const res = await callSliceApi(() => controlApi.tensorChart(req, { signal: ac.signal }), ac.signal);
  if (seq !== sliceChartDrillSeq) return;
  if (sliceChartDrillAbort === ac) sliceChartDrillAbort = null;
  if (!res.ok) {
    if (res.aborted) return;
    if (res.err.kind === "control" && res.err.code === "stale") {
      clearSliceForStale(sliceErrorText(res.err));
      return;
    }
    if (res.err.kind === "control" && (res.err.code === "unauthorized" || res.err.code === "not_found")) {
      setOwnershipLost(res.err.message, res.err.code, res.err.status);
    }
    setD((s) => ({
      slice: { ...s.slice, chart: { ...s.slice.chart, drillLoading: false, drillError: sliceErrorText(res.err) } },
    }));
    return;
  }
  const cur = D();
  const curSnap = cur.snapshot;
  if (!curSnap || curSnap.control_id !== snap.control_id || curSnap.revision !== snap.revision || curSnap.cursor !== snap.cursor) return;
  const body = res.value;
  const bindErr = validateChartBinding(body, curSnap, desc.event.index, desc.event.fingerprint);
  if (bindErr) {
    setD((s) => ({
      slice: { ...s.slice, chart: { ...s.slice.chart, drillLoading: false, drillError: bindErr } },
    }));
    return;
  }
  const result = body.chart.drill ?? null;
  setD((s) => {
    const prev = s.slice.chart.drill;
    let merged = result;
    if (append && result && prev && prev.group === result.group && prev.bin_index === result.bin_index) {
      merged = {
        ...result,
        offset: prev.offset,
        returned: prev.cells.length + result.cells.length,
        cells: [...prev.cells, ...result.cells],
      };
    }
    return {
      slice: {
        ...s.slice,
        chart: {
          ...s.slice.chart,
          drill: merged,
          drillLoading: false,
          drillError: null,
          notice: result
            ? `${result.group_label}: ${result.total_members} raw member(s), showing ${result.returned}${result.has_more ? " (more available)" : ""}.`
            : "No drill members returned.",
        },
      },
    };
  });
}

export function drillChartBin(binIndex: number): void {
  void loadChartDrill(
    { bin_index: binIndex, offset: 0, limit: 64 },
    { binIndex, group: null },
  );
}

export function drillChartGroup(group: SliceChartDrillGroup): void {
  void loadChartDrill(
    { group, offset: 0, limit: 64 },
    { binIndex: null, group },
  );
}

export function loadMoreChartDrill(): void {
  const chart = D().slice.chart;
  const drill = chart.drill;
  if (!drill || !drill.has_more || drill.next_offset == null) return;
  const selected = {
    binIndex: drill.group === "bin" ? drill.bin_index : null,
    group: drill.group === "bin" ? null : (drill.group as SliceChartDrillGroup),
  };
  const req = drill.group === "bin"
    ? { bin_index: drill.bin_index ?? undefined, offset: drill.next_offset, limit: drill.limit }
    : { group: drill.group as SliceChartDrillGroup, offset: drill.next_offset, limit: drill.limit };
  void loadChartDrill(req, selected, true);
}

export function clearChartDrill(): void {
  try {
    sliceChartDrillAbort?.abort();
  } catch {}
  sliceChartDrillSeq += 1;
  sliceChartDrillAbort = null;
  setD((s) => ({
    slice: {
      ...s.slice,
      chart: {
        ...s.slice.chart,
        selectedBin: null,
        selectedGroup: null,
        drill: null,
        drillLoading: false,
        drillError: null,
        notice: null,
      },
    },
  }));
}

export function selectChartCell(cell: SliceCell): void {
  const d = D();
  const slice = d.slice;
  const snap = d.snapshot;
  const scope = slice.scope;
  const desc = slice.descriptor?.descriptor;
  const view = slice.view;
  const chart = slice.chart.data;
  const traceData = slice.chart.trace?.data;
  if (!snap || !scope || !desc || !view || (!chart && !traceData) || d.ownershipLost) {
    setD((s) => ({ slice: { ...s.slice, chart: { ...s.slice.chart, notice: "No chart selection available." } } }));
    return;
  }
  if (
    scope.controlId !== snap.control_id || scope.revision !== snap.revision || scope.cursor !== snap.cursor ||
    scope.eventIndex !== desc.event.index || scope.eventFingerprint !== desc.event.fingerprint ||
    view.shape.join("x") !== scope.shape.join("x") || view.axes.join(",") !== scope.axes.join(",")
  ) {
    setD((s) => ({
      slice: {
        ...s.slice,
        chart: { ...s.slice.chart, notice: "Chart selection rejected: chart scope does not match the current revision/event/axes." },
      },
    }));
    return;
  }
  if (cell.coord.length !== view.shape.length) return;
  const candidates: SliceCell[] = [
    ...(chart?.cells ?? []),
    ...(chart?.points ?? []),
    ...(chart?.drill?.cells ?? []),
    ...(slice.chart.drill?.cells ?? []),
    ...(traceData?.cells ?? []),
    ...(traceData?.points ?? []),
  ];
  const match = candidates.find(
    (c) => c.flat_index === cell.flat_index && c.exact === cell.exact && c.coord.join(",") === cell.coord.join(","),
  );
  if (!match) {
    setD((s) => ({
      slice: { ...s.slice, chart: { ...s.slice.chart, notice: "Chart cell is not part of the current chart or trace response." } },
    }));
    return;
  }
  const clean: SliceCell = {
    flat_index: match.flat_index,
    coord: match.coord.slice(),
    value: match.value,
    exact: match.exact,
    masked: match.masked,
    nonfinite: match.nonfinite,
  };
  selectSliceCell(clean, { focus: true });
  if (D().selectedEventIndex !== desc.event.index) {
    selectEvent(desc.event.index);
  }
  let tokenLink: string | null = null;
  const trInfo = traceData?.trace;
  if (trInfo && trInfo.mode === "axis") {
    const axIdx = view.axes.indexOf(trInfo.axis);
    if (axIdx >= 0 && trInfo.token_uids_matched) {
      const axisPos = clean.coord[axIdx];
      const uid = axisPos != null && axisPos >= 0 && axisPos < trInfo.token_uids.length ? trInfo.token_uids[axisPos] : null;
      if (uid != null) {
        const tokens = snap.run?.prompt?.encoding?.tokens ?? [];
        const tokIdx = tokens.findIndex((t) => t.uid === uid);
        if (tokIdx >= 0) {
          setD({ selToken: tokIdx });
          tokenLink = `token uid ${uid} → prompt token #${tokIdx + 1}`;
        } else {
          tokenLink = `event token id ${uid} (no matching prompt token uid; event #${desc.event.index} and grid cell linked)`;
        }
      }
    }
  }
  const linkText = tokenLink ? ` · ${tokenLink}` : "";
  const viaTrace = traceData && !chart ? "trace" : traceData?.trace ? "chart/trace" : "chart";
  setD((s) => ({
    slice: {
      ...s.slice,
      chart: {
        ...s.slice.chart,
        notice: `${viaTrace} → grid: selected [${clean.coord.join(", ")}] exact ${clean.exact}${linkText}.`,
        trace: s.slice.chart.trace.data
          ? { ...s.slice.chart.trace, notice: `Selected trace cell [${clean.coord.join(", ")}] exact ${clean.exact}${linkText}.` }
          : s.slice.chart.trace,
      },
    },
  }));
}

function histogramBinForValue(chart: SliceChartData, value: number): number | null {
  const bins = chart.bins ?? [];
  if (!bins.length || !Number.isFinite(value)) return null;
  for (let i = 0; i < bins.length; i++) {
    const b = bins[i];
    if (b.lo == null || b.hi == null) continue;
    if (b.lo === b.hi) {
      if (value === b.lo) return b.index;
    } else if (i === bins.length - 1) {
      if (value >= b.lo && value <= b.hi) return b.index;
    } else if (value >= b.lo && value < b.hi) {
      return b.index;
    }
  }
  return null;
}

export function locateSelectedChartBin(): void {
  const d = D();
  const cell = d.slice.selectedCell;
  const chart = d.slice.chart.data;
  if (!chart || chart.kind !== "histogram") {
    setD((s) => ({ slice: { ...s.slice, chart: { ...s.slice.chart, notice: "Switch to histogram to locate the selected cell." } } }));
    return;
  }
  if (!cell) {
    setD((s) => ({ slice: { ...s.slice, chart: { ...s.slice.chart, notice: "Select a cell first to locate its bin." } } }));
    return;
  }
  if (cell.nonfinite || typeof cell.value !== "number") {
    drillChartGroup("nonfinite");
    return;
  }
  if (cell.masked) {
    drillChartGroup("masked");
    return;
  }
  const binIdx = histogramBinForValue(chart, cell.value);
  if (binIdx == null) {
    setD((s) => ({
      slice: { ...s.slice, chart: { ...s.slice.chart, notice: "Selected value is outside the histogram bins; inspect excluded counts." } },
    }));
    return;
  }
  drillChartBin(binIdx);
}

export async function runTensorSearch() {
  const d = D();
  const slice = d.slice;
  const snap = d.snapshot;
  const cap = d.capability;
  const descResp = slice.descriptor;
  if (!snap || !cap || !descResp || !slice.appliedSelection || d.ownershipLost) return;
  const desc = descResp.descriptor;
  if (desc.kind !== "tensor") return;
  const query = slice.searchQuery.trim();
  if (!query) {
    setD((s) => ({ slice: { ...s.slice, searchError: "Enter a coordinate (e.g. 0,12) or value (e.g. 0.5, nan, -inf, masked)." } }));
    return;
  }
  try {
    sliceSearchAbort?.abort();
  } catch {}
  const ac = new AbortController();
  sliceSearchAbort = ac;
  const seq = ++sliceSearchSeq;
  setD((s) => ({ slice: { ...s.slice, searchLoading: true, searchError: null } }));
  const req: TensorSliceRequest = {
    control_id: snap.control_id,
    owner_capability: cap,
    expected_revision: snap.revision,
    cursor: snap.cursor,
    event_index: desc.event.index,
    selection: slice.appliedSelection,
    offset: 0,
    limit: 1,
    search: { query, mode: slice.searchMode, limit: 50 },
  };
  const res = await callSliceApi(() => controlApi.tensorSlice(req, { signal: ac.signal }), ac.signal);
  if (seq !== sliceSearchSeq) return;
  if (sliceSearchAbort === ac) sliceSearchAbort = null;
  if (!res.ok) {
    if (res.aborted) return;
    if (res.err.kind === "control" && res.err.code === "stale") {
      clearSliceForStale(sliceErrorText(res.err));
      return;
    }
    const msg = sliceErrorText(res.err);
    setD((s) => ({ slice: { ...s.slice, searchLoading: false, searchError: msg, searchResult: null } }));
    return;
  }
  const cur = D();
  const curSnap = cur.snapshot;
  if (!curSnap || curSnap.control_id !== snap.control_id || curSnap.revision !== snap.revision || curSnap.cursor !== snap.cursor) return;
  const bindErr = validateSliceBinding(res.value, curSnap, desc.event.index, desc.event.fingerprint);
  if (bindErr) {
    setD((s) => ({ slice: { ...s.slice, searchLoading: false, searchError: bindErr } }));
    return;
  }
  setD((s) => ({
    slice: {
      ...s.slice,
      searchLoading: false,
      searchError: null,
      searchResult: res.value.search,
      notice: res.value.search
        ? `${res.value.search.total_matches} match(es) for ${res.value.search.mode} search ${JSON.stringify(res.value.search.query)}${res.value.search.truncated ? ` (showing first ${res.value.search.returned})` : ""}.`
        : null,
    },
  }));
}

export function selectSliceCell(cell: SliceCell | null, opts?: { focus?: boolean }) {
  setD((d) => ({
    slice: {
      ...d.slice,
      selectedCell: cell,
      focusRequest: opts?.focus && cell
        ? { coord: cell.coord.slice(), seq: (d.slice.focusRequest?.seq ?? 0) + 1 }
        : d.slice.focusRequest,
    },
  }));
}

export function jumpToSearchMatch(match: SliceCell) {
  setD((d) => ({
    slice: {
      ...d.slice,
      selectedCell: match,
      focusRequest: { coord: match.coord.slice(), seq: (d.slice.focusRequest?.seq ?? 0) + 1 },
    },
  }));
}

export function pinSelectedCell() {
  const d = D();
  const slice = d.slice;
  const snap = d.snapshot;
  const descResp = slice.descriptor;
  const cell = slice.selectedCell;
  if (!snap || !descResp || !cell) {
    setD((s) => ({ slice: { ...s.slice, notice: "Select a cell before pinning it." } }));
    return;
  }
  const desc = descResp.descriptor;
  const axes = (slice.view?.axes ?? desc.tensor.axes).slice();
  const fp = desc.event.fingerprint;
  const scope = slice.scope;
  if (
    !scope || scope.controlId !== snap.control_id || scope.revision !== snap.revision || scope.cursor !== snap.cursor ||
    scope.eventIndex !== desc.event.index || scope.eventFingerprint !== fp ||
    scope.axes.join(",") !== axes.join(",") || cell.coord.length !== axes.length
  ) {
    setD((s) => ({
      slice: { ...s.slice, notice: "Selected cell is stale for the current run/revision/event/axes scope; inspect and select again." },
    }));
    return;
  }
  const duplicate = slice.pins.some((p) =>
    p.controlId === scope.controlId && p.runId === scope.runId && p.revision === scope.revision &&
    p.eventIndex === desc.event.index && p.eventFingerprint === fp && p.axes.join(",") === axes.join(",") &&
    p.coord.join(",") === cell.coord.join(",") && p.exact === cell.exact
  );
  if (duplicate) {
    setD((s) => ({ slice: { ...s.slice, notice: "That exact cell is already pinned." } }));
    return;
  }
  const pin: TensorPin = {
    id: `pin-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`,
    controlId: scope.controlId,
    runId: scope.runId,
    branch: scope.branch,
    sequence: scope.sequence,
    eventIndex: desc.event.index,
    eventFingerprint: fp,
    operation: desc.event.operation,
    revision: scope.revision,
    cursor: scope.cursor,
    axes,
    coord: cell.coord.slice(),
    exact: cell.exact,
    value: cell.value,
    masked: cell.masked,
    nonfinite: cell.nonfinite,
    label: `#${desc.event.index} ${desc.event.operation} (${axes.map((a, i) => `${a}=${cell.coord[i] ?? "?"}`).join(", ") || "scalar"}) · run ${scope.runId} · rev ${scope.revision}`,
    at: Date.now(),
  };
  setD((s) => ({
    slice: {
      ...s.slice,
      pins: [...s.slice.pins, pin].slice(-32),
      notice: `Pinned ${pin.exact} at rev ${pin.revision} (${pin.label}).`,
    },
  }));
}

export function removeTensorPin(id: string) {
  setD((s) => ({ slice: { ...s.slice, pins: s.slice.pins.filter((p) => p.id !== id) } }));
}

export function clearTensorPins() {
  setD((s) => ({ slice: { ...s.slice, pins: [] } }));
}

async function writeClipboard(text: string): Promise<boolean> {
  try {
    if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {}
  try {
    if (typeof document === "undefined") return false;
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    return ok;
  } catch {
    return false;
  }
}

export async function copySelectedCell(what: "exact" | "value" | "coord") {
  const d = D();
  const cell = d.slice.selectedCell;
  if (!cell) {
    setD((s) => ({ slice: { ...s.slice, notice: "Select a cell to copy." } }));
    return;
  }
  let text = cell.exact;
  if (what === "value") text = typeof cell.value === "number" ? String(cell.value) : cell.value;
  if (what === "coord") {
    const axes = d.slice.view?.axes ?? d.slice.descriptor?.descriptor.tensor.axes ?? [];
    text = JSON.stringify(Object.fromEntries(axes.map((a, i) => [a, cell.coord[i]])));
  }
  const ok = await writeClipboard(text);
  setD((s) => ({
    slice: {
      ...s.slice,
      notice: ok ? `Copied ${what}: ${text}` : `Clipboard unavailable; selected ${what} is ${text}`,
    },
  }));
}

function csvEscape(value: any): string {
  const s = String(value ?? "");
  return /[",\r\n]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s;
}

export async function exportSliceCsv() {
  const d = D();
  const slice = d.slice;
  const snap = d.snapshot;
  const cap = d.capability;
  const descResp = slice.descriptor;
  if (!snap || !cap || !descResp || !slice.appliedSelection || d.ownershipLost) return;
  const desc = descResp.descriptor;
  if (desc.kind !== "tensor") return;
  try {
    sliceCsvAbort?.abort();
  } catch {}
  const ac = new AbortController();
  sliceCsvAbort = ac;
  const seq = ++sliceCsvSeq;
  const limit = Math.max(1, Math.min(desc.budgets.max_slice_elements, 100000));
  const req: TensorSliceRequest = {
    control_id: snap.control_id,
    owner_capability: cap,
    expected_revision: snap.revision,
    cursor: snap.cursor,
    event_index: desc.event.index,
    selection: slice.appliedSelection,
    offset: 0,
    limit,
  };
  setD((s) => ({ slice: { ...s.slice, notice: `Preparing bounded CSV (up to ${limit} cells)…` } }));
  const res = await callSliceApi(() => controlApi.tensorSlice(req, { signal: ac.signal }), ac.signal);
  if (seq !== sliceCsvSeq) return;
  if (sliceCsvAbort === ac) sliceCsvAbort = null;
  if (!res.ok) {
    if (res.aborted) return;
    if (res.err.kind === "control" && res.err.code === "stale") {
      clearSliceForStale(sliceErrorText(res.err));
      return;
    }
    setD((s) => ({ slice: { ...s.slice, notice: `CSV export failed: ${sliceErrorText(res.err)}` } }));
    return;
  }
  const cur = D();
  const curSnap = cur.snapshot;
  if (!curSnap || curSnap.control_id !== snap.control_id || curSnap.revision !== snap.revision || curSnap.cursor !== snap.cursor) return;
  const body = res.value;
  const bindErr = validateSliceBinding(body, curSnap, desc.event.index, desc.event.fingerprint);
  if (bindErr) {
    setD((s) => ({ slice: { ...s.slice, notice: `CSV export discarded: ${bindErr}` } }));
    return;
  }
  const axes = body.selection.axes;
  const header = ["flat_index", ...axes.map((a) => `coord_${a}`), "value", "exact", "masked", "nonfinite"];
  const rows = body.page.cells.map((c) => [
    String(c.flat_index),
    ...c.coord.map((n) => String(n)),
    csvEscape(c.value),
    csvEscape(c.exact),
    c.masked ? "1" : "0",
    c.nonfinite ? "1" : "0",
  ].join(","));
  const csv = `${header.map(csvEscape).join(",")}\r\n${rows.join("\r\n")}${rows.length ? "\r\n" : ""}`;
  const truncated = body.page.has_more || body.page.total > body.page.returned;
  let downloaded = false;
  try {
    if (typeof document !== "undefined" && typeof URL !== "undefined" && typeof Blob !== "undefined") {
      const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `glassbox-slice-c${snap.control_id.slice(-6)}-e${desc.event.index}-r${snap.revision}.csv`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
      downloaded = true;
    }
  } catch {}
  const meta = { count: body.page.returned, total: body.page.total, truncated, at: Date.now() };
  setD((s) => ({
    slice: {
      ...s.slice,
      lastCsv: meta,
      notice: `CSV ${downloaded ? "exported" : "built"} ${meta.count}/${meta.total} cell(s)${meta.truncated ? ` (bounded at ${limit}; truncated)` : ""} · event #${desc.event.index} · rev ${snap.revision}.`,
    },
  }));
  logLine("info", `CSV ${downloaded ? "export" : "build"} · ${meta.count}/${meta.total} cells${meta.truncated ? " (truncated)" : ""} · event #${desc.event.index} · revision ${snap.revision}.`);
}

export function resetSliceInspector() {
  resetEditPanelForNewSlice();
  abortSliceRequests();
  bumpSliceSequences();
  const cur = D().slice;
  setD({ slice: freshSliceState(cur, false) });
}

// ----------------------------------------------------------------- recovery
export function forgetLocalControl() {
  abortSliceRequests();
  bumpSliceSequences();
  pendingList().forEach((p) => {
    if (p.status !== "lost") pendingRemove(p.id);
  });
  setD({
    snapshot: null,
    capability: null,
    history: [],
    viewKey: null,
    pending: {},
    progress: null,
    progressAt: null,
    transport: "idle",
    transportError: null,
    ownershipLost: false,
    ownershipMessage: null,
    runIntent: false,
    runChunks: 0,
    statusSyncedAt: null,
    actionError: null,
    lastAck: null,
    selToken: null,
    selWord: null,
    selOutputToken: null,
    selSamplerStage: null,
    events: [],
    eventTotal: 0,
    eventFloor: 0,
    eventEnd: -1,
    eventsLoading: false,
    eventError: null,
    eventFetchedAt: null,
    historyMeta: null,
    selectedEventIndex: null,
    branchName: "",
    bookmarkLabel: "",
    slice: freshSliceState(undefined, false),
    notice: "This page forgot the run. If the server still has it, it ends by itself and changes you had not applied are dropped.",
  });
  lastHistoryKey = "";
  if (historyTimer != null && typeof window !== "undefined") {
    window.clearTimeout(historyTimer);
    historyTimer = null;
  }
  logLine("warn", "Forgot local control ownership; a new control can start once the server session is free.");
}

export function dismissError() {
  setD({ actionError: null });
}

export function clearNotice() {
  setD({ notice: null });
}


// --------------------------------------------------- counterfactual edit commands (09)
export type EditDraftPatch = Partial<DebugEditDraft>;

function looseNumber(raw: any): any {
  const text = String(raw ?? "").trim();
  if (text === "") return null;
  if (/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(text)) return Number(text);
  return text;
}

function buildEditSelection(action: EditAction): TensorSelection {
  const d = D();
  const slice = d.slice;
  const descResp = slice.descriptor;
  const desc = descResp?.descriptor;
  if (!desc || desc.kind !== "tensor" || !desc.available) {
    throw new Error("Inspect a tensor event before editing.");
  }
  const axes = desc.tensor.axes ?? [];
  if (action === "scalar" && slice.selectedCell) {
    return {
      axes: axes.map((axis, i) => ({ axis, index: slice.selectedCell!.coord[i] ?? 0 })),
    };
  }
  let base: TensorSelection | null = slice.appliedSelection;
  if (!base) {
    if (!descResp) throw new Error("Tensor descriptor is missing.");
    base = buildSliceSelection(slice, descResp);
  }
  const out: TensorSelection = {};
  if (base.axes && base.axes.length) {
    out.axes = base.axes.map((a) => ({ ...a }));
  }
  return out;
}

function buildEditParams(action: EditAction, draft: DebugEditDraft): Record<string, any> {
  if (action === "scalar") return { value: looseNumber(draft.value) };
  if (action === "multiply") return { factor: looseNumber(draft.factor) };
  if (action === "clamp") {
    const p: Record<string, any> = {};
    if (String(draft.min).trim() !== "") p.min = looseNumber(draft.min);
    if (String(draft.max).trim() !== "") p.max = looseNumber(draft.max);
    return p;
  }
  if (action === "noise") {
    return { seed: looseNumber(draft.seed), std: looseNumber(draft.std), distribution: "normal" };
  }
  if (action === "paste") return { text: draft.paste };
  if (action === "slice") {
    const raw = draft.paste.trim();
    if (!raw) throw new Error("Enter a JSON array for slice values (for example [[0.1],[0.2]]).");
    let parsed: any;
    try {
      parsed = JSON.parse(raw);
    } catch (e: any) {
      throw new Error(`Malformed slice JSON: ${e?.message || e}`);
    }
    return { values: parsed };
  }
  return {};
}

function buildEditRequest(actionOverride?: EditAction, commandId?: string): EditPreviewRequest {
  const d = D();
  const snap = d.snapshot;
  const cap = d.capability;
  const descResp = d.slice.descriptor;
  const desc = descResp?.descriptor;
  if (!snap || !cap || d.ownershipLost) throw new Error("No owned live control is available for counterfactual edits.");
  if (!desc || desc.kind !== "tensor" || !desc.available) throw new Error("Inspect a tensor event before editing.");
  const event = desc.event;
  const draft = d.edit.draft;
  const action = actionOverride ?? draft.action;
  const selection = buildEditSelection(action);
  const params = buildEditParams(action, draft);
  return {
    control_id: snap.control_id,
    owner_capability: cap,
    command_id: commandId ?? newCommandId("editprev"),
    expected_revision: snap.revision,
    cursor: snap.cursor,
    event_index: event.index,
    operation: event.operation,
    event_fingerprint: event.fingerprint,
    phase: event.phase ?? null,
    stage: event.stage ?? null,
    slot: event.slot,
    source_layer: event.source_layer,
    occurrence: event.occurrence,
    address: event.address ?? null,
    shape: desc.tensor.shape,
    axes: desc.tensor.axes,
    selection,
    action,
    params,
    timing: draft.timing,
    scope: draft.scope,
  };
}

export function updateEditDraft(patch: EditDraftPatch): void {
  setD((s) => ({ edit: { ...s.edit, draft: { ...s.edit.draft, ...patch }, error: null } }));
  scheduleEditPreview();
}

export function updateEditAction(action: EditAction): void {
  updateEditDraft({ action });
}

export function scheduleEditPreview(delay = 320): void {
  if (editPreviewTimer != null) {
    window.clearTimeout(editPreviewTimer);
    editPreviewTimer = null;
  }
  if (typeof window === "undefined") return;
  editPreviewTimer = window.setTimeout(() => {
    editPreviewTimer = null;
    void fetchEditPreview();
  }, Math.max(0, delay));
}

export async function fetchEditPreview(): Promise<EditPreviewResponse | null> {
  const d = D();
  if (!d.snapshot || !d.capability || d.ownershipLost) return null;
  const desc = d.slice.descriptor?.descriptor;
  if (!desc || desc.kind !== "tensor" || !desc.available) {
    setD((s) => ({ edit: { ...s.edit, preview: null, previewLoading: false, previewError: "Inspect a tensor event before editing." } }));
    return null;
  }
  if (d.edit.draft.action === "scalar" && !d.slice.selectedCell) {
    setD((s) => ({
      edit: {
        ...s.edit, preview: null, previewLoading: false,
        previewError: "Click a grid cell to choose the single scalar coordinate before previewing.",
      },
    }));
    return null;
  }
  let req: EditPreviewRequest;
  try {
    req = buildEditRequest();
  } catch (e: any) {
    setD((s) => ({ edit: { ...s.edit, preview: null, previewLoading: false, previewError: String(e?.message || e) } }));
    return null;
  }
  try {
    editPreviewAbort?.abort();
  } catch {}
  const ac = new AbortController();
  editPreviewAbort = ac;
  const seq = ++editPreviewSeq;
  setD((s) => ({ edit: { ...s.edit, previewLoading: true, previewError: null } }));
  const res = await callApi(() => controlApi.editPreview(req, { signal: ac.signal }));
  if (seq !== editPreviewSeq) return null;
  if (editPreviewAbort === ac) editPreviewAbort = null;
  if (!res.ok) {
    if ((res.err as any)?.name === "AbortError" || (res.err.kind === "transport" && /abort/i.test(res.err.message))) return null;
    const msg = res.err.kind === "control" ? `${res.err.code}: ${res.err.message}` : res.err.message;
    setD((s) => ({ edit: { ...s.edit, preview: null, previewLoading: false, previewError: msg } }));
    return null;
  }
  const cur = D();
  const snap = cur.snapshot;
  const body = res.value;
  if (
    !snap || !body ||
    body.control_id !== snap.control_id || body.revision !== snap.revision || body.cursor !== snap.cursor
  ) {
    setD((s) => ({ edit: { ...s.edit, previewLoading: false, previewError: "Preview was bound to a stale revision/cursor and was discarded." } }));
    return null;
  }
  setD((s) => ({
    edit: {
      ...s.edit,
      preview: body,
      previewLoading: false,
      previewError: null,
    },
  }));
  return body;
}

function callEditCommand(action: DebugCommandAction, payload: any): Promise<any> {
  switch (action) {
    case "edit_apply": return controlApi.editApply(payload as EditApplyRequest);
    case "edit_undo": return controlApi.editUndo(payload as EditUndoRequest);
    case "edit_redo": return controlApi.editRedo(payload as EditRedoRequest);
    case "edit_reset": return controlApi.editReset(payload as EditResetRequest);
    case "edit_step": return controlApi.editStep(payload as EditStepRequest);
    case "edit_run": return controlApi.editRun(payload as EditRunRequest);
    default: throw new Error(`unknown edit command ${action}`);
  }
}

async function acceptEditResponse(
  id: string,
  action: DebugCommandAction,
  payload: any,
  body: EditCommandResponse,
  label: string,
): Promise<ControlSnapshot | null> {
  const snap = body as unknown as ControlSnapshot;
  if (!snap || !snap.ok || snap.control_id !== payload.control_id) {
    pendingRemove(id);
    return null;
  }
  const replayed = !!body.command?.replayed;
  const workspace = (body.edit ?? body.edit_result?.workspace ?? null) as EditWorkspaceSummary | null;
  const result = body.edit_result ?? null;
  const comparison = (result?.comparison ?? workspace?.comparison ?? null) as EditComparison | null;
  const cur = D();
  const pending = { ...cur.pending };
  delete pending[id];
  const notice =
    action === "edit_apply"
      ? result?.deduplicated
        ? `Apply was an exact duplicate of ${result?.edit?.id ?? "an existing edit"}; no delta was compounded. Parent control/session untouched.`
        : `Applied ${result?.edit?.id ?? "edit"} on an isolated child run; parent control/session untouched. ${comparison?.child?.unchanged_before_edit ?? "?"} earlier event(s) unchanged before the edit.`
      : action === "edit_undo"
        ? `Undo restored the previous edit set (${workspace?.edits?.length ?? 0} active edit(s)); child re-derived from checkpoint; parent untouched.`
        : action === "edit_redo"
          ? `Redo restored the next edit set (${workspace?.edits?.length ?? 0} active edit(s)); child re-derived from checkpoint; parent untouched.`
          : action === "edit_reset"
            ? "Reset cleared all active edits and discarded the isolated child; parent control/session untouched."
            : action === "edit_step"
              ? `Advanced isolated child one real boundary (through event #${workspace?.child?.computed_through_event ?? "?"}); parent untouched.`
              : `Ran isolated child through event #${workspace?.child?.computed_through_event ?? "?"} for comparison; parent untouched.`;
  setD((d) => ({
    snapshot: snap,
    historyMeta: snap.history ?? d.historyMeta,
    pending,
    transport: "online",
    transportError: null,
    lastAck: { action, at: Date.now(), commandId: id, replayed },
    actionError: null,
    edit: {
      ...d.edit,
      busy: false,
      error: null,
      previewLoading: false,
      workspace,
      comparison,
      lastResult: result,
      notice,
    },
  }));
  logLine("ok", `${label} · ${snap.state} · rev ${snap.revision} · cursor ${snap.cursor}${replayed ? " · replayed=true" : ""}`);
  void scheduleEditPreview(420);
  return snap;
}

async function handleEditCommandResult(
  action: DebugCommandAction,
  id: string,
  payload: any,
  res: CallResult<any>,
  label = "",
): Promise<ControlSnapshot | null> {
  if (res.ok) {
    return acceptEditResponse(id, action, payload, res.value as EditCommandResponse, label || action);
  }
  const err = res.err;
  if (err.kind === "transport") {
    markLost(id, err.message, action);
    setD((s) => ({ edit: { ...s.edit, busy: false, error: `Transport interrupted: ${err.message}` } }));
    return null;
  }
  const msg = `${err.code}: ${err.message}`;
  setD((s) => ({ edit: { ...s.edit, busy: false, error: msg } }));
  handleStructuredError(err, action, label || action, id);
  return null;
}

async function sendEditMutation(
  action: DebugCommandAction,
  purpose: string,
  payloadBuilder: (id: string) => any,
  labelFn: (payload: any) => string,
): Promise<ControlSnapshot | null> {
  const d = D();
  const snap = d.snapshot;
  const cap = d.capability;
  if (!snap || !cap || d.ownershipLost) return null;
  if (d.edit.busy || pendingBlocks(d)) return null;
  const id = newCommandId("edit");
  let payload: any;
  try {
    payload = payloadBuilder(id);
  } catch (e: any) {
    setD((s) => ({ edit: { ...s.edit, error: String(e?.message || e) } }));
    return null;
  }
  if (editPreviewTimer != null) {
    window.clearTimeout(editPreviewTimer);
    editPreviewTimer = null;
  }
  editPreviewSeq += 1;
  try {
    editPreviewAbort?.abort();
  } catch {}
  editPreviewAbort = null;
  pendingAdd({
    id,
    action,
    purpose,
    payload,
    status: "inflight",
    startedAt: Date.now(),
    attempt: 0,
    baseRevision: snap.revision,
    baseCursor: snap.cursor,
  });
  setD((s) => ({
    actionError: null,
    notice: null,
    edit: { ...s.edit, busy: true, error: null, notice: null, previewError: null },
  }));
  logLine("command", `${purpose} → command ${id} at rev ${snap.revision} · cursor ${snap.cursor}.`);
  const label = labelFn(payload);
  const res = await callApi(() => callEditCommand(action, payload));
  return handleEditCommandResult(action, id, payload, res, label);
}

export async function applyCounterfactualEdit(autoRun = true): Promise<ControlSnapshot | null> {
  return sendEditMutation(
    "edit_apply",
    autoRun ? "Apply edit and recompute isolated child to compare" : "Apply edit in isolated child (step mode)",
    (id) => ({ ...buildEditRequest(D().edit.draft.action, id), auto_run: autoRun }),
    (p) => `${p.deduplicated ? "Apply" : "Apply"} ${p.action} on event #${p.event_index} (${p.timing}/${p.scope})`,
  );
}

export async function undoCounterfactualEdit(): Promise<ControlSnapshot | null> {
  return sendEditMutation(
    "edit_undo",
    "Undo last counterfactual edit",
    (id) => {
      const d = D();
      const snap = d.snapshot!;
      return {
        control_id: snap.control_id,
        owner_capability: d.capability!,
        command_id: id,
        expected_revision: snap.revision,
        cursor: snap.cursor,
      };
    },
    () => "Undo edit",
  );
}

export async function redoCounterfactualEdit(): Promise<ControlSnapshot | null> {
  return sendEditMutation(
    "edit_redo",
    "Redo counterfactual edit",
    (id) => {
      const d = D();
      const snap = d.snapshot!;
      return {
        control_id: snap.control_id,
        owner_capability: d.capability!,
        command_id: id,
        expected_revision: snap.revision,
        cursor: snap.cursor,
      };
    },
    () => "Redo edit",
  );
}

export async function resetCounterfactualEdits(): Promise<ControlSnapshot | null> {
  return sendEditMutation(
    "edit_reset",
    "Reset all counterfactual edits",
    (id) => {
      const d = D();
      const snap = d.snapshot!;
      return {
        control_id: snap.control_id,
        owner_capability: d.capability!,
        command_id: id,
        expected_revision: snap.revision,
        cursor: snap.cursor,
      };
    },
    () => "Reset edits",
  );
}

export async function stepCounterfactualChild(): Promise<ControlSnapshot | null> {
  return sendEditMutation(
    "edit_step",
    "Step isolated child one boundary",
    (id) => {
      const d = D();
      const snap = d.snapshot!;
      return {
        control_id: snap.control_id,
        owner_capability: d.capability!,
        command_id: id,
        expected_revision: snap.revision,
        cursor: snap.cursor,
      };
    },
    () => "Step child",
  );
}

export async function runCounterfactualChild(maxSteps = 512): Promise<ControlSnapshot | null> {
  return sendEditMutation(
    "edit_run",
    "Run isolated child to compare",
    (id) => {
      const d = D();
      const snap = d.snapshot!;
      return {
        control_id: snap.control_id,
        owner_capability: d.capability!,
        command_id: id,
        expected_revision: snap.revision,
        cursor: snap.cursor,
        max_steps: Math.max(1, Math.min(16384, Math.round(maxSteps || 512))),
      };
    },
    () => "Run child to compare",
  );
}

// ------------------------------------------- control text sandbox (ticket 10)
export async function previewControlText(op: string, params: Record<string, any> = {}): Promise<ControlTextPreviewResponse | null> {
  const d = D();
  const snap = d.snapshot;
  const cap = d.capability;
  if (!snap || !cap || d.ownershipLost) return null;
  const req: ControlTextRequest = {
    control_id: snap.control_id,
    owner_capability: cap,
    command_id: newCommandId("textprev"),
    expected_revision: snap.revision,
    cursor: snap.cursor,
    op,
    params,
  };
  setD((s) => ({ text: { ...s.text, previewLoading: true, previewError: null } }));
  const res = await callApi(() => controlApi.textPreview(req));
  if (!res.ok) {
    const err = res.err;
    const msg = err.kind === "control" ? `${err.code}: ${err.message}` : err.message;
    setD((s) => ({ text: { ...s.text, previewLoading: false, previewError: msg } }));
    if (err.kind === "control" && (err.code === "unauthorized" || err.code === "not_found")) {
      handleStructuredError(err, "text_preview", "Text preview");
    }
    return null;
  }
  const body = res.value;
  const cur = D();
  const live = cur.snapshot;
  if (!live || body.control_id !== live.control_id || body.revision !== live.revision || body.cursor !== live.cursor) {
    setD((s) => ({ text: { ...s.text, previewLoading: false, previewError: "Preview was bound to a stale revision/cursor and was discarded." } }));
    return null;
  }
  setD((s) => ({
    text: {
      ...s.text,
      preview: body,
      previewLoading: false,
      previewError: null,
      workspace: (body as any).workspace ?? s.text.workspace,
    },
  }));
  return body;
}

export function clearControlTextState(patch: Partial<DebugState["text"]> = {}): void {
  setD((s) => ({ text: { ...s.text, ...patch } }));
}

export async function applyControlText(op: string, params: Record<string, any> = {}): Promise<ControlSnapshot | null> {
  const d = D();
  const snap = d.snapshot;
  const cap = d.capability;
  if (!snap || !cap || d.ownershipLost) return null;
  if (d.text.busy || pendingBlocks(d)) return null;
  const id = newCommandId("textapply");
  const payload: ControlTextRequest = {
    control_id: snap.control_id,
    owner_capability: cap,
    command_id: id,
    expected_revision: snap.revision,
    cursor: snap.cursor,
    op,
    params,
  };
  pendingAdd({
    id,
    action: "text_apply",
    purpose: `text sandbox ${op}`,
    payload,
    status: "inflight",
    startedAt: Date.now(),
    attempt: 0,
    baseRevision: snap.revision,
    baseCursor: snap.cursor,
  });
  setD((s) => ({
    actionError: null,
    notice: null,
    text: { ...s.text, busy: true, error: null, notice: null, previewError: null },
  }));
  logLine("command", `Text sandbox ${op} → command ${id} at rev ${snap.revision} · cursor ${snap.cursor}.`);
  const res = await callApi(() => controlApi.textApply(payload));
  return handleTextApplyResult(id, payload, res);
}

function handleTextApplyResult(
  id: string,
  payload: ControlTextRequest,
  res: CallResult<ControlTextApplyResponse>,
): ControlSnapshot | null {
  if (res.ok) {
    const body = res.value;
    const snap = body as unknown as ControlSnapshot;
    if (!snap || !snap.ok || snap.control_id !== payload.control_id) {
      pendingRemove(id);
      return null;
    }
    const replayed = !!body.command?.replayed;
    const ok = acceptSnapshot(snap, {
      action: "text_apply",
      commandId: id,
      label: `Text sandbox ${payload.op} · workspace rev ${(body.text as any)?.revision ?? "?"}`,
      replayed,
    });
    if (!ok) return null;
    const notice = replayed
      ? `Replayed text sandbox ${payload.op} (same command id); workspace revision ${(body.text as any)?.revision ?? "?"}, isolation preserved.`
      : `Applied text sandbox ${payload.op} to isolated workspace revision ${(body.text as any)?.revision ?? "?"}; control run and installed assets untouched.`;
    setD((s) => ({
      text: {
        ...s.text,
        busy: false,
        error: null,
        preview: null,
        previewError: null,
        workspace: body.text ?? s.text.workspace,
        lastResult: body.text_result ?? null,
        notice,
      },
    }));
    void scheduleEditPreview(0);
    return snap;
  }
  const err = res.err;
  if (err.kind === "transport") {
    markLost(id, err.message, "text_apply");
    setD((s) => ({ text: { ...s.text, busy: false, error: `Transport interrupted: ${err.message}` } }));
    return null;
  }
  const msg = `${err.code}: ${err.message}`;
  setD((s) => ({ text: { ...s.text, busy: false, error: msg } }));
  handleStructuredError(err, "text_apply", `Text sandbox ${payload.op}`, id);
  return null;
}

export function clearEditError(): void {
  setD((s) => ({ edit: { ...s.edit, error: null } }));
}

export function clearEditNotice(): void {
  setD((s) => ({ edit: { ...s.edit, notice: null } }));
}

export function resetEditPanelForNewSlice(): void {
  if (editPreviewTimer != null) {
    window.clearTimeout(editPreviewTimer);
    editPreviewTimer = null;
  }
  editPreviewSeq += 1;
  try {
    editPreviewAbort?.abort();
  } catch {}
  editPreviewAbort = null;
  setD((s) => ({
    edit: {
      ...s.edit,
      preview: null,
      previewLoading: false,
      previewError: null,
      error: null,
    },
  }));
}

// ------------------------------------------------------------ workspace mount
export function mountDebugWorkspace(): () => void {
  workspaceMounted = true;
  const first = D();
  if (first.snapshot && first.capability && !first.ownershipLost && !pendingBlocks(first)) {
    void refreshStatus({ quiet: false, reason: "Workspace resumed — status synced" });
  }
  if (tickHandle != null) window.clearInterval(tickHandle);
  tickHandle = window.setInterval(() => {
    if (!workspaceMounted) return;
    const d = D();
    if (pendingList(d).some((p) => p.action === "run_until" && p.status === "inflight")) {
      void pollProgress();
    }
    if (
      typeof document !== "undefined" &&
      document.visibilityState === "visible" &&
      d.snapshot &&
      d.capability &&
      !d.ownershipLost &&
      !pendingBlocks(d) &&
      ACTIVE_STATES.has(d.snapshot.state) &&
      !d.snapshot.closed &&
      !statusInFlight
    ) {
      const leaseMs = Math.max(1000, (d.snapshot.lease?.seconds || 30) * 1000);
      const remaining = (d.snapshot.lease?.remaining_ms ?? leaseMs) - Math.max(0, Date.now() - d.leaseSyncedAt);
      const minGap = Math.max(1200, Math.min(leaseMs * 0.25, 15000));
      if (remaining <= leaseMs * 0.65 && Date.now() - lastHeartbeatAt >= minGap) {
        lastHeartbeatAt = Date.now();
        void refreshStatus({ quiet: true, reason: "Lease heartbeat" });
      }
    }
  }, 180);
  return () => {
    workspaceMounted = false;
    if (tickHandle != null) {
      window.clearInterval(tickHandle);
      tickHandle = null;
    }
    // Stop scheduling further chunks when leaving the workspace; an already
    // requested chunk is allowed to finish and be acknowledged.
    setD((d) => (d.runIntent || d.progress ? { runIntent: false, progress: null, progressAt: null } : {}));
  };
}

export function debugWorkspaceMounted() {
  return workspaceMounted;
}

export function isControlActiveSnapshot(snap: ControlSnapshot | null): boolean {
  return !!snap && ACTIVE_STATES.has(snap.state) && !snap.closed;
}

export function isTerminalControlState(state: ControlState): boolean {
  return TERMINAL_STATES.has(state);
}

export { sleep, pendingBlocks };
