import React, { useEffect, useMemo, useRef, useState } from "react";
import { useLab } from "../store";
import * as ctl from "../debug/controller";
import {
  BoundaryDetailsPanel,
  OperationPanel,
  OutputPanel,
  PassPanel,
  PromptPanel,
  SamplerPanel,
  StopPanel,
  type ViewMode,
} from "../debug/panels";
import { PendingBlock, RevisionStamp, StateBadge, fmtClock, fmtMs, fmtNumber, showWs } from "../debug/widgets";
import { TabHead } from "../components/ui";
import { HistoryPanel } from "../debug/history";
import { TensorPanel } from "../debug/slices";
import { TextControlPanel } from "../debug/TextControlPanel";
import { EmbeddingWorkbench } from "../embed/EmbeddingWorkbench";
import { NormWorkbench } from "../norm/NormWorkbench";
import { QkvWorkbench } from "../qkv/QkvWorkbench";
import { PositionWorkbench } from "../position/PositionWorkbench";
import { ScoresWorkbench } from "../scores/ScoresWorkbench";
import { MixWorkbench } from "../mix/MixWorkbench";
import { MlpWorkbench } from "../mlp/MlpWorkbench";
import { ReadoutWorkbench } from "../readout/ReadoutWorkbench";
import { SamplingWorkbench } from "../sampling/SamplingWorkbench";
import { CacheWorkbench } from "../cache/CacheWorkbench";
import { WeightsWorkbench } from "../weights/WeightsWorkbench";
import { SurgeryWorkbench } from "../surgery/SurgeryWorkbench";
import { ActivationVolumeWorkbench } from "../volume/ActivationVolumeWorkbench";
import { CrossWorkbench } from "../cross/CrossWorkbench";
import { StateWorkbench } from "../state/StateWorkbench";
import { CheckpointWorkbench } from "../checkpoint/CheckpointWorkbench";
import { EvalDrilldownPanel } from "../eval/EvalDrilldownPanel";

const PHASES = ["compose", "template", "encode", "pending_input", "prefill", "decode", "sample", "draw", "append", "stop", "complete"];
const STAGES = ["compose", "template", "encode", "pending_input", "forward", "sample", "draw", "decode", "append", "stop"];
const ACTIVE_STATES = new Set(["ready", "running", "pause_requested", "paused"]);
const TERMINAL_STATES = new Set(["complete", "cancelled", "failed", "expired"]);

function Key({ children }: { children: React.ReactNode }) {
  return <kbd className="kbd dbg-kbd">{children}</kbd>;
}

function safeClampInt(raw: string, min: number, max: number, fallback: number): number {
  const n = Number(raw);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, Math.round(n)));
}

function LegacyDebug() {
  const debug = useLab((s) => s.debug);
  const setDebug = useLab((s) => s.setDebug);
  const state = useLab((s) => s.state);
  const info = useLab((s) => s.info);
  const setTab = useLab((s) => s.setTab);
  const rootRef = useRef<HTMLDivElement>(null);
  const [, setTick] = useState(0);

  useEffect(() => ctl.mountDebugWorkspace(), []);

  // Keep focus and textarea selection across tab switches / remounts.
  useEffect(() => {
    const id = useLab.getState().debug.focusId;
    if (!id) return;
    const safe = id.replace(/[^a-zA-Z0-9_-]/g, "");
    const el = rootRef.current?.querySelector<HTMLElement>(`[data-dbg-focus="${safe}"]`);
    if (!el) return;
    const disabled = (el as HTMLButtonElement).disabled;
    if (disabled) return;
    try {
      el.focus({ preventScroll: true });
    } catch {
      el.focus();
    }
    if (el instanceof HTMLTextAreaElement) {
      const st = useLab.getState().debug;
      if (st.promptSelStart != null && st.promptSelEnd != null) {
        try {
          el.setSelectionRange(st.promptSelStart, st.promptSelEnd);
        } catch {}
      }
    }
  }, []);

  useEffect(() => {
    const t = window.setInterval(() => setTick((v) => v + 1), 1000);
    return () => window.clearInterval(t);
  }, []);

  // Explicit keyboard equivalents. Ignored in editors (input/textarea/select/contenteditable).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.isComposing || e.repeat) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const t = e.target as HTMLElement | null;
      if (t) {
        const tag = (t.tagName || "").toLowerCase();
        if (tag === "input" || tag === "textarea" || tag === "select") return;
        if (t.isContentEditable) return;
        if (typeof t.closest === "function" && t.closest("[contenteditable='true']")) return;
      }
      const key = e.key.toLowerCase();
      if (e.shiftKey) {
        if (key === "r") {
          e.preventDefault();
          void ctl.restartControl();
        }
        return;
      }
      switch (key) {
        case "s":
          e.preventDefault();
          void ctl.stepOnce();
          break;
        case "l":
          e.preventDefault();
          ctl.runToLayer();
          break;
        case "t":
          e.preventDefault();
          ctl.runToToken();
          break;
        case "w":
          e.preventDefault();
          ctl.runToWord();
          break;
        case "r":
          e.preventDefault();
          ctl.runContinuous();
          break;
        case "p":
          e.preventDefault();
          ctl.pauseRun();
          break;
        case "x":
          e.preventDefault();
          void ctl.stopControl();
          break;
        case "b":
          e.preventDefault();
          ctl.backRecorded();
          break;
        case "f":
          e.preventDefault();
          ctl.forwardRecorded();
          break;
        case "e":
          e.preventDefault();
          ctl.returnLive();
          break;
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const trackFocus = (e: React.FocusEvent<HTMLDivElement>) => {
    const target = e.target as HTMLElement | null;
    const id = target?.getAttribute?.("data-dbg-focus");
    if (id && id !== useLab.getState().debug.focusId) setDebug({ focusId: id });
  };

  const live = debug.snapshot;
  const pendingList = useMemo(() => Object.values(debug.pending), [debug.pending]);
  const inflight = pendingList.filter((p) => p.status === "inflight");
  const lost = pendingList.filter((p) => p.status === "lost");
  const hasPending = pendingList.length > 0;
  const hasStartPending = pendingList.some((p) => p.action === "start");
  const hasRunPending = pendingList.some((p) => p.action === "run_until");
  const hasRunInflight = pendingList.some((p) => p.action === "run_until" && p.status === "inflight");
  const hasPausePending = pendingList.some((p) => p.action === "pause");
  const hasCancelPending = pendingList.some((p) => p.action === "cancel");
  const blockingNonRun = pendingList.some((p) => !["run_until", "pause"].includes(p.action));

  const recordedEntry = debug.viewKey ? debug.history.find((e) => e.key === debug.viewKey) ?? null : null;
  const recordedIdx = recordedEntry ? debug.history.findIndex((e) => e.key === recordedEntry.key) : -1;
  const viewingRecorded = !!recordedEntry;
  const progress =
    !viewingRecorded && debug.progress && live && debug.progress.control_id === live.control_id ? debug.progress : null;
  const livePending = !viewingRecorded && hasPending;
  const ownershipStale = debug.ownershipLost;
  const displaySnap = viewingRecorded ? recordedEntry!.snapshot : ownershipStale ? live : livePending ? progress : live;
  const displayMode: ViewMode = viewingRecorded
    ? "recorded"
    : ownershipStale
      ? "last"
      : livePending
        ? progress
          ? "progress"
          : "pending"
        : "live";
  const promptSnap = viewingRecorded ? recordedEntry!.snapshot : live;
  const promptMode: ViewMode = viewingRecorded ? "recorded" : livePending || ownershipStale ? "last" : "live";

  const pendingSummary = useMemo(() => {
    if (!hasPending) return "";
    const parts: string[] = [];
    if (inflight.length) parts.push(`${inflight.map((p) => p.action).join(", ")} in flight`);
    if (lost.length) parts.push(`${lost.map((p) => p.action).join(", ")} response lost`);
    return parts.join(" · ");
  }, [hasPending, inflight, lost]);

  const now = Date.now();
  const leaseRemainingMs = live ? Math.max(0, (live.lease?.remaining_ms ?? 0) - Math.max(0, now - debug.leaseSyncedAt)) : 0;
  const leaseLeftS = Math.ceil(leaseRemainingMs / 1000);

  const snapState = live?.state ?? null;
  const activeControl = !!live && ACTIVE_STATES.has(live.state) && !live.closed;
  const terminalControl = !!live && TERMINAL_STATES.has(live.state);
  const readyOrPaused = !!live && (live.state === "ready" || live.state === "paused") && !live.closed;
  const commandIdle = !hasPending && !debug.ownershipLost;

  const canStep = !!live && commandIdle && !viewingRecorded && readyOrPaused && live.valid_actions.includes("step");
  const canTargetRunBase = !!live && commandIdle && !viewingRecorded && readyOrPaused && live.valid_actions.includes("run_until");
  const canRun = canTargetRunBase;
  const canPause =
    !!live &&
    !viewingRecorded &&
    !debug.ownershipLost &&
    !hasPausePending &&
    !blockingNonRun &&
    (debug.runIntent ||
      hasRunInflight ||
      progress?.state === "running" ||
      progress?.state === "pause_requested" ||
      live.state === "running");
  const canStop =
    !!live &&
    !viewingRecorded &&
    !debug.ownershipLost &&
    !hasCancelPending &&
    activeControl &&
    !blockingNonRun;
  const canRestart =
    !!live &&
    commandIdle &&
    !viewingRecorded &&
    !!(debug.startConfig || live.run?.prompt?.compose || debug.promptDraft.length > 0);
  const canStartNew =
    !hasPending &&
    !debug.ownershipLost &&
    !viewingRecorded &&
    debug.promptDraft.length > 0 &&
    (!live || terminalControl || live.closed);
  const showComposer =
    !debug.ownershipLost &&
    ((!live && !hasStartPending) || (!!live && terminalControl && !hasPending));
  const showStartPending = !live && hasStartPending && !debug.ownershipLost;

  const order: number[] = Array.isArray(state?.knobs?.layer_order)
    ? (state!.knobs.layer_order as number[])
    : Array.from({ length: info?.arch?.n_layers ?? 30 }, (_, i) => i);
  const targetLayer = ctl.resolvedLayerChoice(live, order, debug.layerChoice);
  const targetPhase = debug.phaseFilter;
  const targetStage = debug.stageFilter;

  const liveEnc = live?.run?.prompt?.encoding;
  const selTok = debug.selToken != null && liveEnc?.tokens?.[debug.selToken] ? liveEnc.tokens[debug.selToken] : null;
  const selWord = debug.selWord != null && liveEnc?.source_units?.[debug.selWord] ? liveEnc.source_units[debug.selWord] : null;
  const tokenTargetable = !!selTok;
  const wordTargetable = !!selWord && selWord.token_indices.length > 0;
  const canLayerRun = canTargetRunBase;
  const canTokenRun = canTargetRunBase && tokenTargetable;
  const canWordRun = canTargetRunBase && wordTargetable;

  const canBackRecorded = debug.history.length >= 2 && (viewingRecorded ? recordedIdx > 0 : true);
  const canForwardRecorded = viewingRecorded && recordedIdx >= 0 && recordedIdx < debug.history.length - 1;
  const canReturnLive = viewingRecorded;

  const layerSelectValue = debug.layerChoice === "auto" ? "auto" : String(debug.layerChoice);

  const openFlow = async () => {
    const st = useLab.getState();
    if (st.debug.snapshot && st.debug.snapshot.session_revision !== st.state?.revision) {
      try {
        await st.refresh();
      } catch {}
    }
    setTab("flow");
  };

  const handlePromptChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    const ta = e.currentTarget;
    setDebug({ promptDraft: ta.value, promptSelStart: ta.selectionStart, promptSelEnd: ta.selectionEnd });
  };

  return (
    <div className="dbg-col" ref={rootRef} onFocusCapture={trackFocus} data-debug-workspace>
      <header className="dbg-head">
        <div className="dbg-head-text">
          <div className="row dbg-title-row">
            <h1>Debug workspace</h1>
            <span className="pill accent">manual · live control</span>
            {activeControl && <span className="pill warn">control owns session</span>}
          </div>
          <p className="dbg-lede">
            Submit text, step real server operations, inspect the acknowledged boundary, run to a layer, token, or
            word, and pause at a real boundary. Nothing advances unless you press Step or Run.
          </p>
        </div>
        <div className="row dbg-head-actions">
          <button
            type="button"
            className="btn"
            data-dbg-focus="dbg-open-flow"
            onClick={() => void openFlow()}
            title="Switch to the manual v1 Flow guide with fresh server state (does not generate)"
          >
            Open Flow guide
          </button>
        </div>
      </header>

      {debug.ownershipLost && (
        <div className="dbg-alert dbg-alert-error" role="alert">
          <strong>Lost ownership of this control</strong>
          <span>{debug.ownershipMessage}</span>
          <span>
            This tab can no longer command the live control; staged work is discarded by the server when it ends or its
            lease expires. Read-only v1 state stays available in Flow.
          </span>
          <div className="row">
            <button type="button" className="btn sm ghost" data-dbg-focus="dbg-forget" onClick={() => ctl.forgetLocalControl()}>
              Forget local control
            </button>
            <button
              type="button"
              className="btn sm"
              onClick={() => void ctl.reconnectViaStatus()}
              disabled={!live || !debug.capability}
            >
              Check status
            </button>
          </div>
        </div>
      )}

      {!debug.ownershipLost && debug.actionError && (
        <div className="dbg-alert dbg-alert-error" role="alert">
          <strong>{debug.actionError.code}</strong>
          <span>{debug.actionError.message}</span>
          {debug.actionError.hint && <span className="faint">{debug.actionError.hint}</span>}
          <div className="row">
            <button type="button" className="btn sm ghost" onClick={() => ctl.dismissError()}>
              Dismiss
            </button>
          </div>
        </div>
      )}

      {debug.notice && (
        <div className="dbg-alert dbg-alert-info" role="status">
          <span>{debug.notice}</span>
          <button type="button" className="btn sm ghost" onClick={() => ctl.clearNotice()}>
            Dismiss
          </button>
        </div>
      )}

      {!debug.ownershipLost && !hasPending && (debug.transport === "offline" || debug.transport === "lost") && (
        <div className="dbg-alert dbg-alert-error" role="alert">
          <strong>Transport interrupted</strong>
          <span>{debug.transportError || "A control request could not reach the backend."}</span>
          <div className="row">
            <button
              type="button"
              className="btn sm"
              disabled={!live || !debug.capability}
              onClick={() => void ctl.reconnectViaStatus()}
            >
              Reconnect via status
            </button>
          </div>
        </div>
      )}

      <section
        className="card dbg-status-card"
        aria-label="Live control status"
        data-control-state={live?.state ?? "none"}
        data-control-rev={live?.revision ?? ""}
        data-control-cursor={live?.cursor ?? ""}
        data-pending-count={pendingList.length}
        data-viewing={viewingRecorded ? "recorded" : "live"}
      >
        <div className="dbg-status-top">
          <div className="row">
            {live ? (
              <StateBadge state={live.state} closed={live.closed} />
            ) : (
              <span className="pill">no control yet</span>
            )}
            {hasPending && (
              <span className={`pill ${lost.length ? "danger" : "warn"}`} data-pending-count={pendingList.length}>
                pending · {pendingSummary}
              </span>
            )}
            {debug.runIntent && (
              <span className="pill warn">
                Run active · chunk {Math.max(1, debug.runChunks)}
              </span>
            )}
            {ownershipStale && <span className="pill danger">ownership lost</span>}
            <span
              className={`pill dbg-transport-pill dbg-transport-${debug.transport}`}
              title="Transport state for control commands and status checks"
            >
              transport {debug.transport}
            </span>
            {viewingRecorded && <span className="pill ghost">viewing recorded</span>}
          </div>
          <div className="row">
            <button
              type="button"
              className="btn sm"
              data-dbg-focus="dbg-refresh"
              disabled={!live || !debug.capability}
              onClick={() =>
                void ctl.refreshStatus({ manual: true, reason: "Manual status refresh" })
              }
              title="Read current server status with the acknowledged cursor. Read-only: schedules no work."
            >
              Refresh status
            </button>
          </div>
        </div>

        {live ? (
          <div className="dbg-status-grid">
            <div>
              <span className="faint">revision</span>
              <strong className="num" data-dbg-rev={live.revision}>
                {live.revision}
              </strong>
            </div>
            <div>
              <span className="faint">cursor</span>
              <strong className="num" data-dbg-cursor={live.cursor}>
                {live.cursor}
              </strong>
            </div>
            <div>
              <span className="faint">state</span>
              <strong>{live.closed ? `${live.state} (closed)` : live.state}</strong>
            </div>
            <div title="Lease is renewed by acknowledged commands, status checks, and heartbeats while this tab is visible.">
              <span className="faint">lease</span>
              <strong className="num">
                {fmtNumber(live.lease?.seconds ?? 0)}s · {leaseLeftS > 0 ? `${leaseLeftS}s left` : "elapsed"}
              </strong>
            </div>
            <div>
              <span className="faint">session revision</span>
              <strong className="num">{live.session_revision}</strong>
            </div>
            <div>
              <span className="faint">compute revision</span>
              <strong className="num">{live.compute_revision}</strong>
            </div>
            <div title={live.control_id}>
              <span className="faint">control</span>
              <strong className="mono dbg-ellipsis">{live.control_id}</strong>
            </div>
            <div title={`${live.run_id} · branch ${live.branch} · sequence ${live.sequence}`}>
              <span className="faint">run · branch · sequence</span>
              <strong className="mono dbg-ellipsis">
                {live.run_id} · b{live.branch} · {live.sequence}
              </strong>
            </div>
          </div>
        ) : (
          <p className="faint">
            No manual control has been started from this tab. Submit a prompt below; starting a control prepares the
            runner without executing any model work.
          </p>
        )}

        <div className="row dbg-status-foot">
          {debug.lastAck && (
            <span className="dbg-lastack">
              <span className="faint">Last acknowledged</span> <strong>{debug.lastAck.action}</strong>{" "}
              <span className="faint">{fmtClock(debug.lastAck.at)}</span>{" "}
              {debug.lastAck.commandId && <span className="mono faint">{debug.lastAck.commandId}</span>}
              {debug.lastAck.replayed && <span className="pill warn">replayed · no new work</span>}
            </span>
          )}
          {live?.stop_reason && <span className="pill">stop reason {live.stop_reason}</span>}
          {debug.runIntent && (
            <span className="faint">Run chunks auto-continue up to the bounded step limit until Pause, Stop, or completion.</span>
          )}
        </div>

        {viewingRecorded && recordedEntry && (
          <div className="dbg-recorded-banner" role="status">
            <div>
              <strong>Recorded step {recordedIdx + 1} of {debug.history.length}</strong>{" "}
              <RevisionStamp snapshot={recordedEntry.snapshot} kind="recorded" />{" "}
              <span className="pill">{recordedEntry.snapshot.state}</span>{" "}
              <span className="faint">
                {recordedEntry.label} · read-only; live is revision {live?.revision ?? "—"} · cursor {live?.cursor ?? "—"}.
              </span>
            </div>
            <div className="row">
              <button
                type="button"
                className="btn sm"
                data-dbg-focus="dbg-back-banner"
                disabled={!canBackRecorded}
                onClick={() => ctl.backRecorded()}
              >
                Back to recorded step <Key>B</Key>
              </button>
              <button
                type="button"
                className="btn sm"
                disabled={!canForwardRecorded}
                onClick={() => ctl.forwardRecorded()}
              >
                Forward <Key>F</Key>
              </button>
              <button
                type="button"
                className="btn sm primary"
                data-dbg-focus="dbg-live-banner"
                disabled={!canReturnLive}
                onClick={() => ctl.returnLive()}
              >
                Return live <Key>E</Key>
              </button>
            </div>
          </div>
        )}
      </section>

      <section className="card dbg-toolbar-card" aria-label="Manual controls">
        <div className="row dbg-control-row dbg-control-primary">
          <button
            type="button"
            id="dbg-step"
            data-dbg-focus="dbg-step"
            className="btn primary dbg-key-btn"
            aria-keyshortcuts="S"
            disabled={!canStep}
            title="Execute exactly one real operation or stage boundary (S)"
            onClick={() => void ctl.stepOnce()}
          >
            <span>Step operation</span>
            <Key>S</Key>
          </button>
          <button
            type="button"
            id="dbg-run"
            data-dbg-focus="dbg-run"
            className="btn dbg-key-btn"
            aria-keyshortcuts="R"
            disabled={!canRun}
            title="Run bounded chunks continuously until Pause, Stop, or completion (R)"
            onClick={() => ctl.runContinuous()}
          >
            <span>Run</span>
            <Key>R</Key>
          </button>
          <button
            type="button"
            id="dbg-pause"
            data-dbg-focus="dbg-pause"
            className="btn dbg-key-btn"
            aria-keyshortcuts="P"
            disabled={!canPause}
            title="Pause at the next real operation boundary using the last acknowledged revision and cursor (P)"
            onClick={() => ctl.pauseRun()}
          >
            <span>Pause</span>
            <Key>P</Key>
          </button>
          <button
            type="button"
            id="dbg-stop"
            data-dbg-focus="dbg-stop"
            className="btn dbg-key-btn"
            aria-keyshortcuts="X"
            disabled={!canStop}
            title="Cancel the control and discard uncommitted staged work (X)"
            onClick={() => void ctl.stopControl()}
          >
            <span>Stop</span>
            <Key>X</Key>
          </button>
          <button
            type="button"
            id="dbg-restart"
            data-dbg-focus="dbg-restart"
            className="btn dbg-key-btn"
            aria-keyshortcuts="Shift+R"
            disabled={!canRestart}
            title="Clear context/cache and start a fresh control with the pinned settings (Shift+R)"
            onClick={() => void ctl.restartControl()}
          >
            <span>Restart</span>
            <Key>Shift+R</Key>
          </button>
        </div>

        <div className="row dbg-control-row dbg-target-row">
          <span className="dbg-group-label">Targets</span>
          <label className="dbg-inline-label">
            <span className="faint">Layer</span>
            <select
              className="input dbg-select"
              aria-label="Layer target"
              data-dbg-focus="dbg-layer"
              value={layerSelectValue}
              onChange={(e) =>
                setDebug({
                  layerChoice: e.target.value === "auto" ? "auto" : Number(e.target.value),
                })
              }
              onFocus={() => setDebug({ focusId: "dbg-layer" })}
            >
              <option value="auto">Auto · next layer (L{targetLayer})</option>
              {order.map((li, slot) => (
                <option key={`${li}-${slot}`} value={li}>
                  Layer L{li}
                  {order.length !== info?.arch?.n_layers ? ` · slot ${slot}` : ""}
                </option>
              ))}
            </select>
          </label>
          <button
            type="button"
            id="dbg-layer-run"
            data-dbg-focus="dbg-layer-run"
            className="btn dbg-key-btn"
            aria-keyshortcuts="L"
            disabled={!canLayerRun}
            title={`Run until the next resid_pre in layer L${targetLayer} (L). Uses acknowledged rev/cursor; read-only status polls show progress.`}
            onClick={() => ctl.runToLayer()}
          >
            <span>Step layer</span>
            <Key>L</Key>
          </button>
          <span className="faint">→ resid_pre at L{targetLayer}</span>

          <button
            type="button"
            id="dbg-token-run"
            data-dbg-focus="dbg-token-run"
            className="btn dbg-key-btn"
            aria-keyshortcuts="T"
            disabled={!canTokenRun}
            title={
              tokenTargetable
                ? `Run until the selected prompt token is covered (T)`
                : "Select a prompt token in the token strip first (T)"
            }
            onClick={() => ctl.runToToken()}
          >
            <span>Step token</span>
            <Key>T</Key>
          </button>
          <span className="faint">
            {selTok ? (
              <>
                #{selTok.index} · id {selTok.id} · <span className="chip-tok">{showWs(selTok.text || selTok.piece)}</span>
              </>
            ) : (
              "no prompt token selected"
            )}
          </span>

          <button
            type="button"
            id="dbg-word-run"
            data-dbg-focus="dbg-word-run"
            className="btn dbg-key-btn"
            aria-keyshortcuts="W"
            disabled={!canWordRun}
            title={
              wordTargetable
                ? "Run until every token overlapping the selected source word is covered (W)"
                : "Select a source word that maps to at least one encoded token first (W)"
            }
            onClick={() => ctl.runToWord()}
          >
            <span>Step word</span>
            <Key>W</Key>
          </button>
          <span className="faint">
            {selWord ? (
              <>
                {selWord.kind} #{selWord.index} · <span className="chip-tok">{showWs(selWord.text)}</span> · tokens{" "}
                {selWord.token_indices.length ? selWord.token_indices.map((x) => `#${x}`).join(",") : "none"}
              </>
            ) : (
              "no source word selected"
            )}
          </span>
        </div>

        <div className="row dbg-control-row dbg-filter-row">
          <span className="dbg-group-label">Run-until filters</span>
          <label className="dbg-inline-label">
            <span className="faint">Phase</span>
            <select
              className="input dbg-select"
              aria-label="Phase filter"
              data-dbg-focus="dbg-phase-filter"
              value={debug.phaseFilter}
              onChange={(e) => setDebug({ phaseFilter: e.target.value })}
              onFocus={() => setDebug({ focusId: "dbg-phase-filter" })}
            >
              <option value="">Any phase</option>
              {PHASES.map((p) => (
                <option key={p} value={p}>
                  {p}
                </option>
              ))}
            </select>
          </label>
          <label className="dbg-inline-label">
            <span className="faint">Stage</span>
            <select
              className="input dbg-select"
              aria-label="Stage filter"
              data-dbg-focus="dbg-stage-filter"
              value={debug.stageFilter}
              onChange={(e) => setDebug({ stageFilter: e.target.value })}
              onFocus={() => setDebug({ focusId: "dbg-stage-filter" })}
            >
              <option value="">Any stage</option>
              {STAGES.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </label>
          <span className="faint">
            filters shape the run-until target ({targetPhase || "any phase"} / {targetStage || "any stage"})
          </span>
          <span className="spacer" />
          <label className="dbg-inline-label">
            <span className="faint">Bounded run chunk (max steps)</span>
            <input
              type="number"
              className="input num dbg-num-input"
              aria-label="Bounded run max steps"
              data-dbg-focus="dbg-max-steps"
              min={1}
              max={16384}
              step={1}
              value={debug.maxSteps}
              onChange={(e) =>
                setDebug({ maxSteps: safeClampInt(e.target.value, 1, 16384, useLab.getState().debug.maxSteps) })
              }
              onFocus={() => setDebug({ focusId: "dbg-max-steps" })}
            />
            <span className="faint">steps/request</span>
          </label>
        </div>

        <div className="row dbg-control-row dbg-recorded-row">
          <button
            type="button"
            id="dbg-back"
            data-dbg-focus="dbg-back"
            className="btn sm dbg-key-btn"
            aria-keyshortcuts="B"
            disabled={!canBackRecorded}
            title="View the previous acknowledged snapshot (read-only; does not change the live control) (B)"
            onClick={() => ctl.backRecorded()}
          >
            <span>Back to recorded step</span>
            <Key>B</Key>
          </button>
          <button
            type="button"
            id="dbg-forward"
            data-dbg-focus="dbg-forward"
            className="btn sm dbg-key-btn"
            aria-keyshortcuts="F"
            disabled={!canForwardRecorded}
            title="Move one recorded step forward toward live (F)"
            onClick={() => ctl.forwardRecorded()}
          >
            <span>Forward</span>
            <Key>F</Key>
          </button>
          <button
            type="button"
            id="dbg-live"
            data-dbg-focus="dbg-live"
            className="btn sm primary dbg-key-btn"
            aria-keyshortcuts="E"
            disabled={!canReturnLive}
            title="Return to the latest acknowledged live snapshot (E)"
            onClick={() => ctl.returnLive()}
          >
            <span>Return live</span>
            <Key>E</Key>
          </button>
          <span className="spacer" />
          <span className="faint">
            Shortcuts: S step · L layer · T token · W word · R run · P pause · X stop · Shift+R restart · B back · F
            forward · E live. Ignored inside inputs, selects and editors.
          </span>
        </div>
      </section>

      {hasPending && (
        <section className="card dbg-pending-card" aria-label="Pending commands and queued steps">
          <div className="card-head">
            <h3>
              Pending commands & queued steps
              <span className={`pill ${lost.length ? "danger" : "warn"}`}>
                {inflight.length} in flight · {lost.length} response lost
              </span>
            </h3>
            <span className="faint">Unacknowledged values are marked pending, never shown as current.</span>
          </div>
          <div className="dbg-pending-list">
            {pendingList.map((p) => (
              <div className={`dbg-pending-row ${p.status}`} key={p.id}>
                <div className="row">
                  <span className={`pill ${p.status === "lost" ? "danger" : "warn"}`}>
                    {p.status === "lost" ? "response lost" : "in flight"}
                  </span>
                  <strong>{p.action}</strong>
                  <span className="faint">{p.purpose}</span>
                  <span className="mono faint dbg-ellipsis">command {p.id}</span>
                  <span className="faint">
                    base rev {p.baseRevision ?? "—"} · cursor {p.baseCursor ?? "—"}
                  </span>
                </div>
                {p.error && <div className="faint">transport error: {p.error}</div>}
                {p.status === "lost" && (
                  <div className="row">
                    <button
                      type="button"
                      className="btn sm primary"
                      onClick={() => void ctl.retryPending(p.id)}
                      title="Resend the exact same command_id and payload; the server replays an already executed command"
                    >
                      Retry {p.action} (same id)
                    </button>
                    <button
                      type="button"
                      className="btn sm"
                      disabled={!live || !debug.capability}
                      onClick={() => void ctl.reconnectViaStatus()}
                      title="Read the current server snapshot with status (read-only)"
                    >
                      Reconnect via status
                    </button>
                    {ctl.canDismissPending(p, debug) && (
                      <button type="button" className="btn sm ghost" onClick={() => ctl.dismissPending(p.id)}>
                        Dismiss
                      </button>
                    )}
                  </div>
                )}
              </div>
            ))}
          </div>
          {hasRunInflight && (
            <div className="dbg-queue-box">
              <div className="dbg-subhead">
                <span>Run in progress</span>
                <span className="faint">
                  {progress
                    ? `status poll: ${progress.state} · step ${progress.boundary?.operation ?? "—"} · cursor ${progress.cursor}`
                    : "waiting for first status poll"}
                </span>
              </div>
              <p className="faint">
                Bounded chunk #{Math.max(1, debug.runChunks)} is executing up to {debug.maxSteps} operations. Pause and Stop
                bind to the last acknowledged revision and cursor shown in the status card.
              </p>
            </div>
          )}
          <p className="faint">
            Retry keeps the same command id and payload, so an already executed command is replayed without advancing
            twice. Transport errors are never retried automatically.
          </p>
        </section>
      )}

      {showStartPending && (
        <section className="card dbg-card">
          <PendingBlock
            title="Starting manual control — awaiting server acknowledgement"
            detail="If the response is lost, use Retry start (same command id) in Pending commands."
          />
        </section>
      )}

      {showComposer && (
        <section className="card dbg-card dbg-composer" aria-label="Submit a prompt">
          <div className="card-head">
            <h3>{live ? "Start a new control" : "Submit a prompt"}</h3>
            <span className="faint">Manual only — starting prepares the runner and executes nothing until Step or Run.</span>
          </div>
          <label className="dbg-field-block">
            <span className="label label-row">Prompt</span>
            <textarea
              id="dbg-prompt"
              data-dbg-focus="dbg-prompt"
              className="input dbg-prompt-input"
              rows={4}
              value={debug.promptDraft}
              placeholder="e.g. The sky is blue."
              aria-label="Prompt text"
              onChange={handlePromptChange}
              onSelect={(e) => {
                const ta = e.currentTarget;
                setDebug({ promptSelStart: ta.selectionStart, promptSelEnd: ta.selectionEnd });
              }}
              onFocus={() => setDebug({ focusId: "dbg-prompt" })}
            />
          </label>
          <div className="dbg-form-grid">
            <label className="dbg-field-block">
              <span className="label">Prompt mode</span>
              <select
                className="input"
                aria-label="Prompt mode"
                data-dbg-focus="dbg-mode"
                value={debug.promptMode}
                onChange={(e) => setDebug({ promptMode: e.target.value === "chat" ? "chat" : "raw" })}
                onFocus={() => setDebug({ focusId: "dbg-mode" })}
              >
                <option value="raw">Raw text (no chat template)</option>
                <option value="chat">Chat template (single user message)</option>
              </select>
            </label>
            <label className="dbg-field-block">
              <span className="label">Prefill mode</span>
              <select
                className="input"
                aria-label="Prefill mode"
                data-dbg-focus="dbg-prefill"
                value={debug.prefillMode}
                onChange={(e) => setDebug({ prefillMode: e.target.value === "serial" ? "serial" : "parallel" })}
                onFocus={() => setDebug({ focusId: "dbg-prefill" })}
              >
                <option value="parallel">Parallel (one batch per pass)</option>
                <option value="serial">Serial (one token per pass)</option>
              </select>
            </label>
            <label className="dbg-field-block">
              <span className="label">Max new tokens</span>
              <input
                type="number"
                className="input num"
                aria-label="Max new tokens"
                data-dbg-focus="dbg-max-tokens"
                min={1}
                max={4096}
                step={1}
                value={debug.maxTokens}
                onChange={(e) =>
                  setDebug({ maxTokens: safeClampInt(e.target.value, 1, 4096, useLab.getState().debug.maxTokens) })
                }
                onFocus={() => setDebug({ focusId: "dbg-max-tokens" })}
              />
            </label>
            <label className="dbg-field-block">
              <span className="label">Bounded run chunk (steps)</span>
              <input
                type="number"
                className="input num"
                aria-label="Bounded run max steps"
                data-dbg-focus="dbg-max-steps-form"
                min={1}
                max={16384}
                step={1}
                value={debug.maxSteps}
                onChange={(e) =>
                  setDebug({ maxSteps: safeClampInt(e.target.value, 1, 16384, useLab.getState().debug.maxSteps) })
                }
                onFocus={() => setDebug({ focusId: "dbg-max-steps-form" })}
              />
            </label>
            <label className="dbg-field-block">
              <span className="label">Control lease (seconds)</span>
              <input
                type="number"
                className="input num"
                aria-label="Control lease seconds"
                data-dbg-focus="dbg-lease"
                min={1}
                max={3600}
                step={1}
                value={debug.leaseSeconds}
                onChange={(e) =>
                  setDebug({ leaseSeconds: safeClampInt(e.target.value, 1, 3600, useLab.getState().debug.leaseSeconds) })
                }
                onFocus={() => setDebug({ focusId: "dbg-lease" })}
              />
            </label>
          </div>
          <div className="row dbg-composer-actions">
            <button
              type="button"
              id="dbg-start"
              data-dbg-focus="dbg-start"
              className="btn primary"
              disabled={!canStartNew}
              onClick={() => void ctl.startNewControl()}
            >
              {live ? "Start new control (fresh)" : "Start control"}
            </button>
            {live && (
              <span className="faint">
                Clears session context and cache before starting fresh. Restart keeps the pinned run settings.
              </span>
            )}
            {!debug.promptDraft.length && <span className="faint">Enter a prompt to enable Start.</span>}
          </div>
          {debug.promptMode === "chat" && (
            <p className="faint">
              Chat mode wraps one user message with the tokenizer's chat template. Template insertions and special
              tokens are labelled in the pinned prompt and token strip.
            </p>
          )}
          {debug.prefillMode === "serial" && (
            <p className="faint">
              Serial prefill processes one prompt token per pass so the serial queue is visible in Current pass.
            </p>
          )}
        </section>
      )}

      {live && promptSnap && (
        <PromptPanel snapshot={promptSnap} mode={promptMode} />
      )}

      {live && !viewingRecorded && !debug.ownershipLost && (
        <TextControlPanel />
      )}

      {live && !viewingRecorded && !debug.ownershipLost && (
        <EmbeddingWorkbench mode="control" compact />
      )}

      {live && !viewingRecorded && !debug.ownershipLost && (
        <NormWorkbench mode="control" compact />
      )}

      {live && !viewingRecorded && !debug.ownershipLost && (
        <QkvWorkbench mode="control" compact />
      )}

      {live && !viewingRecorded && !debug.ownershipLost && (
        <PositionWorkbench mode="control" compact />
      )}

      {live && !viewingRecorded && !debug.ownershipLost && (
        <ScoresWorkbench mode="control" compact />
      )}

      {live && !viewingRecorded && !debug.ownershipLost && (
        <MixWorkbench mode="control" compact />
      )}

      {live && !viewingRecorded && !debug.ownershipLost && (
        <MlpWorkbench mode="control" compact />
      )}

      {live && !viewingRecorded && !debug.ownershipLost && (
        <ReadoutWorkbench mode="control" compact />
      )}

      {live && !viewingRecorded && !debug.ownershipLost && (
        <SamplingWorkbench mode="control" compact />
      )}

      {live && !viewingRecorded && !debug.ownershipLost && (
        <CacheWorkbench mode="control" compact />
      )}

      {live && !viewingRecorded && !debug.ownershipLost && (
        <WeightsWorkbench mode="control" compact />
      )}

      {live && !viewingRecorded && !debug.ownershipLost && (
        <SurgeryWorkbench mode="control" compact />
      )}

      {live && !viewingRecorded && !debug.ownershipLost && (
        <ActivationVolumeWorkbench mode="debug" compact height={360} />
      )}

      {(live || viewingRecorded) && (
        <div className="dbg-grid">
          <div className="dbg-grid-main">
            <OperationPanel
              snapshot={displaySnap}
              mode={displayMode}
              pendingLabel={livePending && !progress ? pendingSummary : undefined}
            />
            <OutputPanel
              snapshot={displaySnap}
              mode={displayMode}
              pendingLabel={livePending && !progress ? pendingSummary : undefined}
            />
            <BoundaryDetailsPanel snapshot={displaySnap} mode={displayMode} />
          </div>
          <div className="dbg-grid-side">
            <PassPanel snapshot={displaySnap} mode={displayMode} />
            <SamplerPanel snapshot={displaySnap} mode={displayMode} />
            <StopPanel snapshot={displaySnap} mode={displayMode} />
          </div>
        </div>
      )}

      {debug.history.length > 0 && (
        <section className="card dbg-card" aria-label="Recorded steps">
          <div className="card-head">
            <h3>
              Recorded acknowledgements <span className="pill">{debug.history.length}</span>
            </h3>
            <span className="faint">Browsing history is read-only and never changes the live control.</span>
          </div>
          <div className="dbg-history-list">
            {debug.history.map((e, idx) => {
              const isView = viewingRecorded
                ? e.key === debug.viewKey
                : idx === debug.history.length - 1;
              return (
                <button
                  key={e.key}
                  type="button"
                  className={`dbg-history-row ${isView ? "sel" : ""}`}
                  onClick={() => {
                    if (idx === debug.history.length - 1) ctl.returnLive();
                    else ctl.jumpRecorded(e.key);
                  }}
                  title={`${e.label}\nstate ${e.snapshot.state} · revision ${e.snapshot.revision} · cursor ${e.snapshot.cursor}`}
                >
                  <span className="num faint">#{idx + 1}</span>
                  <span className="dbg-history-label">{e.label}</span>
                  <span className="pill">{e.snapshot.state}</span>
                  <span className="num faint dbg-history-meta">
                    rev {e.snapshot.revision} · {e.snapshot.cursor} · {e.snapshot.pass?.steps ?? 0} steps
                  </span>
                  {e.replayed && <span className="pill warn">replayed</span>}
                </button>
              );
            })}
          </div>
        </section>
      )}

      <HistoryPanel />

      <TensorPanel />

      <section className="card dbg-card" aria-label="Activity log">
        <div className="card-head">
          <h3>Activity log</h3>
          <span className="faint">commands, acknowledgements, transport and status sync</span>
        </div>
        <div className="dbg-log" role="log" aria-live="polite">
          {[...debug.log].reverse().map((e) => (
            <div key={e.id} className={`dbg-log-row dbg-log-${e.kind}`}>
              <span className="faint num">{fmtClock(e.at)}</span>
              <span>{e.text}</span>
            </div>
          ))}
          {debug.log.length === 0 && <span className="faint">No events yet.</span>}
        </div>
      </section>

      <footer className="dbg-foot">
        <span>
          All model math runs in Python. Sampled values come from draws on cloned RNG state; decoded text is derived;
          tokenization/rendering are labelled metadata. Every panel is bound to the revision and cursor stamped on it.
        </span>
      </footer>
    </div>
  );
}


export function Debug() {
  const info = useLab((s) => s.info);
  if (info?.arch?.state?.enabled) {
    const mode = info.arch.state.arch_mode;
    return (
      <>
        <TabHead
          title="Debug"
          sub="This selective state-space / hybrid model exposes real Python operation stepping through explicit recurrent-memory capabilities in the workbench below. Legacy causal Debug stepping and generation are disabled."
          analogy="Like pausing inside the recurrent update (conv → Δ/B/C → discretize → state update → gate) one real operation at a time."
        />
        <div className="dbg-alert" role="status" data-testid="debug-state-disabled">
          <strong>{mode === "hybrid" ? "Hybrid state-space model · use recurrent stepping" : "Pure state-space model · attention tools unavailable"}</strong>
          <span>The legacy causal Debug controller is inactive for state-space architectures. The workbench below steps the real Python operation boundaries via /api/state/step, shows recurrent state × time × layer, single updates, editable decay/state, gradients, replay and memory comparison bound to the current model/state revision.</span>
        </div>
        <div style={{ height: 14 }} />
        <StateWorkbench />
        <div style={{ height: 14 }} />
        <EvalDrilldownPanel />
        <div style={{ height: 14 }} />
        <CheckpointWorkbench mode="debug" />
      </>
    );
  }
  const cross = !!info?.arch?.cross?.enabled;
  if (cross) {
    const mode = info?.arch?.cross?.arch_mode;
    return (
      <>
        <TabHead
          title="Debug"
          sub={mode === "encoder"
            ? "This encoder-only model uses a real Python cross-stepping generator in the workbench below. Causal decoder stepping and generation are unsupported and disabled."
            : "This encoder-decoder model exposes real encoder/self/cross operation stepping in the workbench below. Use /api/cross/step; causal legacy generation cannot supply source memory."}
          analogy="Like inspecting one operation at a time across the source encoder and target decoder instead of a single causal stream."
        />
        <div className="dbg-alert" role="status" data-testid="debug-cross-disabled">
          <strong>{mode === "encoder" ? "Encoder-only model · causal generation disabled" : "Encoder-decoder model · use cross stepping"}</strong>
          <span>The legacy causal Debug controller is inactive for cross architectures. The workbench below steps the real Python operation boundaries, shows encoder memory, decoder self-attention, rectangular cross-attention and separate caches bound to the current model/state revision.</span>
        </div>
        <div style={{ height: 14 }} />
        <CrossWorkbench />
        <div style={{ height: 14 }} />
        <EvalDrilldownPanel />
        <div style={{ height: 14 }} />
        <CheckpointWorkbench mode="debug" />
      </>
    );
  }
  return (
    <>
      <LegacyDebug />
      <div style={{ height: 14 }} />
      <EvalDrilldownPanel />
      <div style={{ height: 14 }} />
      <CheckpointWorkbench mode="debug" />
    </>
  );
}
