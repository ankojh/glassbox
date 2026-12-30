import React, { useMemo } from "react";
import { useLab } from "../store";
import * as ctl from "./controller";
import type {
  ControlBreakpoint,
  ControlEventMetrics,
  ControlHistoryEvent,
} from "../control";
import { fmtBytes, fmtClock, fmtMs, fmtNumber } from "./widgets";

const PHASES = ["compose", "template", "encode", "pending_input", "prefill", "decode", "forward", "sample", "draw", "append", "stop", "complete"];
const STAGES = ["compose", "template", "encode", "pending_input", "forward", "sample", "draw", "decode", "append", "stop"];
const ACTIVE_STATES = new Set(["ready", "running", "pause_requested", "paused"]);

function metricsShort(m: ControlEventMetrics | null): string {
  if (!m) return "";
  const parts: string[] = [];
  if (m.rank != null) parts.push(`rank ${m.rank}`);
  if (m.max != null) parts.push(`max ${fmtNumber(m.max)}`);
  if (m.min != null && m.min !== m.max) parts.push(`min ${fmtNumber(m.min)}`);
  if (m.absmax != null && m.absmax !== m.max) parts.push(`|max| ${fmtNumber(m.absmax)}`);
  if (m.mean != null && m.min == null) parts.push(`mean ${fmtNumber(m.mean)}`);
  if (m.nonfinite) parts.push(`nonfinite ${m.nonfinite}`);
  if (m.vocab_size != null) parts.push(`V ${m.vocab_size}`);
  if (m.head_count != null) parts.push(`${m.head_axis ?? "head"}s ${m.head_count}`);
  return parts.join(" · ");
}

function addressShort(a: string | null): string {
  if (!a) return "—";
  return a.length > 22 ? `${a.slice(0, 12)}…${a.slice(-6)}` : a;
}

function Field({
  label,
  children,
  focus,
}: {
  label: string;
  children: React.ReactNode;
  focus?: string;
}) {
  return (
    <label className="dbg-field-block dbg-hist-field">
      <span className="faint">{label}</span>
      {children}
    </label>
  );
}

/** `part` shows only the breakpoints with the rule builder, or everything else. Both read the same run. */
export function HistoryPanel({ part }: { part: "history" | "breakpoints" }) {
  const rules = part === "breakpoints";
  const debug = useLab((s) => s.debug);
  const setDebug = useLab((s) => s.setDebug);
  const live = debug.snapshot;
  const viewingRecorded = !!debug.viewKey;
  const hist = live?.history ?? debug.historyMeta;
  const events = debug.events;
  const selected = debug.selectedEventIndex;
  const selectedEvent = selected != null ? events.find((e) => e.index === selected) ?? null : null;
  const draft = debug.predicateDraft;
  const pending = Object.values(debug.pending);
  const busy = pending.length > 0 || debug.ownershipLost;
  const canCommand = !!live && !!debug.capability && !debug.ownershipLost && !busy && !viewingRecorded;
  const readyOrPaused = !!live && (live.state === "ready" || live.state === "paused") && !live.closed;
  const canSeek = canCommand && readyOrPaused;
  const activeControl = !!live && ACTIVE_STATES.has(live.state) && !live.closed;
  const canResumeBranch = !busy && !activeControl && !viewingRecorded;
  const bookmarks = hist?.bookmarks ?? [];
  const breakpoints = hist?.breakpoints ?? [];
  const branches = hist?.branches ?? [];
  const eviction = hist?.eviction;
  const lastReplay = hist?.last_replay;
  const lastHit = hist?.last_break_hit;

  const mode = viewingRecorded
    ? "snapshot browsing · recorded (read-only)"
    : live && (live.stop_reason === "seek" || live.stop_reason === "breakpoint_before")
      ? "recomputation · paused at exact inputs"
      : "live execution";
  const modeTone = viewingRecorded ? "ghost" : live && live.stop_reason === "seek" ? "warn" : live && live.stop_reason === "breakpoint_before" ? "warn" : "ok";

  const selectedSummary = useMemo(() => {
    if (!selectedEvent) return null;
    return `#${selectedEvent.index} ${selectedEvent.operation} · ${selectedEvent.phase ?? "?"}/${selectedEvent.stage ?? "?"} · L${selectedEvent.source_layer} slot ${selectedEvent.slot} occ ${selectedEvent.occurrence}`;
  }, [selectedEvent]);

  const liveEvent = live?.history?.live_event ?? (events.length ? events[events.length - 1].index : -1);

  return (
    <section className="card dbg-card dbg-history-card" aria-label={rules ? "Breakpoints" : "Event index and replay"} data-history-mode={mode}>
      <div className="card-head">
        <h3>
          {rules ? "Breakpoints" : <>Event index &amp; replay</>}
          <span className={`pill ${modeTone}`} data-history-mode-pill>
            {mode}
          </span>
          {hist && <span className="pill">events {hist.events_count}</span>}
        </h3>
        <div className="row">
          <button
            type="button"
            className="btn sm"
            data-dbg-focus="dbg-history-refresh"
            disabled={!live || !debug.capability}
            onClick={() => void ctl.refreshEventIndex({ manual: true })}
            title="Read the bounded real event index, checkpoints, bookmarks and breakpoints from the server"
          >
            Refresh index
          </button>
        </div>
      </div>

      {!live ? (
        <p className="faint">Press Start at the top of the page to record real operation events, checkpoints and deterministic replay metadata.</p>
      ) : (
        <>
          {!rules && (
            <>
              <div className="dbg-hist-summary">
                <span className="pill" title="Events recorded in this control timeline (bounded index)">
                  real events {hist?.events_count ?? 0}
                </span>
                <span className="pill" title="Last executed event in the live control timeline">
                  live event #{liveEvent}
                </span>
                <span className="pill" title="Retained real events in the bounded index (event rows loaded may be capped)">
                  retained {hist?.events_retained ?? events.length} · showing {events.length} · floor #{hist?.event_floor ?? debug.eventFloor}
                </span>
                <span className="pill" title="Checkpoints store cloned session state for deterministic replay">
                  checkpoints {hist?.checkpoints.length ?? 0}
                </span>
                <span className="pill" title="Estimated bytes for events and checkpoints">
                  history {fmtBytes(hist?.total_bytes ?? 0)}
                </span>
                {hist?.fingerprints?.model && (
                  <span className="pill mono" title={`model ${hist.fingerprints.model} · tokenizer ${hist.fingerprints.tokenizer ?? "?"} · knobs ${hist.fingerprints.knobs ?? "?"}`}>
                    model {String(hist.fingerprints.model).slice(0, 16)}… · tok {String(hist.fingerprints.tokenizer ?? "").slice(0, 12)}…
                  </span>
                )}
              </div>

              {eviction && (
                <div className="dbg-hist-box" data-eviction-cost>
                  <div className="dbg-subhead">
                    <span>Eviction cost</span>
                    <span className="faint">
                      bounds: events ≤ {hist?.max_events} · checkpoints ≤ {hist?.max_checkpoints} · bytes ≤ {fmtBytes(hist?.max_bytes ?? 0)}
                    </span>
                  </div>
                  <div className="dbg-hist-kv">
                    <span><b>{eviction.events}</b> event(s) evicted</span>
                    <span><b>{eviction.checkpoints}</b> checkpoint(s) evicted</span>
                    <span><b>{fmtBytes(eviction.bytes)}</b> reclaimed</span>
                    <span>event floor <b>#{eviction.event_floor}</b></span>
                    <span>replay floor <b>#{eviction.replay_floor}</b> (earliest checkpoint state)</span>
                    <span>reasons: {eviction.last_reason ? String(eviction.last_reason).replaceAll("_", " ") : "none yet"}{eviction.last_at ? ` · ${fmtClock(eviction.last_at)}` : ""}</span>
                  </div>
                </div>
              )}

              {lastReplay && (
                <div className="dbg-hist-box" data-last-replay>
                  <div className="dbg-subhead">
                    <span>Last recomputation</span>
                    <span className="faint">{lastReplay.mode} · {lastReplay.reason ?? lastReplay.stop_reason ?? ""}</span>
                  </div>
                  <div className="dbg-hist-kv">
                    <span>target event <b>#{lastReplay.event_index}</b></span>
                    <span>checkpoint <b>{lastReplay.from_checkpoint}</b> @ event #{lastReplay.from_checkpoint_event}</span>
                    <span>replayed <b>{lastReplay.replayed_steps}</b> op(s) · matched {lastReplay.matched_events}</span>
                    <span>cache evictions <b>{lastReplay.cache_evictions}</b> · cache slots {lastReplay.cache_slots ?? "—"} ({fmtBytes(lastReplay.cache_bytes ?? 0)})</span>
                    <span>discarded future events <b>{lastReplay.discarded_events ?? 0}</b></span>
                    <span>elapsed <b>{fmtMs(lastReplay.elapsed_ms)}</b></span>
                  </div>
                </div>
              )}

              <div className="dbg-hist-toolbar">
                <button
                  type="button"
                  id="dbg-prev-event"
                  data-dbg-focus="dbg-prev-event"
                  className="btn sm"
                  disabled={!canSeek || liveEvent <= 0}
                  onClick={() => void ctl.previousEvent()}
                  title="Recompute to the previous real event (live state rewinds; future events are discarded and eviction cost is shown)"
                >
                  ← Previous event
                </button>
                <button
                  type="button"
                  id="dbg-seek-event"
                  data-dbg-focus="dbg-seek-event"
                  className="btn sm"
                  disabled={!canSeek || selected == null}
                  onClick={() => selected != null && void ctl.seekToEvent(selected)}
                  title="Recompute deterministically from the nearest checkpoint to the selected event and resume live paused there"
                >
                  Seek to selected event {selected != null ? `#${selected}` : ""}
                </button>
                <button
                  type="button"
                  id="dbg-inspect-tensor"
                  data-dbg-focus="dbg-inspect-tensor"
                  className="btn sm"
                  disabled={selected == null || !live || !debug.capability || debug.ownershipLost || viewingRecorded}
                  onClick={() => ctl.inspectSelectedEvent()}
                  title="Read a versioned tensor descriptor and paged slice of the selected event via isolated read-only recapture (never seeks or changes live state/history/RNG)"
                >
                  Inspect tensor {selected != null ? `#${selected}` : ""}
                </button>
                <span className="faint">
                  {selectedSummary ? `selected: ${selectedSummary}` : "select an event row to seek, bookmark, branch or describe"}
                </span>
              </div>

              <div className="dbg-hist-events" role="listbox" aria-label="Real event index">
                {debug.eventsLoading && events.length === 0 && <span className="faint">Loading event index…</span>}
                {debug.eventError && <span className="dbg-error-box">{debug.eventError}</span>}
                {!debug.eventsLoading && events.length === 0 && <span className="faint">No events recorded yet. Press Next step or Run to record real operation boundaries.</span>}
                {events.map((ev) => (
                  <EventRow
                    key={`${live?.control_id ?? "c"}-${ev.index}`}
                    ev={ev}
                    selected={selected === ev.index}
                    liveEvent={liveEvent}
                    onSelect={() => ctl.selectEvent(ev.index)}
                  />
                ))}
              </div>

              <div className="dbg-hist-panel">
                <div className="dbg-subhead">
                  <span>Bookmarks</span>
                  <span className="faint">{bookmarks.length} saved · click to seek</span>
                </div>
                <div className="row dbg-hist-inline">
                  <input
                    type="text"
                    className="input"
                    aria-label="Bookmark label"
                    data-dbg-focus="dbg-bookmark-label"
                    placeholder="label (optional)"
                    value={debug.bookmarkLabel}
                    maxLength={80}
                    onChange={(e) => setDebug({ bookmarkLabel: e.target.value })}
                  />
                  <button
                    type="button"
                    id="dbg-bookmark-add"
                    data-dbg-focus="dbg-bookmark-add"
                    className="btn sm"
                    disabled={!canCommand || selected == null}
                    onClick={() => void ctl.addBookmarkSelected()}
                    title="Bookmark the selected event"
                  >
                    Bookmark selected
                  </button>
                </div>
                <div className="dbg-hist-list">
                  {bookmarks.length === 0 && <span className="faint">No bookmarks yet.</span>}
                  {bookmarks.map((bm) => (
                    <div className={`dbg-hist-row ${bm.stale ? "stale" : ""}`} key={bm.id}>
                      <span className="mono faint">#{bm.event_index}</span>
                      <span className="dbg-hist-row-main">
                        <strong>{bm.label}</strong>
                        <span className="faint">{bm.operation ?? "evicted"}{bm.phase ? ` · ${bm.phase}/${bm.stage ?? ""}` : ""}</span>
                      </span>
                      {bm.stale && <span className="pill danger" title={bm.stale_reason ?? "event evicted or discarded"}>stale</span>}
                      <button
                        type="button"
                        className="btn sm"
                        disabled={!canSeek || bm.stale}
                        onClick={() => void ctl.seekBookmark(bm.id)}
                      >
                        Seek
                      </button>
                      <button
                        type="button"
                        className="btn sm ghost"
                        disabled={!canCommand}
                        onClick={() => void ctl.removeBookmark(bm.id)}
                      >
                        Remove
                      </button>
                    </div>
                  ))}
                </div>

                <div className="dbg-subhead dbg-hist-gap">
                  <span>Branches from history</span>
                  <span className="faint">parent state/cache/history stay unchanged</span>
                </div>
                <div className="row dbg-hist-inline">
                  <input
                    type="text"
                    className="input"
                    aria-label="Branch name"
                    data-dbg-focus="dbg-branch-name"
                    placeholder="branch name (optional)"
                    value={debug.branchName}
                    maxLength={80}
                    onChange={(e) => setDebug({ branchName: e.target.value })}
                  />
                  <button
                    type="button"
                    id="dbg-branch-from-event"
                    data-dbg-focus="dbg-branch-from-event"
                    className="btn sm"
                    disabled={!canSeek || selected == null}
                    onClick={() => void ctl.branchFromSelectedEvent()}
                    title="Recompute an isolated child branch from the selected event without modifying the parent control/session/cache"
                  >
                    Branch from selected event {selected != null ? `#${selected}` : ""}
                  </button>
                </div>
                <div className="dbg-hist-list">
                  {branches.length === 0 && <span className="faint">No branches stored yet.</span>}
                  {branches.map((br) => (
                    <div className="dbg-hist-row" key={br.id}>
                      <span className="pill ghost">branch</span>
                      <span className="dbg-hist-row-main">
                        <strong>{br.name}</strong>
                        <span className="faint">
                          {br.id} · parent {br.parent_control_id ?? "?"} b{br.parent_branch_id ?? "?"} @ event #{br.parent_event_index ?? "?"} · here #{br.event_index} · {fmtBytes(br.bytes)}
                          {br.resumed_control_id ? ` · resumed as ${br.resumed_control_id}` : ""}
                        </span>
                      </span>
                      <button
                        type="button"
                        className="btn sm"
                        data-dbg-focus={`dbg-branch-resume-${br.id}`}
                        disabled={!canResumeBranch || !!br.resumed_control_id}
                        onClick={() => void ctl.resumeBranch(br.id)}
                        title={
                          br.resumed_control_id
                            ? "This branch was already resumed into a control"
                            : activeControl
                              ? "Stop or close the active control first (one live control per session)"
                              : "Resume this branch as a new paused control"
                        }
                      >
                        Resume
                      </button>
                    </div>
                  ))}
                </div>
              </div>

              <details className="dbg-details">
                <summary>Checkpoints ({hist?.checkpoints.length ?? 0}) · deterministic replay bases with fingerprints</summary>
                <div className="dbg-details-body">
                  {(!hist || hist.checkpoints.length === 0) && <span className="faint">No checkpoints.</span>}
                  <div className="dbg-hist-list">
                    {(hist?.checkpoints ?? []).map((cp) => (
                      <div className="dbg-hist-row" key={cp.id}>
                        <span className="pill accent">cp</span>
                        <span className="dbg-hist-row-main">
                          <strong>{cp.id} · event #{cp.event_index}</strong>
                          <span className="faint">
                            {cp.reason} · {cp.label} · {fmtBytes(cp.bytes)} · cache {cp.cache.slots} slot(s) ({cp.cache.hits} hits / {cp.cache.misses} misses) · model {String(cp.fingerprints.model ?? "").slice(0, 14)}… · state {String(cp.fingerprints.context ?? "").slice(0, 12)}…
                          </span>
                        </span>
                        <span className="mono faint">{cp.state_kind}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </details>
            </>
          )}
          {rules && (
            <div className="dbg-hist-panel">
              <div className="dbg-subhead">
                <span>Typed predicate builder</span>
                <span className="faint">structured fields only · arbitrary expressions are never executed</span>
              </div>
              <div className="dbg-hist-grid">
                <Field label="Timing">
                  <select
                    className="input"
                    aria-label="Breakpoint timing"
                    data-dbg-focus="dbg-pred-timing"
                    value={debug.predicateTiming}
                    onChange={(e) => setDebug({ predicateTiming: e.target.value === "before" ? "before" : "after" })}
                  >
                    <option value="after">after matching operation</option>
                    <option value="before">before matching operation (exact inputs)</option>
                  </select>
                </Field>
                <Field label="Label (optional)">
                  <input
                    type="text"
                    className="input"
                    aria-label="Predicate label"
                    data-dbg-focus="dbg-pred-label"
                    value={debug.predicateLabel}
                    maxLength={80}
                    placeholder="e.g. second L1 resid_pre"
                    onChange={(e) => setDebug({ predicateLabel: e.target.value })}
                  />
                </Field>
                <Field label="Phase">
                  <select
                    className="input"
                    aria-label="Predicate phase"
                    data-dbg-focus="dbg-pred-phase"
                    value={draft.phase}
                    onChange={(e) => ctl.updatePredicateDraft({ phase: e.target.value })}
                  >
                    <option value="">any</option>
                    {PHASES.map((p) => <option key={p} value={p}>{p}</option>)}
                  </select>
                </Field>
                <Field label="Stage">
                  <select
                    className="input"
                    aria-label="Predicate stage"
                    data-dbg-focus="dbg-pred-stage"
                    value={draft.stage}
                    onChange={(e) => ctl.updatePredicateDraft({ stage: e.target.value })}
                  >
                    <option value="">any</option>
                    {STAGES.map((s) => <option key={s} value={s}>{s}</option>)}
                  </select>
                </Field>
                <Field label="Operation">
                  <input
                    type="text"
                    className="input"
                    aria-label="Predicate operation"
                    data-dbg-focus="dbg-pred-operation"
                    placeholder="e.g. resid_pre, draw, logits"
                    value={draft.operation}
                    maxLength={128}
                    onChange={(e) => ctl.updatePredicateDraft({ operation: e.target.value })}
                  />
                </Field>
                <Field label="Token UID">
                  <input
                    type="text"
                    inputMode="numeric"
                    className="input"
                    aria-label="Predicate token UID"
                    data-dbg-focus="dbg-pred-token-uid"
                    placeholder="any"
                    value={draft.tokenUid}
                    onChange={(e) => ctl.updatePredicateDraft({ tokenUid: e.target.value })}
                  />
                </Field>
                <Field label="Source layer">
                  <input
                    type="text"
                    inputMode="numeric"
                    className="input"
                    aria-label="Predicate source layer"
                    data-dbg-focus="dbg-pred-layer"
                    placeholder="any (-1 embed/final)"
                    value={draft.sourceLayer}
                    onChange={(e) => ctl.updatePredicateDraft({ sourceLayer: e.target.value })}
                  />
                </Field>
                <Field label="Slot">
                  <input
                    type="text"
                    inputMode="numeric"
                    className="input"
                    aria-label="Predicate slot"
                    data-dbg-focus="dbg-pred-slot"
                    placeholder="any"
                    value={draft.slot}
                    onChange={(e) => ctl.updatePredicateDraft({ slot: e.target.value })}
                  />
                </Field>
                <Field label="Head">
                  <input
                    type="text"
                    inputMode="numeric"
                    className="input"
                    aria-label="Predicate head"
                    data-dbg-focus="dbg-pred-head"
                    placeholder="any"
                    value={draft.head}
                    onChange={(e) => ctl.updatePredicateDraft({ head: e.target.value })}
                  />
                </Field>
                <Field label="Occurrence">
                  <input
                    type="text"
                    inputMode="numeric"
                    className="input"
                    aria-label="Predicate occurrence"
                    data-dbg-focus="dbg-pred-occurrence"
                    placeholder="any (1 = second visit)"
                    value={draft.occurrence}
                    onChange={(e) => ctl.updatePredicateDraft({ occurrence: e.target.value })}
                  />
                </Field>
                <Field label="Nonfinite">
                  <select
                    className="input"
                    aria-label="Predicate nonfinite"
                    data-dbg-focus="dbg-pred-nonfinite"
                    value={draft.nonfinite}
                    onChange={(e) => ctl.updatePredicateDraft({ nonfinite: e.target.value as any })}
                  >
                    <option value="">any</option>
                    <option value="any">nonfinite present (NaN/Inf)</option>
                    <option value="none">all finite</option>
                  </select>
                </Field>
                <Field label="Threshold metric">
                  <select
                    className="input"
                    aria-label="Threshold metric"
                    data-dbg-focus="dbg-pred-threshold-metric"
                    value={draft.thresholdMetric}
                    onChange={(e) => ctl.updatePredicateDraft({ thresholdMetric: e.target.value as any })}
                  >
                    <option value="">none</option>
                    <option value="min">min</option>
                    <option value="max">max</option>
                    <option value="absmax">absmax</option>
                    <option value="mean">mean</option>
                  </select>
                </Field>
                <Field label="Threshold comparison">
                  <select
                    className="input"
                    aria-label="Threshold comparison"
                    data-dbg-focus="dbg-pred-threshold-op"
                    value={draft.thresholdOp}
                    onChange={(e) => ctl.updatePredicateDraft({ thresholdOp: e.target.value as any })}
                  >
                    <option value="gt">&gt;</option>
                    <option value="gte">≥</option>
                    <option value="lt">&lt;</option>
                    <option value="lte">≤</option>
                    <option value="eq">=</option>
                  </select>
                </Field>
                <Field label="Threshold value (finite)">
                  <input
                    type="text"
                    inputMode="decimal"
                    className="input"
                    aria-label="Threshold value"
                    data-dbg-focus="dbg-pred-threshold-value"
                    placeholder="e.g. 2.5 or -1e-3"
                    value={draft.thresholdValue}
                    onChange={(e) => ctl.updatePredicateDraft({ thresholdValue: e.target.value })}
                  />
                </Field>
                <Field label="Rank comparison">
                  <select
                    className="input"
                    aria-label="Rank comparison"
                    data-dbg-focus="dbg-pred-rank-op"
                    value={draft.rankOp}
                    onChange={(e) => ctl.updatePredicateDraft({ rankOp: e.target.value as any })}
                  >
                    <option value="">none</option>
                    <option value="eq">=</option>
                    <option value="ne">≠</option>
                    <option value="gt">&gt;</option>
                    <option value="gte">≥</option>
                    <option value="lt">&lt;</option>
                    <option value="lte">≤</option>
                  </select>
                </Field>
                <Field label="Rank value">
                  <input
                    type="text"
                    inputMode="numeric"
                    className="input"
                    aria-label="Rank value"
                    data-dbg-focus="dbg-pred-rank-value"
                    placeholder="e.g. 5"
                    value={draft.rankValue}
                    onChange={(e) => ctl.updatePredicateDraft({ rankValue: e.target.value })}
                  />
                </Field>
                <Field label="Rank token id (optional)">
                  <input
                    type="text"
                    inputMode="numeric"
                    className="input"
                    aria-label="Rank token id"
                    data-dbg-focus="dbg-pred-rank-token"
                    placeholder="any / chosen at draw"
                    value={draft.rankTokenId}
                    onChange={(e) => ctl.updatePredicateDraft({ rankTokenId: e.target.value })}
                  />
                </Field>
              </div>
              <label className="row dbg-hist-check">
                <input
                  type="checkbox"
                  data-dbg-focus="dbg-pred-skip-current"
                  checked={draft.skipCurrentOnce}
                  onChange={(e) => ctl.updatePredicateDraft({ skipCurrentOnce: e.target.checked })}
                />
                <span>Skip current event once (run to next match; before-breakpoints skip the matched event once)</span>
              </label>
              <div className="row dbg-hist-inline">
                <button
                  type="button"
                  id="dbg-fill-predicate"
                  data-dbg-focus="dbg-fill-predicate"
                  className="btn sm"
                  disabled={selected == null}
                  onClick={() => ctl.fillPredicateFromSelected()}
                >
                  Fill from selected event
                </button>
                <button
                  type="button"
                  id="dbg-save-breakpoint"
                  data-dbg-focus="dbg-save-breakpoint"
                  className="btn sm"
                  disabled={!canSeek}
                  onClick={() => void ctl.saveBreakpoint()}
                  title="Add this typed predicate as a persistent breakpoint for Run / Step / selection runs"
                >
                  Save breakpoint
                </button>
                <button
                  type="button"
                  id="dbg-run-selection"
                  data-dbg-focus="dbg-run-selection"
                  className="btn sm primary"
                  disabled={!canSeek || !readyOrPaused}
                  onClick={() => ctl.runToSelection()}
                  title="Run live until the typed predicate matches (or a breakpoint fires)"
                >
                  Run to selection
                </button>
              </div>

              <div className="dbg-subhead dbg-hist-gap">
                <span>Breakpoints</span>
                <span className="faint">{breakpoints.length} rule(s) · hit counts persist on the control</span>
              </div>
              <div className="dbg-hist-list">
                {breakpoints.length === 0 && <span className="faint">No breakpoints yet. Build a typed predicate above and save it.</span>}
                {breakpoints.map((bp) => (
                  <BreakpointRow
                    key={bp.id}
                    bp={bp}
                    canCommand={canCommand}
                    onToggle={() => void ctl.toggleBreakpoint(bp.id)}
                    onClear={() => void ctl.clearBreakpointHits(bp.id)}
                    onSkip={() => void ctl.skipBreakpointCurrent(bp.id)}
                    onDelete={() => void ctl.deleteBreakpoint(bp.id)}
                  />
                ))}
              </div>
              {lastHit && (
                <div className="dbg-hist-box" data-last-break-hit>
                  <div className="dbg-subhead">
                    <span>Last breakpoint hit</span>
                    <span className="faint">rule {lastHit.rule_id} · {lastHit.timing}</span>
                  </div>
                  <div className="dbg-hist-kv">
                    <span>matched event <b>#{lastHit.event_index}</b> {lastHit.operation} (L{lastHit.source_layer} slot {lastHit.slot} occ {lastHit.occurrence})</span>
                    <span>hits <b>{lastHit.hits}</b> · matched {lastHit.phase}/{lastHit.stage}</span>
                    {lastHit.stopped_event_index != null && <span>stopped before at event <b>#{lastHit.stopped_event_index}</b> · replayed {lastHit.replayed_steps ?? 0} op(s) from checkpoint @{lastHit.from_checkpoint_event ?? "?"}</span>}
                    {lastHit.rewind_error && <span className="dbg-error-box">rewind error {lastHit.rewind_error.code}: {lastHit.rewind_error.message}</span>}
                  </div>
                </div>
              )}
              {hist?.last_rank_unavailable && (
                <div className="dbg-hist-box" data-rank-unavailable>
                  <div className="dbg-subhead">
                    <span>Rank unavailable (no spurious hit)</span>
                    <span className="faint">
                      {hist.last_rank_unavailable.source}
                      {hist.last_rank_unavailable.rule_id ? ` · rule ${hist.last_rank_unavailable.rule_id}` : ""}
                    </span>
                  </div>
                  <div className="dbg-hist-kv">
                    <span>{hist.last_rank_unavailable.message}</span>
                    {hist.last_rank_unavailable.unavailable?.map((u, i) => (
                      <span key={i} className="mono">
                        token {String(u.token_id ?? "?")} · {String(u.reason ?? "unavailable")} · source {String(u.source ?? "?")}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </>
      )}
    </section>
  );
}

function EventRow({
  ev,
  selected,
  liveEvent,
  onSelect,
}: {
  ev: ControlHistoryEvent;
  selected: boolean;
  liveEvent: number;
  onSelect: () => void;
}) {
  const metrics = metricsShort(ev.metrics);
  const rankProbeText = ev.rank_probes
    ? Object.values(ev.rank_probes).filter((r: any) => r && r.available).map((r: any) => `token ${r.token_id} rank ${r.rank}${r.tied_with ? ` (tied ${r.tied_with})` : ""}`).join(" ; ")
    : "";
  return (
    <button
      type="button"
      role="option"
      aria-selected={selected}
      className={`dbg-hist-event ${selected ? "sel" : ""} ${ev.index === liveEvent ? "live" : ""}`}
      data-dbg-focus={`dbg-event-${ev.index}`}
      onClick={onSelect}
      title={`event #${ev.index} · step ${ev.step} · ${ev.operation} · ${ev.phase}/${ev.stage}\naddress ${ev.address ?? "—"}\nshape [${ev.shape.join(", ")}] · axes ${ev.axes.join(", ")}\ntoken uids ${ev.token_uids.join(", ") || "—"}\nfingerprint ${ev.fingerprint}${rankProbeText ? `\nexact live rank probe: ${rankProbeText}` : ""}`}
    >
      <span className="num dbg-hist-idx">#{ev.index}</span>
      <span className="mono dbg-hist-op">{ev.operation}</span>
      <span className="faint dbg-hist-pos">
        {ev.phase ?? "?"}/{ev.stage ?? "?"} · L{ev.source_layer}·s{ev.slot}·o{ev.occurrence}
      </span>
      <span className="faint dbg-hist-uids">{ev.token_uids.length ? `u${ev.token_uids.join(",")}` : "—"}</span>
      <span className="faint dbg-hist-addr mono">{addressShort(ev.address)}</span>
      <span className="faint dbg-hist-shape">[{ev.shape.join("×")}]</span>
      <span className="dbg-hist-metrics">{metrics}</span>
      {ev.index === liveEvent && <span className="pill accent">live</span>}
    </button>
  );
}

function BreakpointRow({
  bp,
  canCommand,
  onToggle,
  onClear,
  onSkip,
  onDelete,
}: {
  bp: ControlBreakpoint;
  canCommand: boolean;
  onToggle: () => void;
  onClear: () => void;
  onSkip: () => void;
  onDelete: () => void;
}) {
  return (
    <div className={`dbg-hist-bp ${bp.enabled ? "" : "off"}`}>
      <div className="row dbg-hist-bp-head">
        <span className={`pill ${bp.timing === "before" ? "warn" : "accent"}`}>{bp.timing}</span>
        <strong>{bp.label}</strong>
        <span className="pill">{bp.hits} hit{bp.hits === 1 ? "" : "s"}</span>
        {!bp.enabled && <span className="pill ghost">disabled</span>}
        {bp.skip_once_index != null && <span className="pill warn" title="The next execution of this event index is skipped once">skip #{bp.skip_once_index} once</span>}
        <span className="spacer" />
        <button type="button" className="btn sm" disabled={!canCommand} onClick={onToggle}>{bp.enabled ? "Disable" : "Enable"}</button>
        <button type="button" className="btn sm" disabled={!canCommand} onClick={onClear}>Clear hits</button>
        <button type="button" className="btn sm" disabled={!canCommand} onClick={onSkip} title="Mark the current live event as skipped once for this rule">Skip current once</button>
        <button type="button" className="btn sm ghost" disabled={!canCommand} onClick={onDelete}>Delete</button>
      </div>
      <div className="faint mono dbg-hist-bp-pred">{ctl.predicateText(bp.predicate)}</div>
      {bp.last_hit && (
        <div className="faint">
          last hit: event #{bp.last_hit.event_index} {bp.last_hit.operation ?? ""} (L{bp.last_hit.source_layer ?? "?"}·s{bp.last_hit.slot ?? "?"}·o{bp.last_hit.occurrence ?? "?"})
          {bp.last_hit.stopped_event_index != null ? ` · stopped before #${bp.last_hit.stopped_event_index}` : ""}
          {bp.last_hit.at ? ` · ${fmtClock(bp.last_hit.at)}` : ""}
        </div>
      )}
      <div className="faint">skip-current-once {bp.skip_current_once ? "on" : "off"}</div>
    </div>
  );
}
