import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { noRunToRead } from "../debug/controller";
import { NeedsPausedRun } from "../debug/PausedRun";
import { useLab, viewportScopeKey } from "../store";
import { refreshStatus, debugWorkspaceMounted, adoptControlFromSearchFork } from "../debug/controller";
import { Search3D } from "../three/Search3D";
import { useViewportSelection } from "../three/viewport/selection";
import { searchApi, searchErrText, isAbort, isTransientRace, type SearchAccess } from "./api";
import "./search.css";

type AnyObj = Record<string, any>;
type SearchMode = "greedy" | "beam" | "sample";

let srchCmdSeq = 0;
function newCmd(prefix: string): string {
  srchCmdSeq += 1;
  let rand = "";
  try {
    if (typeof crypto !== "undefined" && crypto.randomUUID) rand = crypto.randomUUID().replace(/-/g, "").slice(0, 10);
  } catch {}
  if (!rand) rand = Math.random().toString(36).slice(2, 10);
  return `${prefix}-${rand}-${srchCmdSeq.toString(36)}`.slice(0, 100);
}

function num(v: any, digits = 5): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v === "string") return v;
  if (typeof v !== "number") return String(v);
  if (!Number.isFinite(v)) return v > 0 ? "∞" : v < 0 ? "−∞" : "NaN";
  if (Object.is(v, -0)) return "0";
  const av = Math.abs(v);
  if (av !== 0 && (av < 1e-4 || av >= 1e6)) return `${v > 0 ? "" : "−"}${Math.abs(v).toExponential(Math.max(1, digits - 1))}`;
  const s = String(Number(v.toPrecision(digits)));
  return v < 0 ? `−${s.replace("-", "")}` : s;
}

function short(t: any, n = 24): string {
  const s = String(t ?? "").replace(/\n/g, "\\n").replace(/\t/g, "\\t");
  return s.length > n ? `${s.slice(0, n)}…` : s;
}

function clampInt(raw: string, fallback: number, lo: number, hi: number): number {
  const n = Number(raw);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(lo, Math.min(hi, Math.trunc(n)));
}

function parseFloatOr(raw: string, fallback: number): number {
  const s = raw.trim();
  if (!s) return fallback;
  const n = Number(s);
  return Number.isFinite(n) ? n : fallback;
}

function parseIntOrUndef(raw: string): number | undefined {
  const s = raw.trim();
  if (!s) return undefined;
  const n = Number(s);
  return Number.isFinite(n) && Number.isInteger(n) ? Math.trunc(n) : undefined;
}

function parseStopStrings(raw: string): string[] {
  return raw.split("|").map((x) => x.trim()).filter(Boolean).slice(0, 8);
}

function sameBinding(res: any, base: SearchAccess): boolean {
  if (!res) return false;
  if (res.control_id && res.control_id !== base.control_id) return false;
  if (res.revision != null && Number(res.revision) !== Number(base.expected_revision)) return false;
  if (res.cursor != null && String(res.cursor) !== String(base.cursor)) return false;
  return true;
}

function Pill({ tone, children, testId, title }: { tone?: "ok" | "warn" | "ghost" | "accent" | "danger"; children: React.ReactNode; testId?: string; title?: string }) {
  return <span className={`pill${tone ? ` ${tone}` : ""}`} data-testid={testId} title={title}>{children}</span>;
}

function viewNotice(notice: string | null) {
  if (!notice) return null;
  return (
    <div className="dbg-alert dbg-alert-info" role="status" data-testid="search-notice">
      <span>{notice}</span>
    </div>
  );
}

export function SearchWorkbench({ height = 380 }: { height?: number }) {
  const debug = useLab((s) => s.debug);
  const theme = useLab((s) => s.theme);
  const setTab = useLab((s) => s.setTab);
  const labSessionRevision = useLab((s) => s.state?.revision);
  const snap = debug.snapshot;
  const cap = debug.capability;
  const ownershipLost = debug.ownershipLost;
  const pendingMap = debug.pending;
  const pendingBusy = useMemo(() => Object.values(pendingMap || {}).some((p: any) => p && p.status === "inflight"), [pendingMap]);
  const ready = !!snap && !!cap && !ownershipLost && !snap.closed && !noRunToRead(debug);
  const steppingHeld = !!snap && (pendingBusy || snap.state === "running" || snap.state === "pause_requested");
  const pausedReady = ready && !!snap && (snap.state === "ready" || snap.state === "paused" || snap.state === "complete");
  const base = useMemo<SearchAccess | null>(() => (snap && cap ? {
    control_id: snap.control_id,
    owner_capability: cap,
    expected_revision: snap.revision,
    cursor: snap.cursor,
  } : null), [snap?.control_id, snap?.revision, snap?.cursor, cap]);

  // Keep the paused-control lease alive while this view is open (same pattern as CircuitsWorkbench).
  useEffect(() => {
    if (!pausedReady || debugWorkspaceMounted()) return;
    const t = window.setInterval(() => {
      const d = useLab.getState().debug;
      if (d.snapshot && d.capability && !d.ownershipLost && Object.keys(d.pending || {}).length === 0) {
        void refreshStatus({ quiet: true, reason: "Search view open" });
      }
    }, 4500);
    return () => window.clearInterval(t);
  }, [pausedReady]);

  // ---- draft search configuration
  const [mode, setMode] = useState<SearchMode>("beam");
  const [widthText, setWidthText] = useState("2");
  const [depthText, setDepthText] = useState("3");
  const [alphaText, setAlphaText] = useState("0");
  const [diversityText, setDiversityText] = useState("0");
  const [seedText, setSeedText] = useState("42");
  const [maxNodesText, setMaxNodesText] = useState("240");
  const [stopOnEos, setStopOnEos] = useState(true);
  const [stopStringsText, setStopStringsText] = useState("");
  const [promptOverride, setPromptOverride] = useState("");
  const [samplerTemperature, setSamplerTemperature] = useState("");
  const [samplerTopK, setSamplerTopK] = useState("");
  const [samplerTopP, setSamplerTopP] = useState("");
  const [samplerMinP, setSamplerMinP] = useState("");

  // ---- job / result state
  const [jobId, setJobId] = useState<string | null>(null);
  const [job, setJob] = useState<AnyObj | null>(null);
  const [jobStatus, setJobStatus] = useState<string>("idle");
  const [result, setResult] = useState<AnyObj | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const seqRef = useRef(0);

  const baseKey = base ? `${base.control_id}|${base.expected_revision}|${base.cursor}` : "";
  const lastBaseKey = useRef(baseKey);
  useEffect(() => {
    if (lastBaseKey.current !== baseKey) {
      if (lastBaseKey.current !== "") {
        seqRef.current += 1;
        setJobId(null);
        setJob(null);
        setJobStatus("idle");
        setResult(null);
        setError(null);
        setNotice("Control revision/cursor changed; cleared search results bound to the previous state. Nothing stale is displayed.");
      }
      lastBaseKey.current = baseKey;
    }
  }, [baseKey]);

  const liveStillMatches = useCallback((b: SearchAccess) => {
    const live = useLab.getState().debug.snapshot;
    return !!live && live.control_id === b.control_id && Number(live.revision) === Number(b.expected_revision) && String(live.cursor) === String(b.cursor);
  }, []);

  const adoptResponse = useCallback((res: AnyObj, b: SearchAccess, seq: number): boolean => {
    if (seq !== seqRef.current) return false;
    if (!liveStillMatches(b)) return false;
    const liveSnap = useLab.getState().debug.snapshot;
    if (res.session_revision != null && liveSnap?.session_revision != null && Number(res.session_revision) !== Number(liveSnap.session_revision)) {
      setError("search response is bound to a different session revision; ignoring stale data.");
      return false;
    }
    if (!sameBinding(res, b)) {
      setError("search response is bound to a different control revision/cursor; ignoring stale data.");
      return false;
    }
    setJob(res);
    setJobStatus(String(res.status || "active"));
    if (res.result) setResult(res.result);
    if (res.job?.error) {
      setError(`${String(res.job.error.code || "error")}: ${String(res.job.error.message || "")}`);
    }
    return true;
  }, [liveStillMatches]);

  const buildSpec = useCallback((): AnyObj => {
    const spec: AnyObj = {
      mode,
      max_new_tokens: clampInt(depthText, 3, 1, 32),
      length_penalty: parseFloatOr(alphaText, 0),
      diversity: parseFloatOr(diversityText, 0),
      seed: clampInt(seedText, 42, -(2 ** 53), 2 ** 53),
      max_nodes: clampInt(maxNodesText, 240, 8, 2000),
      stop_on_eos: stopOnEos,
      stop_strings: parseStopStrings(stopStringsText),
    };
    if (mode !== "greedy") spec.width = clampInt(widthText, mode === "beam" ? 2 : 4, 1, 64);
    if (mode === "sample") {
      const sampler: AnyObj = {};
      if (samplerTemperature.trim()) sampler.temperature = parseFloatOr(samplerTemperature, 0.7);
      const tk = parseIntOrUndef(samplerTopK);
      if (tk !== undefined) sampler.top_k = Math.max(0, tk);
      if (samplerTopP.trim()) sampler.top_p = Math.max(0, Math.min(1, parseFloatOr(samplerTopP, 0.95)));
      if (samplerMinP.trim()) sampler.min_p = Math.max(0, parseFloatOr(samplerMinP, 0));
      if (Object.keys(sampler).length) spec.sampler = sampler;
    }
    if (promptOverride.trim()) spec.prompt = promptOverride;
    return spec;
  }, [mode, widthText, depthText, alphaText, diversityText, seedText, maxNodesText, stopOnEos, stopStringsText, promptOverride, samplerTemperature, samplerTopK, samplerTopP, samplerMinP]);

  const startSearch = useCallback(async () => {
    if (!base || !pausedReady || steppingHeld || busy) return;
    const b = base;
    const seq = ++seqRef.current;
    setBusy(true);
    setError(null);
    setNotice(null);
    setJobId(null);
    setJob(null);
    setJobStatus("idle");
    setResult(null);
    try {
      const res = await searchApi.start({ ...b, command_id: newCmd("srch-start"), search: buildSpec() });
      if (!adoptResponse(res, b, seq)) return;
      setJobId(String(res.job_id));
      setNotice(`Search started from ${String(res.result?.prompt?.source || "context")} (${res.result?.prompt?.count ?? 0} prompt tokens) · ${res.result?.config?.mode} · width ${res.result?.config?.width}. Use Step phase to advance one phase at a time (expand → rank → prune → commit), or Step whole depth / Run to end for convenience.`);
    } catch (e: any) {
      if (seq !== seqRef.current || isAbort(e)) return;
      setError(searchErrText(e));
      if (isTransientRace(e)) {
        try { await refreshStatus({ quiet: true, reason: "search start race" }); } catch {}
      }
    } finally {
      if (seq === seqRef.current) setBusy(false);
    }
  }, [base, pausedReady, steppingHeld, busy, buildSpec, adoptResponse]);

  const advanceSearch = useCallback(async (kind: "phase" | "depth" | "all") => {
    if (!base || !jobId || busy || steppingHeld) return;
    const b = base;
    const seq = ++seqRef.current;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      if (kind === "phase") {
        const res = await searchApi.phase({ ...b, job_id: jobId, command_id: newCmd("srch-phase"), action: "next" });
        if (!adoptResponse(res, b, seq)) return;
        const r = res.result || {};
        const replayed = !!res.command?.replayed;
        const phaseNow = String(r.phase ?? "idle");
        const next = r.next_phase ? ` · next ${String(r.next_phase)}` : "";
        setNotice(`Phase advanced${replayed ? " (replayed, no double advance)" : ""}: now ${phaseNow}${next} · committed nodes ${r.node_count ?? 0} · committed steps ${r.steps ?? 0} · staged candidates ${r.staging?.candidate_count ?? 0}. ${phaseNow === "idle" ? "Depth committed to the tree." : "Committed tree/frontier/pruning totals are unchanged until commit."}`);
        return;
      }
      let iterations = 0;
      let last: AnyObj | null = null;
      let cur: AnyObj | null = result;
      while (iterations < 32) {
        const res = await searchApi.step({ ...b, job_id: jobId, command_id: newCmd("srch-depth") });
        if (!adoptResponse(res, b, seq)) return;
        last = res;
        cur = res.result;
        iterations += 1;
        if (kind === "depth" || !cur || cur.complete) break;
      }
      if (last?.result) {
        const r = last.result;
        const replayed = !!last.command?.replayed;
        setNotice(kind === "depth"
          ? `Whole-depth step${replayed ? " (replayed, no double advance)" : ""}: ${r.steps ?? 0} step(s) committed · ${r.nodes?.length ?? 0} materialized nodes (${r.active_count} active, ${r.stopped_count} frozen, ${r.pruned_count} pruned) · pruning decisions total ${r.pruning_totals?.total ?? 0}.`
          : `Search advanced to ${r.steps} step(s); ${r.complete ? `complete (${String(r.stop_reason || "done")})` : `${r.active_count} active frontier node(s)`}.`);
      }
    } catch (e: any) {
      if (seq !== seqRef.current || isAbort(e)) return;
      setError(searchErrText(e));
      if (isTransientRace(e)) {
        try { await refreshStatus({ quiet: true, reason: "search step race" }); } catch {}
      }
    } finally {
      if (seq === seqRef.current) setBusy(false);
    }
  }, [base, jobId, busy, steppingHeld, result, adoptResponse]);

  const configureSearch = useCallback(async () => {
    if (!base || !jobId || busy || steppingHeld) return;
    if (result?.staging) {
      setError("Cannot change configuration while a depth is staged; finish or commit the staged depth first.");
      return;
    }
    const b = base;
    const seq = ++seqRef.current;
    setBusy(true);
    setError(null);
    setNotice(null);
    const patch: AnyObj = {
      length_penalty: parseFloatOr(alphaText, 0),
      diversity: parseFloatOr(diversityText, 0),
      max_new_tokens: clampInt(depthText, 3, 1, 32),
      stop_on_eos: stopOnEos,
      stop_strings: parseStopStrings(stopStringsText),
    };
    if (mode !== "greedy") patch.width = clampInt(widthText, mode === "beam" ? 2 : 4, 1, 64);
    try {
      const res = await searchApi.configure({ ...b, job_id: jobId, config: patch, command_id: newCmd("srch-config") });
      if (!adoptResponse(res, b, seq)) return;
      setNotice(`Applied settings to the existing search${res.command?.replayed ? " (replayed, no double apply)" : ""}: width ${res.result?.config?.width}, length penalty ${res.result?.config?.length_penalty}, diversity ${res.result?.config?.diversity}, max new tokens ${res.result?.config?.max_new_tokens}; derived scores/stops/frontier were re-ranked without re-running model forwards.`);
    } catch (e: any) {
      if (seq !== seqRef.current || isAbort(e)) return;
      setError(searchErrText(e));
    } finally {
      if (seq === seqRef.current) setBusy(false);
    }
  }, [base, jobId, busy, steppingHeld, result?.staging, mode, widthText, alphaText, diversityText, depthText, stopOnEos, stopStringsText, adoptResponse]);

  const refreshSearch = useCallback(async () => {
    if (!base || !jobId || busy) return;
    const b = base;
    const seq = ++seqRef.current;
    setBusy(true);
    setError(null);
    try {
      const res = await searchApi.status({ ...b, job_id: jobId });
      if (!adoptResponse(res, b, seq)) return;
      setNotice("Search status synced from the paused-control binding.");
    } catch (e: any) {
      if (seq !== seqRef.current || isAbort(e)) return;
      setError(searchErrText(e));
    } finally {
      if (seq === seqRef.current) setBusy(false);
    }
  }, [base, jobId, busy, adoptResponse]);

  const nodeItems = useMemo(() => (Array.isArray(result?.nodes) ? result!.nodes : []).map((n: AnyObj) => ({ id: String(n.id) })), [result]);
  const scope = result?.scope ?? null;
  const currentRevision = Math.max(Number(labSessionRevision ?? 0), Number(snap?.session_revision ?? 0));
  const scopeKey = `${viewportScopeKey(scope, currentRevision)}|${jobId ?? ""}|${result?.steps ?? 0}|${result?.nodes?.length ?? 0}|${result?.config?.width ?? ""}|${result?.config?.length_penalty ?? ""}`;
  const sel = useViewportSelection({ scopeKey, items: nodeItems });
  const primaryNode = useMemo(() => {
    if (!result || !sel.primaryId) return null;
    return (result.nodes || []).find((n: AnyObj) => String(n.id) === sel.primaryId) ?? null;
  }, [result, sel.primaryId]);

  const restoreSelected = useCallback(async () => {
    if (!base || !jobId || !primaryNode || !primaryNode.pruned || busy || steppingHeld) return;
    if (result?.staging) {
      setError("Cannot restore while a depth is staged; finish or commit the staged depth first.");
      return;
    }
    const b = base;
    const nodeId = String(primaryNode.id);
    const seq = ++seqRef.current;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const res = await searchApi.restore({ ...b, job_id: jobId, node_id: nodeId, command_id: newCmd("srch-restore") });
      if (!adoptResponse(res, b, seq)) return;
      setNotice(`Restored pruned node ${nodeId}${res.command?.replayed ? " (replayed, no double restore)" : ""} to the committed frontier with its isolated cache/logits replayed deterministically; its next step reproduces the original sibling expansion.`);
    } catch (e: any) {
      if (seq !== seqRef.current || isAbort(e)) return;
      setError(searchErrText(e));
    } finally {
      if (seq === seqRef.current) setBusy(false);
    }
  }, [base, jobId, primaryNode, busy, steppingHeld, result?.staging, adoptResponse]);

  const forkSelected = useCallback(async () => {
    if (!base || !jobId || !primaryNode || primaryNode.pruned || !primaryNode.retained || busy || steppingHeld) return;
    const b = base;
    const nodeId = String(primaryNode.id);
    const seq = ++seqRef.current;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const res: AnyObj = await searchApi.fork({ ...b, job_id: jobId, node_id: nodeId, command_id: newCmd("srch-fork") });
      if (seq !== seqRef.current) return;
      if (res.ok === false) {
        setError(searchErrText({ data: res }));
        return;
      }
      const adopted = await adoptControlFromSearchFork(res);
      if (!adopted) {
        setError("Fork response did not contain a valid live control snapshot.");
        return;
      }
      setNotice(`Forked node ${nodeId} into live Debug (control ${res.control_id}) with isolated cache and RNG; continuing in Debug.`);
      setTab("debug");
    } catch (e: any) {
      if (seq !== seqRef.current || isAbort(e)) return;
      setError(searchErrText(e));
    } finally {
      if (seq === seqRef.current) setBusy(false);
    }
  }, [base, jobId, primaryNode, busy, steppingHeld, setTab]);

  const liveJob = job?.job || {};
  const running = busy || stepBusyStatus(jobStatus);
  const jobActive = jobStatus === "active" || jobStatus === "running";
  const staging = result?.staging ?? null;
  const stagedActive = !!staging;
  const phaseNow = String(result?.phase ?? "idle");
  const nextPhase = result?.next_phase ? String(result.next_phase) : null;
  const canStep = !!jobId && !!result && !result.complete && !!nextPhase && jobActive && pausedReady && !steppingHeld && !busy;
  const canPhase = canStep;

  if (!snap || !cap || ownershipLost || noRunToRead(debug)) {
    return (
      <section className="card srch-workbench" data-testid="search-workbench">
        <div className="srch-head">
          <h3>Branch generation & search tree</h3>
          <div className="row"><Pill tone="ghost">isolated · stepped · Python math</Pill></div>
        </div>
        <NeedsPausedRun id="search"><p className="faint small">
          Search branches run isolated forward passes on the current context with per-node KV caches and cloned RNG state; the live paused context, cache,
          sampler RNG, weights and cursor are never mutated, and results are bound to this control revision/cursor plus session/model revision.
        </p></NeedsPausedRun>
      </section>
    );
  }

  const config = result?.config || {};
  const totals = result?.pruning_totals || { beam_width: 0, finished_rank: 0, node_budget: 0, width_reconfigured: 0, total: 0 };
  const finalRows: AnyObj[] = Array.isArray(result?.final) ? result!.final : [];
  const stepHistory: AnyObj[] = Array.isArray(result?.step_history) ? result!.step_history : [];
  const assumptions: string[] = Array.isArray(result?.assumptions) ? result!.assumptions : [];
  const labels: AnyObj = result?.labels || {};
  const boundOk = !!result && result.binding?.revision === snap.revision && String(result.binding?.cursor) === String(snap.cursor) && Number(result.binding?.session_revision ?? snap.session_revision) === Number(snap.session_revision ?? result.binding?.session_revision);

  const legend = (
    <div className="vp-legend srch-legend">
      <span><span className="swatch" style={{ background: "#059669" }} /> root prompt</span>
      <span><span className="swatch" style={{ background: "#0e7490" }} /> active frontier (box)</span>
      <span><span className="swatch" style={{ background: "#7c3aed" }} /> stopped / frozen (cone)</span>
      <span><span className="swatch" style={{ background: "#94a3b8" }} /> pruned (small octahedron)</span>
      <span><span className="swatch" style={{ background: "#f07a1a" }} /> selected</span>
      <span>x = depth · y = sibling lane · z = length-normalized score</span>
    </div>
  );
  const overlayHint = result ? (
    <div className="srch-overlay-hint" data-testid="search-overlay-hint">
      {String(result.mode)} · step {result.steps}/{config.max_new_tokens ?? "?"} · nodes {result.node_count}/{result.budget?.max_nodes ?? "?"} · active {result.active_count} · frozen {result.stopped_count} · pruned decisions {totals.total ?? 0} · rev {result.binding?.revision ?? "—"}
    </div>
  ) : null;
  const derivedLabels = result ? [
    String(labels.layout || "3D coordinates are derived structural layout only: x = depth, y = sibling lane, z = length-normalized score."),
    String(labels.derived || "Rankings, pruning decisions, pruning totals, prefix IDs, shared-prefix flags and 3D layout are derived in Python from authoritative model scores."),
    String(labels.sampled || "Sampled branch tokens use cloned isolated RNG state in Python; the live session RNG is never consumed."),
  ] : [];

  return (
    <section className="card srch-workbench" data-testid="search-workbench" data-search-mode={mode} data-result-mode={result?.mode ?? ""} data-job-status={jobStatus}>
      <div className="srch-head">
        <div>
          <h3>Branch generation & 3D search tree</h3>
          <div className="faint small">
            Compare greedy, beam and independent sampled continuations under the current paused prompt; step expansion, ranking, pruning and commit;
            select nodes in the 3D tree or equivalent ranked table; fork any retained node into live Debug with isolated cache and RNG.
          </div>
        </div>
        <div className="row srch-head-actions">
          <button type="button" className="btn sm" onClick={() => void refreshStatus({ manual: true, reason: "Search refresh control status" })} data-testid="search-refresh-status">Refresh control status</button>
          <Pill tone={snap.state === "paused" || snap.state === "ready" ? "ok" : "warn"}>{snap.state}</Pill>
          <Pill tone="accent">model math in Python</Pill>
        </div>
      </div>

      <div className="row srch-banner">
        <Pill tone="accent" testId="search-binding-pill">bound · control rev {snap.revision} · cursor {String(snap.cursor).slice(0, 22)}</Pill>
        <Pill>session rev {snap.session_revision ?? "—"} · model v{result?.binding?.model_version ?? (snap as any).model_version ?? "—"}</Pill>
        <Pill tone="ghost">isolated caches / cloned RNG · live session untouched</Pill>
        {jobId && <Pill tone={jobStatus === "completed" ? "ok" : jobStatus === "failed" ? "danger" : "accent"} testId="search-job-status">search {jobStatus}</Pill>}
        {steppingHeld && <Pill tone="warn">held while control steps/runs</Pill>}
      </div>

      {viewNotice(notice)}
      {error && (
        <div className="dbg-alert dbg-alert-error" role="alert" data-testid="search-error">
          <strong>Branch search request</strong><span>{error}</span>
        </div>
      )}
      {steppingHeld && (
        <div className="dbg-alert dbg-alert-warn" role="status" data-testid="search-held">
          <strong>Control is {snap.state}</strong>
          <span>Search requests are held until the control settles at a paused boundary; no request runs ahead while paused.</span>
        </div>
      )}
      {stagedActive && (
        <div className="dbg-alert dbg-alert-warn" role="status" data-testid="search-staged-notice">
          <strong>Staged depth {String(staging.step)} paused at phase {String(staging.phase)} · next {String(staging.next_phase ?? "commit")}</strong>
          <span>
            Committed tree, frontier, steps and pruning totals are unchanged until commit. Configuration and restore are locked while staged;
            fork always uses committed retained nodes only (staged candidates are not forkable until committed). Advance one phase at a time or finish the depth.
          </span>
        </div>
      )}

      <div className="srch-controls">
        <div className="srch-group">
          <span className="srch-group-title">1 · Algorithm, prompt & sampling</span>
          <div className="row srch-inline">
            <label className="small">mode{" "}
              <select className="input srch-select" value={mode} onChange={(e) => setMode(e.target.value as SearchMode)} data-testid="search-mode" aria-label="Search mode">
                <option value="greedy">greedy · width 1</option>
                <option value="beam">beam · ranked width</option>
                <option value="sample">sample · independent branches</option>
              </select>
            </label>
            <label className="small">width{" "}
              <input className="input srch-input srch-input-sm" type="number" min={1} max={64} value={mode === "greedy" ? "1" : widthText} disabled={mode === "greedy"} onChange={(e) => setWidthText(e.target.value)} data-testid="search-width" aria-label="Search width or sampled branch count" />
            </label>
          </div>
          <label className="srch-field small">prompt override (blank = current paused control context)
            <textarea className="input srch-text" rows={2} value={promptOverride} onChange={(e) => setPromptOverride(e.target.value)} placeholder="blank = use paused context tokens" data-testid="search-prompt-override" aria-label="Optional prompt override" />
          </label>
          {mode === "sample" && (
            <div className="row srch-inline">
              <label className="small">temp{" "}
                <input className="input srch-input srch-input-sm" value={samplerTemperature} onChange={(e) => setSamplerTemperature(e.target.value)} placeholder="live" data-testid="search-sampler-temperature" aria-label="Sampler temperature override" />
              </label>
              <label className="small">top-k{" "}
                <input className="input srch-input srch-input-sm" type="number" min={0} value={samplerTopK} onChange={(e) => setSamplerTopK(e.target.value)} placeholder="live" data-testid="search-sampler-top-k" aria-label="Sampler top-k override" />
              </label>
              <label className="small">top-p{" "}
                <input className="input srch-input srch-input-sm" value={samplerTopP} onChange={(e) => setSamplerTopP(e.target.value)} placeholder="live" data-testid="search-sampler-top-p" aria-label="Sampler top-p override" />
              </label>
            </div>
          )}
          <div className="small faint">
            Greedy keeps width 1; beam expands the top width tokens per active parent and prunes to width; sample spawns width independent branches with per-branch seed = base seed + branch index.
          </div>
        </div>

        <div className="srch-group">
          <span className="srch-group-title">2 · Scores, diversity & stop conditions</span>
          <div className="row srch-inline">
            <label className="small">max new tokens{" "}
              <input className="input srch-input srch-input-sm" type="number" min={1} max={32} value={depthText} onChange={(e) => setDepthText(e.target.value)} data-testid="search-max-new-tokens" aria-label="Maximum new tokens" />
            </label>
            <label className="small">length penalty{" "}
              <input className="input srch-input srch-input-sm" type="number" step="0.1" min={-2} max={3} value={alphaText} onChange={(e) => setAlphaText(e.target.value)} data-testid="search-length-penalty" aria-label="Length penalty alpha" />
            </label>
            <label className="small">diversity{" "}
              <input className="input srch-input srch-input-sm" type="number" step="0.1" min={0} max={5} value={diversityText} onChange={(e) => setDiversityText(e.target.value)} data-testid="search-diversity" aria-label="Diversity penalty" />
            </label>
          </div>
          <div className="row srch-inline">
            <label className="small">seed{" "}
              <input className="input srch-input srch-input-sm" type="number" value={seedText} onChange={(e) => setSeedText(e.target.value)} data-testid="search-seed" aria-label="Search base seed" />
            </label>
            <label className="small">max nodes{" "}
              <input className="input srch-input srch-input-sm" type="number" min={8} max={2000} value={maxNodesText} onChange={(e) => setMaxNodesText(e.target.value)} data-testid="search-max-nodes" aria-label="Maximum materialized nodes" />
            </label>
            <label className="check small"><input type="checkbox" checked={stopOnEos} onChange={(e) => setStopOnEos(e.target.checked)} data-testid="search-stop-eos" /> stop on EOS</label>
          </div>
          <label className="srch-field small">stop strings (| separated, max 8)
            <input className="input srch-input" style={{ width: "100%" }} value={stopStringsText} onChange={(e) => setStopStringsText(e.target.value)} placeholder="e.g. Once | END" data-testid="search-stop-strings" aria-label="Search stop strings" />
          </label>
          <div className="small faint">
            normalized score = cumulative logprob / depth<sup>length penalty</sup>. Changing length penalty, width, diversity or stop conditions after start re-ranks/re-freezes existing nodes without re-running model forwards.
          </div>
        </div>

        <div className="srch-group">
          <span className="srch-group-title">3 · Step phases, whole depth or run to end</span>
          <div className="row srch-inline">
            <button type="button" className={`btn${!jobId ? " primary" : ""}`} onClick={() => void startSearch()} disabled={!pausedReady || steppingHeld || busy} data-testid="search-start">
              {busy && !jobId ? "Starting…" : "Start search"}
            </button>
            <button type="button" className={`btn${jobId ? " primary" : ""}`} onClick={() => void advanceSearch("phase")} disabled={!canPhase} data-testid="search-step-phase" title="Advance exactly one phase: expand, rank, prune or commit">
              {busy && jobId ? "Advancing…" : `Step phase: ${nextPhase ? nextPhase : phaseNow === "idle" ? "expand" : phaseNow}`}
            </button>
          </div>
          <div className="row srch-inline">
            <button type="button" className="btn" onClick={() => void advanceSearch("depth")} disabled={!canStep} data-testid="search-step">
              {busy && jobId ? "Stepping…" : stagedActive ? "Finish whole depth" : "Step whole depth (4 phases)"}
            </button>
            <button type="button" className="btn sm" onClick={() => void advanceSearch("all")} disabled={!canStep} data-testid="search-run">Run to end</button>
          </div>
          <div className="row srch-inline">
            <button type="button" className="btn sm" onClick={() => void configureSearch()} disabled={!jobId || busy || steppingHeld || !pausedReady || stagedActive} data-testid="search-configure" title={stagedActive ? "Locked while a depth is staged; finish or commit first" : "Apply settings and re-rank derived scores/stops"}>Apply settings & re-rank</button>
            <button type="button" className="btn sm" onClick={() => void refreshSearch()} disabled={!jobId || busy || steppingHeld} data-testid="search-refresh">Refresh search status</button>
          </div>
          {jobId && (
            <div className="small mono srch-wrap" data-testid="search-progress">
              <div>job <b>{jobId}</b> · status <b>{jobStatus}</b> · phase <b data-testid="search-progress-phase">{phaseNow}{nextPhase ? ` → next ${nextPhase}` : ""}</b> · steps <b>{result?.steps ?? 0}</b>/{config.max_new_tokens ?? "—"} · depth <b>{result?.current_depth ?? 0}</b> · {result?.complete ? `complete (${String(result?.stop_reason || "done")})` : `${result?.active_count ?? 0} active`}</div>
              <div>
                nodes <b data-testid="search-node-count">{result?.node_count ?? 0}</b>/{result?.budget?.max_nodes ?? "—"} · active <b>{result?.active_count ?? 0}</b> · frozen <b>{result?.stopped_count ?? 0}</b> · materialized pruned <b>{result?.pruned_count ?? 0}</b> · forwards <b>{result?.stats?.forwards ?? 0}</b>
              </div>
              <div data-testid="search-pruning-totals">
                pruning decisions: beam_width {totals.beam_width ?? 0} · finished_rank {totals.finished_rank ?? 0} · node_budget {totals.node_budget ?? 0} · width_reconfigured {totals.width_reconfigured ?? 0} · <b>total {totals.total ?? 0}</b>
              </div>
              {liveJob.error && <div className="srch-wrap" style={{ color: "var(--danger, #b91c1c)" }}>{String(liveJob.error.code || "error")}: {String(liveJob.error.message || "")}</div>}
            </div>
          )}
          <div className="small faint">
            <b>Step phase</b> advances exactly one of expand → rank → prune → commit and never runs ahead; intermediate candidates/scores/decisions/pending frontier appear in the staged-depth panel. <b>Step whole depth</b> and <b>Run to end</b> are convenience actions that finish remaining phases to commit. Retries with the same command id replay without double advancing; configuration is frozen during a staged depth.
          </div>
        </div>
      </div>

      {result && (
        <>
          <div className="row srch-banner">
            <Pill tone={boundOk ? "ok" : "danger"} testId="search-result-binding">
              result bound to rev {result.binding?.revision ?? "—"} · cursor {String(result.binding?.cursor ?? "—").slice(0, 22)} · session rev {result.binding?.session_revision ?? "—"} · model v{result.binding?.model_version ?? "—"}
            </Pill>
            <Pill tone={result.complete ? "ok" : stagedActive ? "warn" : "accent"}>{result.complete ? `complete · ${String(result.stop_reason || "done")}` : stagedActive ? `staged depth · phase ${String(staging.phase)}` : "active frontier"}</Pill>
            <Pill tone={stagedActive ? "warn" : "ghost"} testId="search-phase-pill">phase {phaseNow}{nextPhase ? ` · next ${nextPhase}` : ""}{stagedActive ? " · committed tree unchanged" : ""}</Pill>
            <Pill tone="ghost">{String(result.mode)} · width {config.width} · alpha {num(config.length_penalty, 4)} · diversity {num(config.diversity, 4)}</Pill>
            <Pill tone="ghost" title="seed / RNG state digests prove isolated deterministic branch state">
              seed {config.seed} · RNG states isolated
            </Pill>
            {result.pruning_totals?.total > 0 && <Pill tone="warn" testId="search-pruned-pill">{result.pruning_totals.total} pruning decision(s)</Pill>}
          </div>

          <div className="srch-panel" data-testid="search-prompt-panel">
            <div className="srch-panel-title">
              Shared initial prompt <Pill tone="ghost">{String(result.prompt?.source ?? "context")}</Pill>
              <span className="faint small">{result.prompt?.count ?? 0} tokens · shared prefix {String(result.prompt?.prefix_id ?? "—")}</span>
            </div>
            <div className="small srch-wrap mono">
              {(result.prompt?.tokens || []).slice(0, 48).map((t: AnyObj) => (
                <span key={t.index} className="srch-node-chip" title={`token #${t.id} · uid ${t.uid} · pos ${t.pos}${t.hidden ? " · hidden" : ""}`}>{short(t.text, 12)}</span>
              ))}
              {(result.prompt?.tokens?.length ?? 0) > 48 && <span className="faint"> … {result.prompt.tokens.length - 48} more prompt tokens</span>}
            </div>
            <div className="small faint">
              {String(result.prompt?.text ?? "").length > 0 && <span>decoded prompt: <span className="mono">{short(result.prompt.text, 180)}</span> · </span>}
              all branches start from this exact token sequence; edge logprob is the raw model log-softmax; per-node KV caches and branch RNG states are isolated.
            </div>
          </div>

          {staging && (
            <div className="srch-panel" data-testid="search-staging-panel" data-staging-phase={String(staging.phase)}>
              <div className="srch-panel-title">
                Staged depth {String(staging.step)} · intermediate candidates, scores & decisions
                <Pill tone="warn" testId="search-staging-phase">{String(staging.phase)} → next {String(staging.next_phase ?? "commit")}</Pill>
                <Pill tone="ghost">committed tree/frontier unchanged</Pill>
                <Pill tone="ghost">phases done: {(staging.phases_done || []).join(" → ") || "—"}</Pill>
              </div>
              <div className="small srch-wrap">
                <b>Pending frontier (will become active only at commit):</b>{" "}
                <span data-testid="search-pending-frontier">
                  {Array.isArray(staging.pending_frontier) && staging.pending_frontier.length > 0
                    ? staging.pending_frontier.map((cid: string) => {
                        const c = (staging.candidates || []).find((x: AnyObj) => String(x.candidate_id) === cid);
                        return <span key={cid} className="srch-node-chip" title={`parent ${c?.parent_id} · token ${c?.token_text} · norm ${num(c?.normalized_score, 4)}`}>{cid}:{short(c?.token_text ?? "?", 10)} (p{c?.parent_id ?? "?"} d{c?.depth ?? "?"})</span>;
                      })
                    : phaseNow === "pruned" ? "none" : `pending — advance to prune (next: ${String(staging.next_phase ?? "commit")})`}
                </span>
              </div>
              <div className="row srch-inline small">
                <Pill tone="ghost">staged candidates {String(staging.candidate_count ?? 0)}</Pill>
                <Pill tone="ghost">pending stopped {Array.isArray(staging.pending_stopped) ? staging.pending_stopped.length : 0}</Pill>
                <Pill tone="ghost">pending materialized pruned {Array.isArray(staging.pending_materialized_pruned) ? staging.pending_materialized_pruned.length : 0}</Pill>
                <Pill tone="ghost">pending omitted {String(staging.pending_omitted ?? 0)}</Pill>
                <Pill tone="ghost">expanded parents [{Array.isArray(staging.expanded_parent_ids) ? staging.expanded_parent_ids.join(", ") : "—"}]</Pill>
                <Pill tone="ghost">frozen config width {staging.config?.width} · alpha {num(staging.config?.length_penalty, 4)} · diversity {num(staging.config?.diversity, 4)} · max new {staging.config?.max_new_tokens} · seed {staging.config?.seed}</Pill>
                <Pill tone="warn">configure/restore locked · fork uses committed nodes only</Pill>
              </div>
              <div className="small srch-wrap faint" data-testid="search-staging-pruning">
                pruning counts preview: beam_width {staging.pruning_counts?.beam_width ?? 0} · finished_rank {staging.pruning_counts?.finished_rank ?? 0} · node_budget {staging.pruning_counts?.node_budget ?? 0} · width_reconfigured {staging.pruning_counts?.width_reconfigured ?? 0} · totals preview total {staging.pruning_totals_preview?.total ?? 0} · expanded parent ids baked at expand; committed tree, frontier, steps and pruning totals stay untouched until the commit phase.
              </div>
              <div className="scroll-x">
                <table className="t srch-staging-table" data-testid="search-staged-candidates">
                  <thead>
                    <tr>
                      <th>cand</th><th>parent</th><th>token</th><th style={{ textAlign: "right" }}>depth</th>
                      <th style={{ textAlign: "right" }}>logprob</th><th style={{ textAlign: "right" }}>cumulative</th>
                      <th style={{ textAlign: "right" }}>normalized</th><th style={{ textAlign: "right" }}>rank / score</th>
                      <th>stopped</th><th style={{ textAlign: "right" }}>seed</th><th>decision / pruning</th><th>materialized / pending</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(staging.candidates || []).map((c: AnyObj) => (
                      <tr key={String(c.candidate_id)} data-testid={`search-staged-candidate-${c.candidate_id}`} data-decision={String(c.decision ?? "")}>
                        <td className="mono">{String(c.candidate_id)}</td>
                        <td className="mono">{String(c.parent_id)}</td>
                        <td><span className="chip-tok">{short(c.token_text ?? c.text ?? "—", 14)}</span><span className="faint mono"> id {String(c.token_id)}</span></td>
                        <td className="num" style={{ textAlign: "right" }}>{String(c.depth)}</td>
                        <td className="num" style={{ textAlign: "right" }}>{num(c.logprob, 5)}</td>
                        <td className="num" style={{ textAlign: "right" }}>{num(c.cumulative_score, 5)}</td>
                        <td className="num" style={{ textAlign: "right" }}>{num(c.normalized_score, 5)}</td>
                        <td className="num" style={{ textAlign: "right" }}>{c.candidate_rank != null ? `#${c.candidate_rank}` : "—"} · {num(c.rank_score, 5)}{c.diversity_penalty ? ` (div −${num(c.diversity_penalty, 3)})` : ""}</td>
                        <td>{c.stopped ? `yes · ${String(c.stop_reason ?? "frozen")}` : "no"}</td>
                        <td className="num" style={{ textAlign: "right" }}>{String(c.seed)}{c.branch_index != null ? ` · b${c.branch_index}` : ""}</td>
                        <td className="mono">{String(c.decision ?? "—")}{c.pruning_reason ? ` · ${String(c.pruning_reason)}` : ""}</td>
                        <td className="mono">{c.materialized === true ? "materialize at commit" : c.materialized === false ? (c.omitted ? "omitted at commit" : "not materialized") : "pending prune"}{c.in_pending_frontier ? " · pending frontier" : c.in_pending_stopped ? " · pending frozen" : c.in_pending_materialized_pruned ? " · pending pruned node" : ""}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="small faint">
                Expand phase: authoritative candidate token logprobs/scores from committed frontier logits (sample mode draws cloned isolated branch RNG). Rank phase: candidate ranks / diversity-adjusted rank scores. Prune phase: retained/pruned decisions, reasons and pending frontier. Commit phase: materializes committed nodes/edges, updates committed frontier/steps/pruning totals only then.
              </div>
            </div>
          )}

          <div className="srch-view-wrap">
            <Search3D
              nodes={Array.isArray(result.nodes) ? result.nodes : []}
              edges={Array.isArray(result.edges) ? result.edges : []}
              scope={scope}
              currentRevision={currentRevision}
              theme={theme === "dark" ? "dark" : "light"}
              selectedIds={sel.selectedIds}
              primaryId={sel.primaryId}
              onSelect={(id, additive) => sel.select(id, additive, "scene")}
              onClearSelection={() => sel.clear("clear")}
              height={height}
              axisLabels={["depth", "sibling lane", "length-normalized score"]}
              legend={legend}
              hud={<div className="srch-hud"><Pill tone="accent">{String(result.mode)}</Pill><Pill>{result.node_count ?? 0} nodes</Pill><Pill tone="ghost">linked tree ↔ ranked table ↔ details</Pill></div>}
              derivedLabels={derivedLabels}
              overlay={overlayHint}
            />
          </div>
          {sel.scopeNotice && <div className="small srch-notice" data-testid="search-selection-notice">{sel.scopeNotice}</div>}

          <div className="srch-lower-grid">
            <div className="srch-panel" data-testid="search-selected-node">
              <div className="srch-panel-title">
                Selected node / edge
                {primaryNode && <Pill tone={primaryNode.pruned ? "warn" : primaryNode.stopped ? "ghost" : "ok"}>{primaryNode.pruned ? "pruned" : primaryNode.stopped ? "frozen" : String(primaryNode.status)}</Pill>}
              </div>
              {!primaryNode ? (
                <div className="faint small">
                  Click a node in the 3D tree or a row in the ranked table to inspect its exact per-edge ID, log probability, cumulative and length-normalized score,
                  stopped state, seed/RNG state, pruning reason and shared-prefix identity. Retained nodes can be forked into live Debug; pruned nodes can be restored.
                </div>
              ) : (
                <>
                  <dl className="srch-kv">
                    <dt>node / edge</dt><dd data-testid="search-node-id">{String(primaryNode.id)} / {String(primaryNode.edge_id)} · parent {String(primaryNode.parent_id ?? "—")}</dd>
                    <dt>token</dt><dd>{primaryNode.depth === 0 ? "root (prompt)" : `${short(primaryNode.token_text ?? "", 20)} · id ${primaryNode.token_id}`}</dd>
                    <dt>continuation</dt><dd>{primaryNode.depth === 0 ? "(shared prompt)" : `${short(primaryNode.text ?? "", 60)} · ids [${(primaryNode.token_ids || []).join(", ")}]`}</dd>
                    <dt>status</dt><dd>{String(primaryNode.status)} · retained {String(primaryNode.retained)} · pruned {String(primaryNode.pruned)} · expanded {String(primaryNode.expanded)}</dd>
                    <dt>stopped / frozen</dt><dd data-testid="search-node-stopped">{String(primaryNode.stopped)} · reason {String(primaryNode.stop_reason ?? "—")}</dd>
                    <dt>log probability</dt><dd data-testid="search-node-logprob">{num(primaryNode.logprob, 8)} ({String(primaryNode.logprob_source ?? "model_raw_log_softmax")})</dd>
                    <dt>cumulative score</dt><dd data-testid="search-node-cumulative">{num(primaryNode.cumulative_score, 8)}</dd>
                    <dt>length norm</dt><dd data-testid="search-node-normalized">{num(primaryNode.normalized_score, 8)} · {String(primaryNode.length_normalization?.method ?? "cumulative_logprob / depth ** length_penalty")} · α {num(primaryNode.length_normalization?.alpha, 4)} · length {String(primaryNode.length_normalization?.length ?? primaryNode.depth)}</dd>
                    <dt>rank score</dt><dd>{num(primaryNode.rank_score, 8)} · diversity penalty {num(primaryNode.diversity_penalty, 6)}</dd>
                    <dt>seed / RNG</dt><dd data-testid="search-node-seed">seed {String(primaryNode.seed)} · branch {String(primaryNode.branch_index ?? "—")} · rng digest {String(primaryNode.rng_digest ?? "—")}</dd>
                    <dt>pruning reason</dt><dd data-testid="search-node-pruning">{String(primaryNode.pruning_reason ?? "—")} · candidate rank {String(primaryNode.candidate_rank ?? "—")} · final rank {String(primaryNode.final_rank ?? "—")} · table #{String(primaryNode.table_rank ?? "—")}</dd>
                    <dt>shared prefix</dt><dd data-testid="search-node-prefix">{String(primaryNode.prefix_id)} · parent prefix {String(primaryNode.parent_prefix_id ?? "—")} · shared {String(primaryNode.shared_prefix)}{primaryNode.shared_prefix_with?.length ? ` with [${primaryNode.shared_prefix_with.join(", ")}]` : ""} · prefix length {String(primaryNode.prefix_length)}</dd>
                    <dt>isolated cache</dt><dd data-testid="search-node-cache">{String(primaryNode.cache_digest ?? "—")} · {String(primaryNode.cache_bytes ?? "—")} bytes · {String(primaryNode.cache_slots ?? "—")} slots · next logits {String(primaryNode.next_logits_digest ?? "—")}</dd>
                    <dt>coord</dt><dd>[{Array.isArray(primaryNode.coord) ? primaryNode.coord.map((x: any) => num(x, 5)).join(", ") : "—"}] (derived layout)</dd>
                  </dl>
                  {primaryNode.sampler && (
                    <div className="small" data-testid="search-node-sampler">
                      <b>Sampled edge draw:</b> mode {String(primaryNode.sampler.mode ?? "—")} · chosen final p {num(primaryNode.sampler.chosen_final_p, 6)} · u {num(primaryNode.sampler.draw?.u, 6)} · rank {String(primaryNode.sampler.draw?.rank_one_based ?? "—")} · state {String(primaryNode.sampler.state_digest_before ?? "—")} → {String(primaryNode.sampler.state_digest_after ?? "—")} · stages {String(primaryNode.sampler.stages ?? "—")}
                    </div>
                  )}
                  <div className="row srch-inline">
                    <button type="button" className="btn primary sm" onClick={() => void forkSelected()} disabled={!primaryNode.retained || primaryNode.pruned || !pausedReady || steppingHeld || busy} data-testid="search-fork-node" title="Fork this retained node into a new paused live Debug control with isolated KV cache and RNG state">
                      Fork node {String(primaryNode.id)} into live Debug (isolated cache & RNG)
                    </button>
                    <button type="button" className="btn sm" onClick={() => void restoreSelected()} disabled={!primaryNode.pruned || steppingHeld || busy || stagedActive} data-testid="search-restore-node" title={stagedActive ? "Locked while a depth is staged; finish or commit first" : "Restore this pruned sibling to the committed frontier and replay its isolated cache/logits deterministically"}>
                      Restore pruned sibling
                    </button>
                  </div>
                  <div className="small faint">
                    Forking closes this paused search control and opens a new paused Debug control at the node's exact prompt+branch tokens, isolated KV cache and sampler RNG.
                    In sample mode the branch RNG state reproduces the same next sample; in greedy/beam mode the forked sampler is greedy top-1 to match the next search step. Old control {String(snap.control_id).slice(0, 18)}… will be closed.
                  </div>
                </>
              )}
            </div>

            <div className="srch-panel" data-testid="search-final-panel">
              <div className="srch-panel-title">
                Final ranking <Pill tone="ghost">same exact scores as tree/table</Pill>
                {result.best_node_id && <Pill tone="ok" testId="search-best-node">best {String(result.best_node_id)}</Pill>}
              </div>
              {finalRows.length === 0 ? (
                <div className="faint small">No final candidates yet; Step expands, ranks, prunes and commits from the root.</div>
              ) : (
                <div className="col" style={{ gap: 3 }} data-testid="search-final-list">
                  {finalRows.slice(0, 10).map((f: AnyObj) => (
                    <button key={String(f.node_id)} type="button" className={`btn ghost sm srch-final-row${sel.primaryId === String(f.node_id) ? " primary" : ""}`} style={{ justifyContent: "flex-start", textAlign: "left" }} onClick={() => sel.select(String(f.node_id), false, "external")} data-testid={`search-final-${f.node_id}`}>
                      <span className="num faint" style={{ minWidth: 24 }}>#{f.rank}</span>
                      <span className="mono">{String(f.node_id)}</span>
                      <span className="mono" style={{ whiteSpace: "pre-wrap" }}>{short(f.text || "(empty)", 38)}</span>
                      <span className="faint">cum {num(f.cumulative_score, 4)} · norm {num(f.normalized_score, 4)}</span>
                      {f.stopped && <Pill tone="ghost">{String(f.stop_reason || "frozen")}</Pill>}
                      <span className="faint">seed {f.seed}</span>
                    </button>
                  ))}
                </div>
              )}
              <div className="srch-totals" data-testid="search-totals-panel">
                <Pill tone="ghost">beam_width {totals.beam_width ?? 0}</Pill>
                <Pill tone="ghost">finished_rank {totals.finished_rank ?? 0}</Pill>
                <Pill tone="ghost">node_budget {totals.node_budget ?? 0}</Pill>
                <Pill tone="ghost">width_reconfigured {totals.width_reconfigured ?? 0}</Pill>
                <Pill tone="accent">pruning total {totals.total ?? 0}</Pill>
                <Pill tone="ghost">restored siblings {result.stats?.restored ?? 0}</Pill>
              </div>
              <div className="small faint">
                Nodes bounded at {result.budget?.max_nodes ?? "—"} (used {result.budget?.nodes_used ?? "—"}, remaining {result.budget?.nodes_remaining ?? "—"}); pruned decisions beyond the node budget stay counted in totals.
              </div>
            </div>
          </div>

          <div className="srch-lower-grid">
            <div className="srch-panel" data-testid="search-history-panel">
              <div className="srch-panel-title">Step expansion, ranking, pruning & commit history</div>
              {stepHistory.length === 0 ? (
                <div className="faint small">No expansions committed yet. Step performs: expand active frontier → rank candidates → prune to width/budget → freeze stopped nodes → commit.</div>
              ) : (
                <div className="srch-history srch-mono">
                  {stepHistory.slice(-8).reverse().map((h: AnyObj) => (
                    <div key={`${h.step}-${h.action}`} className="srch-wrap">
                      <b>step {h.step}</b> · {String(h.action)} · expanded [{Array.isArray(h.expanded_parent_ids) ? h.expanded_parent_ids.join(", ") : "—"}] · candidates {h.candidates ?? 0} · retained active {h.retained_active ?? 0} / stopped {h.retained_stopped ?? 0} · pruned {JSON.stringify(h.pruned || {})} · frontier [{Array.isArray(h.frontier_after) ? h.frontier_after.join(", ") : "—"}] · {h.complete ? `complete(${h.stop_reason})` : "active"}
                    </div>
                  ))}
                </div>
              )}
              {Array.isArray(result.events) && result.events.length > 0 && (
                <details className="ckt-details">
                  <summary>Configuration / restore events ({result.events.length})</summary>
                  <div className="srch-history srch-mono">
                    {result.events.slice(-12).map((ev: AnyObj, i: number) => (
                      <div key={i}>{String(ev.action)} @ step {ev.steps}: {ev.node_id ? `node ${ev.node_id}` : JSON.stringify(ev.changed || {})}</div>
                    ))}
                  </div>
                </details>
              )}
            </div>

            <div className="srch-panel" data-testid="search-labels-panel">
              <div className="srch-panel-title">Authoritative vs derived vs sampled · tie-break & isolation</div>
              <dl className="srch-kv">
                {Object.entries(labels).map(([k, v]: any) => (
                  <React.Fragment key={k}><dt>{k}</dt><dd>{String(v)}</dd></React.Fragment>
                ))}
                <dt>isolation</dt><dd>{JSON.stringify(result.isolation || {})}</dd>
              </dl>
              <details className="ckt-details" open>
                <summary>Assumptions & algorithm details ({assumptions.length})</summary>
                <ul className="srch-list small">
                  {assumptions.map((a, i) => <li key={i}>{a}</li>)}
                </ul>
              </details>
              <details className="ckt-details">
                <summary>Config & step stats</summary>
                <div className="small mono srch-wrap">
                  <div>config: {JSON.stringify(config)}</div>
                  <div>stop: eos_ids [{Array.isArray(config.eos_ids) ? config.eos_ids.join(", ") : ""}] · stop_strings {JSON.stringify(config.stop_strings || [])} · stop_on_eos {String(config.stop_on_eos)}</div>
                  <div>stats: {JSON.stringify(result.stats || {})}</div>
                  <div>budget: {JSON.stringify(result.budget || {})}</div>
                </div>
              </details>
            </div>
          </div>
        </>
      )}

      <div className="small faint srch-explain">
        <b>Isolated stepped branch search:</b> every model logprob, cumulative score, length-normalized score, sampled draw and RNG digest is computed in Python on a captured model snapshot.
        Each frontier node has its own isolated KV cache and (for sampled branches) cloned sampler RNG state; live paused control context, KV cache, sampler, RNG, weights and cursor are untouched.
        Step phase advances one phase at a time (expand → rank → prune → commit) exposing intermediate candidates, decisions and pending frontier while committed nodes/edges/final/pruning totals stay unchanged until commit; Step whole depth is a convenience that runs remaining phases to commit.
        Configuration/restore are locked during a staged depth (no config drift), retries with the same command id replay without double advancing, and fork/restore use committed retained state only.
        Results are cleared when the paused-control revision/cursor changes; forking any retained committed node replaces the paused control with a new live Debug control at that node's exact tokens, cache and RNG so continuing reproduces its next step.
      </div>
    </section>
  );
}

function stepBusyStatus(status: string): boolean {
  return status === "queued" || status === "running" || status === "cancelling";
}

export default SearchWorkbench;
