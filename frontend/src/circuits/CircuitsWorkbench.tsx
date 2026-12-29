import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Card } from "../components/ui";
import { Heatmap } from "../components/Heatmap";
import { useLab, viewportScopeKey } from "../store";
import { layerPrefix, modelShape } from "../model/shape";
import { refreshStatus, debugWorkspaceMounted } from "../debug/controller";
import { Circuits3D } from "../three/Circuits3D";
import { useViewportSelection } from "../three/viewport/selection";
import { circuitsApi, circuitsErrText, isAbort, isTransientRace, type CircuitsAccess } from "./api";
import "./circuits.css";

type AnyObj = Record<string, any>;
type Kind = "patch_grid" | "ablation" | "patch_path" | "gradient_x_input" | "integrated_gradients" | "direct_attribution";
type GridAxis = "slot_position" | "slot_head" | "slot_channel";
type DirectAxis = "components" | "head" | "channel";

let cktCmdSeq = 0;
function newCmd(prefix: string): string {
  cktCmdSeq += 1;
  let rand = "";
  try {
    if (typeof crypto !== "undefined" && crypto.randomUUID) rand = crypto.randomUUID().replace(/-/g, "").slice(0, 10);
  } catch {}
  if (!rand) rand = Math.random().toString(36).slice(2, 10);
  return `${prefix}-${rand}-${cktCmdSeq.toString(36)}`.slice(0, 100);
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

function short(t: any, n = 26): string {
  const s = String(t ?? "").replace(/\n/g, "\\n").replace(/\t/g, "\\t");
  return s.length > n ? `${s.slice(0, n)}…` : s;
}

function parseListText(raw: string): number[] | undefined {
  const s = raw.trim();
  if (!s || s.toLowerCase() === "all") return undefined;
  const parts = s.replace(/;/g, ",").split(/[,\s]+/).map((x) => x.trim()).filter(Boolean);
  const nums: number[] = [];
  for (const p of parts) {
    const n = Number(p);
    if (!Number.isFinite(n) || !Number.isInteger(n)) continue;
    nums.push(Math.trunc(n));
  }
  return nums.length ? Array.from(new Set(nums)).sort((a, b) => a - b) : undefined;
}

function parseExtraExamples(raw: string): { clean: string; corrupt: string }[] {
  const out: { clean: string; corrupt: string }[] = [];
  for (const line of raw.split(/\r?\n/)) {
    if (!line.trim()) continue;
    const idx = line.indexOf("||");
    if (idx < 0) continue;
    const clean = line.slice(0, idx).trim();
    const corrupt = line.slice(idx + 2).trim();
    if (clean && corrupt) out.push({ clean, corrupt });
  }
  return out.slice(0, 3);
}

function sameBinding(res: any, base: CircuitsAccess): boolean {
  if (!res) return false;
  if (res.control_id && res.control_id !== base.control_id) return false;
  if (res.revision != null && Number(res.revision) !== Number(base.expected_revision)) return false;
  if (res.cursor != null && String(res.cursor) !== String(base.cursor)) return false;
  return true;
}

function Pill({ tone, children, testId, title }: { tone?: "ok" | "warn" | "ghost" | "accent" | "danger"; children: React.ReactNode; testId?: string; title?: string }) {
  return <span className={`pill${tone ? ` ${tone}` : ""}`} data-testid={testId} title={title}>{children}</span>;
}

const PRESETS = [
  { name: "Capital · France/Germany", clean: "The capital of France is", corrupt: "The capital of Germany is", target: "Paris", alt: "Berlin" },
  { name: "Eiffel → Paris", clean: "The Eiffel Tower is located in the city of", corrupt: "The Colosseum is located in the city of", target: "Paris", alt: "Rome" },
  { name: "Plural agreement", clean: "The keys to the cabinet", corrupt: "The key to the cabinet", target: "are", alt: "is" },
];

const MODES: { v: Kind; l: string }[] = [
  { v: "patch_grid", l: "Patch grid · measured intervention" },
  { v: "ablation", l: "Ablation grid · measured intervention" },
  { v: "patch_path", l: "Path-restricted patch · measured intervention" },
  { v: "gradient_x_input", l: "Gradient × input · local gradient" },
  { v: "integrated_gradients", l: "Integrated gradients · local gradient" },
  { v: "direct_attribution", l: "Direct attribution · additive decomposition" },
];

const COMPONENTS = ["resid_pre", "resid_post", "attn_out", "mlp_out", "resid_mid", "z", "act", "embed"];

function EvidenceCard({ title, view, kindLabel }: { title: string; view: AnyObj | null | undefined; kindLabel: string }) {
  if (!view) return null;
  const used = !!view.used_by_result;
  return (
    <div className={`ckt-evidence-card${used ? " used" : ""}`} data-testid={`circuits-evidence-${kindLabel}`}>
      <div className="ckt-evidence-head">
        <b>{title}</b>
        <Pill tone={used ? "ok" : "ghost"}>{used ? "primary evidence" : "reference only"}</Pill>
      </div>
      <div className="small">{view.definition}</div>
      <div className="faint small mono">
        {used ? JSON.stringify(view.summary ?? {}, null, 0).slice(0, 230) : (view.summary?.reason ?? "not used by this result")}
      </div>
    </div>
  );
}

export function CircuitsWorkbench({ height = 380 }: { height?: number }) {
  const debug = useLab((s) => s.debug);
  const theme = useLab((s) => s.theme);
  const setTab = useLab((s) => s.setTab);
  const requestEditorFocus = useLab((s) => s.requestEditorFocus);
  const labSessionRevision = useLab((s) => s.state?.revision);
  const snap = debug.snapshot;
  const cap = debug.capability;
  const ownershipLost = debug.ownershipLost;
  const pendingMap = debug.pending;
  const pendingBusy = useMemo(() => Object.values(pendingMap || {}).some((p: any) => p && p.status === "inflight"), [pendingMap]);
  const ready = !!snap && !!cap && !ownershipLost && !snap.closed;
  const steppingHeld = !!snap && (pendingBusy || snap.state === "running" || snap.state === "pause_requested");
  const pausedReady = ready && !!snap && (snap.state === "ready" || snap.state === "paused" || snap.state === "complete");
  const base = useMemo<CircuitsAccess | null>(() => (snap && cap ? {
    control_id: snap.control_id,
    owner_capability: cap,
    expected_revision: snap.revision,
    cursor: snap.cursor,
  } : null), [snap?.control_id, snap?.revision, snap?.cursor, cap]);

  // keep the paused-control lease alive while this view is open (same pattern as storage/geometry views)
  useEffect(() => {
    if (!pausedReady || debugWorkspaceMounted()) return;
    const t = window.setInterval(() => {
      const d = useLab.getState().debug;
      if (d.snapshot && d.capability && !d.ownershipLost && Object.keys(d.pending || {}).length === 0) {
        void refreshStatus({ quiet: true, reason: "Circuits view open" });
      }
    }, 4500);
    return () => window.clearInterval(t);
  }, [pausedReady]);

  // ---- experiment form state
  const [mode, setMode] = useState<Kind>("patch_grid");
  const [clean, setClean] = useState(PRESETS[0].clean);
  const [corrupt, setCorrupt] = useState(PRESETS[0].corrupt);
  const [target, setTarget] = useState(PRESETS[0].target);
  const [alt, setAlt] = useState(PRESETS[0].alt);
  const [component, setComponent] = useState("resid_pre");
  const [axis, setAxis] = useState<GridAxis>("slot_position");
  const [directAxis, setDirectAxis] = useState<DirectAxis>("components");
  const [slotsText, setSlotsText] = useState("0");
  const [positionsText, setPositionsText] = useState("");
  const [headsText, setHeadsText] = useState("");
  const [channelsText, setChannelsText] = useState("");
  const [ablMode, setAblMode] = useState<"zero" | "mean" | "scale">("zero");
  const [ablFactor, setAblFactor] = useState("0");
  const [baseline, setBaseline] = useState("zero_embedding");
  const [igSteps, setIgSteps] = useState("8");
  const [checkGradient, setCheckGradient] = useState(false);
  const [checkDims, setCheckDims] = useState("2");
  const [extraExamples, setExtraExamples] = useState("");
  const [maxRunsText, setMaxRunsText] = useState("");

  // ---- job / result state
  const [jobId, setJobId] = useState<string | null>(null);
  const [jobStatus, setJobStatus] = useState<string>("idle");
  const [job, setJob] = useState<AnyObj | null>(null);
  const [result, setResult] = useState<AnyObj | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [metricChoice, setMetricChoice] = useState<string>("");
  const startSeq = useRef(0);

  const baseKey = base ? `${base.control_id}|${base.expected_revision}|${base.cursor}` : "";
  const lastBaseKey = useRef(baseKey);
  useEffect(() => {
    if (lastBaseKey.current !== baseKey) {
      if (lastBaseKey.current !== "") {
        setJobId(null);
        setJob(null);
        setJobStatus("idle");
        setResult(null);
        setMetricChoice("");
        setError(null);
        setNotice("Control revision/cursor changed; cleared experiment results that were bound to the previous state. Nothing stale is displayed.");
      }
      lastBaseKey.current = baseKey;
    }
  }, [baseKey]);

  // ---- job polling bound to the paused control snapshot
  useEffect(() => {
    if (!jobId || !base || steppingHeld) return;
    if (!["queued", "running", "cancelling"].includes(jobStatus)) return;
    let cancelled = false;
    let timer: number | null = null;
    let ctrl: AbortController | null = null;
    const tick = async () => {
      if (cancelled) return;
      ctrl = new AbortController();
      try {
        const res = await circuitsApi.status({ ...base, job_id: jobId }, { signal: ctrl.signal });
        if (cancelled) return;
        const live = useLab.getState().debug.snapshot;
        if (!live || live.control_id !== base.control_id || Number(live.revision) !== Number(base.expected_revision) || String(live.cursor) !== String(base.cursor)) return;
        if (!sameBinding(res, base)) {
          setError("circuits status response is bound to a different control revision/cursor; ignoring stale data.");
          return;
        }
        setJob(res);
        if (res.result) setResult(res.result);
        const st = String(res.status || "");
        setJobStatus(st);
        if (["completed", "cancelled", "failed"].includes(st)) return;
      } catch (e: any) {
        if (cancelled || ctrl?.signal.aborted || isAbort(e)) return;
        if (isTransientRace(e)) {
          try { await refreshStatus({ quiet: true, reason: "circuits poll race" }); } catch {}
        } else {
          setError(circuitsErrText(e));
          return;
        }
      }
      if (!cancelled) timer = window.setTimeout(tick, 320);
    };
    timer = window.setTimeout(tick, 100);
    return () => {
      cancelled = true;
      if (timer != null) window.clearTimeout(timer);
      ctrl?.abort();
    };
  }, [jobId, jobStatus, base?.control_id, base?.expected_revision, base?.cursor, steppingHeld]);

  const buildSpec = useCallback((): AnyObj => {
    const spec: AnyObj = {
      kind: mode,
      clean,
      corrupt,
      target: target.trim() || undefined,
      alt: alt.trim() || undefined,
    };
    const slots = parseListText(slotsText);
    const positions = parseListText(positionsText);
    const heads = parseListText(headsText);
    const channels = parseListText(channelsText);
    if (mode === "patch_grid" || mode === "ablation") {
      spec.component = component;
      spec.axis = axis;
      if (slots) spec.slots = slots;
      if (positions) spec.positions = positions;
      if (heads) spec.heads = heads;
      if (channels) spec.channels = channels;
      if (mode === "ablation") {
        spec.mode = ablMode;
        if (ablMode === "scale") {
          const f = Number(ablFactor);
          spec.factor = Number.isFinite(f) ? f : 0;
        }
      }
    } else if (mode === "patch_path") {
      spec.component = component;
      if (slots) spec.slots = slots;
      if (positions) spec.positions = positions;
      if (heads) spec.heads = heads;
      if (channels) spec.channels = channels;
    } else if (mode === "gradient_x_input") {
      if (positions) spec.positions = positions;
      spec.check_gradient = checkGradient;
      if (checkGradient) {
        const d = Number(checkDims);
        spec.check_dims = Number.isFinite(d) ? Math.max(1, Math.min(8, Math.trunc(d))) : 2;
      }
    } else if (mode === "integrated_gradients") {
      if (positions) spec.positions = positions;
      const s = Number(igSteps);
      spec.steps = Number.isFinite(s) ? Math.max(1, Math.min(64, Math.trunc(s))) : 8;
      spec.baseline = baseline;
    } else if (mode === "direct_attribution") {
      spec.axis = directAxis;
      if (slots) spec.slots = slots;
      if (heads) spec.heads = heads;
      if (channels) spec.channels = channels;
    }
    const extras = parseExtraExamples(extraExamples);
    if (extras.length) spec.examples = extras;
    return spec;
  }, [mode, clean, corrupt, target, alt, component, axis, directAxis, slotsText, positionsText, headsText, channelsText, ablMode, ablFactor, baseline, igSteps, checkGradient, checkDims, extraExamples]);

  const startExperiment = useCallback(async () => {
    if (!base || !pausedReady || steppingHeld || busy) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    setResult(null);
    setJob(null);
    setJobId(null);
    setJobStatus("idle");
    setMetricChoice("");
    const seq = ++startSeq.current;
    try {
      const experiment = buildSpec();
      const req: AnyObj = { ...base, command_id: newCmd("ckt-run"), experiment };
      const mr = Number(maxRunsText);
      if (maxRunsText.trim() && Number.isFinite(mr)) req.max_runs = Math.max(1, Math.min(640, Math.trunc(mr)));
      const res = await circuitsApi.start(req as any);
      if (seq !== startSeq.current) return;
      const live = useLab.getState().debug.snapshot;
      if (!live || live.control_id !== base.control_id || Number(live.revision) !== Number(base.expected_revision) || String(live.cursor) !== String(base.cursor)) return;
      if (!sameBinding(res, base)) {
        setError("experiment response binding did not match the paused control snapshot; ignoring it.");
        return;
      }
      setJobId(String(res.job_id));
      setJob(res);
      setJobStatus(String(res.status || "running"));
      if (res.result) setResult(res.result);
    } catch (e: any) {
      if (seq !== startSeq.current) return;
      setError(circuitsErrText(e));
      if (isTransientRace(e)) {
        try { await refreshStatus({ quiet: true, reason: "circuits start race" }); } catch {}
      }
    } finally {
      if (seq === startSeq.current) setBusy(false);
    }
  }, [base, pausedReady, steppingHeld, busy, buildSpec, maxRunsText]);

  const cancelJob = useCallback(async () => {
    if (!base || !jobId || busy) return;
    setBusy(true);
    setError(null);
    try {
      const res = await circuitsApi.cancel({ ...base, job_id: jobId });
      if (sameBinding(res, base)) {
        setJob(res);
        setJobStatus(String(res.status || "cancelled"));
        if (res.result) setResult(res.result);
        setNotice("Cancellation requested; completed units were kept and hooks/gradients were released. Resume continues from the next unit.");
      }
    } catch (e: any) {
      setError(circuitsErrText(e));
    } finally {
      setBusy(false);
    }
  }, [base, jobId, busy]);

  const resumeJob = useCallback(async () => {
    if (!base || !jobId || busy) return;
    setBusy(true);
    setError(null);
    try {
      const res = await circuitsApi.resume({ ...base, job_id: jobId, command_id: newCmd("ckt-resume") });
      if (sameBinding(res, base)) {
        setJob(res);
        setJobStatus(String(res.status || "running"));
        if (res.result) setResult(res.result);
        setNotice("Resumed from the first uncompleted unit; completed units are reused without repeating them.");
      }
    } catch (e: any) {
      setError(circuitsErrText(e));
    } finally {
      setBusy(false);
    }
  }, [base, jobId, busy]);

  const nodeItems = useMemo(() => (Array.isArray(result?.nodes) ? result!.nodes : []).map((n: AnyObj) => ({ id: String(n.id) })), [result]);
  const scope = result?.scope ?? null;
  const currentRevision = Math.max(Number(labSessionRevision ?? 0), Number(snap?.session_revision ?? 0));
  const scopeKey = `${viewportScopeKey(scope, currentRevision)}|${jobId ?? ""}|${result?.kind ?? ""}`;
  const sel = useViewportSelection({ scopeKey, items: nodeItems });
  const primaryNode = useMemo(() => {
    if (!result || !sel.primaryId) return null;
    return (result.nodes || []).find((n: AnyObj) => String(n.id) === sel.primaryId) ?? null;
  }, [result, sel.primaryId]);

  const grid = result?.grid || null;
  const gridMetric = useMemo(() => {
    if (!grid) return "";
    const avail = Object.keys(grid.matrices || {});
    if (metricChoice && avail.includes(metricChoice)) return metricChoice;
    return String(grid.metric || avail[0] || "value");
  }, [grid, metricChoice]);

  const heat = useMemo(() => {
    if (!grid) return null;
    const mat = grid.matrices?.[gridMetric] ?? grid.values;
    if (!Array.isArray(mat) || !mat.length) return null;
    const rows = mat.length;
    const cols = Array.isArray(mat[0]) ? mat[0].length : 0;
    const data: number[] = [];
    const missing: boolean[][] = [];
    for (let r = 0; r < rows; r++) {
      const row = Array.isArray(mat[r]) ? mat[r] : [];
      const missRow: boolean[] = [];
      for (let c = 0; c < cols; c++) {
        const v = row[c];
        const bad = v === null || v === undefined || !Number.isFinite(Number(v));
        data.push(bad ? NaN : Number(v));
        missRow.push(bad);
      }
      missing.push(missRow);
    }
    return { rows, cols, data, missing };
  }, [grid, gridMetric]);

  const selRow = primaryNode && typeof primaryNode.row_index === "number" ? primaryNode.row_index : null;
  const selCol = primaryNode && typeof primaryNode.col_index === "number" ? primaryNode.col_index : null;

  const openWeightsEditor = () => {
    const n = primaryNode;
    if (!n || n.source_layer == null) return;
    const li = Number(n.source_layer);
    const hook = String(n.hook || "");
    const isMlp = hook === "mlp_out" || hook === "act" || n.part === "mlp";
    const m = modelShape(useLab.getState().info);
    const base = layerPrefix(m, li);
    // GPT-2 style models store the same two output tables under other names.
    const tensor = m.gated ? base + (isMlp ? "mlp.down_proj.weight" : "self_attn.o_proj.weight") : base + (isMlp ? "mlp.c_proj.weight" : "attn.c_proj.weight");
    requestEditorFocus({
      kind: "weights",
      tensor,
      row: Math.max(0, Number(n.channel ?? n.head ?? 0)),
      col: 0,
    });
    setTab("debug");
  };

  const derivedLabels = result ? [
    "3D coords are structural layout coordinates (token/head/channel × layer slot); colour encodes the exact signed value shown in the linked table, not an extra measurement.",
    "Cube = measured intervention, sphere = local gradient, octahedron = direct attribution, cone = score definition, small grey sphere = input context. Edges flow parent → child → target score.",
    result.labels?.binding,
  ].filter(Boolean) as string[] : [];

  const legend = (
    <div className="vp-legend ckt-legend">
      <span><span className="swatch" style={{ background: "#dc2626" }} /> positive value</span>
      <span><span className="swatch" style={{ background: "#2563eb" }} /> negative value</span>
      <span><span className="swatch" style={{ background: "#f07a1a" }} /> selected</span>
      <span>cube = measured · sphere = local gradient · octahedron = direct · cone = score</span>
      <span>colour saturates at max |value| among tested nodes</span>
    </div>
  );

  const overlayHint = result ? (
    <div className="ckt-overlay-hint" data-testid="circuits-overlay-hint">
      {result.evidence} · {String(result.kind)} · {result.nodes?.length ?? 0} nodes / {result.edges?.length ?? 0} edges · metric {result.metric} · rev {result.binding?.revision ?? "—"}
    </div>
  ) : null;

  const live = job?.job || {};
  const progress = live.progress || {};
  const running = ["queued", "running"].includes(jobStatus) || busy;
  const jobActive = ["queued", "running"].includes(jobStatus);
  const canResume = jobStatus === "cancelled" || jobStatus === "failed";

  if (!snap || !cap || ownershipLost) {
    return (
      <section className="card ckt-workbench" data-testid="circuits-workbench">
        <div className="ckt-head">
          <h3>Patching & attribution experiments</h3>
          <div className="row"><Pill tone="ghost">explicit · isolated · Python math</Pill></div>
        </div>
        <p className="faint small">
          Start a manual control in Debug and pause at a boundary (for example until operation <span className="mono">forward</span> completes).
          These explicit experiments run isolated local forward passes on the prompts you enter here; they never edit the paused context, KV cache,
          interventions or weights, and never advance the cursor. They reuse the paused-control owner capability, revision and cursor binding and the lease status.
        </p>
      </section>
    );
  }

  return (
    <section className="card ckt-workbench" data-testid="circuits-workbench" data-circuits-mode={mode} data-job-status={jobStatus}>
      <div className="ckt-head">
        <div>
          <h3>Patching, ablation & attribution experiments</h3>
          <div className="faint small">
            Measure changed activations on isolated clean/corrupt/patched runs, compare with local gradients and direct additive attribution, and inspect the linked tested-node subgraph.
          </div>
        </div>
        <div className="row ckt-head-actions">
          <button type="button" className="btn sm" onClick={() => void refreshStatus({ manual: true, reason: "Circuits refresh status" })} data-testid="circuits-refresh-status">Refresh control status</button>
          <Pill tone={snap.state === "paused" || snap.state === "ready" ? "ok" : "warn"}>{snap.state}</Pill>
          <Pill tone="accent">model math in Python</Pill>
        </div>
      </div>

      <div className="row ckt-banner">
        <Pill tone="accent" testId="circuits-binding-pill">bound · control rev {snap.revision} · cursor {String(snap.cursor).slice(0, 22)}</Pill>
        <Pill>session rev {snap.session_revision ?? "—"} · model v{result?.binding?.model_version ?? "—"}</Pill>
        <Pill tone="ghost">explicit experiments separate from live paused state</Pill>
        {jobId && <Pill tone={jobStatus === "completed" ? "ok" : jobStatus === "failed" ? "danger" : jobStatus === "cancelled" ? "warn" : "accent"} testId="circuits-job-status">job {jobStatus}</Pill>}
        {steppingHeld && <Pill tone="warn">held while control steps/runs</Pill>}
      </div>

      {viewNotice(notice)}
      {error && (
        <div className="dbg-alert dbg-alert-error" role="alert" data-testid="circuits-error">
          <strong>Experiment request</strong><span>{error}</span>
        </div>
      )}
      {steppingHeld && (
        <div className="dbg-alert dbg-alert-warn" role="status" data-testid="circuits-held">
          <strong>Control is {snap.state}</strong>
          <span>Job polling and new isolated experiments are held until the control settles at a paused boundary; no request runs ahead while paused.</span>
        </div>
      )}

      <div className="ckt-controls">
        <div className="ckt-group">
          <span className="ckt-group-title">1 · Experiment & prompts</span>
          <div className="row ckt-inline">
            <label className="small">mode{" "}
              <select className="input ckt-select ckt-select-wide" value={mode} onChange={(e) => setMode(e.target.value as Kind)} data-testid="circuits-mode" aria-label="Experiment kind">
                {MODES.map((m) => <option key={m.v} value={m.v}>{m.l}</option>)}
              </select>
            </label>
          </div>
          <div className="row ckt-inline">
            {PRESETS.map((p) => (
              <button key={p.name} type="button" className="btn sm" onClick={() => { setClean(p.clean); setCorrupt(p.corrupt); setTarget(p.target); setAlt(p.alt); }} data-testid={`circuits-preset-${p.name.split(" ")[0]}`} title={`${p.clean} → ${p.corrupt}`}>
                {p.name}
              </button>
            ))}
          </div>
          <label className="ckt-field small">clean / source prompt
            <textarea className="input ckt-text" rows={2} value={clean} onChange={(e) => setClean(e.target.value)} data-testid="circuits-clean" aria-label="Clean source prompt" />
          </label>
          <label className="ckt-field small">corrupted / target prompt
            <textarea className="input ckt-text" rows={2} value={corrupt} onChange={(e) => setCorrupt(e.target.value)} data-testid="circuits-corrupt" aria-label="Corrupted target prompt" />
          </label>
          <div className="row ckt-inline">
            <label className="small">target token{" "}
              <input className="input ckt-input" value={target} onChange={(e) => setTarget(e.target.value)} placeholder="e.g. Paris (blank = clean argmax)" data-testid="circuits-target" aria-label="Target token" />
            </label>
            <label className="small">alt token (margin){" "}
              <input className="input ckt-input" value={alt} onChange={(e) => setAlt(e.target.value)} placeholder="blank = target logit" data-testid="circuits-alt" aria-label="Alternative token for margin" />
            </label>
          </div>
          <div className="small faint">
            Tokens must align 1:1 between clean and corrupted prompts; mismatched tokenization is rejected explicitly. Source → target alignment is shown below after a run.
          </div>
          <details className="ckt-details">
            <summary>Additional paired examples (confidence across examples; clean || corrupt per line, max 3)</summary>
            <textarea className="input ckt-text" rows={2} value={extraExamples} onChange={(e) => setExtraExamples(e.target.value)} placeholder="The capital of France is || The capital of Italy is" data-testid="circuits-extra-examples" aria-label="Additional paired examples" />
          </details>
        </div>

        <div className="ckt-group">
          <span className="ckt-group-title">2 · Selectable tokens, layers, heads, channels</span>
          {(mode === "patch_grid" || mode === "ablation" || mode === "patch_path") && (
            <>
              <div className="row ckt-inline">
                <label className="small">component{" "}
                  <select className="input ckt-select" value={component} onChange={(e) => {
                    const v = e.target.value;
                    setComponent(v);
                    if (mode !== "patch_path") {
                      if (v === "z" && axis !== "slot_head") setAxis("slot_head");
                      else if (v !== "z" && axis === "slot_head") setAxis("slot_position");
                    }
                  }} data-testid="circuits-component" aria-label="Component to patch or ablate">
                    {COMPONENTS.map((c) => <option key={c} value={c}>{c}</option>)}
                  </select>
                </label>
                {(mode === "patch_grid" || mode === "ablation") && (
                  <label className="small">grid{" "}
                    <select className="input ckt-select" value={axis} onChange={(e) => {
                      const v = e.target.value as GridAxis;
                      setAxis(v);
                      if (v === "slot_head") setComponent("z");
                      else if (v === "slot_channel" && component === "z") setComponent("resid_post");
                    }} data-testid="circuits-axis" aria-label="Grid axis">
                      <option value="slot_position">layer slot × token position</option>
                      <option value="slot_head">layer slot × head (component z)</option>
                      <option value="slot_channel">layer slot × channel</option>
                    </select>
                  </label>
                )}
              </div>
              <div className="row ckt-inline">
                <label className="small">layer slots{" "}
                  <input className="input ckt-input" value={slotsText} onChange={(e) => setSlotsText(e.target.value)} placeholder="0 or 0,1,all" data-testid="circuits-slots" aria-label="Layer slots" />
                </label>
                <label className="small">token positions{" "}
                  <input className="input ckt-input" value={positionsText} onChange={(e) => setPositionsText(e.target.value)} placeholder="blank/all or 0,2" data-testid="circuits-positions" aria-label="Token positions" />
                </label>
              </div>
              <div className="row ckt-inline">
                <label className="small">heads{" "}
                  <input className="input ckt-input ckt-input-sm" value={headsText} onChange={(e) => setHeadsText(e.target.value)} placeholder="all / e.g. 0,2" data-testid="circuits-heads" aria-label="Heads" />
                </label>
                <label className="small">channels{" "}
                  <input className="input ckt-input ckt-input-sm" value={channelsText} onChange={(e) => setChannelsText(e.target.value)} placeholder="all / e.g. 0,3" data-testid="circuits-channels" aria-label="Channels" />
                </label>
              </div>
              {mode === "ablation" && (
                <div className="row ckt-inline">
                  <label className="small">ablation{" "}
                    <select className="input ckt-select" value={ablMode} onChange={(e) => setAblMode(e.target.value as any)} data-testid="circuits-ablation-mode" aria-label="Ablation mode">
                      <option value="zero">zero</option>
                      <option value="mean">mean (over token positions)</option>
                      <option value="scale">scale</option>
                    </select>
                  </label>
                  {ablMode === "scale" && (
                    <label className="small">factor{" "}
                      <input className="input ckt-input ckt-input-sm" type="number" step="0.1" value={ablFactor} onChange={(e) => setAblFactor(e.target.value)} data-testid="circuits-ablation-factor" aria-label="Ablation scale factor" />
                    </label>
                  )}
                </div>
              )}
              {mode === "patch_path" && (
                <div className="small faint">Builds one cumulative patch prefix per selected layer slot (in order) using the selected component, positions, heads/channels.</div>
              )}
            </>
          )}
          {mode === "direct_attribution" && (
            <>
              <div className="row ckt-inline">
                <label className="small">attribution grid{" "}
                  <select className="input ckt-select" value={directAxis} onChange={(e) => setDirectAxis(e.target.value as DirectAxis)} data-testid="circuits-direct-axis" aria-label="Direct attribution axis">
                    <option value="components">embedding + per-slot attention/MLP</option>
                    <option value="head">layer slot × head</option>
                    <option value="channel">layer slot × channel (resid_post at last token)</option>
                  </select>
                </label>
              </div>
              <div className="row ckt-inline">
                <label className="small">layer slots{" "}
                  <input className="input ckt-input" value={slotsText} onChange={(e) => setSlotsText(e.target.value)} placeholder="0 or 0,1,all" data-testid="circuits-direct-slots" aria-label="Direct attribution layer slots" />
                </label>
                {directAxis === "head" && (
                  <label className="small">heads{" "}
                    <input className="input ckt-input ckt-input-sm" value={headsText} onChange={(e) => setHeadsText(e.target.value)} placeholder="all / e.g. 0,2" data-testid="circuits-direct-heads" aria-label="Direct attribution heads" />
                  </label>
                )}
                {directAxis === "channel" && (
                  <label className="small">channels{" "}
                    <input className="input ckt-input ckt-input-sm" value={channelsText} onChange={(e) => setChannelsText(e.target.value)} placeholder="first 8 / e.g. 0,3" data-testid="circuits-direct-channels" aria-label="Direct attribution channels" />
                  </label>
                )}
              </div>
              <div className="small faint">Direct attribution is an additive decomposition through the final norm/unembedding direction; residual error is shown with results. It is not a measured intervention.</div>
            </>
          )}
          {(mode === "gradient_x_input" || mode === "integrated_gradients") && (
            <>
              <div className="row ckt-inline">
                <label className="small">token positions{" "}
                  <input className="input ckt-input" value={positionsText} onChange={(e) => setPositionsText(e.target.value)} placeholder="blank/all or 0,2" data-testid="circuits-grad-positions" aria-label="Gradient token positions" />
                </label>
              </div>
              {mode === "gradient_x_input" ? (
                <div className="row ckt-inline">
                  <label className="check small"><input type="checkbox" checked={checkGradient} onChange={(e) => setCheckGradient(e.target.checked)} data-testid="circuits-check-gradient" /> finite-difference gradient check</label>
                  {checkGradient && (
                    <label className="small">dims{" "}
                      <input className="input ckt-input ckt-input-sm" type="number" min={1} max={8} value={checkDims} onChange={(e) => setCheckDims(e.target.value)} data-testid="circuits-check-dims" aria-label="Gradient check dimensions" />
                    </label>
                  )}
                </div>
              ) : (
                <div className="row ckt-inline">
                  <label className="small">baseline{" "}
                    <select className="input ckt-select" value={baseline} onChange={(e) => setBaseline(e.target.value)} data-testid="circuits-baseline" aria-label="Integrated gradients baseline">
                      <option value="zero_embedding">zero embedding</option>
                      <option value="mean_embedding">mean embedding table row</option>
                      <option value="eos_token">EOS token embedding</option>
                    </select>
                  </label>
                  <label className="small">steps{" "}
                    <input className="input ckt-input ckt-input-sm" type="number" min={1} max={64} value={igSteps} onChange={(e) => setIgSteps(e.target.value)} data-testid="circuits-ig-steps" aria-label="Integrated gradients steps" />
                  </label>
                </div>
              )}
              <div className="small faint">
                {mode === "gradient_x_input"
                  ? "Gradient × input: local first-order estimate at the clean input embeddings; not a measured intervention."
                  : "Integrated gradients: midpoint Riemann samples from the chosen baseline to the clean input; completeness residual is reported."}
              </div>
            </>
          )}
        </div>

        <div className="ckt-group">
          <span className="ckt-group-title">3 · Bound cost & run</span>
          <div className="row ckt-inline">
            <label className="small">max forwards{" "}
              <input className="input ckt-input ckt-input-sm" type="number" min={1} max={640} value={maxRunsText} onChange={(e) => setMaxRunsText(e.target.value)} placeholder="640" data-testid="circuits-max-runs" aria-label="Maximum forward evaluations" />
            </label>
          </div>
          <div className="small faint">
            Hard bounds enforced in Python: ≤96 cells, ≤64 tokens/prompt, ≤4 examples, ≤32 path steps, ≤64 IG steps, ≤640 forwards.
            Estimates above your max-forward limit are rejected before work starts.
          </div>
          <div className="row ckt-inline">
            <button type="button" className="btn primary" onClick={() => void startExperiment()} disabled={!pausedReady || steppingHeld || busy} data-testid="circuits-run">
              {busy ? "Starting…" : "Run isolated experiment"}
            </button>
            <button type="button" className="btn sm" onClick={() => void cancelJob()} disabled={!jobActive || busy} data-testid="circuits-cancel">Cancel job</button>
            <button type="button" className="btn sm" onClick={() => void resumeJob()} disabled={!canResume || busy} data-testid="circuits-resume">Resume job</button>
          </div>
          {jobId && (
            <div className="small mono ckt-progress" data-testid="circuits-progress">
              <div>job <b>{jobId}</b> · status <b>{jobStatus}</b> · resume count {live.resume_count ?? 0}</div>
              <div>
                units <b>{progress.completed_units ?? 0}/{progress.total_units ?? "—"}</b> · evals <b>{progress.eval_count ?? 0}/{progress.max_runs ?? "—"}</b> (est {progress.estimated_evals ?? "—"})
              </div>
              {live.error && <div className="ckt-error-line">{String(live.error.code || "error")}: {String(live.error.message || "")}</div>}
              {["completed", "cancelled", "failed"].includes(jobStatus) && live.cleanup && (
                <div data-testid="circuits-cleanup">
                  cleanup: hooks {String(live.cleanup.active_hooks ?? "—")} · grad scopes {String(live.cleanup.active_grad_scopes ?? "—")} · model grads {String(live.cleanup.model_grad_tensors ?? "—")}
                </div>
              )}
            </div>
          )}
          {result?.partial && (
            <div className="small ckt-partial" data-testid="circuits-partial">
              Partial result ({jobStatus}) — completed units only; Resume continues without repeating completed cells.
            </div>
          )}
        </div>
      </div>

      {result && (
        <>
          <div className="ckt-banner-row">
            <Pill tone={result.binding?.revision === snap.revision && String(result.binding?.cursor) === String(snap.cursor) ? "ok" : "danger"} testId="circuits-result-binding">
              result bound to rev {result.binding?.revision ?? "—"} · cursor {String(result.binding?.cursor ?? "—").slice(0, 22)} · session rev {result.binding?.session_revision ?? "—"} · model v{result.binding?.model_version ?? "—"}
            </Pill>
            <Pill tone={result.partial ? "warn" : "ok"}>{result.partial ? "partial" : "complete"}</Pill>
            <Pill tone="ghost">{result.evidence}</Pill>
            <Pill tone="ghost">{result.runtime?.cleanup ? `hooks ${result.runtime.cleanup.active_hooks} · grad scopes ${result.runtime.cleanup.active_grad_scopes}` : "cleanup pending"}</Pill>
          </div>

          <div className="ckt-evidence-grid">
            <EvidenceCard title="Direct attribution" view={result.evidence_views?.direct_attribution} kindLabel="direct" />
            <EvidenceCard title="Local gradient" view={result.evidence_views?.local_gradient} kindLabel="gradient" />
            <EvidenceCard title="Measured intervention" view={result.evidence_views?.measured_intervention} kindLabel="measured" />
          </div>

          <div className="ckt-panel" data-testid="circuits-baseline">
            <div className="ckt-panel-title">Clean, corrupted & patched baseline <span className="faint small">(authoritative Python scores)</span></div>
            <div className="small ckt-wrap">
              <div>
                score <b>{String(result.score?.kind ?? "—")}</b> at <b>{String(result.score?.position ?? "last")}</b> token · target{" "}
                <span className="chip-tok">{String(result.target?.text ?? "auto")} #{String(result.target?.id ?? "?")}</span>
                {result.target?.alt ? <> − alt <span className="chip-tok">{String(result.target.alt.text)} #{String(result.target.alt.id)}</span></> : null}
                {result.target?.source ? <span className="faint"> · source {String(result.target.source)}</span> : null}
              </div>
              <div>
                clean <b>{num(result.score?.clean, 6)}</b> · corrupted <b>{num(result.score?.corrupt, 6)}</b> · denominator{" "}
                <b data-testid="circuits-denominator">{num(result.score?.denominator, 6)}</b>{" "}
                {result.score?.denominator_valid
                  ? <Pill tone="ok">recovery denominator valid</Pill>
                  : <Pill tone="warn" testId="circuits-zero-denominator">zero/near-zero denominator — recovery is null</Pill>}
              </div>
              <div className="faint">{result.score?.policy}</div>
            </div>
            {result.alignment && (
              <>
                <div className="small"><b>Explicit source → target alignment</b> ({result.alignment.aligned_count} pair(s))</div>
                <div className="ckt-tokens">
                  {(result.alignment.pairs || []).map((p: AnyObj) => (
                    <span key={p.index} className={`ckt-align-chip${p.same ? "" : " diff"}`} title={`source ${p.source} → target ${p.target}`}>
                      <span className="ckt-mono">{p.source}:{short(p.source_token, 12)}</span> → <span className="ckt-mono">{p.target}:{short(p.target_token, 12)}</span>
                      {!p.same && <span className="ckt-diff-star">*</span>}
                    </span>
                  ))}
                </div>
                {(result.alignment.unaligned_clean?.length > 0 || result.alignment.unaligned_corrupt?.length > 0) && (
                  <div className="small ckt-wrap faint">
                    unaligned clean positions [{result.alignment.unaligned_clean?.join(", ") || "—"}] · unaligned corrupted positions [{result.alignment.unaligned_corrupt?.join(", ") || "—"}] · tokenization mismatch {String(result.alignment.tokenization_mismatch)}
                  </div>
                )}
              </>
            )}
            {Array.isArray(result.warnings) && result.warnings.length > 0 && (
              <div className="ckt-warnings" data-testid="circuits-warnings">
                {result.warnings.map((w: string, i: number) => <div key={i} className="small">⚠ {w}</div>)}
              </div>
            )}
            {result.examples?.length > 1 && (
              <div className="small faint">Examples: {result.examples.map((e: AnyObj) => `${e.label}: clean ${num(e.clean_score, 4)} / corrupt ${num(e.corrupt_score, 4)} / denom ${num(e.denominator, 4)}`).join(" · ")}</div>
            )}
          </div>

          {grid && heat && (
            <div className="ckt-panel" data-testid="circuits-heatmap-panel">
              <div className="ckt-panel-title">
                <span>Effect heatmap</span>
                <Pill tone="ghost">{result.kind} · {gridMetric}</Pill>
                <span className="row ckt-inline">
                  {Object.keys(grid.matrices || {}).map((m) => (
                    <button key={m} type="button" className={`btn sm${gridMetric === m ? " primary" : ""}`} onClick={() => setMetricChoice(m)} data-testid={`circuits-metric-${m}`}>
                      {m}
                    </button>
                  ))}
                </span>
              </div>
              <div className="scroll-x">
                <Heatmap
                  data={heat.data}
                  rows={heat.rows}
                  cols={heat.cols}
                  ramp="div"
                  symmetric
                  cellH={22}
                  maxCellW={54}
                  rowLabels={(grid.rows || []).map((r: AnyObj) => String(r.label ?? ""))}
                  colLabels={(grid.cols || []).map((c: AnyObj) => String(c.label ?? ""))}
                  labelW={108}
                  labelH={64}
                  mask={(r, c) => !!(heat.missing?.[r]?.[c]) || !Number.isFinite(heat.data[r * heat.cols + c])}
                  selRow={selRow}
                  selCol={selCol}
                  onClick={(r, c) => {
                    const id = grid.cell_ids?.[r]?.[c];
                    if (id) sel.select(String(id), false, "external");
                  }}
                  tip={(r, c, v) => {
                    const id = grid.cell_ids?.[r]?.[c] ?? "missing";
                    const cell = (result.cells || []).find((x: AnyObj) => String(x.id) === String(id));
                    const ci = cell?.confidence?.metrics?.[gridMetric]?.ci95;
                    return `${(grid.rows || [])[r]?.label ?? r} · ${(grid.cols || [])[c]?.label ?? c} · ${gridMetric} ${num(v, 6)}${ci ? ` · 95% CI [${num(ci[0], 4)}, ${num(ci[1], 4)}]` : ""} · click to select node`;
                  }}
                />
              </div>
              <div className="small faint">
                {grid.rows_axis} × {grid.cols_axis} · {grid.complete_cells ?? 0}/{grid.total_cells ?? 0} cells · metric {gridMetric} (toggle above; zero-denominator recovery is masked and raw deltas remain available)
              </div>
            </div>
          )}

          <div className="ckt-view-wrap">
            <Circuits3D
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
              axisLabels={[
                String(result.axis_labels?.[0] ?? (grid?.axis_labels?.[0]) ?? "x"),
                String(result.axis_labels?.[1] ?? (grid?.axis_labels?.[1]) ?? "y"),
                String(result.axis_labels?.[2] ?? (grid?.axis_labels?.[2]) ?? "z"),
              ]}
              legend={legend}
              hud={<div className="ckt-hud"><Pill tone="accent">{String(result.kind)}</Pill><Pill>{Array.isArray(result.nodes) ? result.nodes.length : 0} nodes</Pill><Pill tone="ghost">linked to heatmap & table</Pill></div>}
              derivedLabels={derivedLabels}
              overlay={overlayHint}
            />
          </div>
          {sel.scopeNotice && <div className="small ckt-notice" data-testid="circuits-selection-notice">{sel.scopeNotice}</div>}

          <div className="ckt-lower-grid">
            <div className="ckt-panel" data-testid="circuits-selected-node">
              <div className="ckt-panel-title">Selected tested node</div>
              {!primaryNode ? (
                <div className="faint small">Click a cell in the heatmap, a node in the 3D subgraph or a row in the linked table to inspect its exact intervention/attribution numbers, confidence across examples and parents. Context/target nodes are selectable too.</div>
              ) : (
                <>
                  <div className="small mono ckt-wrap">
                    <div><b>{String(primaryNode.id)}</b> · kind <b>{String(primaryNode.kind)}</b> · evidence <b>{String(primaryNode.evidence)}</b>{primaryNode.hook ? ` · ${String(primaryNode.hook)}` : ""}{primaryNode.part ? ` · ${String(primaryNode.part)}` : ""}</div>
                    <div>{primaryNode.slot != null ? <>slot <b>{String(primaryNode.slot)}</b> · {String(primaryNode.slot_id ?? "")} → source layer <b>L{String(primaryNode.source_layer ?? "?")}</b> · </> : null}
                      {primaryNode.token != null ? <>token <b>{short(primaryNode.token, 18)}</b>{primaryNode.source_token != null ? ` ← source ${short(primaryNode.source_token, 18)}` : ""} · </> : null}
                      {primaryNode.positions?.length ? `positions [${primaryNode.positions.join(", ")}] · ` : (primaryNode.position != null ? `position ${primaryNode.position} · ` : "")}
                      {primaryNode.head != null ? `head ${primaryNode.head} · ` : ""}{primaryNode.channel != null ? `channel ${primaryNode.channel} · ` : ""}{primaryNode.step != null ? `step ${primaryNode.step} · ` : ""}
                    </div>
                    <div>value <b>{num(primaryNode.value, 8)}</b>{primaryNode.metric ? ` (${String(primaryNode.metric)})` : ""} · delta {num(primaryNode.delta, 6)} · recovery {num(primaryNode.recovery, 6)} · normalized {num(primaryNode.normalized, 6)} · score {num(primaryNode.score, 6)}</div>
                    {primaryNode.incremental_delta != null && <div>incremental delta {num(primaryNode.incremental_delta, 6)} (derived from cumulative prefixes)</div>}
                    <div>parents [{Array.isArray(primaryNode.parents) ? primaryNode.parents.join(", ") : "—"}]</div>
                  </div>
                  {primaryNode.confidence && (
                    <div className="small" data-testid="circuits-node-confidence">
                      <b>Across examples:</b> n={primaryNode.confidence.n} · {primaryNode.confidence.note || ""}
                      {primaryNode.confidence.values && <span className="faint"> · per-example [{primaryNode.confidence.values.map((v: any) => num(v, 4)).join(", ")}]</span>}
                    </div>
                  )}
                  <div className="row ckt-inline">
                    <button type="button" className="btn sm primary" onClick={openWeightsEditor} disabled={primaryNode.source_layer == null} data-testid="circuits-open-weights-editor">
                      Open related weights in Debug
                    </button>
                    <button type="button" className="btn sm" onClick={() => { if (primaryNode.row_index != null && primaryNode.col_index != null) setMetricChoice(""); }}>Show selected cell</button>
                  </div>
                  {primaryNode.confidence?.metrics && (
                    <details className="ckt-details">
                      <summary>Per-metric confidence (mean, std, 95% CI)</summary>
                      <div className="small mono ckt-wrap">
                        {Object.entries(primaryNode.confidence.metrics).map(([k, m]: any) => (
                          <div key={k}>{k}: mean {num(m.mean, 6)} · std {num(m.std, 5)} · SE {num(m.se, 5)} · CI95 {m.ci95 ? `[${num(m.ci95[0], 5)}, ${num(m.ci95[1], 5)}]` : "—"} · n {m.n}</div>
                        ))}
                      </div>
                    </details>
                  )}
                </>
              )}
            </div>

            <div className="ckt-panel" data-testid="circuits-diagnostics">
              <div className="ckt-panel-title">Residual error, confidence & assumptions</div>
              <div className="small ckt-wrap">
                <div><b>Confidence across examples:</b> {result.confidence?.available ? `${result.confidence.n_examples} examples · ${result.confidence.method}` : (result.confidence?.note || "single example; no cross-example interval")}</div>
                {result.residual_error?.direct_attribution_residual?.mean != null && (
                  <div><b>Direct attribution residual:</b> mean {num(result.residual_error.direct_attribution_residual.mean, 6)} across n={result.residual_error.direct_attribution_residual.n} · fraction {num(result.residual_error.direct_attribution_residual_fraction, 6)} · score match error {num(result.residual_error.direct_attribution_score_match_error, 8)}</div>
                )}
                {result.residual_error?.gradient_check && (
                  <div data-testid="circuits-gradient-check"><b>Finite-difference gradient check:</b> {result.residual_error.gradient_check.passed ? "passed" : "FAILED"} · max abs error {num(result.residual_error.gradient_check.max_abs_error, 6)} · max rel {num(result.residual_error.gradient_check.max_rel_error, 5)} · eps {result.residual_error.gradient_check.eps} · checked {result.residual_error.gradient_check.checked?.length ?? 0} dim(s)</div>
                )}
                {result.residual_error?.integrated_gradients_completeness_error && (
                  <div><b>IG completeness error (Σattr − ΔF):</b> mean {num(result.residual_error.integrated_gradients_completeness_error.mean, 6)} · abs {num(result.residual_error.integrated_gradients_completeness_abs_error?.mean, 6)} · rel {num(result.residual_error.integrated_gradients_completeness_rel_error?.mean, 5)}</div>
                )}
                {result.residual_error?.path_residual_to_clean != null && (
                  <div><b>Path residual to clean:</b> {num(result.residual_error.path_residual_to_clean, 6)} · normalized {num(result.residual_error.path_residual_normalized, 6)}</div>
                )}
                {result.residual_error?.method_note && <div className="faint">{String(result.residual_error.method_note)}</div>}
              </div>
              {result.direct_attribution && (
                <details className="ckt-details" open>
                  <summary>Direct attribution summary (additive clean-run decomposition; not causal)</summary>
                  <div className="small mono ckt-wrap" data-testid="circuits-direct-summary">
                    <div>total {num(result.direct_attribution.total, 6)} · accounted {num(result.direct_attribution.accounted, 6)} · residual {num(result.direct_attribution.residual, 6)} · residual fraction {num(result.direct_attribution.residual_fraction, 5)}</div>
                    {(result.direct_attribution.components || []).slice(0, 12).map((c: AnyObj, i: number) => (
                      <div key={i}>{String(c.name)}: {num(c.value, 6)}</div>
                    ))}
                  </div>
                </details>
              )}
              <details className="ckt-details" open>
                <summary>Assumptions ({result.assumptions?.length ?? 0})</summary>
                <ul className="ckt-list small">
                  {(result.assumptions || []).map((a: string, i: number) => <li key={i}>{a}</li>)}
                </ul>
              </details>
              <details className="ckt-details">
                <summary>Labels & isolation (authoritative vs derived vs sampled)</summary>
                <div className="small ckt-wrap">
                  {Object.entries(result.labels || {}).map(([k, v]: any) => <div key={k}><b>{k}:</b> {String(v)}</div>)}
                  <div><b>isolation:</b> {JSON.stringify(result.isolation)}</div>
                </div>
              </details>
            </div>
          </div>
        </>
      )}

      <div className="small faint ckt-explain">
        <b>Isolated explicit experiments:</b> every run uses local forward/backward passes on a captured model snapshot and never mutates or advances the live paused control,
        its context, KV cache, interventions or weights. Local hooks and gradient scopes are tracked and released on completion, cancel or failure; results are bound to the
        paused-control revision/cursor + session/model revision and stale answers are cleared. Measured interventions, local gradient attributions and direct additive attribution are labelled separately.
      </div>
    </section>
  );
}

function viewNotice(notice: string | null) {
  if (!notice) return null;
  return (
    <div className="dbg-alert dbg-alert-info" role="status" data-testid="circuits-notice">
      <span>{notice}</span>
    </div>
  );
}

export default CircuitsWorkbench;
