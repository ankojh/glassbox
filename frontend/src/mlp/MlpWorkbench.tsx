import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { useLab } from "../store";
import { Card } from "../components/ui";
import { controlApi } from "../control";
import { refreshStatus } from "../debug/controller";

type Mode = "v1" | "control";
type AnyObj = Record<string, any>;
type ChannelKind = "zero" | "set" | "rescale" | "clamp" | "patch" | "mean";
type EditKind = ChannelKind | "nonlinearity" | "formula";

let mlpCmdSeq = 0;
function newCmd(prefix: string): string {
  mlpCmdSeq += 1;
  let rand = "";
  try {
    if (typeof crypto !== "undefined" && crypto.randomUUID) rand = crypto.randomUUID().replace(/-/g, "").slice(0, 10);
  } catch {}
  if (!rand) rand = Math.random().toString(36).slice(2, 10);
  return `${prefix}-${rand}-${mlpCmdSeq.toString(36)}`.slice(0, 100);
}

function errText(e: any): string {
  const body = e?.data;
  const err = body?.error;
  if (err && typeof err === "object") {
    const details = err.details || {};
    const reason = details.reason ? ` (${details.reason})` : "";
    return `${err.code || "error"}: ${err.message || body?.detail || e?.message || "request failed"}${reason}`;
  }
  return String(body?.detail || e?.message || e || "request failed");
}

function isAbortError(e: any): boolean {
  return e?.name === "AbortError" || /aborted|cancelled/i.test(String(e?.message || ""));
}

function isTransientControlRace(e: any): boolean {
  const err = e?.data?.error || {};
  const status = Number(e?.status ?? err.status ?? 0);
  return status === 409 || err.code === "stale" || err.code === "busy";
}

function strictInt(raw: string): number | null {
  const s = raw.trim();
  if (!/^-?\d+$/.test(s)) return null;
  const n = Number(s);
  return Number.isSafeInteger(n) ? n : null;
}

function strictNum(raw: string): number | null {
  const s = raw.trim();
  if (!s) return null;
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
}

function parseIntList(raw: string): number[] | null {
  const parts = raw.split(",").map((x) => x.trim()).filter((x) => x.length > 0);
  if (!parts.length) return null;
  const out: number[] = [];
  for (const p of parts) {
    if (!/^-?\d+$/.test(p)) return null;
    const n = Number(p);
    if (!Number.isSafeInteger(n) || n < 0) return null;
    if (!out.includes(n)) out.push(n);
  }
  return out;
}

function parseNumList(raw: string): number[] | null {
  const parts = raw.split(",").map((x) => x.trim()).filter((x) => x.length > 0);
  if (!parts.length) return null;
  const out: number[] = [];
  for (const p of parts) {
    const n = Number(p);
    if (!Number.isFinite(n)) return null;
    out.push(n);
  }
  return out;
}

function fmtCell(v: any, digits = 6): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "string") return v === "-inf" ? "−∞" : v === "inf" ? "+∞" : v;
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v !== "number") return String(v);
  if (Number.isNaN(v)) return "NaN";
  if (!Number.isFinite(v)) return v > 0 ? "∞" : "−∞";
  if (Object.is(v, -0)) return "-0";
  const av = Math.abs(v);
  if (av !== 0 && (av < 1e-4 || av >= 1e6)) return v.toExponential(Math.max(1, digits - 1));
  return String(Number(v.toPrecision(digits)));
}

function StatPill({ label, children, title }: { label: string; children: React.ReactNode; title?: string }) {
  return (
    <span className="pill" title={title || label}>
      <span className="faint">{label} </span>
      <b className="num">{children}</b>
    </span>
  );
}

function Bar({ value, maxAbs }: { value: any; maxAbs: number }) {
  const n = Number(value);
  const pctW = Number.isFinite(n) ? Math.max(1, Math.min(100, Math.round((Math.abs(n) / Math.max(maxAbs, 1e-12)) * 100))) : 0;
  return (
    <span style={{ display: "block", height: 9, background: "var(--surface-2)", borderRadius: 2, overflow: "hidden" }}>
      <span style={{ display: "block", height: "100%", width: `${pctW}%`, background: n >= 0 ? "rgba(237,132,44,0.85)" : "rgba(56,132,214,0.85)" }} />
    </span>
  );
}

function ActivationCurve({
  block,
  dragValue,
  onDrag,
}: {
  block: AnyObj | null;
  dragValue: number | null;
  onDrag: (v: string) => void;
}) {
  const curve = block?.curve;
  const x: number[] = curve?.x || [];
  const y: number[] = curve?.y || [];
  if (!curve || x.length < 2 || y.length < 2) return null;
  const width = 520;
  const height = 190;
  const pad = 26;
  const xmin = Number(curve.x_min);
  const xmax = Number(curve.x_max);
  let ymin = Infinity;
  let ymax = -Infinity;
  for (const v of y) {
    if (Number.isFinite(v)) {
      ymin = Math.min(ymin, v);
      ymax = Math.max(ymax, v);
    }
  }
  if (!Number.isFinite(ymin) || !Number.isFinite(ymax) || ymin === ymax) {
    ymin = -1;
    ymax = 1;
  }
  const ypad = (ymax - ymin) * 0.08;
  ymin -= ypad;
  ymax += ypad;
  const sx = (v: number) => pad + ((v - xmin) / Math.max(1e-12, xmax - xmin)) * (width - 2 * pad);
  const sy = (v: number) => height - pad - ((v - ymin) / Math.max(1e-12, ymax - ymin)) * (height - 2 * pad);
  const pts = x.map((vx, i) => `${sx(vx).toFixed(1)},${sy(y[i]).toFixed(1)}`).join(" ");
  const arg = Number(block.selected?.argument);
  const drag = dragValue != null && Number.isFinite(dragValue) ? dragValue : arg;
  const fn = block.fn;
  const actFn = (v: number): number => {
    if (fn === "relu") return Math.max(0, v);
    if (fn === "sigmoid") return 1 / (1 + Math.exp(-v));
    if (fn === "tanh") return Math.tanh(v);
    if (fn === "identity") return v;
    if (fn === "gelu") return 0.5 * v * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (v + 0.044715 * v * v * v)));
    return v / (1 + Math.exp(-v));
  };
  const dragY = actFn(drag);
  const rows = curve.points ? y.length : y.length;
  const onMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (e.buttons !== 1) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / Math.max(1, rect.width)) * width;
    const t = Math.max(0, Math.min(1, (px - pad) / Math.max(1, width - 2 * pad)));
    onDrag(String(Number((xmin + t * (xmax - xmin)).toPrecision(7))));
  };
  return (
    <div className="col" style={{ gap: 4 }}>
      <div className="scroll-x"><svg
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: "100%", minWidth: width, maxWidth: 620, touchAction: "none", cursor: "crosshair" }}
        onPointerDown={onMove}
        onPointerMove={onMove}
        role="img"
        aria-label={`${fn} activation curve`}
        data-testid="mlp-activation-curve"
      >
        <line x1={pad} y1={sy(0)} x2={width - pad} y2={sy(0)} stroke="var(--border)" strokeWidth={1} />
        <line x1={sx(0)} y1={pad} x2={sx(0)} y2={height - pad} stroke="var(--border)" strokeWidth={1} />
        <polyline points={pts} fill="none" stroke="var(--accent)" strokeWidth={2.2} />
        {Number.isFinite(arg) && (
          <>
            <line x1={sx(arg)} y1={pad} x2={sx(arg)} y2={height - pad} stroke="var(--text-3)" strokeDasharray="3 3" strokeWidth={1} />
            <circle cx={sx(arg)} cy={sy(Number(block.selected?.output_derived))} r={4} fill="var(--text)" />
          </>
        )}
        {Number.isFinite(drag) && (
          <>
            <line x1={sx(drag)} y1={pad} x2={sx(drag)} y2={height - pad} stroke="var(--accent)" strokeWidth={1} />
            <circle cx={sx(drag)} cy={sy(dragY)} r={5} fill="var(--accent)" />
            <text x={sx(drag) + 6} y={Math.max(pad + 10, sy(dragY) - 6)} fontSize={12} fill="var(--text)">x={fmtCell(drag, 4)} → {fmtCell(dragY, 4)}</text>
          </>
        )}
        <text x={pad} y={height - 6} fontSize={12} fill="var(--text-3)">{fmtCell(xmin, 3)}</text>
        <text x={width - pad} y={height - 6} textAnchor="end" fontSize={12} fill="var(--text-3)">{fmtCell(xmax, 3)}</text>
        <text x={4} y={pad} fontSize={12} fill="var(--text-3)">{fmtCell(ymax, 3)}</text>
        <text x={4} y={height - pad} fontSize={12} fill="var(--text-3)">{fmtCell(ymin, 3)}</text>
      </svg></div>
      <div className="faint small" data-testid="mlp-curve-labels">
        sampled {rows} points on [{fmtCell(curve.x_min, 4)}, {fmtCell(curve.x_max, 4)}] · {curve.labels?.sampled}
      </div>
    </div>
  );
}

export function MlpWorkbench({ mode, compact = false }: { mode: Mode; compact?: boolean }) {
  const labState = useLab((s) => s.state);
  const labRev = useLab((s) => s.rev);
  const snap = useLab((s) => s.debug.snapshot);
  const cap = useLab((s) => s.debug.capability);
  const ownershipLost = useLab((s) => s.debug.ownershipLost);
  const pendingMap = useLab((s) => s.debug.pending);
  const pendingBusy = useMemo(
    () => Object.values(pendingMap || {}).some((p: any) => p && p.status === "inflight"),
    [pendingMap],
  );

  const initial = useMemo(() => {
    const st = useLab.getState();
    const n = st.state?.tokens?.length ?? 0;
    const sp = st.selPos;
    const token = sp != null && sp >= 0 && sp < n ? sp : Math.max(0, n - 1);
    return { token };
  }, []);

  const [slotInput, setSlotInput] = useState("0");
  const [tokenInput, setTokenInput] = useState(String(initial.token));
  const [neuronInput, setNeuronInput] = useState("0");
  const [outCoordInput, setOutCoordInput] = useState("0");
  const [topN, setTopN] = useState("6");
  const [termLimit, setTermLimit] = useState("12");
  const [coordLimit, setCoordLimit] = useState("12");
  const [sparsityThreshold, setSparsityThreshold] = useState("0.01");
  const [satSlope, setSatSlope] = useState("0.05");
  const [refreshNonce, setRefreshNonce] = useState(0);

  const [inspectData, setInspectData] = useState<AnyObj | null>(null);
  const [inspectError, setInspectError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [workspace, setWorkspace] = useState<AnyObj | null>(null);
  const reqSeqRef = useRef(0);

  const [editAnchor, setEditAnchor] = useState<"act" | "pre_act" | "gate" | "up">("act");
  const [editKind, setEditKind] = useState<EditKind>("zero");
  const [editSlot, setEditSlot] = useState("0");
  const [editToken, setEditToken] = useState(String(initial.token));
  const [editNeuron, setEditNeuron] = useState("0");
  const [editNeurons, setEditNeurons] = useState("");
  const [editFactor, setEditFactor] = useState("2");
  const [editValue, setEditValue] = useState("0");
  const [editMin, setEditMin] = useState("-0.5");
  const [editMax, setEditMax] = useState("0.5");
  const [editSourcePositions, setEditSourcePositions] = useState("");
  const [editSourceToken, setEditSourceToken] = useState("0");
  const [editSourceNeurons, setEditSourceNeurons] = useState("");
  const [editVector, setEditVector] = useState("");
  const [editActFn, setEditActFn] = useState("relu");
  const [editFormula, setEditFormula] = useState("plain");
  const [preview, setPreview] = useState<AnyObj | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const previewSeqRef = useRef(0);
  const previewAbortRef = useRef<AbortController | null>(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [dragValue, setDragValue] = useState("");
  const [dragDirty, setDragDirty] = useState(false);

  const controlReady = mode !== "control" || (!!snap && !!cap && !ownershipLost);
  const controlPausedReady =
    controlReady && !!snap && (snap.state === "ready" || snap.state === "paused") && !snap.closed;
  const steppingHeld =
    mode === "control" && !!snap && (pendingBusy || snap.state === "running" || snap.state === "pause_requested");

  const activeWorkspace = workspace ?? (mode === "control" ? snap?.mlp ?? null : null) ?? inspectData?.workspace ?? null;
  const workspaceRev = Number(activeWorkspace?.revision ?? 0);
  const liveSessionRev = Number(labState?.revision ?? 0);
  const sessionRev =
    mode === "v1"
      ? liveSessionRev
      : Number(snap?.session_revision ?? inspectData?.bind?.session_revision ?? liveSessionRev);
  const snapKey =
    mode === "control" && snap
      ? `${snap.control_id}:${snap.revision}:${snap.cursor}:${snap.state}:${snap.session_revision ?? ""}`
      : "";
  const workRev =
    mode === "control"
      ? `${snapKey}:${workspaceRev}`
      : `${labRev}:${Number(labState?.revision ?? 0)}:${Number(labState?.cache?.slots ?? 0)}:${workspaceRev}`;
  const bind = inspectData?.bind || {};
  const inspectWorkspaceRev = Number(inspectData?.workspace_revision ?? inspectData?.workspace?.revision ?? 0);
  const staleInspect =
    !!inspectData &&
    (mode === "v1"
      ? Number(bind.session_revision ?? inspectData.session_revision) !== liveSessionRev || inspectWorkspaceRev !== workspaceRev
      : Number(inspectData.revision ?? snap?.revision ?? -1) !== Number(snap?.revision ?? -1) ||
        (inspectData.cursor != null && snap?.cursor != null && String(inspectData.cursor) !== String(snap.cursor)) ||
        inspectWorkspaceRev !== workspaceRev) ||
    steppingHeld ||
    busy;

  const buildSelection = useCallback((): { sel?: AnyObj; error?: string } => {
    const slot = strictInt(slotInput);
    if (slot == null || slot < 0) return { error: "slot must be a non-negative integer" };
    const token = strictInt(tokenInput);
    if (token == null || token < 0) return { error: "token row must be a non-negative integer" };
    const neuron = strictInt(neuronInput);
    if (neuron == null || neuron < 0) return { error: "neuron must be a non-negative integer" };
    const outCoord = strictInt(outCoordInput);
    if (outCoord == null || outCoord < 0) return { error: "out coord must be a non-negative integer" };
    const top = strictInt(topN);
    if (top == null || top < 1) return { error: "top_n must be a positive integer" };
    const tl = strictInt(termLimit);
    if (tl == null || tl < 1) return { error: "term limit must be a positive integer" };
    const cl = strictInt(coordLimit);
    if (cl == null || cl < 1) return { error: "coord limit must be a positive integer" };
    const st = strictNum(sparsityThreshold);
    if (st == null || st < 0) return { error: "sparsity threshold must be a finite non-negative number" };
    const sl = strictNum(satSlope);
    if (sl == null || sl < 0) return { error: "saturation slope must be a finite non-negative number" };
    return {
      sel: {
        slot, token, neuron, out_coord: outCoord, top_n: top, term_limit: tl,
        coord_limit: cl, sparsity_threshold: st, saturation_slope: sl,
      },
    };
  }, [slotInput, tokenInput, neuronInput, outCoordInput, topN, termLimit, coordLimit, sparsityThreshold, satSlope]);

  const selection = useMemo(() => buildSelection(), [buildSelection]);
  const selKey = JSON.stringify(selection.sel || selection.error || null);

  const lastSelKey = useRef("");
  useEffect(() => {
    if (lastSelKey.current && lastSelKey.current !== selKey) {
      setPreview(null);
      setPreviewError(null);
    }
    lastSelKey.current = selKey;
  }, [selKey]);

  const lastWorkRev = useRef("");
  useEffect(() => {
    if (lastWorkRev.current && lastWorkRev.current !== workRev) {
      setPreview(null);
      setPreviewError(null);
    }
    lastWorkRev.current = workRev;
  }, [workRev]);

  // Authoritative inspect with abort, fresh-binding guard and no stale polling.
  useEffect(() => {
    if (mode === "control" && !snap) {
      setInspectData(null);
      setInspectError("No live control yet: start a control in Debug to inspect MLP neurons.");
      setLoading(false);
      return;
    }
    if (mode === "control" && !controlReady) {
      setInspectData(null);
      setInspectError("Control capability unavailable.");
      setLoading(false);
      return;
    }
    if (mode === "control" && steppingHeld) {
      setLoading(false);
      return;
    }
    if (mode === "control" && !controlPausedReady) {
      setInspectData(null);
      setInspectError(
        snap?.closed
          ? "Control is closed; start a new control to inspect MLP neurons."
          : `Control is ${snap?.state}; pause to inspect MLP neurons and isolated edits.`,
      );
      setLoading(false);
      return;
    }
    if (selection.error || !selection.sel) {
      setInspectData(null);
      setInspectError(selection.error || "invalid selection");
      setLoading(false);
      return;
    }
    if (busy) {
      setLoading(false);
      return;
    }
    let cancelled = false;
    let ctrl: AbortController | null = null;
    const seq = ++reqSeqRef.current;
    setLoading(true);
    setInspectError(null);
    const timer = window.setTimeout(async () => {
      ctrl = new AbortController();
      try {
        let body: AnyObj;
        if (mode === "v1") {
          body = await api.post<AnyObj>("/mlp/inspect", selection.sel, { signal: ctrl.signal });
        } else {
          body = await controlApi.mlpPreview({
            control_id: snap!.control_id,
            owner_capability: cap!,
            command_id: newCmd("mlp-inspect"),
            expected_revision: snap!.revision,
            cursor: snap!.cursor,
            op: "inspect",
            params: selection.sel,
          }, { signal: ctrl.signal });
        }
        if (cancelled || ctrl.signal.aborted || seq !== reqSeqRef.current) return;
        if (mode === "control") {
          if (body.control_id && body.control_id !== snap!.control_id) return;
          if (body.revision != null && Number(body.revision) !== Number(snap!.revision)) return;
          if (body.cursor != null && String(body.cursor) !== String(snap!.cursor)) return;
        } else {
          const curRev = Number(useLab.getState().state?.revision ?? NaN);
          if (body.session_revision != null && Number.isFinite(curRev) && Number(body.session_revision) !== curRev) return;
        }
        if (body.ok === false) return;
        setInspectData(body);
        if (body.workspace) setWorkspace(body.workspace);
      } catch (e: any) {
        if (cancelled || ctrl.signal.aborted || isAbortError(e) || seq !== reqSeqRef.current) return;
        if (mode === "control" && isTransientControlRace(e)) return;
        setInspectError(errText(e));
      } finally {
        if (!cancelled && seq === reqSeqRef.current) setLoading(false);
      }
    }, mode === "v1" ? 120 : 70);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      ctrl?.abort();
    };
  }, [
    mode, workRev, selKey, selection.error, controlReady, controlPausedReady, steppingHeld, busy,
    cap, snap?.control_id, snap?.revision, snap?.cursor, snap?.state, refreshNonce,
  ]);

  const data = inspectData;
  const selInfo = data?.selection || {};
  const caps = data?.capabilities || null;
  const inp = data?.normalized_input || null;
  const gate = data?.gate || null;
  const up = data?.up || null;
  const actBlock = data?.activation || null;
  const product = data?.product || null;
  const down = data?.down_projection || null;
  const signed = data?.signed_write || null;
  const dist = data?.neuron_distribution || null;
  const sparsity = data?.sparsity || null;
  const rankings = data?.rankings || null;
  const tile = data?.tiled_reduction || null;
  const recon = data?.block_reconstruction || null;
  const formulaCmp = data?.formula_comparison || null;
  const logitsBlock = data?.target_logits || null;
  const measured = data?.measured_effect || null;
  const validation = data?.validation || null;
  const entries: AnyObj[] = activeWorkspace?.entries || [];
  const warnings: string[] = data?.warnings || [];

  const gatedSupported = !!caps?.formulas?.gated?.supported;
  const plainSupported = !!caps?.formulas?.plain?.supported;
  const currentFormula = caps?.current_formula || selInfo.formula || "gated";
  const supportedFns: string[] = caps?.activation?.supported || ["silu", "gelu", "relu", "sigmoid", "tanh", "identity"];

  useEffect(() => {
    if (!actBlock?.selected) return;
    const arg = actBlock.selected.argument;
    if (arg != null && !dragDirty) setDragValue(String(arg));
  }, [actBlock?.selected?.argument, selKey, dragDirty]);

  const pickToken = (t: number) => setTokenInput(String(t));
  const pickNeuron = (n: number) => setNeuronInput(String(n));
  const copySelectionToEdit = () => {
    setEditSlot(slotInput);
    setEditToken(tokenInput);
    setEditNeuron(neuronInput);
  };

  const previewEdit = useCallback(async (override?: { edit?: AnyObj }) => {
    if (mode === "control" && !controlPausedReady) {
      setPreviewError("Pause the control before previewing MLP edits.");
      return;
    }
    if (mode === "control" && steppingHeld) {
      setPreviewError("Stepping in progress: polling and previews are held until the pass settles.");
      return;
    }
    if (busy) return;
    if (selection.error || !selection.sel) {
      setPreviewError(selection.error || "invalid selection");
      return;
    }
    let edit: AnyObj;
    if (override?.edit) {
      edit = override.edit;
    } else if (editKind === "nonlinearity") {
      edit = { kind: "nonlinearity", act_fn: editActFn };
    } else if (editKind === "formula") {
      edit = { kind: "formula", formula: editFormula };
    } else {
      const slot = strictInt(editSlot);
      const token = strictInt(editToken);
      if (slot == null || slot < 0) { setPreviewError("edit slot must be a non-negative integer"); return; }
      if (token == null || token < 0) { setPreviewError("edit token must be a non-negative integer"); return; }
      edit = { kind: editKind, anchor: editAnchor, slot, token };
      if (editNeurons.trim()) {
        const ns = parseIntList(editNeurons);
        if (!ns) { setPreviewError("channels must be comma-separated non-negative integers"); return; }
        edit.neurons = ns;
      } else {
        const n = strictInt(editNeuron);
        if (n == null || n < 0) { setPreviewError("edit neuron must be a non-negative integer"); return; }
        edit.neuron = n;
      }
      if (editKind === "rescale") {
        const f = strictNum(editFactor);
        if (f == null) { setPreviewError("factor must be a finite number"); return; }
        edit.factor = f;
      } else if (editKind === "set") {
        const v = strictNum(editValue);
        if (v == null) { setPreviewError("set value must be a finite number"); return; }
        edit.value = v;
      } else if (editKind === "clamp") {
        const lo = strictNum(editMin);
        const hi = strictNum(editMax);
        if (lo == null && hi == null) { setPreviewError("clamp requires min and/or max"); return; }
        if (lo != null) edit.min = lo;
        if (hi != null) edit.max = hi;
      } else if (editKind === "mean") {
        if (editSourcePositions.trim()) {
          const ps = parseIntList(editSourcePositions);
          if (!ps) { setPreviewError("source positions must be comma-separated non-negative integers"); return; }
          edit.source_positions = ps;
        }
      } else if (editKind === "patch") {
        if (editVector.trim()) {
          const vec = parseNumList(editVector);
          if (!vec) { setPreviewError("patch vector must be comma-separated finite numbers"); return; }
          edit.vector = vec;
        } else {
          const st = strictInt(editSourceToken);
          if (st == null || st < 0) { setPreviewError("patch requires a non-negative source token or an explicit vector"); return; }
          edit.source_token = st;
          if (editSourceNeurons.trim()) {
            const sn = parseIntList(editSourceNeurons);
            if (!sn) { setPreviewError("source channels must be comma-separated non-negative integers"); return; }
            edit.source_neurons = sn;
          }
        }
      }
    }
    setPreviewLoading(true);
    setPreviewError(null);
    setError(null);
    setNotice(null);
    previewAbortRef.current?.abort();
    const ctrl = new AbortController();
    previewAbortRef.current = ctrl;
    const seq = ++previewSeqRef.current;
    try {
      const insp: AnyObj = { ...selection.sel };
      let body: AnyObj;
      if (mode === "v1") {
        body = await api.post<AnyObj>("/mlp/workspace/preview", {
          op: "preview_edit",
          params: { edit, inspect: insp },
          workspace_id: activeWorkspace?.workspace_id,
          expected_revision: workspaceRev,
          expected_session_revision: sessionRev,
        }, { signal: ctrl.signal });
      } else {
        body = await controlApi.mlpPreview({
          control_id: snap!.control_id,
          owner_capability: cap!,
          command_id: newCmd("mlp-preview"),
          expected_revision: snap!.revision,
          cursor: snap!.cursor,
          op: "preview_edit",
          params: { edit, inspect: insp },
        }, { signal: ctrl.signal });
      }
      if (seq !== previewSeqRef.current) return;
      if (mode === "control") {
        if (body.control_id && body.control_id !== snap!.control_id) return;
        if (body.revision != null && Number(body.revision) !== Number(snap!.revision)) return;
        if (body.cursor != null && String(body.cursor) !== String(snap!.cursor)) return;
      } else {
        const curRev = Number(useLab.getState().state?.revision ?? NaN);
        if (body.session_revision != null && Number.isFinite(curRev) && Number(body.session_revision) !== curRev) return;
      }
      setPreview(body);
      setPreviewError(null);
      if (body.workspace) setWorkspace(body.workspace);
    } catch (e: any) {
      if (isAbortError(e) || seq !== previewSeqRef.current) return;
      setPreviewError(errText(e));
    } finally {
      if (seq === previewSeqRef.current) setPreviewLoading(false);
    }
  }, [
    mode, controlPausedReady, steppingHeld, busy, selection, editKind, editAnchor, editSlot, editToken,
    editNeuron, editNeurons, editFactor, editValue, editMin, editMax, editSourcePositions, editSourceToken,
    editSourceNeurons, editVector, editActFn, editFormula, activeWorkspace?.workspace_id, workspaceRev,
    sessionRev, snap?.control_id, snap?.revision, snap?.cursor, cap,
  ]);
  const previewEditRef = useRef(previewEdit);
  previewEditRef.current = previewEdit;

  // Dragging the activation input recomputes downstream via an authoritative isolated preview (debounced, abort-safe).
  useEffect(() => {
    if (!dragDirty || !dragValue.trim() || selection.error || !selection.sel) return;
    const val = strictNum(dragValue);
    if (val == null) return;
    const currentArg = actBlock?.selected?.argument;
    if (typeof currentArg === "number" && Math.abs(val - currentArg) <= 1e-12) return;
    if (mode === "control" && (!controlPausedReady || steppingHeld)) return;
    const timer = window.setTimeout(() => {
      setDragDirty(false);
      const sel = selection.sel!;
      void previewEditRef.current({
        edit: { kind: "set", anchor: "pre_act", slot: sel.slot, token: sel.token, neuron: sel.neuron, value: val },
      });
    }, 260);
    return () => window.clearTimeout(timer);
  }, [dragDirty, dragValue, selKey, selection.error, mode, controlPausedReady, steppingHeld, actBlock?.selected?.argument]);

  const runCommand = async (op: "edit" | "undo" | "reset") => {
    if (busy) return;
    if (mode === "control" && !controlPausedReady) {
      setError("Pause the control before running MLP workspace commands.");
      return;
    }
    if (mode === "control" && steppingHeld) {
      setError("Stepping in progress: workspace commands are held until the pass settles.");
      return;
    }
    let params: AnyObj = {};
    if (op === "edit") {
      if (!preview?.edit) {
        setError("Preview an edit before applying it to the isolated workspace.");
        return;
      }
      const edit = { ...preview.edit };
      delete edit.id;
      params = { edit, inspect: selection.sel };
    }
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      if (mode === "v1") {
        const body = await api.post<AnyObj>("/mlp/workspace/command", {
          command_id: newCmd(`mlp-${op}`),
          op,
          params,
          workspace_id: activeWorkspace?.workspace_id,
          expected_revision: workspaceRev,
          expected_session_revision: sessionRev,
        });
        if (body.state) useLab.getState().setState(body.state);
        if (body.workspace) setWorkspace(body.workspace);
        setPreview(null);
        setPreviewError(null);
        setNotice(`${op} saved in a separate copy · revision ${body.workspace_revision ?? body.workspace?.revision ?? "?"} · live session/cache untouched`);
      } else {
        const body = await controlApi.mlpApply({
          control_id: snap!.control_id,
          owner_capability: cap!,
          command_id: newCmd(`mlp-${op}`),
          expected_revision: snap!.revision,
          cursor: snap!.cursor,
          op,
          params,
        });
        setPreview(null);
        setPreviewError(null);
        await refreshStatus({ quiet: true, reason: "mlp workspace apply" });
        setWorkspace(body.mlp_result?.workspace ?? body.mlp ?? null);
        setNotice(`${op} committed to isolated MLP workspace · rev ${body.mlp_result?.workspace_revision ?? body.mlp_result?.workspace?.revision ?? body.mlp?.revision ?? "?"} · parent control/session/cache untouched`);
      }
      setRefreshNonce((n) => n + 1);
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(false);
    }
  };

  if (mode === "control" && !snap) {
    return (
      <Card title="MLP neurons · gate/up → activation → down → residual · v2 workbench" info="mlp">
        <p className="faint">
          Start a manual control in Debug to inspect one neuron through normalized input, gate and up matmuls,
          activation curve, product, down column and signed residual write, with isolated channel/knob edits.
        </p>
      </Card>
    );
  }

  const pred = preview?.prediction || null;
  const previewMeasured = preview?.measured_effect || null;
  const logitsCmp = measured?.logits || null;
  const curveRange = actBlock?.curve || null;
  const dragCurrent = strictNum(dragValue) ?? (Number(actBlock?.selected?.argument) || 0);

  return (
    <div className="col" style={{ gap: 14 }} data-testid="mlp-workbench" data-mlp-mode={mode}>
      <Card
        title={compact ? "MLP neurons · gate/up → activation → down → residual" : "MLP neuron trace · gate/up, activation, down projection & signed write"}
        info="mlp"
        hint={inspectData ? `bind rev ${bind.session_revision ?? "?"} · cache v${bind.cache_version ?? "?"} · ws rev ${workspaceRev}` : mode === "control" ? "control-bound isolated" : "separate copy · your session stays as it is"}
        actions={
          <span className="row" style={{ gap: 6, flexWrap: "wrap" }}>
            <label className="small">
              slot{" "}
              <input className="input" style={{ width: 42 }} data-testid="mlp-slot-input" aria-label="Layer slot" value={slotInput} onChange={(e) => setSlotInput(e.target.value)} />
            </label>
            <label className="small">
              token{" "}
              <input className="input" style={{ width: 46 }} data-testid="mlp-token-input" aria-label="Token row" value={tokenInput} onChange={(e) => setTokenInput(e.target.value)} />
            </label>
            <label className="small">
              neuron{" "}
              <input className="input" style={{ width: 54 }} data-testid="mlp-neuron-input" aria-label="MLP neuron channel" value={neuronInput} onChange={(e) => setNeuronInput(e.target.value)} />
            </label>
            <label className="small">
              out coord{" "}
              <input className="input" style={{ width: 48 }} data-testid="mlp-out-coord-input" aria-label="Residual output coordinate" value={outCoordInput} onChange={(e) => setOutCoordInput(e.target.value)} />
            </label>
            <label className="small">
              top n{" "}
              <input className="input" style={{ width: 40 }} data-testid="mlp-top-n-input" aria-label="Ranking top N" value={topN} onChange={(e) => setTopN(e.target.value)} />
            </label>
            <label className="small">
              term page{" "}
              <input className="input" style={{ width: 40 }} data-testid="mlp-term-limit-input" aria-label="Matmul term page limit" value={termLimit} onChange={(e) => setTermLimit(e.target.value)} />
            </label>
            <label className="small">
              coord page{" "}
              <input className="input" style={{ width: 40 }} data-testid="mlp-coord-limit-input" aria-label="Reconstruction coordinate page limit" value={coordLimit} onChange={(e) => setCoordLimit(e.target.value)} />
            </label>
            <label className="small">
              sparse ≤{" "}
              <input className="input" style={{ width: 48 }} data-testid="mlp-sparsity-input" aria-label="Sparsity threshold" value={sparsityThreshold} onChange={(e) => setSparsityThreshold(e.target.value)} />
            </label>
            <label className="small">
              sat slope ≤{" "}
              <input className="input" style={{ width: 48 }} data-testid="mlp-saturation-input" aria-label="Saturation slope threshold" value={satSlope} onChange={(e) => setSatSlope(e.target.value)} />
            </label>
            <button type="button" className="btn sm" data-testid="mlp-refresh-btn" onClick={() => setRefreshNonce((n) => n + 1)}>Refresh</button>
          </span>
        }
      >
        {inspectError && (
          <div className="dbg-alert dbg-alert-error" role="alert" data-testid="mlp-inspect-error">
            <strong>Inspect rejected</strong>
            <span>{inspectError}</span>
          </div>
        )}
        {steppingHeld && (
          <div className="dbg-alert dbg-alert-info" role="status" data-testid="mlp-stepping-held">
            <strong>Stepping</strong>
            <span>Polling and previews are held while the control steps/runs; values stay bound to the settled revision.</span>
          </div>
        )}
        {staleInspect && inspectData && (
          <div className="dbg-alert dbg-alert-warn" role="status" data-testid="mlp-stale">
            Displayed values belong to an earlier revision/cursor or workspace revision; refresh to bind to the settled state.
          </div>
        )}
        {loading && !inspectData && <span className="faint">Capturing authoritative MLP chain, neuron distribution and isolated forward…</span>}
        {inspectData && (
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="mlp-bind-row">
            <StatPill label="session rev">{bind.session_revision ?? "—"}</StatPill>
            <StatPill label="compute rev">{bind.compute_revision ?? "—"}</StatPill>
            <StatPill label="model v">{bind.model_version ?? "—"}</StatPill>
            <StatPill label="cache v">{bind.cache_version ?? "—"}</StatPill>
            <span className="pill mono" title={bind.sequence}>{String(bind.sequence || "").slice(0, 18)}</span>
            <span className="pill" data-testid="mlp-formula-pill">formula {currentFormula}</span>
            <span className="pill" data-testid="mlp-activation-pill">activation {actBlock?.fn || "—"}</span>
            <span className={`pill ${gatedSupported ? "ok" : "warn"}`}>gated {gatedSupported ? "capable" : "absent"}</span>
            <span className={`pill ${plainSupported ? "ok" : "warn"}`}>plain {plainSupported ? "capable" : "unavailable"}</span>
            {validation && (
              <span className={`pill ${validation.matches ? "ok" : "danger"}`} data-testid="mlp-validation-pill">
                Python checks {validation.matches ? "match capture" : "MISMATCH"}
              </span>
            )}
            {activeWorkspace?.active && <span className="pill accent">isolated rules {entries.length}</span>}
            {mode === "control" && <span className="pill accent">control rev {snap?.revision} · {snap?.cursor}</span>}
            {staleInspect && <span className="pill warn">stale · refresh</span>}
            {preview && <span className="pill warn" data-testid="mlp-preview-candidate">candidate preview (not committed)</span>}
          </div>
        )}
      </Card>

      {data && inp && up && actBlock && product && down && signed && dist && sparsity && rankings && tile && recon && formulaCmp && (
        <>
          <div className="grid2" style={{ gap: 14 }}>
            <Card
              title="Neuron chain · normalized input → gate/up → activation → product"
              info="neuron"
              hint={`L${selInfo.layer} / slot ${selInfo.slot} · token #${selInfo.token} "${String(selInfo.token_text ?? "")}" · neuron ${selInfo.neuron} · out coord ${selInfo.out_coord}`}
            >
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="mlp-chain-summary">
                <StatPill label="argument">{fmtCell(actBlock.selected?.argument, 8)}</StatPill>
                <StatPill label={`${actBlock.fn}(arg)`}>{fmtCell(actBlock.selected?.output_captured_gate_activation, 8)}</StatPill>
                <StatPill label="up">{fmtCell(up.selected?.argument_value_after_workspace_up_rules ?? up.selected?.pre_edit_projection_value, 8)}</StatPill>
                <StatPill label="product pre-hook">{fmtCell(product.selected?.product_pre_hook, 8)}</StatPill>
                <StatPill label="post-hook act">{fmtCell(product.selected?.post_hook_act, 8)}</StatPill>
                <StatPill label="act hook effect">{fmtCell(product.selected?.act_hook_effect, 8)}</StatPill>
                <span className={`pill ${validation?.activation_matches_captured_gate_activation ? "ok" : "danger"}`}>
                  activation derived {validation?.activation_matches_captured_gate_activation ? "matches capture" : "MISMATCH"}
                </span>
                <span className={`pill ${validation?.product_matches_captured_mlp_product ? "ok" : "danger"}`}>
                  product derived {validation?.product_matches_captured_mlp_product ? "matches capture" : "MISMATCH"}
                </span>
              </div>
              <div className="small" style={{ marginTop: 6 }} data-testid="mlp-normalized-input">
                <b>Normalized input</b> ({inp.operation}, {inp.shape?.join("×")}): l2 {fmtCell(inp.summary?.l2_norm, 6)} · rms {fmtCell(inp.summary?.rms, 6)} · max |x| {fmtCell(inp.summary?.max_abs, 6)} · gain {inp.gain_key || "—"} · eps {fmtCell(inp.eps, 4)}.
                selected in coord {inp.selected_in_coord} = <b className="num">{fmtCell(inp.selected_input_value, 7)}</b>.
                <div className="faint small">{inp.labels?.authoritative}</div>
              </div>
              <div className="scroll-x" style={{ maxHeight: 120, overflow: "auto", marginTop: 4 }}>
                <table className="table small">
                  <thead><tr><th>x coord</th><th>normalized input value</th></tr></thead>
                  <tbody>
                    {(inp.values?.values || []).map((v: AnyObj) => (
                      <tr key={v.coord}><td className="num">{v.coord}</td><td className="num">{fmtCell(v.value, 7)}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="small faint">showing {inp.values?.count} of {inp.values?.total} input coords · omitted {inp.values?.omitted_count}</div>

              <div className="label" style={{ marginTop: 10 }}>Gate and up matmuls · reused QkvEngine._matmul_block</div>
              {gate?.available ? (
                <div className="small" data-testid="mlp-gate-block">
                  <b>gate_proj</b> [{gate.weight_key}] · actual <b className="num">{fmtCell(gate.matmul?.output?.actual, 8)}</b> · derived <b className="num">{fmtCell(gate.matmul?.output?.derived_sum_float64, 8)}</b> · residual {fmtCell(gate.matmul?.output?.residual_rounding, 5)} · bias {gate.bias?.present ? `${gate.bias?.key} = ${fmtCell(gate.bias?.value, 7)} (once)` : "absent (0)"} ·{" "}
                  <span className={`pill ${gate.matmul?.output?.match_actual ? "ok" : "danger"}`}>{gate.matmul?.output?.match_actual ? "matmul matches" : "MISMATCH"}</span>
                  <div className="faint small">
                    pre-edit projection {fmtCell(gate.selected?.pre_edit_projection_value, 8)} → argument after workspace gate rules {fmtCell(gate.selected?.argument_value_after_workspace_gate_rules, 8)} (Δ {fmtCell(gate.selected?.workspace_gate_edit_effect, 7)}) · cell W_gate[{selInfo.neuron},{selInfo.in_coord}] = {fmtCell(gate.selected?.weight_cell, 7)}
                  </div>
                  <div className="faint small">terms page: shown {gate.matmul?.terms?.items?.length ?? 0} of {gate.matmul?.terms?.total ?? 0} · omitted {gate.matmul?.terms?.omitted_count ?? 0} terms · omitted contribution sum {fmtCell(gate.matmul?.terms?.omitted_contribution_sum, 7)} · lazy {String(gate.matmul?.terms?.lazy?.materialized_all_terms === false ? "bounded page" : "complete")}</div>
                  <details className="explain" style={{ marginTop: 3 }}>
                    <summary>gate matmul term page (sorted by |contribution|)</summary>
                    <div className="scroll-x" style={{ maxHeight: 150, overflow: "auto" }}>
                      <table className="table small">
                        <thead><tr><th>rank</th><th>kind</th><th>x</th><th>W_gate[neuron, i]</th><th>contribution</th><th>cumulative</th></tr></thead>
                        <tbody>
                          {(gate.matmul?.terms?.items || []).map((it: AnyObj) => (
                            <tr key={`${it.rank}-${it.kind}-${it.input_index ?? "b"}`}>
                              <td className="num">{it.rank}</td><td>{it.kind}</td><td className="num">{fmtCell(it.x, 5)}</td><td className="num">{fmtCell(it.weight, 5)}</td><td className="num">{fmtCell(it.contribution, 7)}</td><td className="num">{fmtCell(it.cumulative_sum, 7)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </details>
                </div>
              ) : (
                <div className="small faint" data-testid="mlp-gate-absent">
                  gate_proj unavailable ({gate?.reason}) · {gate?.formula_role}
                </div>
              )}
              <div className="small" style={{ marginTop: 6 }} data-testid="mlp-up-block">
                <b>up_proj</b> [{up.weight_key}] · actual <b className="num">{fmtCell(up.matmul?.output?.actual, 8)}</b> · derived <b className="num">{fmtCell(up.matmul?.output?.derived_sum_float64, 8)}</b> · residual {fmtCell(up.matmul?.output?.residual_rounding, 5)} · bias {up.bias?.present ? `${up.bias?.key} = ${fmtCell(up.bias?.value, 7)} (once)` : "absent (0)"} ·{" "}
                <span className={`pill ${up.matmul?.output?.match_actual ? "ok" : "danger"}`}>{up.matmul?.output?.match_actual ? "matmul matches" : "MISMATCH"}</span>
                <div className="faint small">
                  pre-edit projection {fmtCell(up.selected?.pre_edit_projection_value, 8)} → value after workspace up rules {fmtCell(up.selected?.argument_value_after_workspace_up_rules, 8)} (Δ {fmtCell(up.selected?.workspace_up_edit_effect, 7)}) · role: {up.formula_role}
                </div>
                <div className="faint small">terms page: shown {up.matmul?.terms?.items?.length ?? 0} of {up.matmul?.terms?.total ?? 0} · omitted {up.matmul?.terms?.omitted_count ?? 0} terms · omitted contribution sum {fmtCell(up.matmul?.terms?.omitted_contribution_sum, 7)}</div>
                <details className="explain" style={{ marginTop: 3 }}>
                  <summary>up matmul term page (sorted by |contribution|)</summary>
                  <div className="scroll-x" style={{ maxHeight: 150, overflow: "auto" }}>
                    <table className="table small">
                      <thead><tr><th>rank</th><th>kind</th><th>x</th><th>W_up[neuron, i]</th><th>contribution</th><th>cumulative</th></tr></thead>
                      <tbody>
                        {(up.matmul?.terms?.items || []).map((it: AnyObj) => (
                          <tr key={`${it.rank}-${it.kind}-${it.input_index ?? "b"}`}>
                            <td className="num">{it.rank}</td><td>{it.kind}</td><td className="num">{fmtCell(it.x, 5)}</td><td className="num">{fmtCell(it.weight, 5)}</td><td className="num">{fmtCell(it.contribution, 7)}</td><td className="num">{fmtCell(it.cumulative_sum, 7)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </details>
              </div>
              <div className="small" style={{ marginTop: 8 }}>
                <b>Product</b> ({product.formula}): {fmtCell(product.selected?.gate_activation, 7)} × {fmtCell(product.selected?.up, 7)} = derived {fmtCell(product.selected?.derived_product, 8)} · captured pre-hook {fmtCell(product.selected?.product_pre_hook, 8)} · post-hook act {fmtCell(product.selected?.post_hook_act, 8)} · act hook effect {fmtCell(product.selected?.act_hook_effect, 8)}.
              </div>
            </Card>

            <Card
              title="Activation curve, argument & saturation"
              info="activation_function"
              hint={`${actBlock.fn}(x) · ${actBlock.argument_kind} · selected x = ${fmtCell(actBlock.selected?.argument, 7)}`}
            >
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="mlp-activation-summary">
                <StatPill label="argument x">{fmtCell(actBlock.selected?.argument, 8)}</StatPill>
                <StatPill label="derived output">{fmtCell(actBlock.selected?.output_derived, 8)}</StatPill>
                <StatPill label="captured gate_activation">{fmtCell(actBlock.selected?.output_captured_gate_activation, 8)}</StatPill>
                <StatPill label="derivative">{fmtCell(actBlock.selected?.derivative, 7)}</StatPill>
                <span className={`pill ${actBlock.selected?.saturated ? "warn" : "ok"}`} data-testid="mlp-selected-saturation">
                  {actBlock.selected?.saturated ? "saturated token" : "not saturated"}
                </span>
                <StatPill label="saturated tokens">{actBlock.saturation?.saturated_count}/{actBlock.saturation?.tokens_total} = {fmtCell(actBlock.saturation?.saturated_fraction, 4)}</StatPill>
                <span className="pill">slope ≤ {fmtCell(actBlock.saturation?.slope_threshold, 4)}</span>
              </div>
              <div className="small faint" style={{ marginTop: 4 }} data-testid="mlp-saturation-definition">
                saturation definition: {actBlock.saturation?.definition}
              </div>
              <ActivationCurve block={actBlock} dragValue={strictNum(dragValue)} onDrag={(v) => { setDragValue(v); setDragDirty(true); }} />
              <div className="row" style={{ gap: 6, flexWrap: "wrap", alignItems: "center", marginTop: 6 }} data-testid="mlp-activation-drag">
                <label className="small">
                  drag activation input{" "}
                  <input
                    type="range"
                    data-testid="mlp-activation-slider"
                    aria-label="Drag activation input"
                    min={curveRange ? Number(curveRange.x_min) : -6}
                    max={curveRange ? Number(curveRange.x_max) : 6}
                    step={curveRange ? Math.max(1e-4, (Number(curveRange.x_max) - Number(curveRange.x_min)) / 120) : 0.05}
                    value={dragCurrent}
                    onChange={(e) => { setDragValue(e.target.value); setDragDirty(true); }}
                    style={{ width: 220, verticalAlign: "middle", accentColor: "var(--accent)" }}
                  />
                </label>
                <label className="small">
                  x{" "}
                  <input className="input" style={{ width: 76 }} data-testid="mlp-activation-input" aria-label="Activation input value" value={dragValue} onChange={(e) => { setDragValue(e.target.value); setDragDirty(true); }} />
                </label>
                <button
                  type="button"
                  className="btn sm primary"
                  data-testid="mlp-activation-preview-btn"
                  disabled={previewLoading || busy || staleInspect || (mode === "control" && !controlPausedReady)}
                  onClick={() => {
                    const v = strictNum(dragValue);
                    if (v == null) { setPreviewError("activation input must be a finite number"); return; }
                    void previewEdit({ edit: { kind: "set", anchor: "pre_act", slot: selection.sel?.slot, token: selection.sel?.token, neuron: selection.sel?.neuron, value: v } });
                  }}
                >
                  Preview activation input
                </button>
                <span className="small faint">drag or type x; debounced isolated preview recomputes downstream values in Python.</span>
              </div>
              <div className="small faint" style={{ marginTop: 4 }}>
                argument before workspace rules {fmtCell(actBlock.selected?.argument_before_workspace_rules, 7)} · workspace argument edit effect {fmtCell(actBlock.selected?.workspace_argument_edit_effect, 7)} · derived vs captured max |err| {fmtCell(actBlock.selected?.max_abs_error_derived_vs_captured, 4)} (tol {fmtCell(actBlock.selected?.tolerance, 4)})
              </div>
              <div className="small" style={{ marginTop: 4 }}>
                supported nonlinearities: {supportedFns.join(", ")} · current requested {actBlock.requested_fn}
              </div>
            </Card>
          </div>

          <div className="grid2" style={{ gap: 14 }}>
            <Card
              title="Down projection, down column & neuron contribution"
              info="mlp"
              hint={`down_proj[token ${selInfo.token}, out_coord ${selInfo.out_coord}] = Σ act × W_down column + bias`}
            >
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="mlp-down-summary">
                <StatPill label="act[token, neuron]">{fmtCell(down.selected_neuron_contribution?.activation_post_hook, 8)}</StatPill>
                <StatPill label="W_down[out_coord, neuron]">{fmtCell(down.selected_neuron_contribution?.down_column_weight_at_out_coord, 8)}</StatPill>
                <StatPill label="signed neuron write">{fmtCell(down.selected_neuron_contribution?.signed_write_to_out_coord, 8)}</StatPill>
                <StatPill label="derived total (+bias once)">{fmtCell(down.derived_total_with_bias, 8)}</StatPill>
                <StatPill label="actual down_proj">{fmtCell(down.actual_down_proj, 8)}</StatPill>
                <StatPill label="rounding">{fmtCell(down.residual_rounding, 5)}</StatPill>
                <span className={`pill ${down.match_actual ? "ok" : "danger"}`} data-testid="mlp-down-match-pill">
                  {down.match_actual ? "sum with bias once matches actual" : "down MISMATCH"}
                </span>
                <span className={`pill ${down.matmul?.output?.match_actual ? "ok" : "warn"}`}>reused QkvEngine matmul {down.matmul?.output?.match_actual ? "matches" : "differs"}</span>
              </div>
              <div className="small faint" style={{ marginTop: 4 }}>
                {down.formula} · weight {down.weight_key} {down.weight_stored_shape?.join("×")} · bias: {down.bias?.label} · counted once true
              </div>
              <div className="label" style={{ marginTop: 8 }}>down_proj matmul term page at out_coord {selInfo.out_coord} across all {sparsity?.total_channels ?? "ff"} channels</div>
              <div className="small" data-testid="mlp-down-terms-summary">
                shown {down.matmul?.terms?.items?.length ?? 0} of {down.matmul?.terms?.total ?? 0} terms · omitted {down.matmul?.terms?.omitted_count ?? 0} · omitted contribution sum {fmtCell(down.matmul?.terms?.omitted_contribution_sum, 7)} · full sum {fmtCell(down.matmul?.terms?.full_sum_float64, 8)} · bias {down.bias?.present ? `${fmtCell(down.bias?.value_at_out_coord, 7)} once` : "absent"}
              </div>
              <div className="scroll-x" style={{ maxHeight: 190, overflow: "auto", marginTop: 4 }}>
                <table className="table small" data-testid="mlp-down-terms-table">
                  <thead><tr><th>rank</th><th>kind</th><th>channel</th><th>act</th><th>W_down</th><th>contribution</th><th>cumulative</th></tr></thead>
                  <tbody>
                    {(down.matmul?.terms?.items || []).map((it: AnyObj) => (
                      <tr key={`${it.rank}-${it.input_index ?? "bias"}`} style={{ background: it.kind === "product" && it.input_index === selInfo.neuron ? "var(--accent-soft)" : undefined }}>
                        <td className="num">{it.rank}</td><td>{it.kind}</td><td className="num">{it.input_index ?? "bias"}</td><td className="num">{fmtCell(it.x, 5)}</td><td className="num">{fmtCell(it.weight, 5)}</td><td className="num">{fmtCell(it.contribution, 7)}</td><td className="num">{fmtCell(it.cumulative_sum, 7)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="label" style={{ marginTop: 8 }}>down column W_down[:, {selInfo.neuron}] · bounded page ({down.down_column?.values?.count} of {down.down_column?.length})</div>
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                <StatPill label="column norm">{fmtCell(down.down_column?.summary?.l2_norm, 5)}</StatPill>
                <StatPill label="column max |w|">{fmtCell(down.down_column?.summary?.max_abs, 5)}</StatPill>
                <StatPill label="selected weight">{fmtCell(down.down_column?.selected_weight, 7)}</StatPill>
                <span className="pill">share of signed sum {fmtCell(down.selected_neuron_contribution?.share_of_derived_signed_sum, 4)}</span>
                <span className="pill">share of abs mass {fmtCell(down.selected_neuron_contribution?.abs_share_of_down_abs_mass, 4)}</span>
              </div>
              <div className="scroll-x" style={{ maxHeight: 150, overflow: "auto", marginTop: 4 }}>
                <table className="table small">
                  <thead><tr><th>out coord</th><th>W_down[coord, neuron]</th></tr></thead>
                  <tbody>
                    {(down.down_column?.values?.values || []).map((v: AnyObj) => (
                      <tr key={v.out_coord} style={{ background: v.out_coord === selInfo.out_coord ? "var(--accent-soft)" : undefined }}>
                        <td className="num">{v.out_coord}</td><td className="num">{fmtCell(v.value, 7)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="small faint">column page omitted {down.down_column?.values?.omitted_count} coords · {down.labels?.derived}</div>
            </Card>

            <Card
              title="Signed residual write & recomputed target logits"
              info="residual_stream"
              hint={`token #${selInfo.token} · residual coord ${selInfo.out_coord} · neuron ${selInfo.neuron}`}
            >
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="mlp-signed-write-summary">
                <StatPill label="resid_mid">{fmtCell(signed.selected_values?.resid_mid, 7)}</StatPill>
                <StatPill label="down_proj">{fmtCell(signed.selected_values?.down_proj, 7)}</StatPill>
                <StatPill label="mlp_out">{fmtCell(signed.selected_values?.mlp_out, 7)}</StatPill>
                <StatPill label="mlp_out hook">{fmtCell(signed.selected_values?.mlp_out_hook_effect, 7)}</StatPill>
                <StatPill label="mlp_add">{fmtCell(signed.selected_values?.mlp_add, 7)}</StatPill>
                <StatPill label="resid_post">{fmtCell(signed.selected_values?.resid_post, 7)}</StatPill>
                <StatPill label="resid_post hook">{fmtCell(signed.selected_values?.resid_post_hook_effect, 7)}</StatPill>
                <span className={`pill ${validation?.residual_add_matches_mlp_add ? "ok" : "danger"}`} data-testid="mlp-residual-match-pill">
                  {validation?.residual_add_matches_mlp_add ? "resid_mid + mlp_out matches mlp_add" : "residual add MISMATCH"}
                </span>
              </div>
              <div className="small faint" style={{ marginTop: 4 }}>
                {signed.equation} · derived resid_post {fmtCell(signed.selected_values?.derived_resid_mid_plus_mlp_out, 7)} · add rounding {fmtCell(signed.selected_values?.add_rounding, 5)} · mlp_add all-coord check {String(signed.mlp_add_matches_resid_mid_plus_mlp_out_all_coords)} · resid_post==mlp_add {String(signed.resid_post_matches_mlp_add)} · angle(resid_mid, mlp_out) {signed.angle_resid_mid_mlp_out?.defined ? `${fmtCell(signed.angle_resid_mid_mlp_out.angle_deg, 2)}°` : "undefined"}
              </div>
              <div className="small" style={{ marginTop: 4 }} data-testid="mlp-neuron-signed-write">
                selected neuron {selInfo.neuron} writes <b className="num">{fmtCell(signed.selected_values?.selected_neuron_signed_write_to_down_proj, 8)}</b> to down_proj coord {selInfo.out_coord} (= {fmtCell(down.selected_neuron_contribution?.activation_post_hook, 6)} × {fmtCell(down.selected_neuron_contribution?.down_column_weight_at_out_coord, 6)}). {signed.selected_values?.selected_neuron_signed_write_note}
              </div>
              <div className="label" style={{ marginTop: 8 }}>target logits at token position {logitsBlock?.position} (recomputed Python forward)</div>
              {logitsBlock?.available ? (
                <>
                  <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="mlp-target-logits">
                    <StatPill label="argmax">{logitsBlock.argmax?.id} {String(logitsBlock.argmax?.text ?? "")}</StatPill>
                    <StatPill label="logit">{fmtCell(logitsBlock.argmax?.logit, 6)}</StatPill>
                    <StatPill label="prob">{fmtCell(logitsBlock.argmax?.prob, 6)}</StatPill>
                    {logitsBlock.selected && (
                      <span className="pill accent">selected vocab {logitsBlock.selected.id} {String(logitsBlock.selected.text ?? "")} · logit {fmtCell(logitsBlock.selected.logit, 6)} · prob {fmtCell(logitsBlock.selected.prob, 6)} · rank {logitsBlock.selected.rank}</span>
                    )}
                  </div>
                  <div className="row" style={{ gap: 4, flexWrap: "wrap", marginTop: 6 }}>
                    {(logitsBlock.top || []).map((t: AnyObj) => (
                      <span key={t.id} className="pill small">#{t.rank} {t.id} {String(t.text ?? "")} · logit {fmtCell(t.logit, 4)} · p {fmtCell(t.prob, 4)}</span>
                    ))}
                  </div>
                </>
              ) : <span className="faint small">Target logits unavailable.</span>}
              {measured && (
                <div className="col" style={{ gap: 4, marginTop: 8 }} data-testid="mlp-measured-effect">
                  <b className="small">Measured intervention effect · {measured.active ? "isolated workspace active" : "no workspace rule active"}</b>
                  <div className="small faint">{measured.labels?.weight_vs_contribution_vs_effect}</div>
                  <div className="row" style={{ gap: 5, flexWrap: "wrap" }}>
                    <StatPill label="Δ argument">{fmtCell(measured.diff?.gate_argument?.delta, 7)}</StatPill>
                    <StatPill label="Δ activation">{fmtCell(measured.diff?.activation_output?.delta, 7)}</StatPill>
                    <StatPill label="Δ product">{fmtCell(measured.diff?.product?.delta, 7)}</StatPill>
                    <StatPill label="Δ post-hook act">{fmtCell(measured.diff?.post_hook_act?.delta, 7)}</StatPill>
                    <StatPill label="Δ down coord">{fmtCell(measured.diff?.down_proj_coord?.delta, 7)}</StatPill>
                    <StatPill label="Δ resid_post coord">{fmtCell(measured.diff?.resid_post_coord?.delta, 7)}</StatPill>
                    <StatPill label="Δ logit">{fmtCell(logitsCmp?.delta_logit, 6)}</StatPill>
                    <StatPill label="Δ prob">{fmtCell(logitsCmp?.delta_prob, 6)}</StatPill>
                    <StatPill label="max |Δ logit|">{fmtCell(logitsCmp?.max_abs_logit_delta, 6)}</StatPill>
                    <StatPill label="KL">{fmtCell(logitsCmp?.kl_before_to_after, 6)}</StatPill>
                    {logitsCmp?.argmax_changed && <span className="pill warn">argmax changed {logitsCmp?.argmax_before?.id} → {logitsCmp?.argmax_after?.id}</span>}
                  </div>
                </div>
              )}
            </Card>
          </div>

          <div className="grid2" style={{ gap: 14 }}>
            <Card
              title="Neuron distribution across tokens, saturation & sparsity"
              info="neuron"
              hint={`neuron ${selInfo.neuron} · L${selInfo.layer} · ${dist.tokens_total} tokens · page ${dist.page?.start}..${(dist.page?.end ?? 0) - 1}`}
            >
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="mlp-distribution-summary">
                <StatPill label="gate signs + / − / 0">{dist.summary?.gate_signs ? `${dist.summary.gate_signs.positive} / ${dist.summary.gate_signs.negative} / ${dist.summary.gate_signs.zero}` : "plain (no gate)"}</StatPill>
                <StatPill label="saturated">{dist.summary?.saturated_count}/{dist.tokens_total} = {fmtCell(dist.summary?.saturated_fraction, 4)}</StatPill>
                <StatPill label="act mean">{fmtCell(dist.summary?.act_mean, 6)}</StatPill>
                <StatPill label="act range">[{fmtCell(dist.summary?.act_min, 5)}, {fmtCell(dist.summary?.act_max, 5)}]</StatPill>
                <StatPill label="Σ |act|">{fmtCell(dist.summary?.act_abs_sum, 6)}</StatPill>
                <StatPill label="Σ signed contrib">{fmtCell(dist.summary?.signed_contribution_sum_to_out_coord, 7)}</StatPill>
                <StatPill label="Σ |contrib|">{fmtCell(dist.summary?.abs_contribution_mass, 7)}</StatPill>
                {dist.summary?.gate_signs?.selected_token_negative && <span className="pill warn">selected token has negative gate</span>}
              </div>
              <div className="scroll-x" style={{ maxHeight: 250, overflow: "auto", marginTop: 6 }}>
                <table className="table small" data-testid="mlp-distribution-table">
                  <thead>
                    <tr><th>token</th><th>gate / argument</th><th>up</th><th>activation</th><th>product</th><th>post-hook act</th><th>act hook Δ</th><th>deriv</th><th>sat</th><th>signed write</th></tr>
                  </thead>
                  <tbody>
                    {(dist.rows || []).map((r: AnyObj) => (
                      <tr key={r.token} data-testid={`mlp-dist-token-${r.token}`} onClick={() => pickToken(r.token)} style={{ cursor: "pointer", background: r.selected ? "var(--accent-soft)" : undefined }}>
                        <td className="num">#{r.token} <span className="faint">{String(r.token_text ?? "").slice(0, 8)}</span></td>
                        <td className="num">{r.gate == null ? fmtCell(r.argument, 6) : `${fmtCell(r.gate, 6)} (arg ${fmtCell(r.argument, 6)})`}</td>
                        <td className="num">{fmtCell(r.up, 6)}</td>
                        <td className="num">{fmtCell(r.gate_activation, 6)}</td>
                        <td className="num">{fmtCell(r.product, 6)}</td>
                        <td className="num">{fmtCell(r.act, 6)}</td>
                        <td className="num">{fmtCell(r.act_hook_effect, 5)}</td>
                        <td className="num">{fmtCell(r.derivative, 4)}</td>
                        <td><span className={`pill ${r.saturated ? "warn" : "ok"}`}>{r.saturated ? "sat" : "active"}</span></td>
                        <td className="num" style={{ color: Number(r.signed_contribution_to_out_coord) < 0 ? "var(--accent)" : undefined }}>{fmtCell(r.signed_contribution_to_out_coord, 7)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="small faint" style={{ marginTop: 4 }}>
                omitted page tokens {dist.omitted?.token_count} · omitted |act| mass {fmtCell(dist.omitted?.abs_act_mass, 6)} · omitted |signed contrib| mass {fmtCell(dist.omitted?.abs_signed_contribution_mass, 7)}. {dist.labels?.bounded}
              </div>
              <div className="col" style={{ gap: 4, marginTop: 8 }} data-testid="mlp-sparsity-block">
                <b className="small">Sparsity definition · {sparsity.scope}</b>
                <div className="small">{sparsity.definition} · threshold <b className="num">{fmtCell(sparsity.threshold, 5)}</b></div>
                <div className="row" style={{ gap: 5, flexWrap: "wrap" }}>
                  <StatPill label="active">{sparsity.active_count}/{sparsity.total_channels}</StatPill>
                  <StatPill label="sparse fraction">{fmtCell(sparsity.sparse_fraction, 5)}</StatPill>
                  <StatPill label="exact zero">{sparsity.exact_zero_count}/{sparsity.total_channels} = {fmtCell(sparsity.exact_zero_fraction, 5)}</StatPill>
                  <StatPill label="max |act|">{fmtCell(sparsity.max_abs_act, 6)}</StatPill>
                  <StatPill label="act L1">{fmtCell(sparsity.act_l1, 6)}</StatPill>
                </div>
                <div className="faint small">{sparsity.labels?.definition}</div>
              </div>
            </Card>

            <Card
              title="Rankings · magnitude vs signed contribution"
              info="neuron"
              hint={`token #${selInfo.token} · out coord ${selInfo.out_coord} · top ${selInfo.top_n ?? topN} + selected neuron always shown`}
            >
              <div className="grid2" style={{ gap: 10 }}>
                <div className="col" style={{ gap: 4 }} data-testid="mlp-ranking-magnitude">
                  <b className="small">By |post-hook act| (magnitude)</b>
                  <div className="small faint">selected rank {rankings.magnitude?.selected_rank} of {rankings.magnitude?.total_count} · omitted {rankings.magnitude?.omitted_count} · omitted |act| mass {fmtCell(rankings.magnitude?.omitted_abs_mass, 6)}</div>
                  <div className="scroll-x" style={{ maxHeight: 250, overflow: "auto" }}>
                    <table className="table small">
                      <thead><tr><th>rank</th><th>neuron</th><th>|act|</th><th>act</th><th>signed contrib</th></tr></thead>
                      <tbody>
                        {(rankings.magnitude?.items || []).map((it: AnyObj) => (
                          <tr key={it.neuron} onClick={() => pickNeuron(it.neuron)} style={{ cursor: "pointer", background: it.selected ? "var(--accent-soft)" : undefined }}>
                            <td className="num">{it.rank}</td><td className="num">{it.neuron}{it.selected ? " ●" : ""}</td><td className="num">{fmtCell(it.magnitude_abs_act, 6)}</td><td className="num">{fmtCell(it.post_hook_act, 6)}</td><td className="num">{fmtCell(it.signed_contribution, 7)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  {rankings.magnitude?.remainder_bucket && (
                    <div className="small faint">remainder bucket: {rankings.magnitude.remainder_bucket.count} channels · |act| mass {fmtCell(rankings.magnitude.remainder_bucket.abs_act_mass, 6)} · signed {fmtCell(rankings.magnitude.remainder_bucket.signed_contribution, 7)}</div>
                  )}
                </div>
                <div className="col" style={{ gap: 4 }} data-testid="mlp-ranking-signed">
                  <b className="small">By |signed contribution| (act × down column)</b>
                  <div className="small faint">selected rank {rankings.signed_contribution?.selected_rank} of {rankings.signed_contribution?.total_count} · omitted {rankings.signed_contribution?.omitted_count} · omitted |contrib| mass {fmtCell(rankings.signed_contribution?.omitted_abs_mass, 7)} · omitted signed sum {fmtCell(rankings.signed_contribution?.omitted_signed_contribution_sum, 7)}</div>
                  <div className="scroll-x" style={{ maxHeight: 250, overflow: "auto" }}>
                    <table className="table small">
                      <thead><tr><th>rank</th><th>neuron</th><th>signed contrib</th><th>W_down[out,n]</th><th>mag row</th></tr></thead>
                      <tbody>
                        {(rankings.signed_contribution?.items || []).map((it: AnyObj) => (
                          <tr key={it.neuron} onClick={() => pickNeuron(it.neuron)} style={{ cursor: "pointer", background: it.selected ? "var(--accent-soft)" : undefined }}>
                            <td className="num">{it.rank}</td><td className="num">{it.neuron}{it.selected ? " ●" : ""}</td><td className="num" style={{ color: Number(it.signed_contribution) < 0 ? "var(--accent)" : undefined }}>{fmtCell(it.signed_contribution, 7)}</td><td className="num">{fmtCell(it.down_column_weight_at_out_coord, 6)}</td><td className="num">{it.rank_magnitude}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  {rankings.signed_contribution?.remainder_bucket && (
                    <div className="small faint">remainder bucket: {rankings.signed_contribution.remainder_bucket.count} channels · |contrib| mass {fmtCell(rankings.signed_contribution.remainder_bucket.abs_contribution_mass, 7)} · signed {fmtCell(rankings.signed_contribution.remainder_bucket.signed_contribution, 7)}</div>
                  )}
                </div>
              </div>
              <div className="small" style={{ marginTop: 6 }} data-testid="mlp-ranking-comparison">
                top magnitude #{rankings.comparison?.top1_magnitude_neuron} vs top signed #{rankings.comparison?.top1_signed_contribution_neuron} · same top1 {String(rankings.comparison?.top1_same)} · selected rank magnitude {rankings.comparison?.selected_rank_magnitude} / signed {rankings.comparison?.selected_rank_signed_contribution} (gap {rankings.comparison?.selected_rank_gap_signed_minus_magnitude}). {rankings.comparison?.note}
              </div>
              <div className="label" style={{ marginTop: 8 }}>tiled reduction across channels (tile size {tile.tile_size} · {tile.total_tiles} tiles)</div>
              <div className="row" style={{ gap: 5, flexWrap: "wrap" }} data-testid="mlp-tiled-summary">
                <StatPill label="tile sum">{fmtCell(tile.tile_sum, 8)}</StatPill>
                <StatPill label="full sum">{fmtCell(tile.full_sum, 8)}</StatPill>
                <StatPill label="tiles shown">{tile.tiles_shown}/{tile.total_tiles}</StatPill>
                <StatPill label="omitted tiles">{tile.omitted_tile_count}</StatPill>
                <StatPill label="omitted tile signed">{fmtCell(tile.omitted_tile_signed_contribution, 7)}</StatPill>
                <StatPill label="omitted tile |contrib|">{fmtCell(tile.omitted_tile_abs_contribution_mass, 7)}</StatPill>
                <span className={`pill ${tile.matches_full ? "ok" : "danger"}`}>{tile.matches_full ? "tiles match full sum" : "tile MISMATCH"}</span>
              </div>
              <details className="explain" style={{ marginTop: 4 }}>
                <summary>tile page ({tile.tiles_shown} shown)</summary>
                <div className="scroll-x" style={{ maxHeight: 150, overflow: "auto" }}>
                  <table className="table small">
                    <thead><tr><th>tile</th><th>channels</th><th>partial signed</th><th>partial |contrib|</th><th>partial |act|</th><th>cumulative</th></tr></thead>
                    <tbody>
                      {(tile.tiles || []).map((t: AnyObj) => (
                        <tr key={t.tile}><td className="num">{t.tile}</td><td className="mono">[{t.start},{t.end})</td><td className="num">{fmtCell(t.partial_signed_contribution, 7)}</td><td className="num">{fmtCell(t.partial_abs_contribution_mass, 7)}</td><td className="num">{fmtCell(t.partial_abs_act_mass, 6)}</td><td className="num">{fmtCell(t.cumulative_signed_contribution, 7)}</td></tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </details>
              <div className="small faint">{tile.reduction_order}</div>
            </Card>
          </div>

          <div className="grid2" style={{ gap: 14 }}>
            <Card
              title="Reconstruct whole block from neuron writes (all coords checked)"
              info="mlp"
              hint={`${recon.channels_summed} neuron writes → down_proj[token ${selInfo.token}, :] · displayed coords ${recon.displayed_coords?.offset}..${(recon.displayed_coords?.offset ?? 0) + (recon.displayed_coords?.shown ?? 0) - 1} of ${recon.hidden_size}`}
            >
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="mlp-reconstruction-summary">
                <StatPill label="max |reconstruction error| all coords">{fmtCell(recon.max_abs_reconstruction_error, 6)}</StatPill>
                <StatPill label="tolerance">{fmtCell(recon.tolerance, 5)}</StatPill>
                <StatPill label="bias">{recon.bias_present ? `${recon.bias_key} once` : "absent (0)"}</StatPill>
                <span className={`pill ${recon.matches_captured_down_proj ? "ok" : "danger"}`} data-testid="mlp-reconstruction-match-pill">
                  {recon.matches_captured_down_proj ? "all hidden coords match captured down_proj" : "reconstruction MISMATCH"}
                </span>
                <span className={`pill ${recon.mlp_out_matches_down_proj ? "ok" : "warn"}`}>mlp_out==down_proj {String(recon.mlp_out_matches_down_proj)}</span>
                <span className={`pill ${recon.residual_add_matches_all_coords ? "ok" : "danger"}`}>residual add all coords {recon.residual_add_matches_all_coords ? "matches" : "MISMATCH"}</span>
                <span className={`pill ${recon.resid_post_matches_mlp_add ? "ok" : "warn"}`}>resid_post==mlp_add {String(recon.resid_post_matches_mlp_add)}</span>
              </div>
              <div className="small faint" style={{ marginTop: 4 }}>{recon.formula} · {recon.tiled_accumulation?.note}</div>
              <div className="label" style={{ marginTop: 8 }}>bounded coordinate slice ({recon.displayed_coords?.shown} shown · {recon.displayed_coords?.omitted_from_display} omitted from display; full-vector error checked server-side)</div>
              <div className="scroll-x" style={{ maxHeight: 240, overflow: "auto" }}>
                <table className="table small" data-testid="mlp-reconstruction-table">
                  <thead><tr><th>coord</th><th>reconstructed</th><th>actual down_proj</th><th>residual err</th><th>mlp_out</th><th>mlp_out hook</th><th>resid_mid</th><th>mlp_add</th><th>resid_post</th></tr></thead>
                  <tbody>
                    {(recon.coords || []).map((c: AnyObj) => (
                      <tr key={c.out_coord} style={{ background: c.selected ? "var(--accent-soft)" : undefined }}>
                        <td className="num">{c.out_coord}{c.selected ? " ●" : ""}</td>
                        <td className="num">{fmtCell(c.reconstructed_from_neurons, 7)}</td>
                        <td className="num">{fmtCell(c.actual_down_proj, 7)}</td>
                        <td className="num">{fmtCell(c.reconstruction_residual, 5)}</td>
                        <td className="num">{fmtCell(c.neuron_write, 7)}</td>
                        <td className="num">{fmtCell(c.mlp_out_hook_effect, 5)}</td>
                        <td className="num">{fmtCell(c.resid_mid, 7)}</td>
                        <td className="num">{fmtCell(c.mlp_add, 7)}</td>
                        <td className="num">{fmtCell(c.resid_post, 7)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>

            <Card
              title="Gated vs plain MLP formula by capability"
              info="swiglu"
              hint={`current ${formulaCmp.current_formula} · gated ${gatedSupported ? "capable" : "absent"} · plain ${plainSupported ? "capable" : "unavailable"}`}
            >
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="mlp-formula-capabilities">
                <span className={`pill ${gatedSupported ? "ok" : "warn"}`}>gated: {gatedSupported ? "supported" : `missing ${JSON.stringify(formulaCmp.capabilities?.gated?.missing || [])}`}</span>
                <span className={`pill ${plainSupported ? "ok" : "warn"}`}>plain: {plainSupported ? "supported" : `missing ${JSON.stringify(formulaCmp.capabilities?.plain?.missing || [])}`}</span>
                <span className="pill">gate_proj {formulaCmp.capabilities?.gate_present ? "present" : "absent"}</span>
                <span className="pill">up_proj {formulaCmp.capabilities?.up_present ? "present" : "absent"}</span>
                <span className="pill">down_proj {formulaCmp.capabilities?.down_present ? "present" : "absent"}</span>
                <span className="pill">down bias once {String(formulaCmp.down_bias_included_once)}</span>
              </div>
              <div className="scroll-x"><table className="table small" style={{ marginTop: 8 }} data-testid="mlp-formula-table">
                <thead>
                  <tr><th>formula</th><th>capability</th><th>activation at neuron {selInfo.neuron}</th><th>out coord {selInfo.out_coord} contribution</th><th>output (+bias once)</th><th>source</th></tr>
                </thead>
                <tbody>
                  <tr style={{ background: formulaCmp.current_formula === "gated" ? "var(--accent-soft)" : undefined }}>
                    <td><b>gated</b> · act(gate) × up</td>
                    <td>{formulaCmp.gated?.available ? "available" : `unavailable (${formulaCmp.gated?.reason || "unsupported"})`}</td>
                    <td className="num">{fmtCell(formulaCmp.gated?.activation_at_selected_neuron, 7)}</td>
                    <td className="num">{fmtCell(formulaCmp.gated?.out_coord_contribution, 7)}</td>
                    <td className="num">{fmtCell(formulaCmp.gated?.out_coord_output_with_bias, 7)}</td>
                    <td className="small muted">{formulaCmp.gated?.source || "—"}</td>
                  </tr>
                  <tr style={{ background: formulaCmp.current_formula === "plain" ? "var(--accent-soft)" : undefined }}>
                    <td><b>plain</b> · act(up)</td>
                    <td>{formulaCmp.plain?.available ? "available" : `unavailable (${formulaCmp.plain?.reason || "unsupported"})`}</td>
                    <td className="num">{fmtCell(formulaCmp.plain?.activation_at_selected_neuron, 7)}</td>
                    <td className="num">{fmtCell(formulaCmp.plain?.out_coord_contribution, 7)}</td>
                    <td className="num">{fmtCell(formulaCmp.plain?.out_coord_output_with_bias, 7)}</td>
                    <td className="small faint">{formulaCmp.plain?.source || "—"}</td>
                  </tr>
                </tbody>
              </table></div>
              <div className="small" style={{ marginTop: 6 }} data-testid="mlp-formula-diff">
                {formulaCmp.difference_plain_minus_gated ? (
                  <>
                    plain − gated: Δ activation {fmtCell(formulaCmp.difference_plain_minus_gated.activation_plain_minus_gated?.delta, 7)} · Δ contribution {fmtCell(formulaCmp.difference_plain_minus_gated.out_coord_contribution_plain_minus_gated?.delta, 7)} · Δ output {fmtCell(formulaCmp.difference_plain_minus_gated.out_coord_output_plain_minus_gated?.delta, 7)}.{" "}
                  </>
                ) : <span>formula difference unavailable because one formula is unsupported by capability. </span>}
                <span className="faint">{formulaCmp.labels?.by_capability} {formulaCmp.labels?.derived}</span>
              </div>
              <div className="small faint" style={{ marginTop: 4 }}>
                Use an isolated formula edit below to recompute the full forward under the alternate formula. {currentFormula === "plain" ? "Current plain formula is selected by capability/override." : "Current gated formula is active."}
              </div>
            </Card>
          </div>

          <div className="grid2" style={{ gap: 14 }}>
            <Card
              title="Isolated MLP workspace · zero · set · clamp · scale · patch · nonlinearity · formula"
              info="zero_ablation"
              hint={`isolated workspace · rev ${workspaceRev} · ${entries.length} virtual rule(s)`}
            >
              <div className="row" style={{ gap: 6, flexWrap: "wrap", alignItems: "flex-end" }} data-testid="mlp-edit-controls">
                <label className="small">
                  kind{" "}
                  <select className="input" data-testid="mlp-edit-kind" aria-label="MLP edit kind" value={editKind} onChange={(e) => setEditKind(e.target.value as EditKind)}>
                    <option value="zero">zero</option>
                    <option value="set">set value / drag input</option>
                    <option value="rescale">rescale</option>
                    <option value="clamp">clamp</option>
                    <option value="patch">patch vector / source</option>
                    <option value="mean">mean replacement</option>
                    <option value="nonlinearity">change nonlinearity</option>
                    <option value="formula">change formula</option>
                  </select>
                </label>
                {editKind === "nonlinearity" ? (
                  <label className="small">
                    nonlinearity{" "}
                    <select className="input" data-testid="mlp-edit-actfn" aria-label="Isolated nonlinearity" value={editActFn} onChange={(e) => setEditActFn(e.target.value)}>
                      {supportedFns.map((fn) => <option key={fn} value={fn}>{fn}</option>)}
                    </select>
                  </label>
                ) : editKind === "formula" ? (
                  <label className="small">
                    formula{" "}
                    <select className="input" data-testid="mlp-edit-formula" aria-label="Isolated MLP formula" value={editFormula} onChange={(e) => setEditFormula(e.target.value)}>
                      <option value="plain" disabled={!plainSupported}>plain · act(up)</option>
                      <option value="gated" disabled={!gatedSupported}>gated · act(gate)×up</option>
                    </select>
                  </label>
                ) : (
                  <>
                    <label className="small">
                      anchor{" "}
                      <select className="input" data-testid="mlp-edit-anchor" aria-label="MLP edit anchor" value={editAnchor} onChange={(e) => setEditAnchor(e.target.value as any)}>
                        <option value="act">act · post-hook channel</option>
                        <option value="pre_act">activation input (gate/up pre-act)</option>
                        <option value="gate" disabled={!gatedSupported || currentFormula !== "gated"}>gate_proj output</option>
                        <option value="up">up_proj output</option>
                      </select>
                    </label>
                    <label className="small">
                      slot{" "}
                      <input className="input" style={{ width: 40 }} data-testid="mlp-edit-slot" aria-label="Edit slot" value={editSlot} onChange={(e) => setEditSlot(e.target.value)} />
                    </label>
                    <label className="small">
                      token{" "}
                      <input className="input" style={{ width: 46 }} data-testid="mlp-edit-token" aria-label="Edit target token" value={editToken} onChange={(e) => setEditToken(e.target.value)} />
                    </label>
                    <label className="small">
                      neuron / channels{" "}
                      <input className="input" style={{ width: 58 }} data-testid="mlp-edit-neuron" aria-label="Edit neuron" value={editNeuron} onChange={(e) => setEditNeuron(e.target.value)} />
                      <input className="input" style={{ width: 78, marginLeft: 4 }} data-testid="mlp-edit-neurons" aria-label="Edit neurons list" placeholder="list (overrides)" value={editNeurons} onChange={(e) => setEditNeurons(e.target.value)} />
                    </label>
                    {editKind === "rescale" && (
                      <label className="small">
                        factor{" "}
                        <input className="input" style={{ width: 64 }} data-testid="mlp-edit-factor" aria-label="Rescale factor" value={editFactor} onChange={(e) => setEditFactor(e.target.value)} />
                      </label>
                    )}
                    {editKind === "set" && (
                      <label className="small">
                        value{" "}
                        <input className="input" style={{ width: 68 }} data-testid="mlp-edit-value" aria-label="Set value" value={editValue} onChange={(e) => setEditValue(e.target.value)} />
                      </label>
                    )}
                    {editKind === "clamp" && (
                      <>
                        <label className="small">
                          min{" "}
                          <input className="input" style={{ width: 64 }} data-testid="mlp-edit-min" aria-label="Clamp min" value={editMin} onChange={(e) => setEditMin(e.target.value)} />
                        </label>
                        <label className="small">
                          max{" "}
                          <input className="input" style={{ width: 64 }} data-testid="mlp-edit-max" aria-label="Clamp max" value={editMax} onChange={(e) => setEditMax(e.target.value)} />
                        </label>
                      </>
                    )}
                    {editKind === "mean" && (
                      <label className="small">
                        source positions{" "}
                        <input className="input" style={{ width: 82 }} data-testid="mlp-edit-source-positions" aria-label="Mean source positions" placeholder="all" value={editSourcePositions} onChange={(e) => setEditSourcePositions(e.target.value)} />
                      </label>
                    )}
                    {editKind === "patch" && (
                      <>
                        <label className="small">
                          source token{" "}
                          <input className="input" style={{ width: 46 }} data-testid="mlp-edit-source-token" aria-label="Patch source token" value={editSourceToken} onChange={(e) => setEditSourceToken(e.target.value)} />
                        </label>
                        <label className="small">
                          source channels{" "}
                          <input className="input" style={{ width: 66 }} data-testid="mlp-edit-source-neurons" aria-label="Patch source channels" placeholder="same" value={editSourceNeurons} onChange={(e) => setEditSourceNeurons(e.target.value)} />
                        </label>
                        <label className="small">
                          or vector{" "}
                          <input className="input" style={{ width: 90 }} data-testid="mlp-edit-vector" aria-label="Patch explicit vector" placeholder="v1,v2,…" value={editVector} onChange={(e) => setEditVector(e.target.value)} />
                        </label>
                      </>
                    )}
                  </>
                )}
                <button type="button" className="btn sm ghost" data-testid="mlp-edit-copy-selection" onClick={copySelectionToEdit} title="Copy inspected slot, token and neuron into the edit target">
                  use selected target
                </button>
                <button type="button" className="btn sm primary" data-testid="mlp-preview-btn" disabled={previewLoading || busy || staleInspect || (mode === "control" && !controlPausedReady)} onClick={() => void previewEdit()}>
                  {previewLoading ? "Previewing…" : "Preview edit"}
                </button>
                <button type="button" className="btn sm" data-testid="mlp-apply-btn" disabled={busy || !preview?.edit || staleInspect || (mode === "control" && !controlPausedReady)} onClick={() => void runCommand("edit")}>Apply isolated</button>
                <button type="button" className="btn sm" data-testid="mlp-undo-btn" disabled={busy || !entries.length} onClick={() => void runCommand("undo")}>Undo</button>
                <button type="button" className="btn sm" data-testid="mlp-reset-btn" disabled={busy || !entries.length} onClick={() => void runCommand("reset")}>Reset</button>
              </div>
              <div className="small" style={{ marginTop: 6 }}>
                Target axes: <b>{editKind === "nonlinearity" ? "act_fn knob (all slots)" : editKind === "formula" ? "mlp_formula knob (all slots)" : editAnchor === "act" ? "post-hook act[token, ff]" : editAnchor === "pre_act" ? "activation input (gate_proj/up_proj output before nonlinearity)" : editAnchor === "gate" ? "gate_proj output[token, ff]" : "up_proj output[token, ff]"}</b>.
                Source axes are explicit: mean over named token positions; patch from named source token/channels or an explicit finite vector; nonlinearity/formula from supported capabilities.
              </div>
              <div className="faint small" style={{ marginTop: 3 }}>
                Candidate captures recompute a fresh full forward with full logits; live session/model/cache/interventions stay untouched. Each applied rule is added chronologically and reported with target/source axes.
              </div>
              {previewError && <div className="dbg-alert dbg-alert-error" role="alert" data-testid="mlp-preview-error"><strong>Preview rejected</strong><span>{previewError}</span></div>}
              {error && <div className="dbg-alert dbg-alert-error" role="alert" data-testid="mlp-command-error"><strong>Command rejected</strong><span>{error}</span></div>}
              {notice && <div className="dbg-alert" role="status" data-testid="mlp-notice">{notice}</div>}
              {preview && (
                <div className="col" style={{ gap: 6, marginTop: 8 }} data-testid="mlp-preview-result">
                  <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                    <span className="pill accent">{preview.edit?.label || preview.change?.label}</span>
                    <span className="pill">stage: {preview.edit?.stage}</span>
                    <StatPill label="selected post-hook act">{fmtCell(preview.focus?.target_value_before, 8)} → {fmtCell(preview.focus?.target_value_after, 8)}</StatPill>
                    <StatPill label="Δ act">{fmtCell(preview.focus?.target_delta, 8)}</StatPill>
                    <StatPill label="down coord">{fmtCell(preview.focus?.down_proj_coord_before, 8)} → {fmtCell(preview.focus?.down_proj_coord_after, 8)}</StatPill>
                    <span className={`pill ${preview.validation?.matches ? "ok" : "danger"}`}>derived checks after: {preview.validation?.matches ? "match capture" : "MISMATCH"}</span>
                    {pred?.available && (
                      <span className={`pill ${pred.matches_measured ? "ok" : "warn"}`} data-testid="mlp-prediction-match">
                        prediction {pred.matches_measured ? "matches measured" : "differs from measured"}
                      </span>
                    )}
                  </div>
                  <div className="small mono" data-testid="mlp-preview-axes">
                    <b>target axes</b> {JSON.stringify(preview.edit?.target_axes)} · <b>source axes</b> {JSON.stringify(preview.edit?.source_axes)}
                  </div>
                  <div className="row" style={{ gap: 5, flexWrap: "wrap" }}>
                    <StatPill label="Δ gate/argument">{fmtCell(preview.diff?.gate_argument?.delta, 7)}</StatPill>
                    <StatPill label="Δ up">{fmtCell(preview.diff?.up?.delta, 7)}</StatPill>
                    <StatPill label="Δ activation">{fmtCell(preview.diff?.activation_output?.delta, 7)}</StatPill>
                    <StatPill label="Δ product">{fmtCell(preview.diff?.product?.delta, 7)}</StatPill>
                    <StatPill label="Δ post-hook act">{fmtCell(preview.diff?.post_hook_act?.delta, 7)}</StatPill>
                    <StatPill label="Δ down coord">{fmtCell(preview.diff?.down_proj_coord?.delta, 7)}</StatPill>
                    <StatPill label="Δ mlp_out coord">{fmtCell(preview.diff?.mlp_out_coord?.delta, 7)}</StatPill>
                    <StatPill label="Δ resid_post coord">{fmtCell(preview.diff?.resid_post_coord?.delta, 7)}</StatPill>
                    <StatPill label="Δ logit">{fmtCell(previewMeasured?.logits?.delta_logit, 6)}</StatPill>
                    <StatPill label="Δ prob">{fmtCell(previewMeasured?.logits?.delta_prob, 6)}</StatPill>
                    <StatPill label="max |Δ logit|">{fmtCell(previewMeasured?.logits?.max_abs_logit_delta, 6)}</StatPill>
                    <StatPill label="KL">{fmtCell(previewMeasured?.logits?.kl_before_to_after, 6)}</StatPill>
                  </div>
                  {pred?.available ? (
                    <div className="small" data-testid="mlp-prediction-detail">
                      <b>prediction</b> {pred.coordinate} · predicted Δ act {fmtCell(pred.delta_predicted, 8)} vs measured {fmtCell(pred.delta_measured, 8)} (matches {String(pred.act_coordinate_matches)}) · predicted Δ down {fmtCell(pred.down_projection?.delta_predicted, 8)} vs measured {fmtCell(pred.down_projection?.delta_measured, 8)} (matches {String(pred.down_projection?.matches_measured)}) · full-vector max error {fmtCell(pred.down_projection?.full_vector_max_abs_error, 6)} (tol {fmtCell(pred.down_projection?.full_vector_tolerance, 6)}).
                      {pred.down_projection?.down_column_weight != null && (
                        <> down column weight W_down[{selInfo.out_coord},{pred.target_neurons?.[0]}] = {fmtCell(pred.down_projection.down_column_weight, 8)} · before activation {fmtCell(pred.down_projection.before_activation, 8)}{pred.down_projection.zero_channel_relation ? ` · ${pred.down_projection.zero_channel_relation}` : ""}.</>
                      )}
                      {pred.down_projection?.per_channel?.length > 1 && (
                        <div className="faint small">per-channel predicted deltas: {pred.down_projection.per_channel.map((c: AnyObj) => `n${c.neuron}: ${fmtCell(c.predicted_down_delta_at_out_coord, 6)}`).join(" · ")}</div>
                      )}
                    </div>
                  ) : (
                    <div className="small faint" data-testid="mlp-prediction-detail">no closed-form local prediction: {pred?.reason || "—"} · {pred?.note}</div>
                  )}
                  <div className="small faint">{preview.edit?.description}</div>
                  <div className="small faint">{previewMeasured?.labels?.measured_effect}</div>
                </div>
              )}
              {entries.length > 0 && (
                <div className="small" style={{ marginTop: 6 }} data-testid="mlp-workspace-entries">
                  <b>isolated workspace rules:</b>{" "}
                  {entries.map((e: AnyObj) => (
                    <span key={e.id} className="pill" style={{ marginRight: 4 }} title={JSON.stringify({ target_axes: e.target_axes, source_axes: e.source_axes })}>
                      {e.label}{e.id ? ` · ${e.id}` : ""}
                    </span>
                  ))}
                </div>
              )}
            </Card>

            <Card
              title="Interventions, labels & validation"
              info="neuron"
              hint={`slot ${selInfo.slot} · layer ${selInfo.layer} · workspace rules ${data.interventions?.workspace_rules?.length ?? 0}`}
            >
              <div className="col" style={{ gap: 5 }} data-testid="mlp-interventions">
                <b className="small">Live session interventions matching this slot/layer/neuron</b>
                <div className="small">
                  {(data.interventions?.live_matching || []).length === 0 ? "none" : (data.interventions.live_matching as AnyObj[]).map((iv: AnyObj, i: number) => (
                    <span key={i} className="pill" style={{ marginRight: 3 }}>{iv.type} · {iv.source} · {iv.mode ?? "—"} · {iv.value ?? iv.factor ?? ""}</span>
                  ))}
                </div>
                <b className="small">Isolated workspace rules</b>
                <div className="small">
                  {(data.interventions?.workspace_rules || []).length === 0 ? "none" : (data.interventions.workspace_rules as AnyObj[]).map((r: AnyObj, i: number) => (
                    <span key={i} className={`pill ${r.active ? "accent" : "warn"}`} style={{ marginRight: 3 }} title={JSON.stringify(r.target_axes)}>
                      {r.label}{r.active ? "" : " (inactive)"} · tensor {r.applied_count ?? 0}{r.applied_as_knob ? " · knob active" : ""}
                    </span>
                  ))}
                </div>
                <div className="small faint">{data.interventions?.stage}</div>
              </div>
              <div className="col" style={{ gap: 4, marginTop: 8 }} data-testid="mlp-validation-details">
                <b className="small">Derived checks vs captured forward boundaries</b>
                <div className="row" style={{ gap: 5, flexWrap: "wrap" }}>
                  {[
                    ["gate matmul", validation?.gate_matmul_matches_capture],
                    ["up matmul", validation?.up_matmul_matches_capture],
                    ["down matmul", validation?.down_matmul_matches_capture],
                    ["activation", validation?.activation_matches_captured_gate_activation],
                    ["product", validation?.product_matches_captured_mlp_product],
                    ["down sum+bias", validation?.down_projection_matches_signed_sum_with_bias],
                    ["block recon", validation?.down_reconstruction_matches_all_coords],
                    ["residual add", validation?.residual_add_matches_mlp_add],
                    ["resid_post==mlp_add", validation?.resid_post_matches_mlp_add],
                    ["tiles=full", validation?.tiled_reduction_matches_full_sum],
                    ["formula current", validation?.formula_comparison_current_consistent],
                  ].map(([label, ok]) => (
                    <span key={String(label)} className={`pill ${ok ? "ok" : "danger"}`}>{String(label)} {ok ? "✓" : "✗"}</span>
                  ))}
                </div>
                <div className="small faint">{validation?.labels?.derived}</div>
                <div className="small faint">{data.labels?.authoritative}</div>
                <div className="small faint">{data.labels?.revision_binding}</div>
              </div>
              <details className="explain" style={{ marginTop: 8 }}>
                <summary>labels · weights vs contributions vs measured effects · omitted mass</summary>
                <div className="small faint">{data.labels?.derived}</div>
                <div className="small faint">{data.labels?.omitted_mass}</div>
                <div className="small faint">{data.labels?.weight_contribution_effect?.weight} · {data.labels?.weight_contribution_effect?.contribution} · {data.labels?.weight_contribution_effect?.measured_effect}</div>
              </details>
            </Card>
          </div>

          {warnings.length > 0 && (
            <div className="col" style={{ gap: 5 }}>
              {warnings.map((w, i) => (
                <div key={i} className="dbg-alert dbg-alert-info" role="status" data-testid="mlp-warning">
                  <span>{w}</span>
                </div>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  );
}
