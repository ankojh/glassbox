import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { useLab } from "../store";
import { Card } from "../components/ui";
import { controlApi } from "../control";
import { refreshStatus } from "../debug/controller";

type Mode = "v1" | "control";
type AnyObj = Record<string, any>;
type EditKind = "zero" | "mean" | "rescale" | "isolate" | "patch";

let mixCmdSeq = 0;
function newCmd(prefix: string): string {
  mixCmdSeq += 1;
  let rand = "";
  try {
    if (typeof crypto !== "undefined" && crypto.randomUUID) rand = crypto.randomUUID().replace(/-/g, "").slice(0, 10);
  } catch {}
  if (!rand) rand = Math.random().toString(36).slice(2, 10);
  return `${prefix}-${rand}-${mixCmdSeq.toString(36)}`.slice(0, 100);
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

function signedBg(v: any, maxAbs: number): string {
  const n = Number(v);
  if (!Number.isFinite(n)) return "repeating-linear-gradient(0deg,#e3e3e3 0,#e3e3e3 4px,#f7f7f7 4px,#f7f7f7 8px)";
  const t = Math.max(-1, Math.min(1, n / Math.max(maxAbs, 1e-12)));
  if (t >= 0) return `rgba(237,132,44,${Math.round((0.05 + 0.8 * t) * 100) / 100})`;
  return `rgba(56,132,214,${Math.round((0.05 + 0.8 * -t) * 100) / 100})`;
}

function Bar({ value, maxAbs }: { value: any; maxAbs: number }) {
  const n = Number(value);
  const pctW = Number.isFinite(n) ? Math.max(1, Math.min(100, Math.round((Math.abs(n) / Math.max(maxAbs, 1e-12)) * 100))) : 0;
  return (
    <span style={{ display: "block", height: 10, background: "var(--surface-2)", borderRadius: 2, overflow: "hidden" }}>
      <span style={{ display: "block", height: "100%", width: `${pctW}%`, background: n >= 0 ? "rgba(237,132,44,0.85)" : "rgba(56,132,214,0.85)" }} />
    </span>
  );
}

function WaterfallList({
  items,
  remainder,
  bias,
  rounding,
  actual,
  testPrefix,
  onPickHead,
  onPickKey,
}: {
  items: AnyObj[];
  remainder?: AnyObj | null;
  bias?: AnyObj | null;
  rounding?: any;
  actual?: any;
  testPrefix: string;
  onPickHead?: (h: number) => void;
  onPickKey?: (k: number) => void;
}) {
  const all = [
    ...items.map((it) => Math.abs(Number(it.contribution || 0))),
    Math.abs(Number(remainder?.contribution || 0)),
    Math.abs(Number(bias?.value || 0)),
  ];
  const maxAbs = Math.max(1e-12, ...all.filter((x) => Number.isFinite(x)));
  return (
    <div className="col" style={{ gap: 4 }} data-testid={`${testPrefix}-waterfall`}>
      {items.map((it, i) => {
        const isHead = it.kind === "head" && typeof it.head === "number";
        return (
          <button
            key={`${testPrefix}-item-${i}`}
            type="button"
            className="btn sm"
            data-testid={`${testPrefix}-item-${isHead ? `head-${it.head}` : it.kind === "key" ? `key-${it.key}` : i}`}
            onClick={() => {
              if (isHead && onPickHead) onPickHead(it.head as number);
              else if (it.kind === "key" && typeof it.key === "number" && onPickKey) onPickKey(it.key as number);
            }}
            style={{ display: "grid", gridTemplateColumns: "120px 1fr 110px", gap: 6, alignItems: "center", textAlign: "left", padding: "3px 6px" }}
          >
            <span className="small num">
              {isHead ? `head ${it.head} (kv ${it.kv_head})` : it.kind === "key" ? `key #${it.key}` : it.kind}
            </span>
            <Bar value={it.contribution} maxAbs={maxAbs} />
            <span className="small mono" style={{ textAlign: "right", color: Number(it.contribution) < 0 ? "var(--accent)" : undefined }}>
              {fmtCell(it.contribution, 8)}
            </span>
          </button>
        );
      })}
      {remainder && (
        <div className="row" style={{ gap: 6 }} data-testid={`${testPrefix}-remainder`}>
          <span className="pill warn">
            remainder bucket · {remainder.count ?? 0} {remainder.kind === "key" || remainder.keys ? "key(s)" : "head(s)"} ·{" "}
            <b className="num">{fmtCell(remainder.contribution, 8)}</b>
          </span>
          <span style={{ flex: 1 }}><Bar value={remainder.contribution} maxAbs={maxAbs} /></span>
        </div>
      )}
      {bias && (
        <div className="row" style={{ gap: 6 }} data-testid={`${testPrefix}-bias`}>
          <span className={`pill ${bias.present ? "ok" : ""}`}>
            bias bucket · {bias.present ? `${bias.key} = ${fmtCell(bias.value, 8)} (added once)` : "absent (0, not synthesised)"}
          </span>
          {bias.present && <span style={{ flex: 1 }}><Bar value={bias.value} maxAbs={maxAbs} /></span>}
        </div>
      )}
      <div className="small faint">
        rounding {fmtCell(rounding, 6)} · actual {fmtCell(actual, 8)}
      </div>
    </div>
  );
}

export function MixWorkbench({ mode, compact = false }: { mode: Mode; compact?: boolean }) {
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
    const key = token;
    return { token, key };
  }, []);

  const [slotInput, setSlotInput] = useState("0");
  const [headInput, setHeadInput] = useState("0");
  const [tokenInput, setTokenInput] = useState(String(initial.token));
  const [keyInput, setKeyInput] = useState(String(initial.key));
  const tokenTouched = useRef(false);
  const [dimInput, setDimInput] = useState("0");
  const [outCoordInput, setOutCoordInput] = useState("0");
  const [vocabInput, setVocabInput] = useState("");
  const [valueSource, setValueSource] = useState<"auto" | "computed" | "cache">("auto");
  const [topN, setTopN] = useState("6");
  const [refreshNonce, setRefreshNonce] = useState(0);

  const [inspectData, setInspectData] = useState<AnyObj | null>(null);
  const [inspectError, setInspectError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [workspace, setWorkspace] = useState<AnyObj | null>(null);
  const reqSeqRef = useRef(0);

  const [editAnchor, setEditAnchor] = useState<"z" | "v">("z");
  const [editKind, setEditKind] = useState<EditKind>("zero");
  const [editSlot, setEditSlot] = useState("0");
  const [editHead, setEditHead] = useState("0");
  const [editToken, setEditToken] = useState(String(initial.token));
  const [editDims, setEditDims] = useState("");
  const [editFactor, setEditFactor] = useState("1");
  const [editSourcePositions, setEditSourcePositions] = useState("");
  const [editSourceToken, setEditSourceToken] = useState("0");
  const [editSourceHead, setEditSourceHead] = useState("");
  const [editSourceKey, setEditSourceKey] = useState(String(initial.key));
  const [editSourceDim, setEditSourceDim] = useState("");
  const [editSourceDims, setEditSourceDims] = useState("");
  const [preview, setPreview] = useState<AnyObj | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const previewSeqRef = useRef(0);
  const previewAbortRef = useRef<AbortController | null>(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const controlReady = mode !== "control" || (!!snap && !!cap && !ownershipLost);
  const controlPausedReady =
    controlReady && !!snap && (snap.state === "ready" || snap.state === "paused") && !snap.closed;
  const steppingHeld =
    mode === "control" && !!snap && (pendingBusy || snap.state === "running" || snap.state === "pause_requested");

  const activeWorkspace = workspace ?? (mode === "control" ? snap?.mix ?? null : null) ?? inspectData?.workspace ?? null;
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
    const head = strictInt(headInput);
    if (head == null || head < 0) return { error: "head must be a non-negative integer" };
    const token = strictInt(tokenInput);
    if (token == null || token < 0) return { error: "query token row must be a non-negative integer" };
    const key = strictInt(keyInput);
    if (key == null || key < 0) return { error: "key column must be a non-negative integer" };
    const dim = strictInt(dimInput);
    if (dim == null || dim < 0) return { error: "head dim must be a non-negative integer" };
    const outCoord = strictInt(outCoordInput);
    if (outCoord == null || outCoord < 0) return { error: "out coord must be a non-negative integer" };
    const top = strictInt(topN);
    if (top == null || top < 1) return { error: "top_n must be a positive integer" };
    const sel: AnyObj = { slot, head, token, key, dim, out_coord: outCoord, top_n: top, value_source: valueSource };
    if (vocabInput.trim()) {
      const v = strictInt(vocabInput);
      if (v == null || v < 0) return { error: "vocab id must be a non-negative integer" };
      sel.vocab_id = v;
    }
    return { sel };
  }, [slotInput, headInput, tokenInput, keyInput, dimInput, outCoordInput, topN, valueSource, vocabInput]);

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
      setInspectError("No live control yet: start a control in Debug to inspect value transport.");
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
          ? "Control is closed; start a new control to inspect value transport."
          : `Control is ${snap?.state}; pause to inspect value transport and value edits.`,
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
          body = await api.post<AnyObj>("/mix/inspect", selection.sel, { signal: ctrl.signal });
        } else {
          body = await controlApi.mixPreview({
            control_id: snap!.control_id,
            owner_capability: cap!,
            command_id: newCmd("mix-inspect"),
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
  const pv = data?.pattern_v || null;
  const zBlock = data?.z || null;
  const opBlock = data?.output_projection || null;
  const residual = data?.residual_update || null;
  const concat = data?.concatenation || null;
  const atlas = data?.head_atlas || null;
  const logitsBlock = data?.target_logits || null;
  const measured = data?.measured_effect || null;
  const effectSummary = data?.effect_summary || null;
  const validation = data?.validation || null;
  const entries: AnyObj[] = activeWorkspace?.entries || [];
  const warnings: string[] = data?.warnings || [];
  const keysRows: AnyObj[] = pv?.keys || [];
  const selectedKeyDetail = pv?.selected_key_detail || null;
  const matrix: any[][] = pv?.matrix || [];
  const dh = Number(matrix[0]?.length ?? 0);
  const massTotals = pv?.mass_totals || null;

  let matrixMaxAbs = 1e-12;
  for (const row of matrix) for (const v of row || []) {
    const n = Number(v);
    if (Number.isFinite(n)) matrixMaxAbs = Math.max(matrixMaxAbs, Math.abs(n));
  }

  const pickKey = (k: number) => { setKeyInput(String(k)); };
  const pickDim = (d: number) => { setDimInput(String(d)); };
  const pickHead = (h: number) => { setHeadInput(String(h)); };
  const copySelectionToEdit = () => {
    setEditSlot(slotInput);
    setEditHead(headInput);
    setEditToken(tokenInput);
    setEditSourceKey(keyInput);
  };

  const previewEdit = useCallback(async (override?: { edit?: AnyObj }) => {
    if (mode === "control" && !controlPausedReady) {
      setPreviewError("Pause the control before previewing value edits.");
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
    } else {
      const slot = strictInt(editSlot);
      const head = strictInt(editHead);
      const token = strictInt(editToken);
      if (slot == null || slot < 0) { setPreviewError("edit slot must be a non-negative integer"); return; }
      if (head == null || head < 0) { setPreviewError("edit head must be a non-negative integer"); return; }
      if (token == null || token < 0) { setPreviewError("edit token must be a non-negative integer"); return; }
      edit = { kind: editKind, anchor: editAnchor, slot, head, token };
      if (editDims.trim()) {
        const ds = parseIntList(editDims);
        if (!ds) { setPreviewError("target dims must be comma-separated non-negative integers"); return; }
        edit.dims = ds;
      }
      if (editKind === "rescale") {
        const f = strictNum(editFactor);
        if (f == null) { setPreviewError("factor must be a finite number"); return; }
        edit.factor = f;
      } else if (editKind === "mean") {
        if (editSourcePositions.trim()) {
          const ps = parseIntList(editSourcePositions);
          if (!ps) { setPreviewError("source positions must be comma-separated non-negative integers"); return; }
          edit.source_positions = ps;
        }
      } else if (editKind === "patch") {
        const st = strictInt(editSourceToken);
        if (st == null || st < 0) { setPreviewError("patch requires a non-negative source token"); return; }
        edit.source_token = st;
        if (editSourceHead.trim()) {
          const sh = strictInt(editSourceHead);
          if (sh == null || sh < 0) { setPreviewError("source head must be a non-negative integer"); return; }
          edit.source_head = sh;
        }
        if (editSourceDims.trim()) {
          const sd = parseIntList(editSourceDims);
          if (!sd) { setPreviewError("source dims must be comma-separated non-negative integers"); return; }
          edit.source_dims = sd;
        } else if (editSourceDim.trim()) {
          const sd = strictInt(editSourceDim);
          if (sd == null || sd < 0) { setPreviewError("source dim must be a non-negative integer"); return; }
          edit.source_dim = sd;
        }
      } else if (editKind === "isolate") {
        if (editAnchor === "v") { setPreviewError("isolate is defined on z heads (source key contribution); choose anchor z"); return; }
        const k = strictInt(editSourceKey);
        if (k == null || k < 0) { setPreviewError("isolate requires a non-negative source key token"); return; }
        edit.key = k;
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
        body = await api.post<AnyObj>("/mix/workspace/preview", {
          op: "preview_edit",
          params: { edit, inspect: insp },
          workspace_id: activeWorkspace?.workspace_id,
          expected_revision: workspaceRev,
          expected_session_revision: sessionRev,
        }, { signal: ctrl.signal });
      } else {
        body = await controlApi.mixPreview({
          control_id: snap!.control_id,
          owner_capability: cap!,
          command_id: newCmd("mix-preview"),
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
    mode, controlPausedReady, steppingHeld, busy, selection, editAnchor, editKind, editSlot, editHead, editToken,
    editDims, editFactor, editSourcePositions, editSourceToken, editSourceHead, editSourceKey, editSourceDim,
    editSourceDims, activeWorkspace?.workspace_id, workspaceRev, sessionRev, snap?.control_id, snap?.revision,
    snap?.cursor, cap,
  ]);

  const runCommand = async (op: "edit" | "undo" | "reset") => {
    if (busy) return;
    if (mode === "control" && !controlPausedReady) {
      setError("Pause the control before running value workspace commands.");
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
        const body = await api.post<AnyObj>("/mix/workspace/command", {
          command_id: newCmd(`mix-${op}`),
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
        setNotice(`${op} committed to isolated v1 mix workspace · rev ${body.workspace_revision ?? body.workspace?.revision ?? "?"} · live session/cache untouched`);
      } else {
        const body = await controlApi.mixApply({
          control_id: snap!.control_id,
          owner_capability: cap!,
          command_id: newCmd(`mix-${op}`),
          expected_revision: snap!.revision,
          cursor: snap!.cursor,
          op,
          params,
        });
        setPreview(null);
        setPreviewError(null);
        await refreshStatus({ quiet: true, reason: "mix workspace apply" });
        setWorkspace(body.mix_result?.workspace ?? body.mix ?? null);
        setNotice(`${op} committed to isolated mix workspace · rev ${body.mix_result?.workspace_revision ?? body.mix_result?.workspace?.revision ?? body.mix?.revision ?? "?"} · parent control/session/cache untouched`);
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
      <Card title="Value transport · heads → output projection · v2 workbench" info="attention">
        <p className="faint">
          Start a manual control in Debug to inspect pattern × V by key and dimension, signed z, head interventions,
          concatenation offsets, output projection slices, residual update and isolated value edits.
        </p>
      </Card>
    );
  }

  const selectedHeadSlice = opBlock?.selected_head_slice || null;
  const outputWaterfall = opBlock?.waterfall || null;
  const keyWaterfall = zBlock?.waterfall || null;
  const atlasMetrics = atlas?.metrics || null;
  const logitsCmp = measured?.logits || null;
  const pred = preview?.prediction || null;

  return (
    <div className="col" style={{ gap: 14 }} data-testid="mix-workbench" data-mix-mode={mode}>
      <Card
        title={compact ? "Value transport · pattern × V → z → O → residual" : "Value transport · heads, output projection & residual · interactive workbench"}
        info="attention"
        hint={inspectData ? `bind rev ${bind.session_revision ?? "?"} · cache v${bind.cache_version ?? "?"} · ws rev ${workspaceRev}` : mode === "control" ? "control-bound isolated" : "v1 isolated"}
        actions={
          <span className="row" style={{ gap: 6, flexWrap: "wrap" }}>
            <label className="small">
              slot{" "}
              <input className="input" style={{ width: 42 }} data-testid="mix-slot-input" aria-label="Layer slot" value={slotInput} onChange={(e) => setSlotInput(e.target.value)} />
            </label>
            <label className="small">
              head{" "}
              <input className="input" style={{ width: 42 }} data-testid="mix-head-input" aria-label="Query head" value={headInput} onChange={(e) => setHeadInput(e.target.value)} />
            </label>
            <label className="small">
              query row{" "}
              <input className="input" style={{ width: 48 }} data-testid="mix-token-input" aria-label="Query token row" value={tokenInput}
                onChange={(e) => { tokenTouched.current = true; setTokenInput(e.target.value); }} />
            </label>
            <label className="small">
              key col{" "}
              <input className="input" style={{ width: 48 }} data-testid="mix-key-input" aria-label="Key token column" value={keyInput} onChange={(e) => setKeyInput(e.target.value)} />
            </label>
            <label className="small">
              dim{" "}
              <input className="input" style={{ width: 44 }} data-testid="mix-dim-input" aria-label="Head dimension" value={dimInput} onChange={(e) => setDimInput(e.target.value)} />
            </label>
            <label className="small">
              out coord{" "}
              <input className="input" style={{ width: 48 }} data-testid="mix-out-coord-input" aria-label="Residual output coordinate" value={outCoordInput} onChange={(e) => setOutCoordInput(e.target.value)} />
            </label>
            <label className="small">
              vocab{" "}
              <input className="input" style={{ width: 52 }} data-testid="mix-vocab-input" aria-label="Target logit vocabulary id" placeholder="argmax" value={vocabInput} onChange={(e) => setVocabInput(e.target.value)} />
            </label>
            <label className="small">
              source{" "}
              <select className="input" data-testid="mix-value-source" aria-label="KV value source" value={valueSource} onChange={(e) => setValueSource(e.target.value as any)}>
                <option value="auto">auto</option>
                <option value="computed">replay computed</option>
                <option value="cache">live cache</option>
              </select>
            </label>
            <label className="small">
              top n{" "}
              <input className="input" style={{ width: 42 }} data-testid="mix-top-n-input" aria-label="Waterfall top N" value={topN} onChange={(e) => setTopN(e.target.value)} />
            </label>
            <button type="button" className="btn sm" data-testid="mix-refresh-btn" onClick={() => setRefreshNonce((n) => n + 1)}>Refresh</button>
          </span>
        }
      >
        {inspectError && (
          <div className="dbg-alert dbg-alert-error" role="alert" data-testid="mix-inspect-error">
            <strong>Inspect rejected</strong>
            <span>{inspectError}</span>
          </div>
        )}
        {steppingHeld && (
          <div className="dbg-alert dbg-alert-info" role="status" data-testid="mix-stepping-held">
            <strong>Stepping</strong>
            <span>Polling and previews are held while the control steps/runs; values stay bound to the settled revision.</span>
          </div>
        )}
        {staleInspect && inspectData && (
          <div className="dbg-alert dbg-alert-warn" role="status" data-testid="mix-stale">
            Displayed values belong to an earlier revision/cursor or workspace revision; refresh to bind to the settled state.
          </div>
        )}
        {loading && !inspectData && <span className="faint">Capturing authoritative value transport, output projection and target logits…</span>}
        {inspectData && (
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="mix-bind-row">
            <StatPill label="session rev">{bind.session_revision ?? "—"}</StatPill>
            <StatPill label="compute rev">{bind.compute_revision ?? "—"}</StatPill>
            <StatPill label="model v">{bind.model_version ?? "—"}</StatPill>
            <StatPill label="cache v">{bind.cache_version ?? "—"}</StatPill>
            <span className="pill mono" title={bind.sequence}>{String(bind.sequence || "").slice(0, 18)}</span>
            <span className="pill">{data?.grouped_sharing?.mapping_kind || "head map —"}</span>
            {validation && (
              <span className={`pill ${validation.matches ? "ok" : "danger"}`} data-testid="mix-validation-pill">
                Python sums {validation.matches ? "match capture" : "MISMATCH"}
              </span>
            )}
            {activeWorkspace?.active && <span className="pill accent">isolated rules {entries.length}</span>}
            {mode === "control" && <span className="pill accent">control rev {snap?.revision} · {snap?.cursor}</span>}
            {staleInspect && <span className="pill warn">stale · refresh</span>}
            {preview && <span className="pill warn" data-testid="mix-preview-candidate">candidate preview (not committed)</span>}
          </div>
        )}
      </Card>

      {data && pv && zBlock && opBlock && residual && (
        <>
          <div className="grid2" style={{ gap: 14 }}>
            <Card
              title="Pattern × V by key and dimension"
              info="attention"
              hint={`slot ${selInfo.slot} · head ${selInfo.head} → kv ${selInfo.kv_head} · query #${selInfo.token} → key #${selInfo.key} · dim ${selInfo.dim}`}
            >
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="mix-pattern-v-summary">
                <StatPill label="post-hook mass (weight)">{fmtCell(selectedKeyDetail?.probability?.post_hook_mass, 8)}</StatPill>
                <StatPill label="softmax probability">{fmtCell(selectedKeyDetail?.probability?.softmax_probability, 8)}</StatPill>
                <StatPill label="V[key,dim]">{fmtCell(selectedKeyDetail?.signed_result?.v, 8)}</StatPill>
                <StatPill label="signed contribution at dim">{fmtCell(selectedKeyDetail?.signed_result?.v_times_mass, 8)}</StatPill>
                <StatPill label="row post-hook total mass">{fmtCell(massTotals?.post_hook_total_mass, 8)}</StatPill>
                <StatPill label="row softmax total">{fmtCell(massTotals?.softmax_total, 8)}</StatPill>
                <span className={`pill ${massTotals?.mass_is_normalized ? "ok" : "warn"}`} data-testid="mix-mass-normalized-pill">
                  post-hook mass {massTotals?.mass_is_normalized ? "normalized" : "NOT normalized"}
                </span>
                {massTotals?.mass_differs_from_probability_total && <span className="pill warn">mass ≠ probability total (z uses post-hook mass)</span>}
              </div>
              <div className="small faint" style={{ marginTop: 4 }}>{pv.matrix_formula} · {pv.labels?.probability}</div>
              <div className="label" style={{ marginTop: 8 }}>signed contribution matrix · rows = key tokens · cols = d_head (click a cell)</div>
              <div className="scroll-x" style={{ maxHeight: 320, overflow: "auto" }}>
                <div
                  data-testid="mix-pattern-v-matrix"
                  style={{ display: "inline-grid", gridTemplateColumns: `86px repeat(${dh}, 14px)`, gap: 1, alignItems: "center" }}
                >
                  <div />
                  {Array.from({ length: dh }, (_, d) => (
                    <button
                      key={`d${d}`}
                      type="button"
                      title={`select dim ${d}`}
                      onClick={() => pickDim(d)}
                      style={{ border: "none", background: "transparent", color: d === Number(selInfo.dim) ? "var(--accent)" : "var(--text-3)", fontSize: 8, padding: 0, cursor: "pointer", fontWeight: d === Number(selInfo.dim) ? 700 : 400 }}
                    >
                      {d}
                    </button>
                  ))}
                  {keysRows.map((kr) => (
                    <React.Fragment key={`k${kr.key}`}>
                      <button
                        type="button"
                        title={`key #${kr.key} ${kr.token_text ?? ""} · mass ${fmtCell(kr.post_hook_mass, 5)} · click to select key`}
                        onClick={() => pickKey(kr.key)}
                        style={{ border: "none", background: "transparent", color: kr.key === Number(selInfo.key) ? "var(--accent)" : "var(--text-3)", fontSize: 8.5, padding: 0, cursor: "pointer", textAlign: "right", fontWeight: kr.key === Number(selInfo.key) ? 700 : 400, overflow: "hidden", whiteSpace: "nowrap" }}
                      >
                        #{kr.key} {String(kr.token_text ?? "").slice(0, 6)}
                      </button>
                      {Array.from({ length: dh }, (_, d) => {
                        const v = matrix?.[kr.key]?.[d];
                        const isSel = kr.key === Number(selInfo.key) && d === Number(selInfo.dim);
                        return (
                          <button
                            key={`c${d}`}
                            type="button"
                            title={`key #${kr.key} (${kr.token_text ?? ""}) · dim ${d}\nmass ${fmtCell(kr.post_hook_mass, 5)} × V ${fmtCell(kr.v_vector?.[d], 5)} = signed ${fmtCell(v, 6)}\nclick to select key and dim`}
                            data-testid={isSel ? "mix-matrix-selected-cell" : `mix-matrix-cell-${kr.key}-${d}`}
                            onClick={() => { pickKey(kr.key); pickDim(d); }}
                            style={{
                              width: 14, height: 13, padding: 0,
                              border: isSel ? "2px solid var(--text)" : "1px solid rgba(0,0,0,0.08)",
                              borderRadius: 2, background: signedBg(v, matrixMaxAbs), cursor: "pointer",
                              boxShadow: isSel ? "0 0 0 1px var(--accent)" : undefined,
                            }}
                          />
                        );
                      })}
                    </React.Fragment>
                  ))}
                </div>
              </div>
              <div className="faint small">orange = positive signed result · blue = negative · matrix is derived from captured post-hook pattern × post-hook V and validated against value_mix.</div>
              <div className="label" style={{ marginTop: 8 }}>per-key contributions · selected row/head/dim {selInfo.dim} (key links probability and signed result)</div>
              <div className="scroll-x" style={{ maxHeight: 210, overflow: "auto" }}>
                <table className="table small" data-testid="mix-keys-table">
                  <thead>
                    <tr><th>key</th><th>token</th><th>post-hook mass</th><th>softmax prob</th><th>V[dim]</th><th>signed result</th><th>V cache source</th></tr>
                  </thead>
                  <tbody>
                    {keysRows.map((kr) => (
                      <tr key={kr.key} data-testid={`mix-key-row-${kr.key}`} style={{ background: kr.key === Number(selInfo.key) ? "var(--accent-soft)" : undefined, cursor: "pointer" }} onClick={() => pickKey(kr.key)}>
                        <td className="num">#{kr.key}</td>
                        <td>{String(kr.token_text ?? "")}</td>
                        <td className="num">{fmtCell(kr.post_hook_mass, 6)}</td>
                        <td className="num">{fmtCell(kr.softmax_probability, 6)}</td>
                        <td className="num">{fmtCell(kr.v_selected_dim, 6)}</td>
                        <td className="num" style={{ color: Number(kr.signed_contribution) < 0 ? "var(--accent)" : undefined }}>{fmtCell(kr.signed_contribution, 7)}</td>
                        <td><span className={`pill ${kr.cache_source?.cached ? "ok" : ""}`}>{kr.cache_source?.kind || "computed"}{kr.cache_source?.cache_index != null ? ` @${kr.cache_source.cache_index}` : ""}</span></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {selectedKeyDetail && (
                <div className="small" style={{ marginTop: 6 }} data-testid="mix-selected-key-detail">
                  <b>Selected source token #{selectedKeyDetail.key} {String(selectedKeyDetail.token?.text ?? "")}</b>{" "}
                  probability/mass <b className="num">{fmtCell(selectedKeyDetail.probability?.post_hook_mass, 8)}</b>{" "}
                  (softmax {fmtCell(selectedKeyDetail.probability?.softmax_probability, 8)}) → signed result at dim {selInfo.dim}:{" "}
                  <b className="num">{fmtCell(selectedKeyDetail.signed_result?.v_times_mass, 8)}</b>.
                  <div className="faint small">
                    V cache source: {selectedKeyDetail.cache_source?.kind || "computed"} · cached {String(selectedKeyDetail.cache_source?.cached)} · cache value {fmtCell(selectedKeyDetail.cache_source?.cache_value, 7)} · matches recomputed {selectedKeyDetail.cache_source?.matches_recomputed == null ? "—" : selectedKeyDetail.cache_source?.matches_recomputed ? "yes" : "no"} · {selectedKeyDetail.cache_source?.source_label}
                  </div>
                  <details className="explain" style={{ marginTop: 4 }}>
                    <summary>selected key dimension terms ({selectedKeyDetail.dimension_terms?.length ?? 0} dims)</summary>
                    <div className="scroll-x" style={{ maxHeight: 180, overflow: "auto" }}>
                      <table className="table small">
                        <thead><tr><th>dim</th><th>V</th><th>mass</th><th>signed contribution</th></tr></thead>
                        <tbody>
                          {(selectedKeyDetail.dimension_terms || []).map((t: AnyObj) => (
                            <tr key={t.dim} onClick={() => pickDim(t.dim)} style={{ background: t.dim === Number(selInfo.dim) ? "var(--accent-soft)" : undefined, cursor: "pointer" }}>
                              <td className="num">{t.dim}</td><td className="num">{fmtCell(t.v, 7)}</td><td className="num">{fmtCell(t.mass, 7)}</td><td className="num">{fmtCell(t.contribution, 7)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </details>
                </div>
              )}
            </Card>

            <Card
              title="Signed sum z, waterfall & head interventions"
              info="attention"
              hint={`z[token ${selInfo.token}, head ${selInfo.head}, dim ${selInfo.dim}] = Σ_key mass × V`}
            >
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="mix-z-summary">
                <StatPill label="pre-hook value_mix">{fmtCell(zBlock.pre_hook_value_mix, 8)}</StatPill>
                <StatPill label="derived Σ mass×V">{fmtCell(zBlock.derived_signed_sum, 8)}</StatPill>
                <StatPill label="post-hook z">{fmtCell(zBlock.post_hook_z, 8)}</StatPill>
                <StatPill label="rounding">{fmtCell(zBlock.rounding, 5)}</StatPill>
                <StatPill label="z hook effect">{fmtCell(zBlock.head_hook_effect, 8)}</StatPill>
                <span className={`pill ${zBlock.match_pre_hook ? "ok" : "danger"}`} data-testid="mix-z-match-pill">
                  {zBlock.match_pre_hook ? "Σ contributions matches captured value_mix" : "Σ MISMATCH"}
                </span>
              </div>
              <div className="small faint" style={{ marginTop: 4 }}>{zBlock.signed_sum?.formula} · tolerance {fmtCell(zBlock.tolerance, 4)}</div>
              <div className="label" style={{ marginTop: 8 }}>per-key contribution waterfall · selected dim {selInfo.dim}</div>
              <WaterfallList
                items={keyWaterfall?.items || []}
                remainder={keyWaterfall?.remainder}
                rounding={keyWaterfall?.residual_rounding_pre_hook}
                actual={keyWaterfall?.actual_pre_hook}
                testPrefix="mix-key"
                onPickKey={pickKey}
              />
              <div className="small faint" style={{ marginTop: 4 }}>
                shown + remainder = {fmtCell(keyWaterfall?.derived_total, 8)} · pre-hook actual {fmtCell(keyWaterfall?.actual_pre_hook, 8)} · post-hook z {fmtCell(keyWaterfall?.actual_post_hook, 8)} · hook effect {fmtCell(keyWaterfall?.z_hook_intervention_effect, 8)} · matches {String(keyWaterfall?.sum_with_remainder_matches_pre_hook)}
              </div>
              <div className="col" style={{ gap: 4, marginTop: 8 }} data-testid="mix-head-interventions">
                <b className="small">Head interventions at z hook</b>
                <div className="small">
                  live matching heads: {(data.head_interventions?.live_matching || []).length === 0 ? "none" : (data.head_interventions.live_matching as AnyObj[]).map((iv: AnyObj, i: number) => (
                    <span key={i} className="pill" style={{ marginRight: 3 }}>{iv.type} · {iv.source} · mode {iv.mode ?? "—"} · factor {iv.factor ?? "—"}</span>
                  ))}
                </div>
                <div className="small">
                  isolated workspace rules: {(data.head_interventions?.workspace_rules || []).length === 0 ? "none" : (data.head_interventions.workspace_rules as AnyObj[]).map((r: AnyObj, i: number) => (
                    <span key={i} className={`pill ${r.active ? "accent" : "warn"}`} style={{ marginRight: 3 }} title={JSON.stringify(r.target_axes)}>
                      {r.label}{r.active ? "" : " (inactive)"} · applied {r.applied_count ?? 0}
                    </span>
                  ))}
                </div>
                <div className="small faint">
                  stage: {data.head_interventions?.stage}. {data.head_interventions?.labels?.hook_effect}
                </div>
                <div className="small faint">
                  {data.labels?.weight_contribution_effect?.weight} {data.labels?.weight_contribution_effect?.contribution}
                </div>
              </div>
            </Card>
          </div>

          <div className="grid2" style={{ gap: 14 }}>
            <Card
              title="Concatenation offsets & output projection slices"
              info="attention"
              hint={`z.reshape(token, ${Number(data.architecture?.n_heads ?? 0)}×${Number(data.architecture?.d_head ?? 0)}) → o_proj → residual coord ${selInfo.out_coord}`}
            >
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="mix-output-summary">
                <StatPill label="derived Σ heads + bias once">{fmtCell(opBlock.derived_total_with_bias, 8)}</StatPill>
                <StatPill label="actual o_proj">{fmtCell(opBlock.actual, 8)}</StatPill>
                <StatPill label="rounding">{fmtCell(opBlock.residual_rounding, 5)}</StatPill>
                <StatPill label="bias">{opBlock.bias?.present ? fmtCell(opBlock.bias?.value, 8) : "absent (0)"}</StatPill>
                <span className={`pill ${opBlock.match_actual ? "ok" : "danger"}`} data-testid="mix-output-match-pill">
                  {opBlock.match_actual ? "sum with bias once matches actual" : "output MISMATCH"}
                </span>
                <span className={`pill ${opBlock.qkv_matmul_matches_slices ? "ok" : "warn"}`}>reused QkvEngine matmul {opBlock.qkv_matmul_matches_slices ? "matches" : "differs"}</span>
                <span className={`pill ${concat?.reshape_matches_selected_head && concat?.selected_coordinate_matches_flat ? "ok" : "danger"}`}>concat offsets match</span>
              </div>
              <div className="small faint" style={{ marginTop: 4 }}>
                {opBlock.formula} · weight {opBlock.weight_key} {opBlock.stored_weight_shape?.join("×")} · bias counted once {String(opBlock.bias_counted_once)}
              </div>
              <div className="label" style={{ marginTop: 8 }}>head concatenation offsets · click head to select</div>
              <div className="row" style={{ gap: 4, flexWrap: "wrap" }} data-testid="mix-concat-offsets">
                {(concat?.slice_offsets || []).map((sl: AnyObj) => (
                  <button
                    key={sl.head}
                    type="button"
                    className={`btn sm ${sl.selected ? "primary" : "ghost"}`}
                    data-testid={`mix-concat-head-${sl.head}`}
                    title={`head ${sl.head} (kv ${sl.kv_head}) flat columns [${sl.start}, ${sl.end}) · z norm ${fmtCell(sl.slice_summary?.l2_norm, 4)}`}
                    onClick={() => pickHead(sl.head)}
                  >
                    h{sl.head} → [{sl.start},{sl.end})
                  </button>
                ))}
              </div>
              <div className="faint small" style={{ marginTop: 4 }}>
                flat coordinate [{concat?.selected_flat_coordinate?.join(",")}] value {fmtCell(concat?.selected_flat_value, 8)} = z[token,head,dim] {fmtCell(concat?.selected_head_value, 8)}. {concat?.labels?.offsets}
              </div>
              <div className="scroll-x" style={{ maxHeight: 220, overflow: "auto", marginTop: 6 }}>
                <table className="table small" data-testid="mix-output-slices-table">
                  <thead>
                    <tr><th>head</th><th>kv</th><th>offset</th><th>z slice norm</th><th>W_o slice norm</th><th>slice contribution</th></tr>
                  </thead>
                  <tbody>
                    {(opBlock.slices || []).map((sl: AnyObj) => (
                      <tr key={sl.head} style={{ background: sl.selected ? "var(--accent-soft)" : undefined, cursor: "pointer" }} onClick={() => pickHead(sl.head)}>
                        <td className="num">h{sl.head}{sl.selected ? " ●" : ""}</td>
                        <td className="num">{sl.kv_head}</td>
                        <td className="mono">[{sl.concat_offset?.join(",")}]</td>
                        <td className="num">{fmtCell(sl.z_slice_summary?.l2_norm, 4)}</td>
                        <td className="num">{fmtCell(sl.weight_slice_summary?.l2_norm, 4)}</td>
                        <td className="num">{fmtCell(sl.contribution, 8)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="label" style={{ marginTop: 8 }}>per-head contribution waterfall to residual coord {selInfo.out_coord} (remainder + bias once)</div>
              <WaterfallList
                items={outputWaterfall?.items || []}
                remainder={outputWaterfall?.remainder}
                bias={outputWaterfall?.bias_bucket}
                rounding={outputWaterfall?.residual_rounding}
                actual={outputWaterfall?.actual}
                testPrefix="mix-head"
                onPickHead={pickHead}
              />
              <div className="small faint" style={{ marginTop: 4 }}>
                shown + remainder + bias = {fmtCell(outputWaterfall?.derived_with_bias, 8)} · actual {fmtCell(outputWaterfall?.actual, 8)} · sum check {String(outputWaterfall?.sum_shown_plus_remainder_plus_bias_matches_actual)} · {outputWaterfall?.labels?.bias}
              </div>
              {selectedHeadSlice && (
                <details className="explain" style={{ marginTop: 6 }} open={false}>
                  <summary>selected head {selectedHeadSlice.head} output projection slice terms (dim × z × W_o)</summary>
                  <div className="scroll-x" style={{ maxHeight: 200, overflow: "auto" }}>
                    <table className="table small" data-testid="mix-selected-head-slice">
                      <thead><tr><th>dim</th><th>flat coord</th><th>z</th><th>W_o[out,dim]</th><th>contribution</th></tr></thead>
                      <tbody>
                        {(selectedHeadSlice.dim_terms || []).map((t: AnyObj) => (
                          <tr key={t.dim} onClick={() => pickDim(t.dim)} style={{ background: t.dim === Number(selInfo.dim) ? "var(--accent-soft)" : undefined, cursor: "pointer" }}>
                            <td className="num">{t.dim}</td><td className="num">{t.slice_coord}</td><td className="num">{fmtCell(t.z, 7)}</td><td className="num">{fmtCell(t.weight, 6)}</td><td className="num">{fmtCell(t.contribution, 7)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </details>
              )}
              <details className="explain" style={{ marginTop: 4 }}>
                <summary>reused QkvEngine matmul block · {opBlock.matmul?.output?.match_actual ? "matches actual" : "see terms"}</summary>
                <div className="small mono">full sum {fmtCell(opBlock.matmul?.terms?.full_sum_float64, 8)} · bias {opBlock.matmul?.weight?.bias?.present ? fmtCell(opBlock.matmul?.weight?.bias?.value, 8) : "absent"} · terms {opBlock.matmul?.terms?.total} · actual {fmtCell(opBlock.matmul?.output?.actual, 8)}
                </div>
              </details>
            </Card>

            <Card
              title="Residual update & recomputed target logits"
              info="attention"
              hint={`token #${selInfo.token} · residual coord ${selInfo.out_coord}`}
            >
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="mix-residual-summary">
                <StatPill label="resid_pre">{fmtCell(residual.selected_values?.resid_pre, 7)}</StatPill>
                <StatPill label="o_proj">{fmtCell(residual.selected_values?.o_proj, 7)}</StatPill>
                <StatPill label="attn_out">{fmtCell(residual.selected_values?.attn_out, 7)}</StatPill>
                <StatPill label="attn_add">{fmtCell(residual.selected_values?.attn_add, 7)}</StatPill>
                <StatPill label="resid_mid">{fmtCell(residual.selected_values?.resid_mid, 7)}</StatPill>
                <span className={`pill ${residual.match_attn_add ? "ok" : "danger"}`} data-testid="mix-residual-match-pill">
                  {residual.match_attn_add ? "resid_pre + attn_out matches attn_add" : "residual add MISMATCH"}
                </span>
              </div>
              <div className="small faint" style={{ marginTop: 4 }}>
                {residual.equation} · attn_out hook effect {fmtCell(residual.selected_values?.attn_out_hook_effect, 7)} · resid_mid hook effect {fmtCell(residual.selected_values?.resid_mid_hook_effect, 7)} · angle(resid_pre, attn_out) {residual.angle_resid_pre_attn_out?.defined ? `${fmtCell(residual.angle_resid_pre_attn_out.angle_deg, 2)}°` : "undefined"}
              </div>
              <div className="label" style={{ marginTop: 8 }}>target logits at token position {logitsBlock?.position} (recomputed)</div>
              {logitsBlock?.available ? (
                <>
                  <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="mix-target-logits">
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
                  <div className="faint small" style={{ marginTop: 4 }}>{logitsBlock.position_policy}</div>
                </>
              ) : <span className="faint small">Target logits unavailable.</span>}
              {measured && (
                <div className="col" style={{ gap: 4, marginTop: 8 }} data-testid="mix-measured-effect">
                  <b className="small">Measured intervention effect · {measured.active ? "isolated workspace active" : "no workspace rule active"}</b>
                  <div className="small faint">{measured.labels?.weight_vs_contribution_vs_effect}</div>
                  <div className="row" style={{ gap: 5, flexWrap: "wrap" }}>
                    <StatPill label="Δ z pre-hook">{fmtCell(measured.diff?.z_pre_hook?.delta, 7)}</StatPill>
                    <StatPill label="Δ z post-hook">{fmtCell(measured.diff?.z_post_hook?.delta, 7)}</StatPill>
                    <StatPill label="Δ o_proj coord">{fmtCell(measured.diff?.o_proj_coord?.delta, 7)}</StatPill>
                    <StatPill label="Δ resid_mid coord">{fmtCell(measured.diff?.resid_mid_coord?.delta, 7)}</StatPill>
                    <StatPill label="Δ logit">{fmtCell(logitsCmp?.delta_logit, 6)}</StatPill>
                    <StatPill label="Δ prob">{fmtCell(logitsCmp?.delta_prob, 6)}</StatPill>
                    <StatPill label="max |Δ logit|">{fmtCell(logitsCmp?.max_abs_logit_delta, 6)}</StatPill>
                    <StatPill label="KL(before||after)">{fmtCell(logitsCmp?.kl_before_to_after, 6)}</StatPill>
                    {logitsCmp?.argmax_changed && <span className="pill warn">argmax changed {logitsCmp?.argmax_before?.id} → {logitsCmp?.argmax_after?.id}</span>}
                  </div>
                  <div className="small faint">{measured.basis}</div>
                </div>
              )}
            </Card>
          </div>

          <div className="grid2" style={{ gap: 14 }}>
            <Card
              title="Grouped KV sharing, cached sources & head atlas links"
              info="attention"
              hint={`${data.grouped_sharing?.mapping_kind} · query head ${selInfo.head} → kv head ${selInfo.kv_head} · group ${JSON.stringify(selInfo.group_query_heads)}`}
            >
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="mix-grouped-sharing">
                <span className="pill mono">query head → kv head: {JSON.stringify(data.grouped_sharing?.groups?.map((g: AnyObj) => [g.kv_head, g.query_heads]) ?? [])}</span>
                <span className="pill">{data.grouped_sharing?.shared_value}</span>
              </div>
              <div className="row" style={{ gap: 8, flexWrap: "wrap", marginTop: 6 }}>
                {(data.grouped_sharing?.groups || []).map((g: AnyObj) => (
                  <div key={g.kv_head} className="small" style={{ border: "1px solid var(--border)", borderRadius: 6, padding: "5px 8px", borderColor: Number(g.kv_head) === Number(selInfo.kv_head) ? "var(--accent)" : undefined }} data-testid={`mix-group-${g.kv_head}`}>
                    <b>KV head {g.kv_head}</b> ← query heads [{g.query_heads?.join(", ")}]<br />
                    <span className="faint">V rows [{g.v_proj_weight_rows?.join(":")}] · cached V {fmtCell(g.cached_dim_value?.v, 5)}</span>
                  </div>
                ))}
              </div>
              <div className="small faint" style={{ marginTop: 4 }}>{data.grouped_sharing?.lazy_expansion?.description || data.grouped_sharing?.labels?.sharing}</div>
              <div className="label" style={{ marginTop: 8 }}>V cache source per key token (live metadata; candidate math recomputes fresh)</div>
              <div className="row" style={{ gap: 4, flexWrap: "wrap" }} data-testid="mix-cache-sources">
                {keysRows.map((kr) => (
                  <span key={kr.key} className={`pill ${kr.cache_source?.cached ? "ok" : kr.cache_source?.stale || kr.cache_source?.ghost ? "warn" : ""}`} title={JSON.stringify(kr.cache_source)}>
                    key #{kr.key} {String(kr.token_text ?? "").slice(0, 6)}: {kr.cache_source?.kind}{kr.cache_source?.cache_index != null ? ` @${kr.cache_source.cache_index}` : ""}{kr.cache_source?.cached ? ` · cache ${fmtCell(kr.cache_source?.cache_value, 4)} · match ${kr.cache_source?.matches_recomputed ? "yes" : "no"}` : ""}
                  </span>
                ))}
              </div>
              {atlas && atlasMetrics && (
                <div className="col" style={{ gap: 5, marginTop: 8 }} data-testid="mix-head-atlas">
                  <b className="small">Head atlas metrics linked to actual example cells · L{atlas.layer} head {atlas.head}</b>
                  {(["prev", "first", "self", "entropy", "induction"] as const).map((mk) => {
                    const m = atlasMetrics[mk];
                    if (!m) return null;
                    return (
                      <div key={mk} className="small" data-testid={`mix-atlas-${mk}`}>
                        <span className="pill">{m.label}: mean {fmtCell(m.mean, 5)}</span>{" "}
                        <span className="faint">selected row {fmtCell(atlas.selected_row_metrics?.[mk === "entropy" ? "entropy_bits" : mk], 5)} · {m.definition}</span>
                        <div className="row" style={{ gap: 4, flexWrap: "wrap", marginTop: 2 }}>
                          {(m.examples || []).slice(0, 5).map((ex: AnyObj, i: number) => (
                            <button
                              key={i}
                              type="button"
                              className="btn sm ghost"
                              data-testid={`mix-atlas-${mk}-example-${i}`}
                              onClick={() => { pickKey(ex.key_token); setTokenInput(String(ex.query_token)); tokenTouched.current = true; }}
                              title={`query #${ex.query_token} ${ex.query_text ?? ""} → key #${ex.key_token} ${ex.key_text ?? ""} · value ${fmtCell(ex.value, 6)}`}
                            >
                              q#{ex.query_token}→k#{ex.key_token} · {fmtCell(ex.value, 4)}
                            </button>
                          ))}
                        </div>
                      </div>
                    );
                  })}
                  <div className="faint small">{atlas.labels?.metrics} {atlas.labels?.scope}</div>
                </div>
              )}
            </Card>

            <Card
              title="Edit value transport · zero · mean · rescale · isolate · patch"
              info="attention"
              hint={`isolated workspace · rev ${workspaceRev} · ${entries.length} virtual rule(s)`}
            >
              <div className="row" style={{ gap: 6, flexWrap: "wrap", alignItems: "flex-end" }} data-testid="mix-edit-controls">
                <label className="small">
                  anchor{" "}
                  <select className="input" data-testid="mix-edit-anchor" aria-label="Edit anchor" value={editAnchor} onChange={(e) => setEditAnchor(e.target.value as any)}>
                    <option value="z">z · post-hook head output</option>
                    <option value="v">V · shared value vector</option>
                  </select>
                </label>
                <label className="small">
                  kind{" "}
                  <select className="input" data-testid="mix-edit-kind" aria-label="Edit kind" value={editKind} onChange={(e) => setEditKind(e.target.value as any)}>
                    <option value="zero">zero</option>
                    <option value="mean">mean replacement</option>
                    <option value="rescale">rescale</option>
                    <option value="isolate">isolate source key</option>
                    <option value="patch">patch</option>
                  </select>
                </label>
                <label className="small">
                  slot{" "}
                  <input className="input" style={{ width: 40 }} data-testid="mix-edit-slot" aria-label="Edit slot" value={editSlot} onChange={(e) => setEditSlot(e.target.value)} />
                </label>
                <label className="small">
                  head{" "}
                  <input className="input" style={{ width: 40 }} data-testid="mix-edit-head" aria-label="Edit query head" value={editHead} onChange={(e) => setEditHead(e.target.value)} />
                </label>
                <label className="small">
                  target token{" "}
                  <input className="input" style={{ width: 48 }} data-testid="mix-edit-token" aria-label="Edit target token" value={editToken} onChange={(e) => setEditToken(e.target.value)} />
                </label>
                <label className="small">
                  dims{" "}
                  <input className="input" style={{ width: 64 }} data-testid="mix-edit-dims" aria-label="Edit target dims" placeholder="all" value={editDims} onChange={(e) => setEditDims(e.target.value)} />
                </label>
                {editKind === "rescale" && (
                  <label className="small">
                    factor{" "}
                    <input className="input" style={{ width: 64 }} data-testid="mix-edit-factor" aria-label="Rescale factor" value={editFactor} onChange={(e) => setEditFactor(e.target.value)} />
                  </label>
                )}
                {editKind === "mean" && (
                  <label className="small">
                    source positions{" "}
                    <input className="input" style={{ width: 86 }} data-testid="mix-edit-source-positions" aria-label="Mean source token positions" placeholder="all" value={editSourcePositions} onChange={(e) => setEditSourcePositions(e.target.value)} />
                  </label>
                )}
                {editKind === "patch" && (
                  <>
                    <label className="small">
                      source token{" "}
                      <input className="input" style={{ width: 48 }} data-testid="mix-edit-source-token" aria-label="Patch source token" value={editSourceToken} onChange={(e) => setEditSourceToken(e.target.value)} />
                    </label>
                    <label className="small">
                      source head{" "}
                      <input className="input" style={{ width: 42 }} data-testid="mix-edit-source-head" aria-label="Patch source head" placeholder="same" value={editSourceHead} onChange={(e) => setEditSourceHead(e.target.value)} />
                    </label>
                    <label className="small">
                      source dims{" "}
                      <input className="input" style={{ width: 58 }} data-testid="mix-edit-source-dims" aria-label="Patch source dims" placeholder="same" value={editSourceDims} onChange={(e) => setEditSourceDims(e.target.value)} />
                    </label>
                    <label className="small">
                      source dim{" "}
                      <input className="input" style={{ width: 46 }} data-testid="mix-edit-source-dim" aria-label="Patch source dim" placeholder="—" value={editSourceDim} onChange={(e) => setEditSourceDim(e.target.value)} />
                    </label>
                  </>
                )}
                {editKind === "isolate" && (
                  <label className="small">
                    source key{" "}
                    <input className="input" style={{ width: 48 }} data-testid="mix-edit-source-key" aria-label="Isolate source key token" value={editSourceKey} onChange={(e) => setEditSourceKey(e.target.value)} />
                  </label>
                )}
                <button type="button" className="btn sm ghost" data-testid="mix-edit-copy-selection" onClick={copySelectionToEdit} title="Copy inspected slot, head, token and key into the edit target">
                  use selected target
                </button>
                <button type="button" className="btn sm primary" data-testid="mix-preview-btn" disabled={previewLoading || busy || staleInspect || (mode === "control" && !controlPausedReady)} onClick={() => void previewEdit()}>
                  {previewLoading ? "Previewing…" : "Preview edit"}
                </button>
                <button type="button" className="btn sm" data-testid="mix-apply-btn" disabled={busy || !preview?.edit || staleInspect || (mode === "control" && !controlPausedReady)} onClick={() => void runCommand("edit")}>Apply isolated</button>
                <button type="button" className="btn sm" data-testid="mix-undo-btn" disabled={busy || !entries.length} onClick={() => void runCommand("undo")}>Undo</button>
                <button type="button" className="btn sm" data-testid="mix-reset-btn" disabled={busy || !entries.length} onClick={() => void runCommand("reset")}>Reset</button>
              </div>
              <div className="small" style={{ marginTop: 6 }}>
                Target axes: <b>{editAnchor === "z" ? "post-hook z[token, query_head, d_head]" : "post-hook V[token, kv_head, d_head]"}</b>.
                Source axes are explicit: mean over named source token positions; patch from named source token/head/dims; isolate from one named source key's pattern×V contribution.
              </div>
              <div className="faint small" style={{ marginTop: 3 }}>
                Candidate captures recompute a fresh full forward with full logits; live session/model/cache/interventions stay untouched. Each applied rule is added chronologically and reported with target/source axes.
              </div>
              {previewError && <div className="dbg-alert dbg-alert-error" role="alert" data-testid="mix-preview-error"><strong>Preview rejected</strong><span>{previewError}</span></div>}
              {error && <div className="dbg-alert dbg-alert-error" role="alert" data-testid="mix-command-error"><strong>Command rejected</strong><span>{error}</span></div>}
              {notice && <div className="dbg-alert" role="status" data-testid="mix-notice">{notice}</div>}
              {preview && (
                <div className="col" style={{ gap: 6, marginTop: 8 }} data-testid="mix-preview-result">
                  <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                    <span className="pill accent">{preview.edit?.label || preview.change?.label}</span>
                    <span className="pill">stage: {preview.edit?.stage}</span>
                    <StatPill label={`target ${preview.edit?.anchor || editAnchor}`}>{fmtCell(preview.focus?.target_value_before, 8)} → {fmtCell(preview.focus?.target_value_after, 8)}</StatPill>
                    <StatPill label="Δ target">{fmtCell(preview.focus?.target_delta, 8)}</StatPill>
                    <span className={`pill ${preview.validation?.matches ? "ok" : "danger"}`}>derived checks after: {preview.validation?.matches ? "match capture" : "MISMATCH"}</span>
                    {pred?.available && (
                      <span className={`pill ${pred.matches_measured ? "ok" : "warn"}`} data-testid="mix-prediction-match">
                        prediction {pred.matches_measured ? "matches measured" : "differs from measured"}
                      </span>
                    )}
                  </div>
                  <div className="small mono" data-testid="mix-preview-axes">
                    <b>target axes</b> {JSON.stringify(preview.edit?.target_axes)} · <b>source axes</b> {JSON.stringify(preview.edit?.source_axes)}
                  </div>
                  <div className="row" style={{ gap: 5, flexWrap: "wrap" }}>
                    <StatPill label="Δ z pre-hook">{fmtCell(preview.diff?.z_pre_hook?.delta, 7)}</StatPill>
                    <StatPill label="Δ z post-hook">{fmtCell(preview.diff?.z_post_hook?.delta, 7)}</StatPill>
                    <StatPill label="Δ selected contribution">{fmtCell(preview.diff?.selected_key_contribution?.delta, 7)}</StatPill>
                    <StatPill label="Δ o_proj coord">{fmtCell(preview.diff?.o_proj_coord?.delta, 7)}</StatPill>
                    <StatPill label="Δ attn_out coord">{fmtCell(preview.diff?.attn_out_coord?.delta, 7)}</StatPill>
                    <StatPill label="Δ resid_mid coord">{fmtCell(preview.diff?.resid_mid_coord?.delta, 7)}</StatPill>
                    <StatPill label="Δ logit">{fmtCell(preview.measured_effect?.logits?.delta_logit, 6)}</StatPill>
                    <StatPill label="Δ prob">{fmtCell(preview.measured_effect?.logits?.delta_prob, 6)}</StatPill>
                    <StatPill label="max |Δ logit|">{fmtCell(preview.measured_effect?.logits?.max_abs_logit_delta, 6)}</StatPill>
                    <StatPill label="KL">{fmtCell(preview.measured_effect?.logits?.kl_before_to_after, 6)}</StatPill>
                  </div>
                  {pred?.available && (
                    <div className="small" data-testid="mix-prediction-detail">
                      <b>prediction</b> {pred.coordinate} · before {fmtCell(pred.before, 8)} → predicted {fmtCell(pred.predicted_after, 8)} · measured {fmtCell(pred.measured_after, 8)} · Δ predicted {fmtCell(pred.delta_predicted, 8)} · Δ measured {fmtCell(pred.delta_measured, 8)} · matches {String(pred.matches_measured)}.
                      {pred.v_target && <> V target before {fmtCell(pred.v_target.before, 8)} → predicted {fmtCell(pred.v_target.predicted_after, 8)} → measured {fmtCell(pred.v_target.measured_after, 8)} (V matches {String(pred.v_target.v_matches_predicted)}).</>}
                    </div>
                  )}
                  <div className="small faint">{preview.edit?.description}</div>
                  <div className="small faint">{preview.measured_effect?.labels?.measured_effect}</div>
                </div>
              )}
              {entries.length > 0 && (
                <div className="small" style={{ marginTop: 6 }}>
                  <b>isolated workspace rules:</b>{" "}
                  {entries.map((e: AnyObj) => (
                    <span key={e.id} className="pill" style={{ marginRight: 4 }} title={JSON.stringify({ target_axes: e.target_axes, source_axes: e.source_axes })}>
                      {e.label}{e.id ? ` · ${e.id}` : ""}
                    </span>
                  ))}
                </div>
              )}
            </Card>
          </div>

          {warnings.length > 0 && (
            <div className="col" style={{ gap: 5 }}>
              {warnings.map((w, i) => (
                <div key={i} className="dbg-alert dbg-alert-info" role="status" data-testid="mix-warning">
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
