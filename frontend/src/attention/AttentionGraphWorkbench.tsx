import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useLab } from "../store";
import { Card } from "../components/ui";
import { controlApi } from "../control";
import { debugWorkspaceMounted, refreshStatus } from "../debug/controller";
import { AttentionGraph3D } from "../three/AttentionGraph3D";
import {
  attention3dApi,
  attention3dErrText,
  isAbort,
  type Attention3DAxisMode,
  type Attention3DRequest,
  type Attention3DResponse,
  type Attention3DStack,
  type Attention3DSurface,
} from "./api";
import "./attention.css";

type EditKind = "block" | "force" | "zero_v" | "isolate_z" | "zero_z";

let attnCmdSeq = 0;
function newCmd(prefix: string): string {
  attnCmdSeq += 1;
  let rand = "";
  try {
    if (typeof crypto !== "undefined" && crypto.randomUUID) rand = crypto.randomUUID().replace(/-/g, "").slice(0, 10);
  } catch {}
  if (!rand) rand = Math.random().toString(36).slice(2, 10);
  return `${prefix}-${rand}-${attnCmdSeq.toString(36)}`.slice(0, 100);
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

function isTransientRace(e: any): boolean {
  const err = e?.data?.error || {};
  const status = Number(e?.status ?? err.status ?? 0);
  return status === 409 || err.code === "stale" || err.code === "busy";
}

function fmt(v: any, digits = 6): string {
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

function fmtExact(v: any, exact?: string | null): string {
  if (typeof exact === "string" && exact) return exact;
  return fmt(v, 8);
}

function shortText(t: any, n = 16): string {
  const s = String(t ?? "").replace(/\n/g, "\\n").replace(/\t/g, "\\t");
  return s.length > n ? `${s.slice(0, n)}…` : s;
}

function signedText(v: any): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "—";
  if (v > 0) return `+${fmt(v, 6)}`;
  return fmt(v, 6);
}

function Pill({ tone, children, title }: { tone?: "ok" | "warn" | "ghost" | "accent" | "danger"; children: React.ReactNode; title?: string }) {
  return <span className={`pill${tone ? ` ${tone}` : ""}`} title={title}>{children}</span>;
}

export function AttentionGraphWorkbench({
  mode = "experiments",
  compact = false,
  height = 400,
}: {
  mode?: "experiments" | "debug";
  compact?: boolean;
  height?: number;
}) {
  const debug = useLab((s) => s.debug);
  const state = useLab((s) => s.state);
  const setTab = useLab((s) => s.setTab);
  const theme = useLab((s) => s.theme);
  const snap = debug.snapshot;
  const cap = debug.capability;
  const ownershipLost = debug.ownershipLost;
  const ready = !!snap && !!cap && !ownershipLost && !snap.closed;
  const snapKey = snap ? `${snap.control_id}:${snap.revision}:${snap.cursor}:${snap.session_revision ?? ""}:${snap.state}` : "";
  const base = useMemo(() => (snap && cap ? {
    control_id: snap.control_id,
    owner_capability: cap,
    expected_revision: snap.revision,
    cursor: snap.cursor,
  } : null), [snap?.control_id, snap?.revision, snap?.cursor, cap]);
  const steppingHeld = !!snap && (snap.state === "running" || snap.state === "pause_requested");
  const pausedReady = ready && !!snap && (snap.state === "ready" || snap.state === "paused" || snap.state === "complete");

  // Keep the debug control lease fresh while this view is used outside Debug.
  useEffect(() => {
    if (!pausedReady || debugWorkspaceMounted()) return;
    const t = window.setInterval(() => {
      const d = useLab.getState().debug;
      if (d.snapshot && d.capability && !d.ownershipLost && Object.keys(d.pending || {}).length === 0) {
        void refreshStatus({ quiet: true, reason: "Attention graph view open" });
      }
    }, 4500);
    return () => window.clearInterval(t);
  }, [pausedReady]);

  // ---- view controls ----
  const [stack, setStack] = useState<Attention3DStack>("heads");
  const [slot, setSlot] = useState<number | null>(null);
  const [activeHead, setActiveHead] = useState(0);
  const [kvGroup, setKvGroup] = useState<number | null>(null);
  const [lockHead, setLockHead] = useState(false);
  const [surface, setSurface] = useState<Attention3DSurface>("probability");
  const [dim, setDim] = useState(0);
  const [dimDraft, setDimDraft] = useState("0");
  const [axisMode, setAxisMode] = useState<Attention3DAxisMode>("position");
  const [queryIndex, setQueryIndex] = useState<number | null>(null);
  const [keyIndex, setKeyIndex] = useState<number | null>(null);
  const [topN, setTopN] = useState(8);
  const [topNDraft, setTopNDraft] = useState("8");
  const [compareSlot, setCompareSlot] = useState<number | null>(null);
  const [showDelta, setShowDelta] = useState(false);
  const [selectedCellId, setSelectedCellId] = useState<string | null>(null);
  const [appliedRange, setAppliedRange] = useState<{ query_start?: number; query_count?: number; key_start?: number; key_count?: number } | null>(null);
  const [rangeForm, setRangeForm] = useState({ qs: "", qc: "", ks: "", kc: "" });
  const [rangeError, setRangeError] = useState<string | null>(null);

  // ---- graph request ----
  const [graph, setGraph] = useState<Attention3DResponse | null>(null);
  const [graphLoading, setGraphLoading] = useState(false);
  const [graphError, setGraphError] = useState<string | null>(null);
  const requestSeq = useRef(0);

  const requestSpec = useMemo(() => ({
    slot: slot ?? undefined,
    stack,
    head: activeHead,
    kv_group: kvGroup,
    surface,
    dim,
    query: queryIndex ?? undefined,
    key: keyIndex ?? undefined,
    axis_mode: axisMode,
    top_n: topN,
    compare_slot: compareSlot ?? undefined,
    ...(appliedRange ? {
      query_start: appliedRange.query_start,
      query_count: appliedRange.query_count,
      key_start: appliedRange.key_start,
      key_count: appliedRange.key_count,
    } : {}),
  }), [slot, stack, activeHead, kvGroup, surface, dim, queryIndex, keyIndex, axisMode, topN, compareSlot, appliedRange]);
  const reqKey = JSON.stringify(requestSpec);

  // Keep auto-window coverage values mirrored in the range inputs when no explicit range is applied.
  useEffect(() => {
    if (appliedRange != null || !graph?.coverage) return;
    const c = graph.coverage;
    setRangeForm({
      qs: String(c.query_start), qc: String(c.query_count),
      ks: String(c.key_start), kc: String(c.key_count),
    });
  }, [appliedRange, graph?.coverage?.query_start, graph?.coverage?.query_count, graph?.coverage?.key_start, graph?.coverage?.key_count, graph?.revision, graph?.cursor]);

  useEffect(() => {
    if (!base) {
      setGraph(null);
      setGraphError(null);
      setGraphLoading(false);
      return;
    }
    if (steppingHeld) {
      setGraphLoading(false);
      return;
    }
    const ac = new AbortController();
    let cancelled = false;
    const seq = ++requestSeq.current;
    setGraphLoading(true);
    setGraphError(null);
    const timer = window.setTimeout(() => {
      const req: Attention3DRequest = { ...base, ...(requestSpec as any) };
      attention3dApi.graph(req, { signal: ac.signal })
        .then((d) => {
          if (cancelled || ac.signal.aborted || seq !== requestSeq.current) return;
          const live = useLab.getState().debug.snapshot;
          if (!live || live.control_id !== d.control_id) return;
          if (Number(live.revision) !== Number(d.revision) || String(live.cursor) !== String(d.cursor)) return;
          if ((d as any).ok === false) return;
          setGraph(d);
          setSelectedCellId((prev) => (prev == null && d.selection?.cell_id ? d.selection.cell_id : prev));
        })
        .catch((e: any) => {
          if (cancelled || ac.signal.aborted || isAbort(e) || seq !== requestSeq.current) return;
          if (isTransientRace(e)) return;
          setGraphError(attention3dErrText(e));
        })
        .finally(() => {
          if (!cancelled && !ac.signal.aborted && seq === requestSeq.current) setGraphLoading(false);
        });
    }, 110);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      ac.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [snapKey, cap, reqKey, steppingHeld]);

  const graphStale = !!graph && !!snap && (
    graph.control_id !== snap.control_id ||
    Number(graph.revision) !== Number(snap.revision) ||
    String(graph.cursor) !== String(snap.cursor) ||
    Number(graph.session_revision) !== Number(snap.session_revision ?? graph.session_revision)
  );
  const coverage = (graph as any)?.coverage ?? null;
  const rangeMatches = !graph ? false : (
    appliedRange == null
      ? coverage?.explicit !== true
      : coverage?.explicit === true &&
        (appliedRange.query_start == null || coverage?.query_start === appliedRange.query_start) &&
        (appliedRange.key_start == null || coverage?.key_start === appliedRange.key_start)
  );
  const specMatches = !!graph && (
    graph.spec.stack === stack &&
    graph.spec.head === activeHead &&
    graph.spec.surface === surface &&
    graph.spec.dim === dim &&
    graph.spec.axis_mode === axisMode &&
    graph.spec.top_n === topN &&
    (graph.spec.kv_group ?? null) === (kvGroup ?? null) &&
    (graph.spec.compare_slot ?? null) === (compareSlot ?? null) &&
    (slot == null || graph.spec.slot === slot) &&
    (queryIndex == null || graph.spec.query === queryIndex) &&
    (keyIndex == null || graph.spec.key === keyIndex) &&
    rangeMatches
  );
  const current = !!graph && !graphStale && specMatches && !steppingHeld;
  const busy = graphLoading || !current;

  const resolvedSlot = slot ?? graph?.spec.slot ?? 0;
  const resolvedQuery = queryIndex ?? graph?.spec.query_index ?? 0;
  const resolvedKey = keyIndex ?? graph?.spec.key_index ?? 0;
  const T = graph?.axes.query.length ?? 0;
  const nHeads = graph?.architecture?.n_heads ?? 0;
  const nKv = graph?.architecture?.n_kv_heads ?? 0;
  const dHead = graph?.architecture?.d_head ?? 0;
  const allHeads = useMemo(() => Array.from({ length: nHeads }, (_, i) => i), [nHeads]);
  const kvGroups = graph?.kv_groups ?? [];
  const headOptions = useMemo(() => {
    if (kvGroup == null) return allHeads;
    const g = kvGroups.find((x) => x.kv_head === kvGroup);
    return g ? g.query_heads : allHeads;
  }, [allHeads, kvGroup, kvGroups]);
  const planSlots = useMemo(() => {
    const raw: any[] = Array.isArray(graph?.scope?.graph_plan) ? graph!.scope.graph_plan : [];
    if (raw.length) {
      return raw.map((p: any, i: number) => ({
        slot: Number.isInteger(p?.slot) ? Number(p.slot) : i,
        slot_id: String(p?.slot_id ?? `slot-${i}`),
        source: Number(p?.source ?? i),
        occurrence: Number(p?.occurrence ?? 0),
      }));
    }
    return Array.from({ length: graph?.architecture?.slot_count ?? 0 }, (_, i) => ({
      slot: i, slot_id: `slot-${i}`, source: graph?.architecture?.layer_order?.[i] ?? i, occurrence: 0,
    }));
  }, [graph]);

  const selectCellById = useCallback((id: string) => {
    if (!graph) return;
    const cell = graph.cells.find((c) => c.id === id);
    if (!cell) return;
    setSelectedCellId(cell.id);
    setQueryIndex(cell.query_index);
    setKeyIndex(cell.key_index);
    if (stack === "heads") {
      setActiveHead(cell.head);
      if (kvGroup != null && Math.floor(cell.head / Math.max(1, nHeads / Math.max(1, nKv))) !== kvGroup) setKvGroup(null);
    } else {
      setSlot(cell.slot);
      setActiveHead(cell.head);
    }
  }, [graph, stack, kvGroup, nHeads, nKv]);

  const clearCellSelection = useCallback(() => {
    setSelectedCellId(null);
  }, []);

  const applyExplicitRange = useCallback(() => {
    const parseStrict = (raw: string, min: number, label: string): number | string => {
      const s = raw.trim();
      if (!/^\d+$/.test(s)) return `${label} must be a non-negative integer`;
      const n = Number(s);
      if (!Number.isSafeInteger(n) || n < min) return `${label} must be >= ${min}`;
      return n;
    };
    const qs = parseStrict(rangeForm.qs, 0, "query_start");
    if (typeof qs === "string") { setRangeError(qs); return; }
    const qc = parseStrict(rangeForm.qc, 1, "query_count");
    if (typeof qc === "string") { setRangeError(qc); return; }
    const ks = parseStrict(rangeForm.ks, 0, "key_start");
    if (typeof ks === "string") { setRangeError(ks); return; }
    const kc = parseStrict(rangeForm.kc, 1, "key_count");
    if (typeof kc === "string") { setRangeError(kc); return; }
    setRangeError(null);
    setAppliedRange({ query_start: qs, query_count: qc, key_start: ks, key_count: kc });
    setSelectedCellId(null);
  }, [rangeForm]);

  const useAutoRowWindow = useCallback(() => {
    setRangeError(null);
    setAppliedRange(null);
    setSelectedCellId(null);
  }, []);

  // ---- edit state (isolated ScoresEngine / MixEngine workspaces) ----
  const [editKind, setEditKind] = useState<EditKind>("block");
  const [editPreview, setEditPreview] = useState<any | null>(null);
  const [editPreviewLoading, setEditPreviewLoading] = useState(false);
  const [editPreviewError, setEditPreviewError] = useState<string | null>(null);
  const [editBusy, setEditBusy] = useState(false);
  const [editError, setEditError] = useState<string | null>(null);
  const [editNotice, setEditNotice] = useState<string | null>(null);
  const previewSeq = useRef(0);

  const sel: any = graph?.selected_edge ?? null;
  const selId = sel?.id ?? "";
  const selKey = `${selId}:${sel?.status ?? ""}:${sel?.masked ? "m" : ""}:${graph?.revision ?? ""}:${graph?.cursor ?? ""}:${graph?.spec?.surface ?? ""}:${graph?.spec?.dim ?? ""}`;
  useEffect(() => {
    setEditPreview(null);
    setEditPreviewError(null);
    setEditPreviewLoading(false);
    setEditError(null);
  }, [selKey]);

  const selComputed = !!sel?.computed;
  const selMasked = !!sel?.masked;
  const selPresent = !!sel?.present && !selMasked && selComputed;
  const canPreviewKind = useMemo(() => {
    if (!sel || busy || editBusy || editPreviewLoading) return false;
    if (!selComputed) return false;
    if (editKind === "block") return !selMasked;
    if (editKind === "force") return !selMasked && Number(sel.query?.index ?? 0) >= Number(sel.key?.index ?? 0);
    if (editKind === "zero_v") return true;
    if (editKind === "isolate_z") return selPresent;
    if (editKind === "zero_z") return true;
    return false;
  }, [sel, busy, editBusy, editPreviewLoading, editKind, selComputed, selMasked, selPresent]);

  const buildEditPayload = useCallback((): { engine: "scores" | "mix"; edit: Record<string, any>; inspect: Record<string, any> } | { error: string } => {
    if (!sel) return { error: "Select a computed edge first." };
    if (!selComputed) return { error: "Selected edge is uncomputed at the paused cursor." };
    const q = Number(sel.query?.index);
    const k = Number(sel.key?.index);
    const slotN = Number(sel.slot);
    const headN = Number(sel.head);
    const dimN = Number(sel.dim ?? dim);
    const inspect = { slot: slotN, head: headN, token: q, key: k, dim: dimN };
    if (editKind === "block" || editKind === "force") {
      return {
        engine: "scores",
        edit: { kind: editKind, slot: slotN, head: headN, token: q, key: k },
        inspect,
      };
    }
    if (editKind === "zero_v") {
      return {
        engine: "mix",
        edit: { kind: "zero", anchor: "v", slot: slotN, token: k, head: headN, dim: dimN },
        inspect,
      };
    }
    if (editKind === "isolate_z") {
      return {
        engine: "mix",
        edit: { kind: "isolate", anchor: "z", slot: slotN, token: q, head: headN, key: k, dim: dimN },
        inspect,
      };
    }
    return {
      engine: "mix",
      edit: { kind: "zero", anchor: "z", slot: slotN, token: q, head: headN, dim: dimN },
      inspect,
    };
  }, [sel, selComputed, editKind, dim]);

  const previewEdit = useCallback(async () => {
    if (!snap || !cap || !base || busy || editBusy) return;
    const payload = buildEditPayload();
    if ("error" in payload) {
      setEditPreviewError(payload.error);
      return;
    }
    setEditPreviewLoading(true);
    setEditPreviewError(null);
    setEditError(null);
    setEditNotice(null);
    const seq = ++previewSeq.current;
    try {
      let body: any;
      if (payload.engine === "scores") {
        body = await controlApi.scoresPreview({
          ...base,
          command_id: newCmd("attn-scores-preview"),
          op: "preview_edit",
          params: { edit: payload.edit, inspect: payload.inspect },
        });
      } else {
        body = await controlApi.mixPreview({
          ...base,
          command_id: newCmd("attn-mix-preview"),
          op: "preview_edit",
          params: { edit: payload.edit, inspect: payload.inspect },
        });
      }
      if (seq !== previewSeq.current) return;
      const live = useLab.getState().debug.snapshot;
      if (!live || live.control_id !== snap.control_id) return;
      if (body?.revision != null && Number(body.revision) !== Number(snap.revision)) return;
      if (body?.cursor != null && String(body.cursor) !== String(snap.cursor)) return;
      setEditPreview({ ...body, _engine: payload.engine, _inspect: payload.inspect });
    } catch (e: any) {
      if (seq !== previewSeq.current) return;
      setEditPreviewError(errText(e));
    } finally {
      if (seq === previewSeq.current) setEditPreviewLoading(false);
    }
  }, [snap, cap, base, busy, editBusy, buildEditPayload]);

  const applyEdit = useCallback(async () => {
    if (!snap || !cap || !base || busy || editBusy) return;
    if (!editPreview?.edit) {
      setEditError("Preview the edit first; apply commits only the validated isolated child workspace edit.");
      return;
    }
    const engine: "scores" | "mix" = editPreview._engine === "mix" ? "mix" : "scores";
    const inspect = editPreview._inspect ?? editPreview.selection ?? (() => {
      const p = buildEditPayload();
      return "inspect" in p ? p.inspect : {};
    })();
    const cleanEdit = { ...editPreview.edit };
    delete cleanEdit.id;
    setEditBusy(true);
    setEditError(null);
    setEditNotice(null);
    try {
      let body: any;
      if (engine === "scores") {
        body = await controlApi.scoresApply({
          ...base,
          command_id: newCmd("attn-scores-apply"),
          op: "edit",
          params: { edit: cleanEdit, inspect },
        });
      } else {
        body = await controlApi.mixApply({
          ...base,
          command_id: newCmd("attn-mix-apply"),
          op: "edit",
          params: { edit: cleanEdit, inspect },
        });
      }
      setEditPreview(null);
      setEditPreviewError(null);
      await refreshStatus({ quiet: true, reason: "attention graph edit apply" });
      const res = engine === "scores" ? body?.scores_result : body?.mix_result;
      const wsRev = res?.workspace_revision ?? res?.workspace?.revision ?? "?";
      setEditNotice(
        `${engine} edit applied to isolated child workspace rev ${wsRev}; parent session/cache untouched. Graph re-bound to control rev ${body?.revision ?? "?"} · ${body?.cursor ?? "?"}.`,
      );
    } catch (e: any) {
      setEditError(errText(e));
    } finally {
      setEditBusy(false);
    }
  }, [snap, cap, base, busy, editBusy, editPreview, buildEditPayload]);

  const runWorkspaceCommand = useCallback(async (engine: "scores" | "mix", op: "undo" | "reset") => {
    if (!snap || !cap || !base || editBusy || busy) return;
    setEditBusy(true);
    setEditError(null);
    setEditNotice(null);
    try {
      const body = engine === "scores"
        ? await controlApi.scoresApply({ ...base, command_id: newCmd(`attn-scores-${op}`), op, params: {} })
        : await controlApi.mixApply({ ...base, command_id: newCmd(`attn-mix-${op}`), op, params: {} });
      setEditPreview(null);
      setEditPreviewError(null);
      await refreshStatus({ quiet: true, reason: `attention graph ${engine} ${op}` });
      const res = engine === "scores" ? body?.scores_result : body?.mix_result;
      const wsRev = res?.workspace_revision ?? res?.workspace?.revision ?? "?";
      setEditNotice(`${engine} workspace ${op} applied (isolated child rev ${wsRev}); parent untouched.`);
    } catch (e: any) {
      setEditError(errText(e));
    } finally {
      setEditBusy(false);
    }
  }, [snap, cap, base, editBusy, busy]);

  const mass = graph?.mass ?? null;
  const scale = graph?.scale ?? null;
  const cmp = graph?.compare ?? null;
  const editState = graph?.edit_state ?? null;
  const provenance = (graph as any)?.provenance ?? "";
  const forecastMode = provenance === "intervention_forecast";
  const replayInfo = (graph as any)?.replay ?? null;
  const parentReplay = (graph as any)?.recorded_replay ?? replayInfo?.parent_recorded_replay ?? null;
  const cachedInputsUsed = !!(graph as any)?.identity?.cached_inputs_used || !!replayInfo?.cached_inputs_used;
  const passMode = (graph as any)?.identity?.primary_pass_mode ?? null;
  const scoresCount = Number(editState?.scores?.rule_count ?? 0);
  const mixCount = Number(editState?.mix?.rule_count ?? 0);
  const chosenSlotPlan = planSlots.find((p) => p.slot === resolvedSlot);
  const chosenSlotLabel = chosenSlotPlan ? `slot ${chosenSlotPlan.slot} · ${chosenSlotPlan.slot_id} → L${chosenSlotPlan.source}` : `slot ${resolvedSlot}`;

  if (!ready) {
    return (
      <Card
        title="Attention graph · query → key → shared value (3D)"
        hint="manual · paused control required"
        info="attention"
      >
        <p className="small">
          Follow one query through source keys, shared values and signed output on a selectable 3D attention graph:
          query tokens on X, key tokens on Z and heads or execution slots stacked on Y, with score / mask / probability /
          signed-contribution surfaces, sparse top-N edges, exact edge math, layer comparison and isolated block/force and
          ablation edits. It needs a live manual Debug control so every value is bound to a revision, paused cursor and
          authoritative graph plan.
        </p>
        <div className="row">
          <button type="button" className="btn primary" onClick={() => setTab("debug")} data-testid="attn-open-debug">
            Open Debug workspace
          </button>
          <span className="faint">Start a control, then Step or Run to an attention boundary and pause. Nothing runs automatically here.</span>
        </div>
      </Card>
    );
  }

  const activeStack = graph ? graph.axes.stack[graph.spec.active_stack_index] : null;
  const selectedCellInGraph = graph && selId ? graph.cells.find((c) => c.id === selId) ?? null : null;
  const rowCells = graph && activeStack
    ? graph.cells.filter((c) => c.stack_index === graph.spec.active_stack_index && c.query_index === graph.spec.query_index)
    : [];
  const maskedRowCells = rowCells.filter((c) => c.masked);
  const selectedEdges = graph?.edges ?? [];
  const selectedExtra = selectedEdges.find((e) => e.id === selId && e.drilldown_extra);

  return (
    <section
      className={`card attn3d-workbench${compact ? " compact" : ""}`}
      aria-label="Attention graph workbench"
      data-testid="attn-workbench"
      data-graph-rev={graph?.revision ?? ""}
      data-graph-cursor={graph?.cursor ?? ""}
      data-loading={graphLoading ? "1" : "0"}
      data-current={current ? "1" : "0"}
      data-stale={graphStale ? "1" : "0"}
      data-child-active={graph?.edit_state?.child_active ? "1" : "0"}
    >
      <div className="card-head attn3d-head">
        <h3>
          Attention graph · query → key → shared value
          <span className="pill accent">rev {graph?.revision ?? snap?.revision ?? "?"}</span>
          <span className="pill mono">{graph?.cursor ?? snap?.cursor ?? "—"}</span>
          {graph?.paused ? <span className="pill warn">paused cursor</span> : null}
          {graph && (
            <span className={`pill ${forecastMode ? "warn" : "ok"}`} data-testid="attn-provenance" data-provenance={provenance}>
              {forecastMode ? "INTERVENTION FORECAST · isolated (not recorded)" : "recorded pass replay · bounded"}
            </span>
          )}
          {graph?.edit_state?.child_active ? <span className="pill warn">isolated child edits</span> : <span className="pill ghost">parent view</span>}
          {graphStale ? <span className="pill warn">stale · refreshing</span> : null}
        </h3>
        <div className="row attn3d-head-actions">
          <button type="button" className="btn sm ghost" onClick={() => setTab("debug")} data-testid="attn-go-debug">
            Debug workspace
          </button>
          <button
            type="button"
            className="btn sm"
            onClick={() => {
              setSelectedCellId(null);
              setGraphError(null);
            }}
            data-testid="attn-refresh"
            title="Re-request the graph bound to the current revision/cursor (never advances the control)"
          >
            Refresh view
          </button>
        </div>
      </div>

      <div className="row attn3d-banner">
        <span className="pill" title="Authoritative Session.viewport_scope() graph plan and bound revision">
          {planSlots.length} execution slots · model v{graph?.scope?.model_version ?? "?"}{graph?.scope?.graph_active ? " · graph active" : ""}
        </span>
        <span className="pill">recorded through event #{graph?.recorded_through_event ?? "—"} of {graph?.event_total ?? "—"}</span>
        {graph && (
          <span className="pill" data-testid="attn-counts" data-computed={graph.stats.computed_cells} data-masked={graph.stats.masked_cells} data-zero={graph.stats.zero_cells} data-uncomputed={graph.stats.uncomputed_cells}>
            {graph.stats.computed_cells} computed · {graph.stats.masked_cells} masked gaps · {graph.stats.zero_cells} real zeros · {graph.stats.uncomputed_cells} uncomputed
          </span>
        )}
        <span className={`pill ${pausedReady ? "ok" : "warn"}`}>{snap?.state ?? "?"}</span>
        {graph && replayInfo && (
          <span
            className="pill"
            data-testid="attn-replay-info"
            data-boundary={graph.capture_boundary_event ?? ""}
            data-provenance={provenance}
            data-cached={cachedInputsUsed ? "1" : "0"}
            data-pass-mode={passMode ?? ""}
            title={replayInfo?.labels?.bounded || "bounded replay stops at the latest needed recorded boundary; later operations are not executed"}
          >
            bounded replay through event #{graph.capture_boundary_event ?? "—"} {replayInfo?.latest_needed_operation ?? parentReplay?.last_operation ?? "—"} slot {replayInfo?.latest_needed_slot ?? parentReplay?.last_slot ?? "—"} · cp {parentReplay?.from_checkpoint ?? "?"}@{parentReplay?.from_checkpoint_event ?? "?"}{cachedInputsUsed ? ` · cached inputs (${passMode ?? "cached"})` : ""} · no later ops
          </span>
        )}
        <span className="faint small">
          Every value below is computed in Python by a bounded recorded-pass replay from the checkpoint snapshot (or an explicit isolated intervention forecast when workspace rules are active),
          stopped at the latest already-recorded event needed by the displayed stack/compare/partial slots. Masked gaps, real zeros and uncomputed cells are distinct; no later operations are executed and picking/editing never advances the control.
        </span>
      </div>

      {steppingHeld && (
        <div className="dbg-alert dbg-alert-warn" role="status" data-testid="attn-held">
          <strong>Control is {snap?.state}</strong>
          <span>The graph is held until the control settles at a paused boundary; no request is sent while stepping.</span>
        </div>
      )}
      {!steppingHeld && graphLoading && (
        <div className="faint small attn3d-loading" data-testid="attn-loading">Replaying bounded recorded attention boundary in isolated Python…</div>
      )}
      {graphError && (
        <div className="dbg-alert dbg-alert-error" role="alert" data-testid="attn-error">
          <strong>Attention graph request</strong>
          <span>{graphError}</span>
        </div>
      )}

      <div className="attn3d-controls">
        <div className="attn3d-control-group">
          <span className="attn3d-group-title">Axes & stack</span>
          <div className="row attn3d-inline">
            <span className="faint">stack third axis</span>
            <button type="button" className={`btn sm${stack === "heads" ? " primary" : ""}`} onClick={() => { setStack("heads"); setSelectedCellId(null); setShowDelta(false); }} aria-pressed={stack === "heads"} data-testid="attn-stack-heads">heads</button>
            <button type="button" className={`btn sm${stack === "slots" ? " primary" : ""}`} onClick={() => { setStack("slots"); setSelectedCellId(null); setShowDelta(false); }} aria-pressed={stack === "slots"} data-testid="attn-stack-slots">slots / layers</button>
          </div>
          <label className="attn3d-field"><span className="faint">Execution slot / layer (primary)</span>
            <select className="input dbg-select" value={resolvedSlot} onChange={(e) => { setSlot(Number(e.target.value)); setSelectedCellId(null); }} data-testid="attn-slot">
              {planSlots.length === 0 && <option value={resolvedSlot}>slot {resolvedSlot}</option>}
              {planSlots.map((p) => (
                <option key={`${p.slot}-${p.slot_id}`} value={p.slot}>slot {p.slot} · {p.slot_id} → L{p.source}{p.occurrence > 0 ? ` #${p.occurrence + 1}` : ""}</option>
              ))}
            </select>
          </label>
          <label className="attn3d-field"><span className="faint">Active query head {stack === "heads" ? "(edges / selected row)" : "(all slots use this head)"}</span>
            <span className="row attn3d-inline">
              <select className="input dbg-select" value={headOptions.includes(activeHead) ? activeHead : headOptions[0] ?? 0} onChange={(e) => { setActiveHead(Number(e.target.value)); setSelectedCellId(null); }} data-testid="attn-head">
                {headOptions.map((h) => <option key={h} value={h}>head {h} · KV group {Math.floor(h / Math.max(1, nHeads / Math.max(1, nKv)))}</option>)}
              </select>
              <label className="attn3d-check" title="Keep only the active head on the 3D surface and lock it while changing layer">
                <input type="checkbox" checked={lockHead} onChange={(e) => {
                  const v = e.target.checked;
                  setLockHead(v);
                  if (v && graph) {
                    const cell = graph.cells.find((c) => c.stack_kind === "head" && c.head === activeHead && c.query_index === graph.selection.query_index && c.key_index === graph.selection.key_index);
                    if (cell) setSelectedCellId(cell.id);
                  }
                }} data-testid="attn-lock-head" />
                lock head
              </label>
              {lockHead && <Pill tone="accent">head {activeHead} locked</Pill>}
            </span>
          </label>
          <label className="attn3d-field"><span className="faint">Isolate KV group (shared keys/values)</span>
            <select className="input dbg-select" value={kvGroup == null ? "" : String(kvGroup)} onChange={(e) => {
              const v = e.target.value === "" ? null : Number(e.target.value);
              setKvGroup(v);
              setSelectedCellId(null);
              if (v != null && graph) {
                const g = graph.kv_groups.find((x) => x.kv_head === v);
                if (g && !g.query_heads.includes(activeHead)) setActiveHead(g.query_heads[0] ?? 0);
              }
            }} data-testid="attn-kv-group">
              <option value="">all KV groups</option>
              {kvGroups.map((g) => (
                <option key={g.kv_head} value={g.kv_head}>KV group {g.kv_head} · heads {g.query_heads.join(",")}</option>
              ))}
            </select>
          </label>
          <div className="row attn3d-inline">
            <span className="faint">token labels</span>
            <button type="button" className={`btn sm${axisMode === "position" ? " primary" : ""}`} onClick={() => setAxisMode("position")} aria-pressed={axisMode === "position"} data-testid="attn-axis-position">absolute positions</button>
            <button type="button" className={`btn sm${axisMode === "uid" ? " primary" : ""}`} onClick={() => setAxisMode("uid")} aria-pressed={axisMode === "uid"} data-testid="attn-axis-uid">real token UIDs</button>
          </div>
          <div className="small attn3d-note">
            {kvGroup != null && graph ? (() => {
              const g = graph.kv_groups.find((x) => x.kv_head === kvGroup);
              return g ? <><b>KV group {g.kv_head}:</b> heads {g.query_heads.join(", ")} share the same K/V rows and cache source. {g.shared_value}</> : null;
            })() : "Grouped-query KV groups share the same keys/values; isolate one to compare heads that read the same values."}
          </div>
        </div>

        <div className="attn3d-control-group">
          <span className="attn3d-group-title">Surface, dim & sparse budget</span>
          <div className="row attn3d-inline">
            <span className="faint">surface</span>
            {(["score", "mask", "probability", "contribution"] as Attention3DSurface[]).map((s) => (
              <button key={s} type="button" className={`btn sm${surface === s ? " primary" : ""}`} onClick={() => { setSurface(s); setEditPreview(null); }} aria-pressed={surface === s} data-testid={`attn-surface-${s}`}>{s}</button>
            ))}
          </div>
          <label className="attn3d-field"><span className="faint">Head dim for signed contribution (0–{Math.max(0, dHead - 1) || "?"})</span>
            <span className="row attn3d-inline">
              <input className="input mono attn3d-num" type="number" min={0} max={Math.max(0, dHead - 1)} value={dimDraft} onChange={(e) => setDimDraft(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter") { const n = Math.max(0, Math.min(Math.max(0, dHead - 1), Math.trunc(Number(dimDraft) || 0))); setDim(n); setDimDraft(String(n)); } }} onBlur={() => { const n = Math.max(0, Math.min(Math.max(0, dHead - 1), Math.trunc(Number(dimDraft) || 0))); if (Number.isFinite(n) && n !== dim) setDim(n); }} data-testid="attn-dim-input" />
              <input className="attn3d-slider" type="range" min={0} max={Math.max(0, dHead - 1)} step={1} value={Math.min(dim, Math.max(0, dHead - 1))} onChange={(e) => { const n = Number(e.target.value); setDim(n); setDimDraft(String(n)); }} aria-label="Drag head dim" data-testid="attn-dim-slider" />
              <Pill tone="ghost">dim {dim}</Pill>
            </span>
            <span className="faint small">{graph?.axes.surface?.formula}</span>
          </label>
          <label className="attn3d-field"><span className="faint">Sparse top-N budget per query row (0 = all, max 64)</span>
            <span className="row attn3d-inline">
              <input className="input mono attn3d-num" type="number" min={0} max={64} value={topNDraft} onChange={(e) => setTopNDraft(e.target.value)} onBlur={() => { const n = Math.max(0, Math.min(64, Math.trunc(Number(topNDraft) || 0))); setTopNDraft(String(n)); if (n !== topN) setTopN(n); }} onKeyDown={(e) => { if (e.key === "Enter") { const n = Math.max(0, Math.min(64, Math.trunc(Number(topNDraft) || 0))); setTopNDraft(String(n)); setTopN(n); } }} data-testid="attn-top-n-input" />
              <input className="attn3d-slider" type="range" min={0} max={32} step={1} value={Math.min(topN, 32)} onChange={(e) => { const n = Number(e.target.value); setTopN(n); setTopNDraft(String(n)); }} aria-label="Drag sparse top-N budget" data-testid="attn-top-n-slider" />
              <Pill>{topN === 0 ? "all keys kept" : `keep top ${topN}`}</Pill>
            </span>
          </label>
        </div>

        <div className="attn3d-control-group">
          <span className="attn3d-group-title">Row plane, compare layers & delta</span>
          <label className="attn3d-field"><span className="faint">Drag row plane · query row #{resolvedQuery} {graph?.axes.query[resolvedQuery]?.axis_label ?? ""}</span>
            <span className="row attn3d-inline">
              <input
                className="attn3d-slider attn3d-row-slider"
                type="range"
                min={0}
                max={Math.max(0, T - 1)}
                step={1}
                value={Math.min(resolvedQuery, Math.max(0, T - 1))}
                onChange={(e) => { const n = Number(e.target.value); setQueryIndex(n); setSelectedCellId(null); setEditPreview(null); }}
                aria-label="Drag query row plane"
                data-testid="attn-row-plane"
              />
              <Pill tone="accent">query #{resolvedQuery} · uid {graph?.axes.query[resolvedQuery]?.uid ?? "?"}</Pill>
            </span>
          </label>
          <label className="attn3d-field"><span className="faint">Selected key column (click a cell or edge in 3D/table to select exact edge)</span>
            <span className="row attn3d-inline">
              <select className="input dbg-select" value={Math.min(resolvedKey, Math.max(0, T - 1))} onChange={(e) => { setKeyIndex(Number(e.target.value)); setSelectedCellId(null); setEditPreview(null); }} data-testid="attn-key-select">
                {(graph?.axes.key ?? []).map((t) => (
                  <option key={`${t.index}-${t.uid}`} value={t.index}>key #{t.index} {shortText(t.text)} · {t.piece !== t.text ? `${shortText(t.piece, 8)} · ` : ""}uid {t.uid} · {t.axis_label}</option>
                ))}
              </select>
            </span>
          </label>
          <label className="attn3d-field"><span className="faint">Compare layers: stack B vs current A</span>
            <span className="row attn3d-inline">
              <select className="input dbg-select" value={compareSlot == null ? "" : String(compareSlot)} onChange={(e) => { const v = e.target.value === "" ? null : Number(e.target.value); setCompareSlot(v); setShowDelta(false); setEditPreview(null); }} data-testid="attn-compare-slot">
                <option value="">compare off</option>
                {planSlots.map((p) => (
                  <option key={`cmp-${p.slot}-${p.slot_id}`} value={p.slot}>B: slot {p.slot} · {p.slot_id} → L{p.source}</option>
                ))}
              </select>
              <button type="button" className={`btn sm${showDelta && cmp?.available ? " primary" : ""}`} disabled={!cmp?.available} onClick={() => setShowDelta((v) => !v)} aria-pressed={!!(showDelta && cmp?.available)} data-testid="attn-show-delta">Δ surface B − A</button>
            </span>
            <span className="faint small" data-testid="attn-compare-summary">
              {cmp ? (cmp.available ? (
                <>compared slot {cmp.slot} {cmp.slot_id} → L{cmp.source_layer} · paired {cmp.summary?.paired_cells ?? "—"} · changed {cmp.summary?.changed_cells ?? "—"} · max |Δ| {fmt(cmp.summary?.max_abs_delta, 6)}</>
              ) : (
                <>compare layer uncomputed at cursor: {cmp.reason}</>
              )) : "Choose a compare layer to inspect float64 B − A deltas on the selected edge and optional delta surface."}
            </span>
          </label>
          <div className="small attn3d-note">
            Row plane X = query token #{resolvedQuery} ({graph?.axes.query[resolvedQuery]?.label ?? "—"}). Each key keeps its own real UID even when token text repeats.
          </div>
        </div>

        <div className="attn3d-control-group">
          <span className="attn3d-group-title">Bounded query / key window</span>
          <div className="row attn3d-inline attn3d-range-inputs">
            <label className="attn3d-field"><span className="faint">query start</span>
              <input className="input mono attn3d-num" type="number" min={0} value={rangeForm.qs} onChange={(e) => setRangeForm({ ...rangeForm, qs: e.target.value })} data-testid="attn-range-qs" aria-label="Query window start" />
            </label>
            <label className="attn3d-field"><span className="faint">query count</span>
              <input className="input mono attn3d-num" type="number" min={1} value={rangeForm.qc} onChange={(e) => setRangeForm({ ...rangeForm, qc: e.target.value })} data-testid="attn-range-qc" aria-label="Query window count" />
            </label>
            <label className="attn3d-field"><span className="faint">key start</span>
              <input className="input mono attn3d-num" type="number" min={0} value={rangeForm.ks} onChange={(e) => setRangeForm({ ...rangeForm, ks: e.target.value })} data-testid="attn-range-ks" aria-label="Key window start" />
            </label>
            <label className="attn3d-field"><span className="faint">key count</span>
              <input className="input mono attn3d-num" type="number" min={1} value={rangeForm.kc} onChange={(e) => setRangeForm({ ...rangeForm, kc: e.target.value })} data-testid="attn-range-kc" aria-label="Key window count" />
            </label>
          </div>
          <div className="row attn3d-inline">
            <button type="button" className="btn sm primary" onClick={applyExplicitRange} data-testid="attn-range-apply">Apply query/key range</button>
            <button type="button" className={`btn sm${appliedRange == null ? " primary" : ""}`} onClick={useAutoRowWindow} data-testid="attn-range-auto">Auto selected-row window</button>
          </div>
          {rangeError && <div className="small warn" role="alert" data-testid="attn-range-error">{rangeError}</div>}
          {coverage && (
            <div
              className="small attn3d-wrap"
              data-testid="attn-coverage"
              data-windowed={coverage.windowed ? "1" : "0"}
              data-automatic={coverage.automatic ? "1" : "0"}
              data-explicit={coverage.explicit ? "1" : "0"}
              data-query-start={coverage.query_start}
              data-query-end={coverage.query_end}
              data-query-count={coverage.query_count}
              data-query-total={coverage.query_total}
              data-key-start={coverage.key_start}
              data-key-end={coverage.key_end}
              data-key-count={coverage.key_count}
              data-key-total={coverage.key_total}
              data-full-cells={coverage.grid?.full_cells ?? ""}
              data-window-cells={coverage.grid?.window_cells ?? ""}
              data-max-cells={coverage.grid?.max_cells ?? ""}
            >
              <div className="row attn3d-inline">
                <Pill tone={coverage.windowed ? "warn" : "ok"}>
                  {coverage.windowed
                    ? (coverage.automatic ? "automatic selected-row window" : "explicit query/key range")
                    : "full grid covered"}
                </Pill>
                <Pill tone="ghost">queries [{coverage.query_start}, {coverage.query_end}) of {coverage.query_total} · keys [{coverage.key_start}, {coverage.key_end}) of {coverage.key_total}</Pill>
                <Pill>cells {coverage.grid?.window_cells ?? "—"} / full {coverage.grid?.full_cells ?? "—"} · hard limit {coverage.grid?.max_cells ?? 16384}</Pill>
              </div>
              <div className="faint">
                {coverage.windowed
                  ? `window reason ${coverage.reason ?? "windowed"} · cells/edges list only this window; mass accounting for the selected row still uses all ${coverage.key_total} context keys. Expand via an explicit bounded range within the hard ${coverage.grid?.max_cells ?? 16384}-cell server limit.`
                  : "Full query × key grid is inside the hard cell budget."}
                {(!coverage.selected_query_in_window || !coverage.selected_key_in_window) ? " Selected query/key lies outside this window; selected edge exact math is still computed from the full captured matrices." : ""}
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="attn3d-mini-grid">
        <div className="attn3d-mini-card" data-testid="attn-mass-summary"
          data-computed={mass?.computed ? "1" : "0"}
          data-total-mass={mass?.total_post_hook_mass ?? ""}
          data-filtered-mass={mass?.filtered_post_hook_mass ?? ""}
          data-remainder-mass={mass?.remainder_post_hook_mass ?? ""}
          data-masked-mass={mass?.masked_post_hook_mass ?? ""}
          data-total-softmax={mass?.total_softmax_mass ?? ""}
          data-filtered-softmax={mass?.filtered_softmax_mass ?? ""}
          data-remainder-softmax={mass?.remainder_softmax_mass ?? ""}
          data-accounting-ok={mass?.accounting_ok ? "1" : "0"}
          data-softmax-accounting-ok={mass?.softmax_accounting_ok ? "1" : "0"}
          data-kept={mass?.kept_count ?? 0}
          data-omitted={mass?.omitted_count ?? 0}
          data-masked-keys={mass?.masked_key_count ?? 0}
        >
          <div className="attn3d-mini-title">Filtered mass · selected query row #{resolvedQuery} {activeStack ? `· ${activeStack.short_label}` : ""}{forecastMode ? " · forecast" : ""}</div>
          {mass?.computed ? (
            <>
              <div className="row attn3d-inline">
                <Pill tone={mass.accounting_ok ? "ok" : "danger"}>accounting {mass.accounting_ok ? "closes" : "MISMATCH"}</Pill>
                <Pill tone="ghost">{mass.kept_count} kept / {mass.allowed_count} allowed · {mass.masked_key_count} masked</Pill>
                <Pill tone={mass.normalized ? "ok" : "warn"}>{mass.normalized ? "mass normalized (total 1)" : "explicit non-normalized mass"}</Pill>
                {forecastMode && mass.recorded_baseline && <Pill tone="ghost">recorded baseline total {fmt(mass.recorded_baseline.total_post_hook_mass, 8)}</Pill>}
              </div>
              <div className="small mono attn3d-mass-lines">
                <div>total allowed post-hook mass <b>{fmt(mass.total_post_hook_mass, 9)}</b> · filtered (top-N kept) <b data-testid="attn-filtered-mass">{fmt(mass.filtered_post_hook_mass, 9)}</b> · remainder (omitted) <b data-testid="attn-remainder-mass">{fmt(mass.remainder_post_hook_mass, 9)}</b></div>
                <div>softmax total <b>{fmt(mass.total_softmax_mass, 9)}</b> · filtered <b>{fmt(mass.filtered_softmax_mass, 9)}</b> · remainder <b>{fmt(mass.remainder_softmax_mass, 9)}</b> · masked mass <b>{fmt(mass.masked_post_hook_mass, 9)}</b></div>
                <div className="faint">kept + remainder = {fmt((mass.filtered_post_hook_mass ?? 0) + (mass.remainder_post_hook_mass ?? 0), 9)} · selected extra outside budget mass {fmt(mass.selected_extra_post_hook_mass, 9)} · masked keys are excluded and never treated as zero weights</div>
              </div>
            </>
          ) : (
            <div className="small warn">Mass unavailable: slot uncomputed at paused cursor ({mass?.missing_reason ?? "uncomputed"}).</div>
          )}
        </div>

        <div className="attn3d-mini-card" data-testid="attn-scale-summary"
          data-max-abs={scale?.max_abs ?? ""}
          data-active-count={scale?.active?.count ?? ""}
          data-signed={scale?.signed ? "1" : "0"}
        >
          <div className="attn3d-mini-title">Active scale · {surface}{showDelta && cmp?.available ? " · delta B−A" : ""}</div>
          <div className="row attn3d-inline">
            <Pill>active max |v| {fmt(showDelta && cmp?.available ? cmp?.scale?.max_abs : scale?.max_abs, 6)}</Pill>
            <Pill tone={scale?.signed ? "warn" : "ghost"}>{scale?.signed ? "signed: negative ↓ below plane blue · positive ↑ orange" : "nonnegative: bars above layer plane"}</Pill>
          </div>
          <div className="small mono attn3d-mass-lines">
            <div>active (in top-N non-masked): min {fmt((showDelta && cmp?.available ? cmp?.scale?.active?.min : scale?.active?.min), 5)} · max {fmt((showDelta && cmp?.available ? cmp?.scale?.active?.max : scale?.active?.max), 5)} · count {showDelta && cmp?.available ? cmp?.scale?.active?.count : scale?.active?.count ?? 0}</div>
            <div>full computed non-masked: min {fmt((showDelta && cmp?.available ? cmp?.scale?.full?.min : scale?.full?.min), 5)} · max {fmt((showDelta && cmp?.available ? cmp?.scale?.full?.max : scale?.full?.max), 5)} · count {showDelta && cmp?.available ? cmp?.scale?.full?.count : scale?.full?.count ?? 0} · zero baseline 0.0</div>
            <div className="faint">{scale?.negative_encoding}</div>
          </div>
        </div>
      </div>

      <div className="attn3d-view-grid">
        <div className="attn3d-view-main">
          {graph ? (
            <AttentionGraph3D
              data={graph}
              scope={graph.scope ?? null}
              currentRevision={Number(graph.session_revision ?? snap?.session_revision ?? state?.revision ?? 0)}
              theme={theme}
              selectedId={selectedCellId ?? graph.selection?.cell_id ?? null}
              onSelectCell={(id) => selectCellById(id)}
              onClearSelection={clearCellSelection}
              showDelta={showDelta && !!cmp?.available}
              lockHead={lockHead}
              height={height}
            />
          ) : (
            <div className="attn3d-empty faint" data-testid="attn-empty">
              {graphLoading ? "Loading attention graph…" : graphError ? "Attention graph unavailable." : steppingHeld ? "Control is stepping; graph is held." : "No graph data yet. Pause the control at a recorded boundary."}
            </div>
          )}
          <div className="attn3d-picked-bar" data-testid="attn-picked"
            data-picked-id={selId}
            data-picked-status={sel?.status ?? ""}
            data-picked-masked={sel?.masked ? "1" : "0"}
            data-picked-computed={sel?.computed ? "1" : "0"}
          >
            {sel ? (
              <>
                <Pill tone="accent">selected edge</Pill>
                <span>stack {activeStack?.short_label ?? graph?.spec.active_stack_key}</span>
                <span>· slot {sel.slot} <span className="mono">{sel.slot_id}</span> → L{sel.source_layer}{sel.occurrence > 0 ? ` #${sel.occurrence + 1}` : ""}</span>
                <span>· head {sel.head} (kv {sel.kv_head}) · dim {sel.dim}</span>
                <span>· query #{sel.query?.index} <b>{shortText(sel.query?.text)}</b> (uid {sel.query?.uid}, {sel.query?.axis_label}) → key #{sel.key?.index} <b>{shortText(sel.key?.text)}</b> (uid {sel.key?.uid}, {sel.key?.axis_label})</span>
                <span>· {sel.computed ? (sel.masked ? <Pill tone="warn">masked gap · {sel.mask?.reasons?.join("+") || "masked"}</Pill> : sel.status === "zero" ? <Pill tone="ghost">real zero {fmtExact(sel.value, sel.exact)}</Pill> : <><b>{sel.status}</b> {sel.sign === "negative" ? "− negative" : sel.sign === "positive" ? "+ positive" : ""} = <span className="mono">{fmtExact(sel.value, sel.exact)}</span></>) : <Pill tone="danger">uncomputed · {sel.missing_reason}</Pill>}</span>
              </>
            ) : (
              <span className="faint">Pick a cell/edge in the 3D graph or linked table to inspect exact math, source cache slot and isolated edits.</span>
            )}
          </div>
        </div>
      </div>

      <div className="attn3d-lower-grid">
        <section className="attn3d-panel" aria-label="Selected edge exact math" data-testid="attn-selected-edge"
          data-id={sel?.id ?? ""}
          data-status={sel?.status ?? ""}
          data-masked={sel?.masked ? "1" : "0"}
          data-computed={sel?.computed ? "1" : "0"}
          data-present={sel?.present ? "1" : "0"}
          data-value={sel?.value ?? ""}
          data-exact={sel?.exact ?? ""}
          data-score={sel?.score?.value ?? ""}
          data-softmax={sel?.probability?.softmax ?? ""}
          data-mass={sel?.probability?.post_hook_mass ?? ""}
          data-contribution={sel?.contribution?.signed_contribution ?? ""}
          data-sign={sel?.sign ?? ""}
          data-cache-index={sel?.source_cache?.cache_index ?? ""}
          data-cache-kind={sel?.source_cache?.kind ?? ""}
          data-cache-label={sel?.source_cache?.source_cache_slot_label ?? ""}
          data-provenance={sel?.provenance ?? provenance}
          data-outside-window={sel?.outside_window ? "1" : "0"}
          data-recorded-value={sel?.recorded_baseline?.value ?? ""}
          data-recorded-status={sel?.recorded_baseline?.status ?? ""}
          data-delta-from-recorded={sel?.delta_from_recorded ?? ""}
        >
          <div className="attn3d-panel-head">
            <h4>Selected edge · exact math</h4>
            {sel && <Pill tone="ghost">event token UIDs {sel.query?.uid} → {sel.key?.uid}</Pill>}
            {sel && <Pill tone={forecastMode ? "warn" : "ok"}>{forecastMode ? "forecast child value" : "recorded replay value"}</Pill>}
          </div>
          {forecastMode && (
            <div className="attn3d-forecast-box" data-testid="attn-selected-forecast-note">
              <strong>Explicit intervention forecast (separate from recorded pass)</strong>
              <span>
                Displayed selected-edge values below are isolated child forecast values. Recorded parent baseline:
                {" "}{sel?.recorded_baseline ? (
                  sel.recorded_baseline.masked ? <b>masked gap</b> : <b className="mono">{fmtExact(sel.recorded_baseline.value, sel.recorded_baseline.exact)}</b>
                ) : "unavailable"} ({sel?.recorded_baseline?.status ?? "—"}) · Δ forecast−recorded {signedText(sel?.delta_from_recorded)}.
              </span>
            </div>
          )}
          {sel?.outside_window && (
            <p className="small" data-testid="attn-outside-window-note">
              <Pill tone="warn">outside displayed window</Pill> The selected query/key cell is not in the bounded query/key window, but its exact edge math is computed directly from the full captured matrices; mass still accounts the full row.
            </p>
          )}
          {!sel && <p className="faint small">Select an edge or cell to see score → mask → probability/mass → signed contribution, dot terms, source cache slot and layer delta.</p>}
          {sel && !sel.computed && (
            <p className="small" data-testid="attn-edge-missing-note">
              <Pill tone="danger">uncomputed region</Pill> {sel.missing_reason === "uncomputed_future_slot_or_operation"
                ? "This slot/operation has not executed yet at the paused cursor. Step or Run the control to record it; no score, weight or contribution is inferred."
                : sel.missing_reason === "token_not_in_recorded_pass"
                  ? "These tokens were not part of the recorded pass at this boundary."
                  : `No computed value is available (${sel.missing_reason ?? "missing"}).`}
            </p>
          )}
          {sel && sel.computed && (
            <div className="attn3d-edge-body" data-testid="attn-edge-body">
              <div className="attn3d-stage-grid">
                <div className="attn3d-stage-card">
                  <div className="attn3d-stage-title">1 · score <span className="faint">(pre-mask logit)</span></div>
                  <div className="mono attn3d-big">{sel.score?.value == null ? "—" : fmtExact(sel.score.value, sel.score.exact)}</div>
                  <div className="faint small">captured scores hook after score edits, before mask_apply</div>
                  <div className="small mono attn3d-wrap">
                    dot Σ q·k = {fmt(sel.dot_terms?.sum, 8)} · raw scaled = {fmt(sel.dot_terms?.raw_scaled_score, 8)} ({fmt(sel.dot_terms?.attn_scale, 6)}/√{fmt(sel.dot_terms?.sqrt_d_head, 4)}) · captured − raw = {signedText(sel.dot_terms?.captured_minus_raw_scaled)}
                    {sel.dot_terms?.derived ? <span className="faint"> · derived in float64{sel.dot_terms?.truncated ? " · vectors truncated" : ""}</span> : null}
                  </div>
                  {Array.isArray(sel.dot_terms?.products) && sel.dot_terms.products.length > 0 && (
                    <div className="attn3d-chip-list" data-testid="attn-dot-terms">
                      {sel.dot_terms.products.slice(0, 16).map((p: number, i: number) => (
                        <span key={i} className="attn3d-chip">d{i}: {fmt(sel.dot_terms.q?.[i], 4)}×{fmt(sel.dot_terms.k?.[i], 4)} = <b>{fmt(p, 5)}</b></span>
                      ))}
                      {sel.dot_terms.products.length > 16 && <span className="faint small">… {sel.dot_terms.products.length - 16} more terms</span>}
                    </div>
                  )}
                </div>

                <div className={`attn3d-stage-card${sel.masked ? " masked" : ""}`} data-testid="attn-mask-stage">
                  <div className="attn3d-stage-title">2 · mask</div>
                  <div className="attn3d-big">{sel.masked ? <span className="mono">−∞ masked gap</span> : <span className="mono">allowed</span>}</div>
                  {sel.masked ? (
                    <>
                      <div className="small">No weight and no contribution: this key is explicitly masked at <span className="mono">mask_apply</span>, never a real zero weight.</div>
                      <div className="row attn3d-inline">
                        {(sel.mask?.reasons ?? []).map((code: string) => (
                          <Pill key={code} tone="warn" title={sel.mask?.reason_labels?.[code] || code}>{code}</Pill>
                        ))}
                      </div>
                      <div className="faint small">{Object.values(sel.mask?.reason_labels || {}).join(" · ")}</div>
                    </>
                  ) : (
                    <div className="small">
                      allowed edge (self exception {sel.mask?.self_exception ? <b>note</b> : "no"} · causal {String(sel.mask?.causal)} · key visible {String(sel.mask?.key_visible)}).
                    </div>
                  )}
                </div>

                <div className="attn3d-stage-card">
                  <div className="attn3d-stage-title">3 · probability / post-hook mass</div>
                  {sel.masked ? (
                    <div className="small">
                      <Pill tone="warn">masked = −inf at masked stage</Pill> no softmax probability and no post-hook mass are reported for this masked key (null, not zero).
                    </div>
                  ) : (
                    <>
                      <div className="small">
                        softmax probability <b className="mono" data-testid="attn-softmax-val">{fmtExact(sel.probability?.softmax, sel.probability?.softmax_exact)}</b>
                      </div>
                      <div className="small">
                        post-hook mass (used by value mix) <b className="mono" data-testid="attn-mass-val">{fmtExact(sel.probability?.post_hook_mass, sel.probability?.post_hook_mass_exact)}</b>
                      </div>
                      <div className="faint small">row totals: softmax {fmt(sel.probability?.row_softmax_total, 8)} · post-hook mass {fmt(sel.probability?.row_post_hook_total_mass, 8)} · zero row {String(sel.probability?.zero_row)} · normalized {String(sel.probability?.mass_is_normalized)}</div>
                    </>
                  )}
                  <div className="faint small attn3d-wrap">{sel.probability?.formula}</div>
                </div>

                <div className="attn3d-stage-card">
                  <div className="attn3d-stage-title">4 · signed value contribution · dim {sel.dim}</div>
                  {sel.masked ? (
                    <div className="small">
                      <Pill tone="warn">masked edge has no contribution (null)</Pill> V at dim {fmt(sel.contribution?.v_at_dim, 7)} exists, but the masked edge contributes nothing and is not a real zero.
                    </div>
                  ) : (
                    <>
                      <div className="mono attn3d-big" data-testid="attn-contribution-val">
                        {sel.contribution?.signed_contribution == null ? "—" : `${sel.contribution?.sign === "negative" ? "− " : sel.contribution?.sign === "positive" ? "+ " : ""}${fmtExact(sel.contribution.signed_contribution, sel.contribution.signed_contribution_exact)}`}
                      </div>
                      <div className="small mono">mass {fmt(sel.contribution?.post_hook_mass, 8)} × V[key, kv{sel.kv_head}, dim {sel.dim}] {signedText(sel.contribution?.v_at_dim)} = <b>{signedText(sel.contribution?.signed_contribution)}</b></div>
                    </>
                  )}
                  <div className="faint small attn3d-wrap">{sel.contribution?.formula}</div>
                  {Array.isArray(sel.contribution?.dimension_terms) && sel.contribution.dimension_terms.length > 0 && (
                    <div className="attn3d-dim-terms">
                      {sel.contribution.dimension_terms.slice(0, 12).map((t: any) => (
                        <span key={t.dim} className={`attn3d-chip${t.dim === sel.dim ? " sel" : ""}`} title={`dim ${t.dim}: ${t.contribution == null ? "masked" : fmtExact(t.contribution, t.exact)}`}>
                          d{t.dim} {t.contribution == null ? "—" : signedText(t.contribution)}
                        </span>
                      ))}
                      {sel.contribution.dimension_terms.length > 12 && <span className="faint small">… {sel.contribution.dimension_terms.length - 12} more</span>}
                    </div>
                  )}
                </div>
              </div>

              <div className="attn3d-kv-grid">
                <div>
                  <span className="faint">z signed sum (derived from captured pattern × V at dim {sel.dim})</span>
                  <div className="mono">{fmt(sel.z_sum?.derived_signed_sum, 8)}</div>
                  <div className="faint small">
                    {sel.z_sum?.actual_available
                      ? <>actual pre-hook value_mix {fmt(sel.z_sum?.actual_pre_hook_value_mix, 8)} · post-hook z {fmt(sel.z_sum?.actual_post_hook_z, 8)} · rounding {signedText(sel.z_sum?.rounding)} · matches pre-hook <b>{String(sel.z_sum?.matches_actual_pre_hook)}</b> · z-hook effect {signedText(sel.z_sum?.z_hook_effect)}</>
                      : <>actual value_mix/z not recorded at this cursor yet; derived sum shown only (no run-ahead).</>}
                  </div>
                </div>
                <div>
                  <span className="faint">source cache slot</span>
                  <div className="mono" data-testid="attn-cache-slot">{sel.source_cache?.source_cache_slot_label ?? "—"}</div>
                  <div className="small">
                    cache v{sel.source_cache?.cache_version ?? "?"} · kind {sel.source_cache?.kind ?? "—"} · slot {sel.source_cache?.slot ?? "—"} ({sel.source_cache?.slot_id ?? "—"}) · key #{sel.source_cache?.key_index ?? "—"} uid {sel.source_cache?.key_uid ?? "—"} · kv_head {sel.source_cache?.kv_head ?? "—"}
                    {sel.source_cache?.cached ? ` · cache column ${sel.source_cache?.cache_index}` : ""}{sel.source_cache?.pending ? " · pending not cached yet" : ""}
                  </div>
                  {sel.source_cache?.detail && (
                    <div className="faint small">
                      {sel.source_cache.detail.source_label} · cache_value {fmt(sel.source_cache.detail.cache_value, 6)} · matches recomputed {String(sel.source_cache.detail.matches_recomputed)}
                    </div>
                  )}
                </div>
                <div>
                  <span className="faint">layer comparison {sel.compare ? `(B = slot ${sel.compare.slot} ${sel.compare.slot_id})` : ""}</span>
                  {sel.compare ? (
                    <>
                      <div className="mono">{sel.compare.available ? `${signedText(sel.compare.delta)} (B ${fmt(sel.compare.value, 7)} − A ${fmt(sel.value, 7)})` : "—"}</div>
                      <div className="faint small">
                        {sel.compare.available
                          ? `exact Δ ${sel.compare.delta_exact ?? "—"} · changed ${String(sel.compare.changed)} · B masked ${String(sel.compare.masked)}`
                          : sel.compare.compared_slot_computed ? `compare cannot be paired: ${sel.compare.status ?? "masked/unavailable"}` : `compare layer uncomputed at cursor (${sel.compare.reason})`}
                      </div>
                    </>
                  ) : (
                    <div className="faint small">Choose a compare layer above to see float64 B − A deltas for this edge.</div>
                  )}
                </div>
                <div>
                  <span className="faint">validation & provenance</span>
                  <div className="small">
                    masked edge not zero <b>{String(graph?.validation?.masked_edges_not_zero)}</b> · mass accounting <b>{String(graph?.validation?.mass_accounting_ok)}</b>
                    {Array.isArray(sel.mask?.reasons) && sel.mask.reasons.length > 0 ? ` · mask reasons ${sel.mask.reasons.join(", ")}` : ""}
                  </div>
                  <div className="faint small">{sel.validation?.labels?.dot}</div>
                </div>
              </div>
              <p className="faint small">{sel.labels?.masked_vs_zero}</p>
            </div>
          )}
        </section>

        <section className="attn3d-panel" aria-label="Sparse row edges and isolated edits" data-testid="attn-edit-panel">
          <div className="attn3d-panel-head">
            <h4>Query row drilldown & isolated edge edits</h4>
            {sel?.status && <Pill tone={sel.masked ? "warn" : "ghost"}>{sel.status}</Pill>}
            {selectedExtra && <Pill tone="accent">drilldown extra outside top-N</Pill>}
            {maskedRowCells.length > 0 && <Pill tone="warn">{maskedRowCells.length} masked gap{maskedRowCells.length === 1 ? "" : "s"}</Pill>}
          </div>

          {forecastMode && (
            <div className="attn3d-forecast-box" data-testid="attn-forecast-box" data-separate="1">
              <div className="row attn3d-inline">
                <Pill tone="warn">explicit intervention forecast</Pill>
                <Pill tone="ghost">separate from recorded pass replay</Pill>
                <Pill tone="ok">parent untouched</Pill>
              </div>
              <div className="small">
                Displayed surfaces/cells are forecast values from a bounded checkpoint-snapshot clone with the active isolated workspace rules, stopped at the same recorded boundary.
                They are not recorded pass values. Recorded parent baseline stays separate in each cell&apos;s <span className="mono">recorded_*</span> fields, selected-edge recorded baseline and mass baseline.
              </div>
              {sel && (
                <div className="small mono attn3d-wrap" data-testid="attn-forecast-baseline">
                  recorded parent: {sel.recorded_baseline ? (sel.recorded_baseline.masked ? "masked gap" : fmtExact(sel.recorded_baseline.value, sel.recorded_baseline.exact)) : "—"} ({sel.recorded_baseline?.status ?? "—"}) · forecast child: {sel.masked ? "masked gap" : fmtExact(sel.value, sel.exact)} ({sel.status}) · Δ forecast−recorded {signedText(sel.delta_from_recorded)}
                  {mass?.recorded_baseline ? ` · recorded mass total ${fmt(mass.recorded_baseline.total_post_hook_mass, 8)} vs forecast ${fmt(mass.total_post_hook_mass, 8)}` : ""}
                </div>
              )}
              {replayInfo?.labels?.forecast && <div className="faint small">{replayInfo.labels.forecast}</div>}
            </div>
          )}

          <div className="attn3d-row-key-list" data-testid="attn-row-keys">
            {rowCells.length === 0 && <span className="faint small">No computed row cells at this cursor.</span>}
            {rowCells.map((c) => (
              <button
                key={c.id}
                type="button"
                className={`attn3d-row-key${c.id === selId ? " sel" : ""}${c.masked ? " masked" : ""}${!c.computed ? " missing" : ""}${c.is_zero ? " zero" : ""}`}
                onClick={() => selectCellById(c.id)}
                title={`${c.masked ? "masked gap: " + (c.mask_reasons || []).join("+") : c.computed ? stateLabelForCell(c) : "uncomputed: " + c.missing_reason} · mass ${c.post_hook_mass == null ? "—" : fmt(c.post_hook_mass, 7)}`}
                data-testid={`attn-key-${c.key_index}`}
                data-state={c.computed ? (c.masked ? "masked" : c.is_zero ? "zero" : "computed") : "uncomputed"}
                data-in-top-n={c.in_top_n ? "1" : "0"}
                data-key-uid={c.key_uid}
              >
                <span className="attn3d-row-key-head">#{c.key_index} {shortText(c.key_text, 9)} · uid {c.key_uid}</span>
                <span className="attn3d-row-key-state">
                  {!c.computed ? "uncomputed" : c.masked ? "masked gap" : c.is_zero ? "real zero" : c.in_top_n ? `top-${c.top_n_rank}` : `outside top-${topN} (rank ${c.top_n_rank})`}
                </span>
                <span className="attn3d-row-key-val">
                  {!c.computed || c.masked ? "—" : c.surface === "mask" ? "allowed" : fmt(c.value, 5)}
                </span>
              </button>
            ))}
          </div>
          {graph && mass?.computed && (
            <div className="small mono attn3d-wrap" data-testid="attn-row-mass-line">
              row kept edges {selectedEdges.filter((e) => e.in_top_n).length} (top-N budget {mass.top_n_budget === 0 ? "all" : mass.top_n_budget}) · remainder {mass.omitted_count} omitted allowed key(s): mass {fmt(mass.remainder_post_hook_mass, 8)} · total {fmt(mass.total_post_hook_mass, 8)} · masked keys {mass.masked_key_count} (mass {fmt(mass.masked_post_hook_mass, 8)})
              {maskedRowCells.length > 0 ? ` · masked gaps at keys ${maskedRowCells.map((c) => `#${c.key_index}:${(c.mask_reasons || []).join("+") || "masked"}`).join(", ")}` : ""}
            </div>
          )}

          <div className="attn3d-edit-box">
            <div className="attn3d-panel-head">
              <h5>Edit selected edge (isolated child only)</h5>
              {editState?.child_active && <Pill tone="warn">child active</Pill>}
              <Pill tone="ok">parent untouched</Pill>
            </div>
            <div className="attn3d-controls attn3d-edit-controls">
              <label className="attn3d-field"><span className="faint">Edit kind</span>
                <select className="input dbg-select" value={editKind} onChange={(e) => { setEditKind(e.target.value as EditKind); setEditPreview(null); setEditPreviewError(null); }} data-testid="attn-edit-kind">
                  <option value="block">block edge (scores hook → −inf before masks)</option>
                  <option value="force">force edge (post-softmax one-hot; backwards only)</option>
                  <option value="zero_v">ablate: zero V source key at dim</option>
                  <option value="isolate_z">ablate: isolate this key contribution at z (dim)</option>
                  <option value="zero_z">ablate: zero z query/head output at dim</option>
                </select>
              </label>
              <div className="row attn3d-inline attn3d-edit-actions">
                <button type="button" className="btn sm" disabled={!canPreviewKind || !current} onClick={() => void previewEdit()} data-testid="attn-preview-edit">
                  {editPreviewLoading ? "Validating…" : "Preview edit (read-only)"}
                </button>
                <button type="button" className="btn sm primary" disabled={!editPreview?.edit || editBusy || busy || !current} onClick={() => void applyEdit()} data-testid="attn-apply-edit">
                  {editBusy ? "Applying…" : "Apply isolated child edit"}
                </button>
              </div>
            </div>
            <div className="faint small">
              ScoresEngine block/force rules and MixEngine V/z ablations run through their isolated workspaces; the graph shows them only as an explicit separate intervention forecast (bounded to the same recorded boundary), while recorded parent values stay in recorded_* fields / recorded_baseline.
              Applying an edit updates only the isolated child candidate; parent session, cache, interventions, weights and RNG stay untouched.
              {sel && !sel.computed ? " Selected edge is uncomputed; step the control first." : sel?.masked && (editKind === "block" || editKind === "force") ? " Selected edge is already a masked gap; block/force needs an allowed edge." : editKind === "force" && sel && Number(sel.query?.index ?? 0) < Number(sel.key?.index ?? 0) ? " Force only attends backwards (key index ≤ query index)." : ""}
            </div>

            {(editPreviewError || editError) && (
              <div className="dbg-alert dbg-alert-error" role="alert" data-testid="attn-edit-error">
                <strong>{editError ? "Workspace edit" : "Preview validation"}</strong>
                <span>{editError || editPreviewError}</span>
              </div>
            )}
            {editNotice && (
              <div className="dbg-alert" role="status" data-testid="attn-edit-notice">{editNotice}</div>
            )}
            {editPreview && (
              <div className="attn3d-preview-box" data-testid="attn-edit-preview" data-engine={editPreview._engine}>
                <div className="row attn3d-inline">
                  <Pill tone="accent">{editPreview._engine} preview</Pill>
                  <Pill>{editPreview.edit?.kind ?? editPreview.change?.kind ?? "edit"}{editPreview.edit?.anchor ? ` · ${editPreview.edit.anchor}` : ""}</Pill>
                  <Pill tone="ghost">read-only · explicit commit required</Pill>
                  <Pill tone={editPreview.parent_untouched ? "ok" : "warn"}>parent untouched {String(!!editPreview.parent_untouched)}</Pill>
                </div>
                <div className="small">{editPreview.edit?.label || editPreview.change?.label || "candidate edit"}</div>
                {editPreview._engine === "scores" ? (
                  <div className="small mono attn3d-wrap">
                    stage {editPreview.change?.stage ?? editPreview.edit?.stage ?? "—"} · validation matches <b>{String(editPreview.validation?.matches)}</b> · logit {fmt(editPreview.diff?.logit?.before, 7)} → {fmt(editPreview.diff?.logit?.after, 7)} · softmax {fmt(editPreview.diff?.softmax?.before, 7)} → {fmt(editPreview.diff?.softmax?.after, 7)} · mass {fmt(editPreview.diff?.post_hook_mass?.before, 7)} → {fmt(editPreview.diff?.post_hook_mass?.after, 7)} · allowed {String(editPreview.diff?.allowed?.before)} → {String(editPreview.diff?.allowed?.after)} · row total {fmt(editPreview.diff?.post_hook_total?.after, 7)} · entropy {fmt(editPreview.diff?.entropy_bits?.after, 5)} bits
                  </div>
                ) : (
                  <div className="small mono attn3d-wrap">
                    stage {editPreview.edit?.stage ?? "—"} · validation matches <b>{String(editPreview.validation?.matches)}</b> · target {fmt(editPreview.focus?.target_value_before, 7)} → {fmt(editPreview.focus?.target_value_after, 7)} (Δ {signedText(editPreview.focus?.target_delta)}) · Δ z pre-hook {signedText(editPreview.diff?.z_pre_hook?.delta)} · Δ z post-hook {signedText(editPreview.diff?.z_post_hook?.delta)} · Δ selected contribution {signedText(editPreview.diff?.selected_key_contribution?.delta)} · Δ o_proj {signedText(editPreview.diff?.o_proj_coord?.delta)} · Δ attn_out {signedText(editPreview.diff?.attn_out_coord?.delta)} · Δ resid_mid {signedText(editPreview.diff?.resid_mid_coord?.delta)} · Δ logit {signedText(editPreview.measured_effect?.logits?.delta_logit)} · Δ prob {signedText(editPreview.measured_effect?.logits?.delta_prob)} · KL {fmt(editPreview.measured_effect?.logits?.kl_before_to_after, 6)}
                  </div>
                )}
                <div className="faint small">{editPreview.edit?.description || editPreview.change?.description || editPreview.measured_effect?.labels?.measured_effect || editPreview.validation?.labels?.derived}</div>
              </div>
            )}
          </div>

          <div className="attn3d-workspaces">
            <div className="attn3d-ws-row">
              <span className="pill">scores workspace</span>
              <span className="small">rev {editState?.scores?.revision ?? 0} · {scoresCount} rule{scoresCount === 1 ? "" : "s"} · undo {editState?.scores?.undo_count ?? 0}</span>
              <button type="button" className="btn sm" disabled={busy || editBusy || scoresCount === 0} onClick={() => void runWorkspaceCommand("scores", "undo")} data-testid="attn-undo-scores">Undo scores edit</button>
              <button type="button" className="btn sm ghost" disabled={busy || editBusy || scoresCount === 0} onClick={() => void runWorkspaceCommand("scores", "reset")} data-testid="attn-reset-scores">Reset scores</button>
            </div>
            <div className="attn3d-ws-row">
              <span className="pill">mix workspace</span>
              <span className="small">rev {editState?.mix?.revision ?? 0} · {mixCount} rule{mixCount === 1 ? "" : "s"} · undo {editState?.mix?.undo_count ?? 0}</span>
              <button type="button" className="btn sm" disabled={busy || editBusy || mixCount === 0} onClick={() => void runWorkspaceCommand("mix", "undo")} data-testid="attn-undo-mix">Undo mix edit</button>
              <button type="button" className="btn sm ghost" disabled={busy || editBusy || mixCount === 0} onClick={() => void runWorkspaceCommand("mix", "reset")} data-testid="attn-reset-mix">Reset mix</button>
            </div>
            {editState?.child_active && (
              <div className="small attn3d-wrap" data-testid="attn-active-edits">
                active isolated edits: scores [{scoresCount}] {(editState.scores.entries || []).map((e) => `${e.kind ?? e.field ?? "edit"}${e.label ? `: ${e.label}` : ""}`).join(" · ") || "—"}; mix [{mixCount}] {(editState.mix.entries || []).map((e) => `${e.anchor ?? ""}${e.kind ?? e.field ?? "edit"}${e.label ? `: ${e.label}` : ""}`).join(" · ") || "—"}
              </div>
            )}
          </div>

          {(graph?.warnings?.length ?? 0) > 0 && (
            <div className="attn3d-warnings">
              {graph!.warnings.map((w, i) => <div key={i} className="small warn" data-testid={`attn-warning-${i}`}>• {w}</div>)}
            </div>
          )}
          <p className="faint small attn3d-wrap">{graph?.labels?.masking}</p>
          <p className="faint small attn3d-wrap">{graph?.labels?.filtering}</p>
        </section>
      </div>

      <footer className="attn3d-foot faint small">
        Python-authoritative calculations: bounded recorded-pass replay from the nearest checkpoint snapshot (including cached KV inputs) or an explicit separate intervention forecast, float64 dot terms/contributions/deltas, sparse top-N mass accounting over the full selected row and authoritative graph_plan slot_ids from Session.viewport_scope().
        Selection scope: {graph?.control_id ?? snap?.control_id} · run {graph?.run_id ?? "?"} · branch {graph?.branch ?? "?"} · seq {graph?.sequence ?? "?"} · provenance {provenance || "—"} · token UIDs {graph?.identity?.token_uids_source ?? "—"}.
        Replay stops at the latest needed recorded boundary event; later operations are not executed and picking/previewing/editing never advances the paused control.
      </footer>
    </section>
  );
}

function stateLabelForCell(c: any): string {
  if (!c.computed) return "uncomputed";
  if (c.masked) return "masked gap";
  if (c.is_zero) return "real zero";
  return c.in_top_n ? `computed top-${c.top_n_rank}` : `computed outside top-N (rank ${c.top_n_rank})`;
}

export default AttentionGraphWorkbench;
