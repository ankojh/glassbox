import { create } from "zustand";
import { useEffect, useRef, useState } from "react";
import { api, troubleOf, type Trouble } from "./api";
import { isNarrow, panelFolded } from "./layout/narrow";
import type { FlowData, SamplerPreview } from "./flow/samplerPreview";
import type {
  ControlBookmark,
  ControlBreakpoint,
  ControlBranchSummary,
  ControlEventMetrics,
  ControlHistoryEvent,
  ControlHistorySummary,
  ControlReplayInfo,
  ControlRecovery,
  ControlSnapshot,
  EditAction,
  EditComparison,
  EditPreviewResponse,
  EditResultPayload,
  EditScope,
  EditTiming,
  EditWorkspaceSummary,
  PrefillMode,
  SliceCell,
  SliceChartData,
  SliceChartDrillGroup,
  SliceChartDrillResult,
  SliceChartKind,
  SliceChartOrder,
  SliceChartPoint,
  SliceChartScale,
  SlicePage,
  SliceReductionOp,
  SliceSearchResult,
  SliceView,
  TensorDescribeResponse,
  TensorSelection,
} from "./control";

export type Token = {
  i: number; uid: number; id: number; text: string; piece: string; pos: number; custom_pos: boolean;
  hidden: boolean; src: string; cached: boolean; stale: boolean;
  surprisal?: number | null; rank?: number | null; entropy?: number; pred?: { id: number; text: string; p: number };
};
export type Intervention = { id: number; type: string; enabled: boolean; [k: string]: any };
export type LabState = {
  revision: number; run_id?: string;
  model_revision?: number; model_id?: string | null; model_state?: "loaded" | "unloaded";
  tokens: Token[]; text: string; traced: boolean;
  cache: { slots: number; ghost: number; stale: number; disabled: number; edited: number; bytes: number; hits: number; misses: number; policy: string };
  interventions: Intervention[];
  vectors: { name: string; source: string; norm: number; [k: string]: any }[];
  sampler: Record<string, any>;
  knobs: Record<string, any>;
  default_knobs: Record<string, any>;
  modified_weights: string[];
  /** Goes up with every change to the weights or to the switches of Surgery. */
  weights_version?: number;
  compose: { mode: "chat" | "raw"; messages: { role: string; content: string; open?: boolean }[]; raw: string; template?: Record<string, any> };
  /** How the live tokens relate to `compose`: see Session.prompt_view. `holds` while they are exactly that prompt, plus what was generated. */
  prompt: { holds: boolean; length: number; text: string; messages: { role: string; content: string; open?: boolean }[] | null; own: [number, number] | null; marks: number };
  pos_offset: number;
  branches: { id: number; name: string; parent: number | null; fork_at: number | null; length: number; tail: string; current: boolean }[];
  branch: number;
};
export type Info = {
  arch: any; activations: string[]; stages: string[]; default_sampler: Record<string, any>; special: Record<string, number>; eos: number; threads: number; template: any;
  tokenizer?: { merges: number; byte_only: boolean };
  model_revision?: number; model_state?: "loaded" | "unloaded"; model?: any;
};

export type TabId =
  | "flow" | "debug" | "overview" | "tokens" | "embeddings" | "attention" | "mlp" | "residual" | "cache"
  | "sampling" | "weights" | "surgery" | "scratch" | "builder" | "training" | "experiments" | "learn" | "tour";

export type ViewportPlanSlot = {
  slot: number;
  slot_id: string;
  source: number;
  occurrence?: number;
};

/** Revision/branch/sequence/graph-plan scope attached to authoritative 3D viewport data. */
export type ViewportScope = {
  revision: number;
  compute_revision?: number;
  run_id?: string;
  branch?: number;
  sequence?: string;
  model_version?: number;
  graph_active?: boolean;
  graph_plan?: ViewportPlanSlot[];
  token_uids?: number[];
};

export type EvalDrilldown = {
  checkpoint_id: string;
  checkpoint_name?: string | null;
  run_id?: string | null;
  dataset_id: string;
  expected_revision?: number | null;
  split: "validation" | "test" | "train";
  confirm_final_test?: boolean;
  config: Record<string, any>;
  example_index: number;
  position: number;
  row_id?: string | null;
  window_index?: number | null;
  label_id?: number | null;
  nll?: number | null;
  delta_nll?: number | null;
  baseline_checkpoint_id?: string | null;
  candidate_checkpoint_id?: string | null;
  source: "evaluation" | "comparison";
};

export type EditorFocus = {
  kind: "cache" | "weights";
  nonce: number;
  slot?: number | null;
  uid?: number | null;
  layerSlot?: number;
  kvHead?: number;
  tensor?: string | null;
  row?: number;
  col?: number;
};

export type FlowChange = {
  id: string;
  label: string;
  ivId?: number;
  uid?: number;
  undo: () => Promise<void>;
};

export type DebugCommandAction =
  | "start" | "step" | "run_until" | "pause" | "cancel" | "context_clear"
  | "seek" | "bookmark" | "breakpoint" | "branch" | "branch_resume"
  | "edit_preview" | "edit_apply" | "edit_undo" | "edit_redo" | "edit_reset"
  | "edit_step" | "edit_run" | "text_apply";

export type DebugPending = {
  id: string;
  action: DebugCommandAction;
  purpose: string;
  payload: Record<string, any>;
  status: "inflight" | "lost";
  error?: string;
  startedAt: number;
  attempt: number;
  baseRevision?: number;
  baseCursor?: string;
};

export type DebugHistoryEntry = {
  key: string;
  action: string;
  label: string;
  snapshot: ControlSnapshot;
  receivedAt: number;
  replayed: boolean;
  commandId: string | null;
};

export type DebugLogEntry = {
  id: string;
  at: number;
  kind: "info" | "ok" | "warn" | "error" | "command";
  text: string;
};

export type DebugStartConfig = {
  prompt: string;
  promptMode: "raw" | "chat";
  prefill: PrefillMode;
  maxTokens: number;
  maxSteps: number;
  leaseSeconds: number;
};

export type DebugActionError = {
  code: string;
  message: string;
  action: string;
  at: number;
  recovery?: ControlRecovery;
  hint?: string;
  details?: Record<string, any>;
};

export type PredicateDraft = {
  phase: string;
  stage: string;
  operation: string;
  tokenUid: string;
  sourceLayer: string;
  slot: string;
  head: string;
  occurrence: string;
  nonfinite: "" | "any" | "none";
  thresholdMetric: "" | "min" | "max" | "absmax" | "mean";
  thresholdOp: "gt" | "gte" | "lt" | "lte" | "eq";
  thresholdValue: string;
  rankOp: "" | "eq" | "ne" | "gt" | "gte" | "lt" | "lte";
  rankValue: string;
  rankTokenId: string;
  skipCurrentOnce: boolean;
};

export const EMPTY_PREDICATE_DRAFT: PredicateDraft = {
  phase: "",
  stage: "",
  operation: "",
  tokenUid: "",
  sourceLayer: "",
  slot: "",
  head: "",
  occurrence: "",
  nonfinite: "",
  thresholdMetric: "",
  thresholdOp: "gte",
  thresholdValue: "",
  rankOp: "",
  rankValue: "",
  rankTokenId: "",
  skipCurrentOnce: true,
};

export type SliceAxisDraft = {
  mode: "all" | "index" | "range";
  index: string;
  start: string;
  stop: string;
  stride: string;
};

export type SliceReductionDraft = {
  op: SliceReductionOp | "";
  axes: string;
};

export type TensorSelectionScope = {
  controlId: string;
  runId: string;
  branch: number;
  sequence: string;
  revision: number;
  cursor: string;
  eventIndex: number;
  eventFingerprint: string;
  axes: string[];
  shape: number[];
};

export type TensorPin = {
  id: string;
  controlId: string;
  runId: string;
  branch: number;
  sequence: string;
  eventIndex: number;
  eventFingerprint: string;
  operation: string;
  revision: number;
  cursor: string;
  axes: string[];
  coord: number[];
  exact: string;
  value: number | string;
  masked: boolean;
  nonfinite: boolean;
  label: string;
  at: number;
};

export type ChartRange = { min: number; max: number };

export type ChartHistoryTraceMetric = "mean" | "min" | "max" | "absmax" | "numel" | "finite";
export type ChartHistoryTraceGroupBy = "event" | "layer";

export type ChartHistoryTraceSettings = {
  operation: string;
  metric: ChartHistoryTraceMetric;
  groupBy: ChartHistoryTraceGroupBy;
  tokenUid: string;
  layerFilter: string;
};

export type ChartBaseline = {
  id: string;
  pinnedAt: number;
  controlId: string;
  runId: string;
  branch: number;
  sequence: string;
  revision: number;
  cursor: string;
  eventIndex: number;
  eventFingerprint: string;
  operation: string;
  axes: string[];
  shape: number[];
  dtype: string;
  units: string;
  selection: TensorSelection | null;
  kind: SliceChartKind;
  scale: SliceChartData["scale"];
  domains: SliceChartData["domains"];
  points: SliceChartPoint[];
  returnedPoints: number;
  totalPoints: number;
  truncated: boolean;
  sourceLabel: string;
};

export type TensorTraceState = {
  mode: "off" | "axis" | "history";
  axis: string;
  fixed: Record<string, string>;
  history: ChartHistoryTraceSettings;
  data: SliceChartData | null;
  loading: boolean;
  error: string | null;
  fetchedAt: number | null;
  notice: string | null;
};

export const EMPTY_TENSOR_TRACE_STATE: TensorTraceState = {
  mode: "off",
  axis: "",
  fixed: {},
  history: {
    operation: "",
    metric: "mean",
    groupBy: "event",
    tokenUid: "",
    layerFilter: "",
  },
  data: null,
  loading: false,
  error: null,
  fetchedAt: null,
  notice: null,
};

export type TensorChartState = {
  kind: SliceChartKind;
  bins: number;
  scale: SliceChartScale;
  topN: number;
  order: SliceChartOrder;
  lockScale: boolean;
  lockedDomain: ChartRange | null;
  zoomDomain: ChartRange | null;
  brush: ChartRange | null;
  selectedBin: number | null;
  selectedGroup: SliceChartDrillGroup | null;
  drill: SliceChartDrillResult | null;
  drillLoading: boolean;
  drillError: string | null;
  data: SliceChartData | null;
  loading: boolean;
  error: string | null;
  fetchedAt: number | null;
  notice: string | null;
  baseline: ChartBaseline | null;
  trace: TensorTraceState;
};

export const EMPTY_TENSOR_CHART_STATE: TensorChartState = {
  kind: "histogram",
  bins: 32,
  scale: "linear",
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
  data: null,
  loading: false,
  error: null,
  fetchedAt: null,
  notice: null,
  baseline: null,
  trace: { ...EMPTY_TENSOR_TRACE_STATE, fixed: {}, history: { ...EMPTY_TENSOR_TRACE_STATE.history } },
};

export type SliceInspectorState = {
  eventIndex: number | null;
  eventFingerprint: string | null;
  scope: TensorSelectionScope | null;
  descriptor: TensorDescribeResponse | null;
  descriptorLoading: boolean;
  descriptorError: string | null;
  descriptorFetchedAt: number | null;
  axisDrafts: Record<string, SliceAxisDraft>;
  order: string[];
  reductions: SliceReductionDraft[];
  appliedSelection: TensorSelection | null;
  view: SliceView | null;
  page: SlicePage | null;
  pageLoading: boolean;
  pageError: string | null;
  pageFetchedAt: number | null;
  searchQuery: string;
  searchMode: "auto" | "coordinate" | "value";
  searchResult: SliceSearchResult | null;
  searchLoading: boolean;
  searchError: string | null;
  precision: number;
  scientific: boolean;
  selectedCell: SliceCell | null;
  focusRequest: { coord: number[]; seq: number } | null;
  pins: TensorPin[];
  lastCsv: { count: number; total: number; truncated: boolean; at: number } | null;
  notice: string | null;
  chart: TensorChartState;
};

export const EMPTY_SLICE_INSPECTOR: SliceInspectorState = {
  eventIndex: null,
  eventFingerprint: null,
  scope: null,
  descriptor: null,
  descriptorLoading: false,
  descriptorError: null,
  descriptorFetchedAt: null,
  axisDrafts: {},
  order: [],
  reductions: [],
  appliedSelection: null,
  view: null,
  page: null,
  pageLoading: false,
  pageError: null,
  pageFetchedAt: null,
  searchQuery: "",
  searchMode: "auto",
  searchResult: null,
  searchLoading: false,
  searchError: null,
  precision: 6,
  scientific: false,
  selectedCell: null,
  focusRequest: null,
  pins: [],
  lastCsv: null,
  notice: null,
  chart: EMPTY_TENSOR_CHART_STATE,
};

export type DebugEditDraft = {
  action: EditAction;
  timing: EditTiming;
  scope: EditScope;
  value: string;
  factor: string;
  min: string;
  max: string;
  seed: string;
  std: string;
  paste: string;
  autoRun: boolean;
};

export type DebugEditState = {
  draft: DebugEditDraft;
  preview: EditPreviewResponse | null;
  previewLoading: boolean;
  previewError: string | null;
  busy: boolean;
  error: string | null;
  workspace: EditWorkspaceSummary | null;
  comparison: EditComparison | null;
  lastResult: EditResultPayload | null;
  notice: string | null;
};

export const EMPTY_EDIT_DRAFT: DebugEditDraft = {
  action: "scalar",
  timing: "after",
  scope: "one_shot",
  value: "0.0",
  factor: "2.0",
  min: "",
  max: "",
  seed: "1",
  std: "0.1",
  paste: "",
  autoRun: true,
};

export const EMPTY_DEBUG_EDIT_STATE: DebugEditState = {
  draft: { ...EMPTY_EDIT_DRAFT },
  preview: null,
  previewLoading: false,
  previewError: null,
  busy: false,
  error: null,
  workspace: null,
  comparison: null,
  lastResult: null,
  notice: null,
};

export type DebugTextState = {
  preview: any | null;
  previewLoading: boolean;
  previewError: string | null;
  busy: boolean;
  error: string | null;
  workspace: any | null;
  lastResult: any | null;
  notice: string | null;
};

export const EMPTY_DEBUG_TEXT_STATE: DebugTextState = {
  preview: null,
  previewLoading: false,
  previewError: null,
  busy: false,
  error: null,
  workspace: null,
  lastResult: null,
  notice: null,
};

export type DebugState = {
  snapshot: ControlSnapshot | null;
  capability: string | null;
  history: DebugHistoryEntry[];
  viewKey: string | null;
  pending: Record<string, DebugPending>;
  progress: ControlSnapshot | null;
  progressAt: number | null;
  transport: "idle" | "online" | "offline" | "lost";
  transportError: string | null;
  ownershipLost: boolean;
  ownershipMessage: string | null;
  runIntent: boolean;
  /** A run is being set up for the tools outside Debug, and has not read the whole text yet. */
  settingUp?: boolean;
  runChunks: number;
  statusSyncedAt: number | null;
  leaseSyncedAt: number;
  log: DebugLogEntry[];
  logSeq: number;
  actionError: DebugActionError | null;
  notice: string | null;
  lastAck: { action: string; at: number; commandId: string | null; replayed: boolean } | null;
  startConfig: DebugStartConfig | null;
  promptDraft: string;
  promptMode: "raw" | "chat";
  prefillMode: PrefillMode;
  maxTokens: number;
  maxSteps: number;
  leaseSeconds: number;
  promptSelStart: number | null;
  promptSelEnd: number | null;
  selToken: number | null;
  selWord: number | null;
  selOutputToken: number | null;
  selSamplerStage: number | null;
  layerChoice: "auto" | number;
  phaseFilter: string;
  stageFilter: string;
  focusId: string | null;
  // Bounded real event index, replay, bookmarks and typed breakpoints.
  events: ControlHistoryEvent[];
  eventTotal: number;
  eventFloor: number;
  eventEnd: number;
  eventsLoading: boolean;
  eventError: string | null;
  eventFetchedAt: number | null;
  historyMeta: ControlHistorySummary | null;
  selectedEventIndex: number | null;
  predicateDraft: PredicateDraft;
  predicateLabel: string;
  predicateTiming: "before" | "after";
  branchName: string;
  bookmarkLabel: string;
  // Read-only tensor descriptor/slice inspector bound to event + revision.
  slice: SliceInspectorState;
  // Reversible counterfactual child edits (isolated from the live parent).
  edit: DebugEditState;
  // Reversible text/tokenizer sandbox bound to this control/branch (ticket 10).
  text: DebugTextState;
};

const INITIAL_DEBUG_STATE: DebugState = {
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
  leaseSyncedAt: 0,
  log: [],
  logSeq: 0,
  actionError: null,
  notice: null,
  lastAck: null,
  startConfig: null,
  promptDraft: "",
  promptMode: "raw",
  prefillMode: "parallel",
  maxTokens: 8,
  maxSteps: 2048,
  leaseSeconds: 30,
  promptSelStart: null,
  promptSelEnd: null,
  selToken: null,
  selWord: null,
  selOutputToken: null,
  selSamplerStage: null,
  layerChoice: "auto",
  phaseFilter: "",
  stageFilter: "",
  focusId: null,
  events: [],
  eventTotal: 0,
  eventFloor: 0,
  eventEnd: -1,
  eventsLoading: false,
  eventError: null,
  eventFetchedAt: null,
  historyMeta: null,
  selectedEventIndex: null,
  predicateDraft: { ...EMPTY_PREDICATE_DRAFT },
  predicateLabel: "",
  predicateTiming: "after",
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
  edit: {
    ...EMPTY_DEBUG_EDIT_STATE,
    draft: { ...EMPTY_EDIT_DRAFT },
  },
  text: { ...EMPTY_DEBUG_TEXT_STATE },
};

export type FlowStoreState = {
  flow: FlowData | null;
  knownRev: number;
  flowInterventions: Intervention[];
  flowSamplerCfg: Record<string, any> | null;
  before: { flow: FlowData; preview: SamplerPreview | null; fromStation: number } | null;
  staleFrom: number | null;
  changes: Record<number, FlowChange[]>;
  editCounter: number;
  selLayerNum: number | null;
  /** For a layer that runs more than once: how often it already ran before the chosen place. */
  selLayerTime: number;
};

const INITIAL_FLOW_STATE: FlowStoreState = {
  flow: null,
  knownRev: -1,
  flowInterventions: [],
  flowSamplerCfg: null,
  before: null,
  staleFrom: null,
  changes: {},
  editCounter: 0,
  selLayerNum: null,
  selLayerTime: 0,
};

type Store = {
  state: LabState | null;
  info: Info | null;
  rev: number;
  modelRevision: number;
  activeModelId: string | null;
  syncModelRevision: (rev: any, modelId?: string | null) => void;
  tab: TabId;
  selPos: number | null;
  /** False until the reader, a lesson or a link picks a token (or a layer or head). Until then a page may suggest a better one. */
  pickedToken: boolean;
  pickedHead: boolean;
  selLayer: number; // layer *slot* in the current layer order
  selHead: number;
  generating: boolean;
  /** Why the server does not answer, or null while it does. */
  trouble: Trouble | null;
  lastStep: any | null;
  genLog: any[];
  error: string | null;
  theme: "light" | "dark";
  colorBy: "none" | "surprisal" | "entropy" | "cache" | "attention";
  lesson: number | null; // index of the active tour lesson
  tourOpen: boolean; // lesson panel expanded
  tourDone: Record<string, boolean>; // "lessonId:stepIndex" ticked steps
  tourData: Record<string, any>; // results stored by lesson actions
  flowDetailed: boolean;
  railCollapsed: Record<string, boolean>;
  flowState: FlowStoreState;
  debug: DebugState;
  editorFocus: EditorFocus | null;
  evalDrilldown: EvalDrilldown | null;
  setEvalDrilldown: (d: EvalDrilldown | null) => void;
  requestEditorFocus: (focus: Omit<EditorFocus, "nonce">) => void;
  clearEditorFocus: (nonce: number) => void;
  setDebug: (patch: Partial<DebugState> | ((prev: DebugState) => Partial<DebugState>)) => void;
  setFlowDetailed: (v: boolean) => void;
  setRailCollapsed: (tab: TabId, collapsed: boolean) => void;
  toggleRail: (tab: TabId) => void;
  setFlowState: (patch: Partial<FlowStoreState> | ((prev: FlowStoreState) => Partial<FlowStoreState>)) => void;
  tickStep: (key: string, v: boolean) => void;
  setTab: (t: TabId) => void;
  select: (p: Partial<Pick<Store, "selPos" | "selLayer" | "selHead">>) => void;
  setState: (s: LabState) => void;
  refresh: (options?: { signal: AbortSignal }) => Promise<void>;
  act: (path: string, body?: any) => Promise<any>;
  setError: (e: string | null) => void;
  set: (p: Partial<Store>) => void;
};

const initialTheme = (): "light" | "dark" => {
  try {
    const t = localStorage.getItem("lab-theme");
    if (t === "light" || t === "dark") return t;
  } catch {}
  return window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light";
};

function loadDone(): Record<string, boolean> {
  try { return JSON.parse(localStorage.getItem("lab-tour") || "{}"); } catch { return {}; }
}

function loadFlowDetailed(): boolean {
  try {
    return localStorage.getItem("lab-flow-detailed") === "1";
  } catch {}
  return false;
}

function loadRailCollapsed(): Record<string, boolean> {
  try {
    const raw = localStorage.getItem("lab-rail");
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === "object") return { flow: true, ...parsed };
    }
  } catch {}
  return { flow: true };
}

const freshInitialDebug = (): DebugState => JSON.parse(JSON.stringify(INITIAL_DEBUG_STATE));
const freshInitialFlow = (): FlowStoreState => JSON.parse(JSON.stringify(INITIAL_FLOW_STATE));

export const useLab = create<Store>((set, get) => ({
  state: null,
  info: null,
  rev: 0,
  modelRevision: 0,
  activeModelId: null,
  syncModelRevision: (rev, modelId) => {
    const n = Number(rev);
    if (!Number.isFinite(n) || n < 0) return;
    const cur = get().modelRevision;
    const changed = cur > 0 && n !== cur;
    const patch: Partial<Store> = { modelRevision: n };
    if (modelId !== undefined) patch.activeModelId = modelId;
    if (changed) {
      // Traces, breakpoints, debug history and guided tour state belong to the
      // previous model revision; clear them so stale UI is never shown as current.
      Object.assign(patch, {
        debug: freshInitialDebug(),
        tourDone: {},
        tourData: {},
        lesson: null,
        flow: null,
        flowState: freshInitialFlow(),
        editorFocus: null,
        // A layer or head picked on the last model may not exist on this one; 0 always does.
        selLayer: 0,
        selHead: 0,
        pickedHead: false,
        lastStep: null,
        genLog: [],
        error: null,
      });
      try { localStorage.removeItem("lab-tour"); } catch {}
    }
    set(patch as any);
  },
  tab: "flow",
  selPos: null,
  pickedToken: false,
  pickedHead: false,
  selLayer: 0, // set to startLayer() once the server has described the model
  selHead: 0,
  generating: false,
  trouble: null,
  lastStep: null,
  genLog: [],
  error: null,
  theme: initialTheme(),
  colorBy: "none",
  lesson: null,
  tourOpen: true,
  tourDone: loadDone(),
  tourData: {},
  flowDetailed: loadFlowDetailed(),
  railCollapsed: loadRailCollapsed(),
  flowState: INITIAL_FLOW_STATE,
  debug: INITIAL_DEBUG_STATE,
  editorFocus: null,
  evalDrilldown: null,
  setEvalDrilldown: (d) => set({ evalDrilldown: d }),
  requestEditorFocus: (focus) => set({ editorFocus: { ...focus, nonce: Date.now() + Math.random() } }),
  clearEditorFocus: (nonce) =>
    set((s) => (s.editorFocus && s.editorFocus.nonce === nonce ? { editorFocus: null } : {})),
  setDebug: (patch) =>
    set((s) => ({
      debug: {
        ...s.debug,
        ...(typeof patch === "function" ? patch(s.debug) : patch),
      },
    })),
  setFlowDetailed: (v) => {
    set({ flowDetailed: v });
    try { localStorage.setItem("lab-flow-detailed", v ? "1" : "0"); } catch {}
  },
  setRailCollapsed: (tab, collapsed) => {
    const next = { ...get().railCollapsed, [tab]: collapsed };
    set({ railCollapsed: next });
    try { localStorage.setItem("lab-rail", JSON.stringify(next)); } catch {}
  },
  toggleRail: (tab) => {
    get().setRailCollapsed(tab, !panelFolded(get().railCollapsed, tab, isNarrow()));
  },
  setFlowState: (patch) =>
    set((s) => ({
      flowState: {
        ...s.flowState,
        ...(typeof patch === "function" ? patch(s.flowState) : patch),
      },
    })),
  tickStep: (key, v) => {
    const d = { ...get().tourDone, [key]: v };
    set({ tourDone: d });
    try { localStorage.setItem("lab-tour", JSON.stringify(d)); } catch {}
  },
  setTab: (tab) => set({ tab }),
  select: (p) => set((s) => ({
    ...p,
    ...(p.selPos != null && { pickedToken: true }), ...((p.selLayer !== undefined || p.selHead !== undefined) && { pickedHead: true }),
    ...fitSelection(s.state, s.info, { ...s, ...p }) })),
  setState: (s) => {
    if (s && (s as any).model_revision !== undefined) {
      get().syncModelRevision((s as any).model_revision, (s as any).model_id ?? undefined);
    }
    const n = s.tokens.length;
    const sp = get().selPos;
    const kept = sp !== null && sp < n;
    set({ state: s, rev: get().rev + 1, selPos: kept ? sp : n ? n - 1 : null, ...(!kept && { pickedToken: false }), ...fitSelection(s, get().info, get()) });
  },
  refresh: async (options) => {
    const { rev, modelRevision, flowState } = get();
    const stale = () => options && (options.signal.aborted || rev !== get().rev || modelRevision !== get().modelRevision ||
      flowState.editCounter !== get().flowState.editCounter);
    try {
      const s = await api.get<LabState>("/state", undefined, options);
      if (stale()) return;
      get().setState(s);
      set({ trouble: null });
    } catch (e: any) {
      if (stale()) return;
      set({ trouble: troubleOf(e) });
    }
  },
  act: async (path, body) => {
    try {
      const res = await api.post(path, body);
      if (res && res.tokens && res.cache) get().setState(res);
      else if (res && res.state) get().setState(res.state);
      return res;
    } catch (e: any) {
      set({ error: String(e.message || e) });
      throw e;
    }
  },
  setError: (error) => set({ error }),
  set: (p) => set((s) => {
    if (!p.info) return p;
    // A model described for the first time starts on its own default layer; after that, only repair.
    const before = revisionOf(s.info), now = revisionOf(p.info);
    const pick = !s.info || before !== now
      ? { selLayer: startLayer(nLayers(null, p.info)), selHead: 0 }
      : { selLayer: s.selLayer, selHead: s.selHead };
    return { ...p, ...fitSelection(s.state, p.info, pick) };
  }),
}));

/** Fetch an analysis endpoint, refetching whenever the lab state changes. */
export function useApi<T = any>(path: string | null, params?: Record<string, any>, extraDeps: any[] = []) {
  const rev = useLab((s) => s.rev);
  const generating = useLab((s) => s.generating);
  const [data, setData] = useState<T | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [again, setAgain] = useState(0);
  const key = JSON.stringify([path, params]);
  const seq = useRef(0);
  useEffect(() => {
    if (!path || generating) return;
    const my = ++seq.current;
    setLoading(true);
    api
      .get<T>(path, params)
      .then((d) => {
        if (my === seq.current) {
          setData(d);
          setError(null);
        }
      })
      .catch((e) => {
        if (my !== seq.current) return;
        // 422: the model's numbers grew too large to work out, so the answer from before the change no longer holds.
        if (e?.status === 422) setData(null);
        setError(String(e.message || e));
      })
      .finally(() => my === seq.current && setLoading(false));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, rev, generating, again, ...extraDeps]);
  return { data, loading, error, setData, reload: () => setAgain((n) => n + 1) };
}

/** Run a POST on demand (for experiments). */
export function useRun<T = any>() {
  const [data, setData] = useState<T | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const run = async (path: string, body?: any) => {
    setLoading(true);
    setError(null);
    try {
      const d = await api.post<T>(path, body);
      setData(d);
      const st: any = (d as any)?.state;
      if (st && st.tokens) useLab.getState().setState(st);
      return d;
    } catch (e: any) {
      setError(String(e.message || e));
    } finally {
      setLoading(false);
    }
  };
  return { data, loading, error, run, setData };
}

/** Stable key for a viewport data scope, reusing the run/branch/sequence/revision conventions of tensor selection scopes. */
export function viewportScopeKey(scope?: ViewportScope | null, fallbackRevision?: number): string {
  if (!scope) return `rev-${fallbackRevision ?? "unbound"}`;
  const plan = (scope.graph_plan ?? []).map((p) => `${p.slot}:${p.slot_id}:${p.source}:${p.occurrence ?? 0}`).join(",");
  return [
    scope.run_id ?? "run",
    `b${scope.branch ?? 0}`,
    `r${scope.revision ?? fallbackRevision ?? "?"}`,
    `m${scope.model_version ?? "?"}`,
    scope.sequence ?? "seq",
    plan || "plan",
  ].join("|");
}

export function layerName(slot: number, state: LabState | null): string {
  const order = state?.knobs?.layer_order;
  const li = order ? order[slot] : slot;
  return `L${li}`;
}

export function layerOf(slot: number, state: LabState | null): number {
  const order = state?.knobs?.layer_order;
  return order ? order[slot] : slot;
}

/** How many layer slots run, counting repeats. 0 until the server has described the model. */
export function nLayers(state: LabState | null, info: Info | null): number {
  const order = state?.knobs?.layer_order;
  return order ? order.length : Number(info?.arch?.n_layers) || 0;
}

/** Which slot to look at first: a third of the way in, where attention patterns are easy to read (10 of 30). */
export function startLayer(slots: number): number {
  return Math.max(0, Math.min(slots - 1, Math.round(slots / 3)));
}

const revisionOf = (info: Info | null) => info?.model_revision ?? info?.model?.model_revision;

/** Keep the picked layer slot and head inside the loaded model. */
export function fitSelection(state: LabState | null, info: Info | null, pick: { selLayer: number; selHead: number }) {
  const rev = revisionOf(info);
  // Mid-swap the state and the description can be about different models; the newer one is still on its way.
  const layers = state && rev !== undefined && state.model_revision !== undefined && Number(rev) !== Number(state.model_revision)
    ? nLayers(null, info) : nLayers(state, info);
  const heads = Number(info?.arch?.n_heads) || 0;
  const fit = (v: number, n: number) => (n ? Math.max(0, Math.min(n - 1, Math.trunc(v) || 0)) : v);
  return { selLayer: fit(pick.selLayer, layers), selHead: fit(pick.selHead, heads) };
}
