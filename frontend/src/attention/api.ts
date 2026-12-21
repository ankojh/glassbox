// Typed client for ticket 25's Python-authoritative attention 3D graph.
import { api } from "../api";

export const ATTENTION3D_SCHEMA = "glassbox.v2.attention3d";
export const ATTENTION3D_VERSION = 1;

export type Attention3DSurface = "score" | "mask" | "probability" | "contribution";
export type Attention3DStack = "heads" | "slots";
export type Attention3DAxisMode = "position" | "uid";

export type Attention3DRequest = {
  control_id: string;
  owner_capability: string;
  expected_revision: number;
  cursor: string;
  slot?: number | null;
  stack?: Attention3DStack;
  head?: number;
  kv_group?: number | null;
  surface?: Attention3DSurface;
  dim?: number;
  query?: number | null;
  key?: number | null;
  axis_mode?: Attention3DAxisMode;
  top_n?: number;
  compare_slot?: number | null;
  query_start?: number | null;
  query_count?: number | null;
  key_start?: number | null;
  key_count?: number | null;
};

export type Attention3DCell = {
  id: string;
  stack_index: number;
  stack_key: string;
  stack_kind: "head" | "slot";
  slot: number;
  slot_id: string;
  source_layer: number;
  occurrence: number;
  head: number;
  query_head: number;
  kv_head: number;
  query_index: number;
  query_uid: number;
  key_index: number;
  key_uid: number;
  query_text: string | null;
  key_text: string | null;
  query_axis_label?: string;
  key_axis_label?: string;
  surface: Attention3DSurface;
  computed: boolean;
  missing: boolean;
  masked: boolean;
  mask_allowed: boolean | null;
  missing_reason: string | null;
  status: "computed" | "masked" | "zero" | "uncomputed" | string;
  value: number | null;
  exact: string | null;
  sign: "positive" | "negative" | "zero" | null;
  is_zero: boolean;
  score: number | null;
  score_exact: string | null;
  softmax: number | null;
  softmax_exact: string | null;
  post_hook_mass: number | null;
  mass_exact: string | null;
  contribution: number | null;
  contribution_exact: string | null;
  mask_reasons: string[];
  self_exception: boolean;
  in_top_n: boolean;
  top_n_rank: number | null;
  filtered_out: boolean;
  derived: boolean;
  provenance?: string;
  recorded_value?: number | null;
  recorded_exact?: string | null;
  recorded_sign?: string | null;
  recorded_status?: string | null;
  recorded_masked?: boolean;
  recorded_computed?: boolean;
  recorded_is_zero?: boolean;
  delta_from_recorded?: number | null;
  delta_from_recorded_exact?: string | null;
  changed_from_recorded?: boolean | null;
  compare_computed?: boolean;
  compare_masked?: boolean;
  compare_status?: string;
  compare_value?: number | null;
  compare_exact?: string | null;
  delta?: number | null;
  delta_exact?: string | null;
  changed?: boolean | null;
};

export type Attention3DToken = {
  index: number;
  uid: number;
  id: number;
  text: string;
  piece: string;
  pos: number | null;
  src?: string | null;
  hidden?: boolean;
  axis_label: string;
  label: string;
};

export type Attention3DStackEntry = {
  stack_index: number;
  stack_key: string;
  stack_kind: "head" | "slot";
  slot: number;
  slot_id: string;
  source_layer: number;
  occurrence: number;
  head: number;
  query_head: number;
  kv_head: number;
  label: string;
  short_label: string;
  computed: boolean;
  missing_reason: string | null;
  recorded_events: Record<string, number>;
  z_recorded: boolean;
  missing_ops: string[];
  selected: boolean;
};

export type Attention3DResponse = {
  schema: string;
  version: number;
  ok: boolean;
  control_id: string;
  revision: number;
  session_revision: number;
  compute_revision: number;
  cursor: string;
  run_id: string;
  branch: number;
  sequence: string;
  state: string;
  paused: boolean;
  closed: boolean;
  view: string;
  parent_untouched: boolean;
  isolated_workspace: boolean;
  provenance: string;
  replay: Record<string, any>;
  recorded_replay: Record<string, any>;
  intervention_forecast: null | Record<string, any>;
  recorded_baseline: null | Record<string, any>;
  coverage: {
    windowed: boolean;
    complete: boolean;
    automatic: boolean;
    explicit: boolean;
    reason: string | null;
    query_start: number;
    query_end: number;
    query_count: number;
    query_total: number;
    key_start: number;
    key_end: number;
    key_count: number;
    key_total: number;
    grid: { stack_layers: number; full_cells: number; window_cells: number; max_cells: number; hard_cell_limit: number; within_limit: boolean };
    selected_query_in_window: boolean;
    selected_key_in_window: boolean;
    labels: Record<string, string>;
  };
  checkpoint_id?: string | null;
  capture_boundary_event?: number | null;
  recorded_through_event: number;
  event_total: number;
  event_floor: number;
  scope: any;
  input?: any;
  output?: any;
  spec: {
    slot: number;
    slot_id: string;
    source_layer: number;
    occurrence: number;
    stack: Attention3DStack;
    head: number;
    kv_group: number | null;
    surface: Attention3DSurface;
    dim: number;
    query: number;
    key: number;
    query_index: number;
    key_index: number;
    axis_mode: Attention3DAxisMode;
    top_n: number;
    compare_slot: number | null;
    compare_slot_id?: string | null;
    active_head: number;
    active_kv_head: number;
    active_stack_index: number;
    active_stack_key: string;
    surface_label: string;
    query_start?: number;
    query_end?: number;
    query_count?: number;
    query_total?: number;
    key_start?: number;
    key_end?: number;
    key_count?: number;
    key_total?: number;
    windowed?: boolean;
    window_automatic?: boolean;
    window_reason?: string | null;
    provenance?: string;
    capture_boundary_event?: number | null;
    checkpoint_id?: string | null;
  };
  architecture: {
    n_heads: number;
    n_kv_heads: number;
    d_head: number;
    hidden_size: number;
    context_length: number;
    slot_count: number;
    mapping_kind: string;
    head_mapping?: number[];
    layer_order?: number[];
  };
  axes: {
    query: Attention3DToken[];
    key: Attention3DToken[];
    stack: Attention3DStackEntry[];
    surface: Record<string, any>;
  };
  kv_groups: {
    kv_head: number;
    query_heads: number[];
    group_size: number;
    isolated: boolean;
    active_head_in_group: boolean;
    shared_value: string;
  }[];
  identity: {
    token_uids: number[];
    token_uids_source: string;
    recorded_event_uids_match_current_context: boolean;
    recorded_event_uids_checked_slots?: number[];
    recorded_pass_token_uids?: number[] | null;
    primary_pass_mode?: string | null;
    pass_modes_by_slot?: Record<string, string | null>;
    cached_inputs_used?: boolean;
    repeated_tokens: { text: string; indices: number[]; uids: number[] }[];
    labels?: Record<string, string>;
  };
  selection: {
    query_index: number;
    query_uid: number;
    key_index: number;
    key_uid: number;
    stack_index: number;
    stack_key: string;
    slot: number;
    slot_id: string;
    head: number;
    kv_head: number;
    cell_id: string;
    edge_id: string;
  };
  mass: Record<string, any>;
  scale: Record<string, any>;
  compare: null | {
    active: boolean;
    slot: number;
    slot_id: string;
    source_layer: number;
    occurrence: number;
    label: string;
    available: boolean;
    computed: boolean;
    reason: string | null;
    compared_on: string;
    selected_head: number;
    delta_formula: string;
    summary: Record<string, any>;
    scale: Record<string, any>;
    labels: Record<string, string>;
  };
  edit_state: {
    scores: {
      exists: boolean;
      active: boolean;
      revision: number;
      rule_count: number;
      entries: { id?: string; kind?: string; label?: string; stage?: string; field?: string }[];
      undo_count: number;
      virtual_edits: any;
    };
    mix: {
      exists: boolean;
      active: boolean;
      revision: number;
      rule_count: number;
      entries: { id?: string; kind?: string; label?: string; stage?: string; field?: string; anchor?: string }[];
      undo_count: number;
      virtual_edits: any;
    };
    child_active: boolean;
    parent_untouched: boolean;
    applied_rules?: { scores: any[]; mix: any[] };
    labels: Record<string, string>;
  };
  stats: Record<string, any>;
  events_used: Record<string, any>;
  cells: Attention3DCell[];
  edges: Record<string, any>[];
  selected_edge: Record<string, any>;
  validation: Record<string, any>;
  labels: Record<string, any>;
  warnings: string[];
};

export const attention3dApi = {
  graph: (req: Attention3DRequest, opts?: { signal?: AbortSignal }) =>
    api.post<Attention3DResponse>("/control/attention3d", req, opts),
};

export function attention3dErrText(e: any): string {
  const body = e?.data;
  const err = body?.error;
  if (err && typeof err === "object") {
    const reason = err.details?.reason ? ` (${err.details.reason})` : "";
    return `${err.code || "error"}: ${err.message || body?.detail || e?.message || "request failed"}${reason}`;
  }
  return String(body?.detail || e?.message || e || "request failed");
}

export function isAbort(e: any): boolean {
  return e?.name === "AbortError" || /aborted|cancelled/i.test(String(e?.message || ""));
}
