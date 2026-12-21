// Typed client for ticket 24's Python-authoritative activation volume views.
import { api } from "../api";

export const VOLUME_SCHEMA = "glassbox.v2.volume";
export const VOLUME_VERSION = 1;

export type VolumeView = "parent" | "child" | "delta";
export type VolumeFeatureMode = "exact" | "statistic" | "binned";
export type VolumeStatistic = "mean" | "absmax" | "min" | "max" | "rms" | "l2";

export type VolumeAccessRequest = {
  control_id: string;
  owner_capability: string;
  expected_revision: number;
  cursor: string;
};

export type VolumeSpec = {
  operation: string;
  slot?: number | null;
  feature_mode: VolumeFeatureMode;
  feature?: number;
  bins?: number;
  statistic: VolumeStatistic;
  view?: VolumeView;
};

export type VolumeRequest = VolumeAccessRequest & VolumeSpec;

export type VolumeGraphRequest = VolumeAccessRequest & {
  slot?: number | null;
  operation?: string | null;
};

export type VolumeScalarRequest = VolumeRequest & {
  event_index?: number | null;
  token_uid?: number | null;
  token_index?: number | null;
  bin_index?: number;
  coord?: number[] | null;
};

export type VolumeCompareRequest = VolumeAccessRequest & {
  a: VolumeSpec;
  b: VolumeSpec;
};

export type VolumeBin = {
  index: number;
  lo: number;
  hi: number;
  count: number;
};

export type VolumeToken = {
  index: number;
  uid: number;
  id: number;
  text: string;
  piece: string;
  pos: number | null;
  src?: string | null;
  hidden?: boolean;
};

export type VolumeSlotAxis = {
  index: number;
  slot: number;
  slot_id: string;
  source_layer: number;
  occurrence: number;
  has_recorded_event: boolean;
};

export type VolumeCell = {
  id: string;
  operation: string;
  token_index: number;
  token_uid: number;
  token_id?: number;
  token_text?: string;
  token_piece?: string;
  token_pos?: number | null;
  slot_index: number;
  slot: number;
  slot_id: string;
  source_layer: number;
  occurrence: number;
  z_index: number;
  z_key: string;
  feature_mode: VolumeFeatureMode;
  feature_index: number;
  bin_index: number;
  bin_lo: number;
  bin_hi: number;
  bin_count: number;
  statistic: VolumeStatistic | null;
  selected_feature?: number | null;
  event_index?: number | null;
  event_fingerprint?: string | null;
  computed: boolean;
  missing: boolean;
  missing_reason?: string | null;
  future?: boolean;
  value: number | null;
  exact: string | null;
  nonfinite?: boolean;
  masked?: boolean;
  derived?: boolean;
  aggregation?: string | null;
  finite_count?: number;
  excluded_count?: number;
  terms_count?: number;
  coord?: number[] | null;
  parent_value?: number | null;
  parent_exact?: string | null;
  child_value?: number | null;
  child_exact?: string | null;
  delta?: number | null;
  delta_exact?: string | null;
  changed?: boolean | null;
  a_value?: number | null;
  a_exact?: string | null;
  b_value?: number | null;
  b_exact?: string | null;
  a_computed?: boolean;
  b_computed?: boolean;
  a_missing_reason?: string | null;
  b_missing_reason?: string | null;
  child_event_fingerprint?: string | null;
};

export type VolumeScope = {
  revision: number;
  compute_revision?: number;
  run_id?: string;
  branch?: number;
  sequence?: string;
  model_version?: number;
  graph_active?: boolean;
  graph_plan?: { slot: number; slot_id: string; source: number; occurrence?: number }[];
};

export type VolumeResponse = {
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
  view: VolumeView;
  recorded_through_event: number;
  event_total: number;
  event_floor: number;
  scope: VolumeScope;
  spec: VolumeSpec & { feature_dim: number };
  labels: Record<string, string>;
  axes: {
    token: VolumeToken[];
    slot: VolumeSlotAxis[];
    feature: {
      axis: string;
      axis_index: number;
      dim: number;
      mode: VolumeFeatureMode;
      statistic: VolumeStatistic | null;
      selected_feature: number | null;
      bins_requested: number;
      bin_count: number;
      bounds_rule: string;
      bins: VolumeBin[];
    };
    value: { axis: string; signed: boolean; zero_baseline: number; units: string; height_or_color: string };
  };
  domains: { min: number | null; max: number | null; absmax: number | null; zero: number; signed: boolean };
  stats: {
    total_cells: number;
    computed_cells: number;
    missing_cells: number;
    missing_reasons: Record<string, number>;
    tokens: number;
    slots: number;
    feature_bins: number;
    changed_cells?: number;
  };
  events_used: { event_index: number; operation: string; slot: number; slot_id?: string; source_layer: number; occurrence: number; fingerprint: string; shape: number[]; axes: string[] }[];
  cells: VolumeCell[];
  edit_compare?: {
    active: boolean;
    edits: number;
    edit_signature: string | null;
    child: Record<string, any> | null;
    parent_untouched: boolean;
  } | null;
};

export type VolumeGraphNode = {
  id: string;
  event_index: number;
  operation: string;
  phase?: string | null;
  stage?: string | null;
  slot: number;
  slot_index: number;
  slot_id: string;
  source_layer: number;
  occurrence: number;
  address?: string | null;
  dtype?: string | null;
  axes: string[];
  shape: number[];
  token_uids: number[];
  fingerprint?: string | null;
  computed: boolean;
  recorded: boolean;
  category: string;
  parents: string[];
  parent_refs: string[];
  external_parents: Record<string, any>[];
  children: string[];
};

export type VolumeGraphEdge = {
  parent: string;
  child: string;
  parent_event_index?: number;
  child_event_index: number;
  kind: string;
  external: boolean;
  parent_operation?: string;
};

export type VolumeGraphResponse = {
  schema: string;
  version: number;
  ok: boolean;
  control_id: string;
  revision: number;
  cursor: string;
  state: string;
  paused: boolean;
  recorded_through_event: number;
  scope: VolumeScope;
  filters: { slot: number | null; operation: string | null };
  labels: Record<string, string>;
  slots: {
    slot: number;
    slot_id: string;
    source: number;
    occurrence: number;
    slot_index: number;
    events: number;
    operations: string[];
  }[];
  nodes: VolumeGraphNode[];
  edges: VolumeGraphEdge[];
  unresolved_parents: Record<string, any>[];
  counts: {
    nodes: number;
    edges: number;
    external_edges: number;
    unresolved_parents: number;
    recorded_through_event: number;
  };
};

export type VolumeScalarResponse = {
  schema: string;
  version: number;
  ok: boolean;
  control_id: string;
  revision: number;
  session_revision: number;
  cursor: string;
  state: string;
  paused: boolean;
  recorded_through_event: number;
  scope: VolumeScope;
  event: {
    event_index: number;
    index: number;
    operation: string;
    phase?: string | null;
    stage?: string | null;
    slot: number;
    source_layer: number;
    occurrence: number;
    address?: string | null;
    dtype: string;
    axes: string[];
    shape: number[];
    fingerprint: string;
    token_uids: number[];
  };
  spec: VolumeSpec;
  labels: Record<string, string>;
  token: VolumeToken | null;
  row_index: number | null;
  axes: string[];
  shape: number[];
  dtype: string;
  mode: VolumeFeatureMode;
  statistic: VolumeStatistic | null;
  feature: {
    axis: string;
    axis_index: number;
    dim: number;
    mode: VolumeFeatureMode;
    statistic: VolumeStatistic | null;
    raw_feature: number;
    raw_coord: number[];
    range: [number, number];
    bin_index: number;
    bin_count: number;
    bins: VolumeBin[];
    bounds_rule: string;
  };
  axes_explained: { axis: string; axis_index: number; dim: number; coord: number; role: string; note: string }[];
  raw: {
    coord: number[];
    value: number | null;
    exact: string | null;
    nonfinite: boolean;
    masked: boolean;
    feature: number;
    parent_value?: number | null;
    parent_exact?: string | null;
    child_value?: number | null;
    child_exact?: string | null;
  };
  aggregate: Record<string, any>;
  reduction: {
    feature_range: [number, number];
    terms_total: number;
    terms_returned: number;
    terms_truncated: boolean;
    terms: { feature: number; value: number | null; exact: string | null; nonfinite: boolean; masked: boolean; selected: boolean }[];
    formula: string;
    value: number | null;
    exact: string | null;
    finite_count: number;
    excluded_count: number;
    sum: number | null;
    sum_squares: number | null;
    mean: number | null;
    rms: number | null;
    l2: number | null;
    absmax: number | null;
    min: number | null;
    max: number | null;
    derived: boolean;
  };
  row: {
    axis: string;
    feature_dim: number;
    offset: number;
    returned: number;
    total: number;
    truncated: boolean;
    cells: { feature: number; value: number | null; exact: string | null; nonfinite: boolean; masked: boolean; selected: boolean }[];
  };
  matrix: {
    row_axis: string;
    col_axis: string;
    row_dim: number;
    col_dim: number;
    row_start: number;
    row_end: number;
    col_start: number;
    col_end: number;
    center: [number, number];
    truncated: boolean;
    cells: { r: number; c: number; value: number | null; exact: string | null; nonfinite: boolean; masked: boolean; selected: boolean }[];
  };
  parent_view: { value: number | null; exact: string | null; nonfinite: boolean; masked: boolean; coord: number[] } | null;
  child_view: { value: number | null; exact: string | null; nonfinite: boolean; masked: boolean; coord: number[] } | null;
  delta: number | null;
  delta_exact: string | null;
  changed: boolean | null;
  governing_input: {
    event_index: number;
    operation: string;
    input_parents: string[];
    parents: { address: string; event_index: number | null; operation: string | null; slot: number | null; recorded: boolean }[];
    note: string;
  };
  edit_compare: Record<string, any> | null;
};

export type VolumeCompareResponse = Omit<VolumeResponse, "spec" | "cells" | "view"> & {
  hidden_view: "delta";
  spec: {
    operation: string;
    a: VolumeSpec;
    b: VolumeSpec;
    comparison: string;
  };
  a: { spec: VolumeSpec; domains: VolumeResponse["domains"]; stats: VolumeResponse["stats"]; axes: VolumeResponse["axes"] };
  b: { spec: VolumeSpec; domains: VolumeResponse["domains"]; stats: VolumeResponse["stats"]; axes: VolumeResponse["axes"] };
  cells: VolumeCell[];
};

export const volumeApi = {
  volume: (req: VolumeRequest, opts?: { signal?: AbortSignal }) =>
    api.post<VolumeResponse>("/control/volume", req, opts),
  graph: (req: VolumeGraphRequest, opts?: { signal?: AbortSignal }) =>
    api.post<VolumeGraphResponse>("/control/volume/graph", req, opts),
  scalar: (req: VolumeScalarRequest, opts?: { signal?: AbortSignal }) =>
    api.post<VolumeScalarResponse>("/control/volume/scalar", req, opts),
  compare: (req: VolumeCompareRequest, opts?: { signal?: AbortSignal }) =>
    api.post<VolumeCompareResponse>("/control/volume/compare", req, opts),
};

export function volumeErrText(e: any): string {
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
