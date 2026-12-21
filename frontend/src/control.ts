// Typed client contract for the Glassbox v2 live-run control plane.
// Authoritative state and math stay in Python; these types mirror backend/lab/control.py.
import { api } from "./api";

export const CONTROL_SCHEMA = "glassbox.v2.control";
export const CONTROL_VERSION = 1;

export type ControlState =
  | "ready"
  | "running"
  | "pause_requested"
  | "paused"
  | "complete"
  | "cancelled"
  | "failed"
  | "expired";

export type ControlAction = "step" | "run_until" | "pause" | "cancel" | "close";

export type ErrorCode =
  | "stale"
  | "busy"
  | "invalid_transition"
  | "unauthorized"
  | "not_found"
  | "expired"
  | "command_conflict"
  | "failed"
  | "invalid_request"
  | "cancelled"
  | "evicted"
  | "event_not_recorded"
  | "replay_mismatch"
  | "replay_failed"
  | "incompatible_revision"
  | "missing_weights"
  | "not_a_tensor"
  | "oversized"
  | "timeout"
  | "stale";

export type ControlPhase =
  | "control"
  | "compose"
  | "template"
  | "encode"
  | "pending_input"
  | "prefill"
  | "forward"
  | "sample"
  | "draw"
  | "decode"
  | "append"
  | "stop"
  | "complete";

export type PrefillMode = "parallel" | "serial";

export type ControlEquivalence = {
  serial_parallel_valid: boolean;
  reason: string | null;
  message: string;
};

export type ControlSpan = {
  start: number;
  end: number;
  source?: string;
};

export type ControlSourceSegment = {
  kind: "template" | "content" | "template_injected" | "rendered" | string;
  text: string;
  start: number;
  end: number;
  source?: string | null;
  message_index?: number | null;
  role?: string | null;
  template?: boolean;
};

export type ControlTokenDescriptor = {
  index: number;
  id: number;
  piece: string;
  text: string;
  offsets: [number, number];
  rendered_span: [number, number];
  source: string;
  source_text: string;
  message_index: number | null;
  source_span: [number, number];
  segments: { kind: string; start: number; end: number; source?: string | null; template: boolean }[];
  template: boolean;
  special: boolean;
  special_kind: "raw" | "chat" | null;
  special_source: string | null;
  ambiguous: boolean;
  ambiguous_template: boolean;
  ambiguous_bytes: boolean;
  ambiguous_reasons: string[];
  uid?: number | null;
  position?: number | null;
  consuming_position?: number | null;
  predicting_position?: number | null;
  cached?: boolean;
  context_source?: string;
};

export type ControlSourceUnit = {
  index: number;
  kind: "word" | "whitespace";
  text: string;
  source: string | null;
  message_index: number | null;
  source_span: [number, number];
  rendered_span: [number, number];
  token_indices: number[];
  templates: unknown[];
  ambiguous: boolean;
  ambiguous_bytes: boolean;
  ambiguous_template: boolean;
  ambiguous_reasons: string[];
};

export type ControlSpecialToken = {
  index: number;
  id: number;
  piece: string;
  text: string;
  offsets: [number, number];
  special_kind: "raw" | "chat";
  special_source: string;
};

export type ControlEncoding = {
  ids: number[];
  tokens: ControlTokenDescriptor[];
  offsets: [number, number][];
  source_segments: ControlSourceSegment[];
  rendered_text: string;
  mode: "raw" | "chat";
  encoder: string;
  special_tokens: { raw: ControlSpecialToken[]; chat: ControlSpecialToken[] };
  ambiguous_tokens: number[];
  ambiguous_byte_tokens: number[];
  ambiguous_template_tokens: number[];
  source_units: ControlSourceUnit[];
};

export type ControlSourceSpanMapping = {
  span: [number, number];
  rendered_span: [number, number];
  text: string;
  token_indices: number[];
  tokens: ControlTokenDescriptor[];
  units: ControlSourceUnit[];
  template_spans: { start: number; end: number; text: string; kind: string }[];
  ambiguous: boolean;
  ambiguous_bytes: boolean;
  ambiguous_template: boolean;
  ambiguous_reasons: string[];
  source?: string;
  source_span?: [number, number];
};

export type ControlPassToken = {
  index: number;
  uid: number;
  id: number;
  pos: number;
  source: string | null;
  hidden: boolean;
};

export type ControlPassDetail = {
  pass_index: number;
  mode: PrefillMode;
  phase: string;
  batch_size: number;
  pending_indices: number[];
  tokens: ControlPassToken[];
  positions: number[];
  hits_delta: number;
  misses_delta: number;
  recompute_slot: number | null;
  recompute_uid: number | null;
  cached_before: number;
  predicting_position: number | null;
  consuming_position: number | null;
  next_append_position?: number | null;
  serial_index: number | null;
  serial_total: number;
  committed?: boolean;
  cache_after?: { slots: number; hits: number; misses: number; revision: number };
  ms_forward?: number;
  [k: string]: unknown;
};

export type ControlSamplerTopToken = {
  id: number;
  text: string;
  p: number;
  logit: number | null;
};

export type ControlSamplerStageSnapshot = {
  stage: string;
  alive: number;
  entropy: number;
  top: ControlSamplerTopToken[];
  note: string;
};

export type ControlSamplerDraw =
  | { greedy: true }
  | { manual: true; id: number }
  | { u: number; rank: number; lo: number; hi: number; mu?: number };

export type ControlSampleRecord = {
  stages: ControlSamplerStageSnapshot[];
  final_alive: number;
  final_entropy: number;
  draw: ControlSamplerDraw | null;
  mode: string;
  chosen?: { id: number; piece?: string; text?: string; special?: boolean; [k: string]: unknown };
  chosen_path?: number[];
  chosen_final_p?: number;
  raw_rank?: number;
};

export type ControlDrawSummary = {
  chosen_id: number;
  record: ControlSampleRecord;
  draw_info: ControlSamplerDraw | null;
  mu: number;
  manual: boolean;
  predicting_position: number | null;
  consuming_position: number | null;
  token_index: number;
  sample_cycle: number;
  ms_sample: number;
};

export type ControlDecodeMeta = {
  token_id: number;
  info: Record<string, unknown>;
  piece: string;
  decoded_token: string;
  decoded_text: string;
  previous_text: string;
  new_text: string;
  token_index: number;
  predicting_position: number | null;
  consuming_position: number | null;
  ambiguous_bytes: boolean;
  byte_fallback: boolean;
  decode_boundary_shift: boolean;
  value_kind: string;
};

export type ControlOutputToken = {
  index: number;
  uid: number;
  id: number;
  text: string;
  piece: string;
  special: boolean;
  position: number;
  predicting_position: number | null;
  consuming_position: number | null;
  manual: boolean;
  ambiguous_bytes: boolean;
};

export type ControlAppendMeta = {
  token_id: number;
  token: Record<string, unknown>;
  index: number;
  uid: number;
  position: number;
  text: string;
  decoded_text: string;
  predicting_position: number | null;
  consuming_position: number | null;
  manual: boolean;
  revision: number;
  sampler_state_committed: boolean;
  output_count: number;
};

export type ControlStopDetails = {
  reason: string;
  [k: string]: unknown;
};

export type ControlOutput = {
  token_ids: number[];
  tokens: ControlOutputToken[];
  text: string;
  count: number;
};

export type ControlRun = {
  mode: "legacy" | "loop" | "prompt";
  loop: boolean;
  prompt_provided: boolean;
  prefill: PrefillMode;
  max_tokens?: number;
  manual_tokens_remaining?: number;
  phase: string;
  stage: string;
  next_stage: string;
  equivalence: ControlEquivalence;
  prompt: {
    compose: Record<string, unknown> | null;
    rendered: {
      mode: "raw" | "chat";
      rendered_text: string;
      segments: ControlSourceSegment[];
      template_spans: { start: number; end: number; kind: string; text: string }[];
      template?: Record<string, unknown> | null;
      used_template?: Record<string, unknown> | null;
      default_system_applied?: boolean;
      template_mismatch?: boolean;
      mapping_approximate?: boolean;
    } | null;
    encoding: ControlEncoding | null;
  } | null;
  pass: ControlPass;
  pass_detail: ControlPassDetail | null;
  sampling?: { plan: string[]; completed: number; active: boolean; completed_stages: number } | null;
  draw: ControlDrawSummary | null;
  decode: ControlDecodeMeta | null;
  append: ControlAppendMeta | null;
  stop: ControlStopDetails | null;
  output: ControlOutput;
  serial?: { queue_remaining: number[]; total: number };
  stats: {
    steps: number;
    passes: number;
    tokens_generated: number;
    forward_ms: number;
    sample_ms: number;
  };
};

export type ControlBoundary = {
  index: number;
  operation: string;
  slot: number;
  source_layer: number;
  occurrence: number;
  address: string | null;
  dtype: string;
  axes: string[];
  shape: number[];
  steps: number;
  pending_tokens: number;
  committed: boolean;
  pass_status: string;
  state: ControlState;
  phase?: ControlPhase | string;
  stage?: string;
  details?: Record<string, unknown>;
  run_step?: number;
  next_stage?: string;
  pass?: ControlPass;
};

export type ControlPass = {
  pending_tokens: number;
  steps: number;
  committed: boolean;
  done: boolean;
  status: string;
};

export type ControlLease = {
  seconds: number;
  remaining_ms: number;
};

// ------------------------------------------------- history / replay / predicates
export type ThresholdPredicate = {
  metric: "min" | "max" | "absmax" | "mean";
  op: "gt" | "gte" | "lt" | "lte" | "eq";
  value: number;
};

export type RankPredicate = {
  op: "eq" | "ne" | "gt" | "gte" | "lt" | "lte";
  value: number;
  token_id?: number | null;
};

export type BreakpointPredicate = {
  phase?: string | null;
  stage?: string | null;
  operation?: string | null;
  token_uid?: number | null;
  source_layer?: number | null;
  slot?: number | null;
  head?: number | null;
  occurrence?: number | null;
  nonfinite?: boolean | null;
  threshold?: ThresholdPredicate | null;
  rank?: RankPredicate | null;
};

export type ControlEventMetrics = {
  numel?: number;
  finite?: number;
  nonfinite?: number;
  nan?: number;
  inf?: number;
  min?: number | null;
  max?: number | null;
  absmax?: number | null;
  mean?: number | null;
  rank?: number | null;
  chosen_id?: number | null;
  head_axis?: string;
  head_count?: number;
  heads?: Record<string, ControlEventMetrics>;
  vocab_size?: number;
  top_ids?: number[];
  top_logits?: (number | null)[];
  top_count?: number;
  [k: string]: any;
};

export type ControlHistoryEvent = {
  index: number;
  step: number;
  operation: string;
  phase: string | null;
  stage: string | null;
  slot: number;
  source_layer: number;
  occurrence: number;
  address: string | null;
  dtype: string;
  axes: string[];
  shape: number[];
  token_uids: number[];
  metrics: ControlEventMetrics | null;
  rank_probes?: Record<string, any> | null;
  details: Record<string, any>;
  fingerprint: string;
};

export type ControlRankUnavailable = {
  source: string;
  event_index: number;
  operation?: string | null;
  phase?: string | null;
  stage?: string | null;
  rule_id?: string;
  label?: string;
  unavailable: Record<string, any>[];
  all_unavailable?: Record<string, any>[];
  reason: string;
  message: string;
  at?: number;
};

export type ControlCheckpointSummary = {
  id: string;
  event_index: number;
  step_index: number;
  reason: string;
  label: string;
  created_at: number;
  bytes: number;
  state_kind: string;
  cache: { slots: number; bytes: number; hits: number; misses: number };
  fingerprints: Record<string, any>;
};

export type ControlBookmark = {
  id: string;
  event_index: number;
  label: string;
  operation?: string | null;
  phase?: string | null;
  stage?: string | null;
  created_at: number;
  stale: boolean;
  stale_reason?: string | null;
};

export type ControlBreakpointHit = {
  rule_id?: string;
  label?: string;
  timing?: "before" | "after";
  event_index: number;
  operation?: string | null;
  phase?: string | null;
  stage?: string | null;
  source_layer?: number | null;
  slot?: number | null;
  occurrence?: number | null;
  address?: string | null;
  hits?: number;
  stopped_event_index?: number;
  replayed_steps?: number;
  from_checkpoint_event?: number;
  replay_elapsed_ms?: number;
  skipped_current_once?: boolean;
  rewind_error?: { code: string; message: string; details?: Record<string, any> };
  at?: number;
  already_at_target?: boolean;
  description?: string;
  hit_count?: number;
  predicate?: BreakpointPredicate;
};

export type ControlBreakpoint = {
  id: string;
  label: string;
  timing: "before" | "after";
  predicate: BreakpointPredicate;
  enabled: boolean;
  skip_current_once: boolean;
  hits: number;
  last_hit: ControlBreakpointHit | null;
  skip_once_index?: number | null;
  created_at?: number;
  updated_at?: number;
};

export type ControlBranchSummary = {
  id: string;
  name: string;
  parent_control_id: string | null;
  parent_branch_id: number | null;
  parent_event_index: number | null;
  event_index: number;
  created_at: number;
  bytes: number;
  lineage: Record<string, any>[];
  fingerprints: Record<string, any>;
  resumed_control_id: string | null;
};

export type ControlEvictionSummary = {
  events: number;
  checkpoints: number;
  bytes: number;
  last_reason: string | null;
  last_at: number | null;
  event_floor: number;
  replay_floor: number;
  last_event: number;
  events_retained: number;
  checkpoints_retained: number;
};

export type ControlReplayInfo = {
  mode: "recomputation" | "live" | string;
  event_index: number;
  from_checkpoint: string;
  from_checkpoint_event: number;
  replayed_steps: number;
  matched_events: number;
  cache_evictions: number;
  elapsed_ms: number;
  steps_before_checkpoint?: number;
  cache_slots?: number;
  cache_bytes?: number;
  cache_hits?: number;
  cache_misses?: number;
  reason?: string;
  stop_reason?: string;
  discarded_events?: number;
  eviction?: ControlEvictionSummary;
  fingerprints?: Record<string, any>;
  [k: string]: any;
};

export type ControlHistorySummary = {
  events_count: number;
  events_retained: number;
  live_event: number;
  event_floor: number;
  events_bytes: number;
  checkpoints_bytes: number;
  max_events: number;
  max_checkpoints: number;
  max_bytes: number;
  total_bytes: number;
  checkpoints: ControlCheckpointSummary[];
  bookmarks: ControlBookmark[];
  breakpoints: ControlBreakpoint[];
  branches: ControlBranchSummary[];
  eviction: ControlEvictionSummary;
  last_replay: ControlReplayInfo | null;
  last_break_hit: ControlBreakpointHit | null;
  last_selection_hit: ControlBreakpointHit | null;
  last_rank_unavailable?: ControlRankUnavailable | null;
  fingerprints: Record<string, any>;
  lineage: Record<string, any>[];
};

export type ControlHistoryResponse = {
  schema: typeof CONTROL_SCHEMA;
  version: typeof CONTROL_VERSION;
  ok: true;
  control_id: string;
  state: ControlState;
  revision: number;
  session_revision: number;
  cursor: string;
  closed: boolean;
  history: ControlHistorySummary;
  events: ControlHistoryEvent[];
  event_start: number;
  event_end: number;
  event_floor: number;
  event_total: number;
};

export type ControlRecovery = {
  action: string;
  reason: string | null;
  retryable: boolean;
  message: string;
  state: ControlState | null;
  revision: number | null;
  session_revision: number | null;
  cursor: string | null;
  boundary: ControlBoundary | null;
  valid_actions: ControlAction[];
  closed?: boolean;
};

export type ControlCommand = {
  id: string | null;
  replayed: boolean;
};

export type ControlSnapshot = {
  schema: typeof CONTROL_SCHEMA;
  version: typeof CONTROL_VERSION;
  ok: true;
  control_id: string;
  state: ControlState;
  revision: number;
  session_revision: number;
  compute_revision: number;
  run_id: string;
  branch: number;
  sequence: string;
  cursor: string;
  boundary: ControlBoundary | null;
  valid_actions: ControlAction[];
  pass: ControlPass;
  run: ControlRun | null;
  closed: boolean;
  stop_reason: string | null;
  failure: { reason: string; message: string } | null;
  lease: ControlLease;
  recovery: ControlRecovery;
  command: ControlCommand;
  stale?: boolean;
  session_stale?: boolean;
  history?: ControlHistorySummary;
  branch_created?: ControlBranchSummary;
  edit?: EditWorkspaceSummary | null;
  text?: Record<string, any> | null;
  text_result?: Record<string, any> | null;
  embedding?: Record<string, any> | null;
  embedding_result?: Record<string, any> | null;
  norm?: Record<string, any> | null;
  norm_result?: Record<string, any> | null;
  qkv?: Record<string, any> | null;
  qkv_result?: Record<string, any> | null;
  position?: Record<string, any> | null;
  position_result?: Record<string, any> | null;
  scores?: Record<string, any> | null;
  scores_result?: Record<string, any> | null;
  mix?: Record<string, any> | null;
  mix_result?: Record<string, any> | null;
  mlp?: Record<string, any> | null;
  mlp_result?: Record<string, any> | null;
  readout?: Record<string, any> | null;
  readout_result?: Record<string, any> | null;
  sampling?: Record<string, any> | null;
  sampling_result?: Record<string, any> | null;
  sampling_live?: Record<string, any> | null;
  cache?: Record<string, any> | null;
  cache_result?: Record<string, any> | null;
  weights?: Record<string, any> | null;
  weights_result?: Record<string, any> | null;
  surgery?: Record<string, any> | null;
  surgery_result?: Record<string, any> | null;
};

export type ControlStartResponse = ControlSnapshot & {
  owner_capability: string;
};

export type ControlErrorInfo = {
  code: ErrorCode | string;
  message: string;
  status: number;
  recovery: ControlRecovery;
  details?: { loc: string[]; msg: string; type: string }[];
};

export type ControlErrorResponse = {
  schema?: typeof CONTROL_SCHEMA;
  version?: typeof CONTROL_VERSION;
  ok: false;
  detail: string;
  error: ControlErrorInfo;
  command?: ControlCommand;
};

export type ControlResponse = ControlSnapshot | ControlErrorResponse;

// ------------------------------------------------ counterfactual edits (09)
export type EditAction = "scalar" | "slice" | "multiply" | "clamp" | "zero" | "noise" | "paste" | "restore";
export type EditTiming = "after" | "before";
export type EditScope = "one_shot" | "persistent";

export type EditRequestBase = ControlRequestBase & {
  event_index: number;
  operation?: string | null;
  event_fingerprint: string;
  phase?: string | null;
  stage?: string | null;
  slot?: number | null;
  source_layer?: number | null;
  occurrence?: number | null;
  address?: string | null;
  shape?: number[] | null;
  axes?: string[] | null;
  selection?: TensorSelection | null;
  action: EditAction;
  params?: Record<string, any>;
  timing?: EditTiming;
  scope?: EditScope;
};

export type EditPreviewRequest = EditRequestBase;
export type EditApplyRequest = EditRequestBase & { auto_run?: boolean };
export type EditUndoRequest = ControlRequestBase;
export type EditRedoRequest = ControlRequestBase;
export type EditResetRequest = ControlRequestBase;
export type EditStepRequest = ControlRequestBase;
export type EditRunRequest = ControlRequestBase & { max_steps?: number };

export type EditComparisonCell = {
  flat_index: number;
  coord: number[];
  coord_axes: Record<string, number>;
  changed: boolean;
  value: number | null;
  exact: string;
  masked: boolean;
  nonfinite: boolean;
  before: number | null;
  after: number | null;
  delta: number | null;
  before_exact: string;
  after_exact: string;
  delta_exact: string | null;
  nonfinite_before: boolean;
  nonfinite_after: boolean;
};

export type EditComparisonSummary = {
  comparable: boolean;
  shape: number[];
  axes: string[];
  total: number;
  changed_count: number;
  before_fingerprint?: string | null;
  after_fingerprint?: string | null;
  delta_fingerprint?: string | null;
  max_abs_delta?: number;
  sum_abs_delta?: number;
  l2_delta?: number;
  mean_delta?: number;
  finite_delta_count?: number;
  unchanged_count?: number;
  returned_cells?: number;
  truncated?: boolean;
  labels?: Record<string, string>;
};

export type EditComparisonEvent = {
  event_index: number;
  operation: string;
  phase?: string | null;
  stage?: string | null;
  slot?: number;
  source_layer?: number;
  occurrence?: number;
  axes: string[];
  shape: number[];
  dtype?: string;
  parent_fingerprint?: string | null;
  child_fingerprint?: string | null;
  computed: boolean;
  changed: boolean;
  pending?: boolean;
  message?: string;
  parent_metrics?: Record<string, any> | null;
  child_metrics?: Record<string, any> | null;
  applied_edits?: any;
  comparison?: EditComparisonSummary | null;
  cells?: EditComparisonCell[];
  labels?: Record<string, string>;
};

export type EditComparisonMetaEvent = {
  event_index: number;
  operation: string;
  phase?: string | null;
  stage?: string | null;
  computed: boolean;
  changed: boolean;
  parent?: Record<string, any> | null;
  child?: Record<string, any> | null;
  labels?: Record<string, string>;
};

export type EditComparison = {
  schema: string;
  version: number;
  parent: Record<string, any>;
  child: Record<string, any>;
  events: EditComparisonEvent[];
  metadata_events?: EditComparisonMetaEvent[];
  priority_coordinates?: number[][];
  labels?: Record<string, string>;
};

export type EditWorkspaceSummary = {
  schema: string;
  version: number;
  workspace_id: string;
  active: boolean;
  parent: Record<string, any>;
  edits: Record<string, any>[];
  undo_count: number;
  redo_count: number;
  next_order?: number;
  child: Record<string, any> | null;
  comparison: EditComparison | null;
  updated_at: number | null;
  last_action?: string | null;
  labels?: Record<string, string>;
};

export type EditPreviewResponse = {
  schema: string;
  version: number;
  ok: true;
  control_id: string;
  revision: number;
  session_revision: number;
  cursor: string;
  run_id: string;
  branch: number;
  valid: boolean;
  event: Record<string, any>;
  action: EditAction;
  params: Record<string, any>;
  selection: TensorSelection;
  timing: EditTiming;
  timings_allowed: string[];
  scope: EditScope;
  scopes_allowed: string[];
  actions_allowed: string[];
  dtype: {
    dtype: string;
    supported: boolean;
    kind: string;
    finite_only: boolean;
    min: number | null;
    max: number | null;
    values: any[] | null;
  };
  selected_shape: number[];
  selected_axes: string[];
  selected_count: number;
  affected_coordinates: number[][];
  affected_truncated: boolean;
  order: number;
  candidate_applied?: Record<string, any> | null;
  duplicate_of?: string | null;
  conflicts: Record<string, any>[];
  target_preview: {
    before: Record<string, any>;
    comparison?: EditComparisonSummary | null;
    cells: EditComparisonCell[];
    labels?: Record<string, string>;
  };
  governing_input: {
    event_index: number;
    operation: string;
    input_parents: string[];
    note: string;
  };
  workspace: EditWorkspaceSummary;
  explicit_commit_required: boolean;
  read_only_preview: boolean;
};

export type EditResultPayload = {
  schema: string;
  version: number;
  action: string;
  accepted: boolean;
  parent_untouched: boolean;
  parent_session_revision?: number;
  workspace: EditWorkspaceSummary;
  edit?: Record<string, any>;
  deduplicated?: boolean;
  compounded?: boolean;
  changed?: boolean;
  mode?: string;
  comparison?: EditComparison;
  child_recomputed?: boolean;
};

export type EditCommandResponse = ControlSnapshot & {
  edit?: EditWorkspaceSummary;
  edit_result?: EditResultPayload;
};

export type ControlTextRequest = ControlRequestBase & {
  op: string;
  params?: Record<string, any>;
};

export type ControlTextPreviewResponse = ControlSnapshot & {
  op: string;
  op_meta?: Record<string, any>;
  candidate?: Record<string, any>;
  baseline?: Record<string, any>;
  preview?: Record<string, any>;
  retokenization?: Record<string, any>;
  cost?: Record<string, any>;
  cache?: Record<string, any> | null;
  workspace_revision?: number;
  read_only_preview?: boolean;
  labels?: Record<string, any>;
};

export type ControlTextApplyResponse = ControlSnapshot & {
  text?: Record<string, any>;
  text_result?: Record<string, any>;
};


export type ControlEmbeddingRequest = ControlRequestBase & {
  op: string;
  params?: Record<string, any>;
};

export type ControlEmbeddingPreviewResponse = Record<string, any> & {
  control_id?: string;
  revision?: number;
  cursor?: string;
  workspace?: Record<string, any>;
  read_only_preview?: boolean;
};

export type ControlEmbeddingApplyResponse = ControlSnapshot & {
  embedding?: Record<string, any>;
  embedding_result?: Record<string, any>;
};

export type ControlNormRequest = ControlRequestBase & {
  op: string;
  params?: Record<string, any>;
};

export type ControlNormPreviewResponse = Record<string, any> & {
  control_id?: string;
  revision?: number;
  cursor?: string;
  workspace?: Record<string, any>;
  read_only_preview?: boolean;
};

export type ControlNormApplyResponse = ControlSnapshot & {
  norm?: Record<string, any>;
  norm_result?: Record<string, any>;
};

export type ControlQkvRequest = ControlRequestBase & {
  op: string;
  params?: Record<string, any>;
};

export type ControlQkvPreviewResponse = Record<string, any> & {
  control_id?: string;
  revision?: number;
  cursor?: string;
  workspace?: Record<string, any>;
  read_only_preview?: boolean;
};

export type ControlQkvApplyResponse = ControlSnapshot & {
  qkv?: Record<string, any>;
  qkv_result?: Record<string, any>;
};

export type ControlPositionRequest = ControlRequestBase & {
  op: string;
  params?: Record<string, any>;
};

export type ControlPositionPreviewResponse = Record<string, any> & {
  control_id?: string;
  revision?: number;
  cursor?: string;
  workspace?: Record<string, any>;
  read_only_preview?: boolean;
};

export type ControlPositionApplyResponse = ControlSnapshot & {
  position?: Record<string, any>;
  position_result?: Record<string, any>;
};

export type ControlScoresRequest = ControlRequestBase & {
  op: string;
  params?: Record<string, any>;
};

export type ControlScoresPreviewResponse = Record<string, any> & {
  control_id?: string;
  revision?: number;
  cursor?: string;
  workspace?: Record<string, any>;
  read_only_preview?: boolean;
};

export type ControlScoresApplyResponse = ControlSnapshot & {
  scores?: Record<string, any>;
  scores_result?: Record<string, any>;
};

export type ControlMixRequest = ControlRequestBase & {
  op: string;
  params?: Record<string, any>;
};

export type ControlMixPreviewResponse = Record<string, any> & {
  control_id?: string;
  revision?: number;
  cursor?: string;
  workspace?: Record<string, any>;
  read_only_preview?: boolean;
};

export type ControlMixApplyResponse = ControlSnapshot & {
  mix?: Record<string, any>;
  mix_result?: Record<string, any>;
};

export type ControlMlpRequest = ControlRequestBase & {
  op: string;
  params?: Record<string, any>;
};

export type ControlMlpPreviewResponse = Record<string, any> & {
  control_id?: string;
  revision?: number;
  cursor?: string;
  workspace?: Record<string, any>;
  read_only_preview?: boolean;
};

export type ControlMlpApplyResponse = ControlSnapshot & {
  mlp?: Record<string, any>;
  mlp_result?: Record<string, any>;
};

export type ControlReadoutRequest = ControlRequestBase & {
  op: string;
  params?: Record<string, any>;
};

export type ControlReadoutPreviewResponse = Record<string, any> & {
  control_id?: string;
  revision?: number;
  cursor?: string;
  workspace?: Record<string, any>;
  read_only_preview?: boolean;
};

export type ControlReadoutApplyResponse = ControlSnapshot & {
  readout?: Record<string, any>;
  readout_result?: Record<string, any>;
};

export type ControlSamplingRequest = ControlRequestBase & {
  op: string;
  params?: Record<string, any>;
};

export type ControlSamplingPreviewResponse = Record<string, any> & {
  control_id?: string;
  revision?: number;
  cursor?: string;
  workspace?: Record<string, any>;
  read_only_preview?: boolean;
};

export type ControlSamplingApplyResponse = ControlSnapshot & {
  sampling?: Record<string, any>;
  sampling_result?: Record<string, any>;
};

export type ControlSamplingApplyNextRequest = ControlRequestBase & {
  op?: "apply_next";
  params?: Record<string, any>;
};

export type ControlSamplingApplyNextResponse = ControlSnapshot & {
  sampling_apply_next?: Record<string, any>;
  sampling_live?: Record<string, any> | null;
};

export type ControlSamplingRestoreLiveRequest = ControlRequestBase & {
  op?: "restore_live";
  params?: Record<string, any>;
};

export type ControlSamplingRestoreLiveResponse = ControlSnapshot & {
  sampling_restore_live?: Record<string, any>;
  sampling_live?: Record<string, any> | null;
};

export type ControlCacheRequest = ControlRequestBase & {
  op: string;
  params?: Record<string, any>;
};

export type ControlCachePreviewResponse = Record<string, any> & {
  control_id?: string;
  revision?: number;
  cursor?: string;
  cache_live?: Record<string, any> | null;
  read_only_preview?: boolean;
  parent_untouched?: boolean;
};

export type ControlCacheApplyResponse = ControlSnapshot & {
  cache?: Record<string, any> | null;
  cache_result?: Record<string, any> | null;
};

export type ControlWeightsRequest = ControlRequestBase & {
  op: string;
  params?: Record<string, any>;
};

export type ControlWeightsPreviewResponse = Record<string, any> & {
  control_id?: string;
  revision?: number;
  cursor?: string;
  weights_live?: Record<string, any> | null;
  read_only_preview?: boolean;
  parent_untouched?: boolean;
};

export type ControlWeightsApplyResponse = ControlSnapshot & {
  weights?: Record<string, any> | null;
  weights_result?: Record<string, any> | null;
};

export type ControlSurgeryRequest = ControlRequestBase & {
  op: string;
  params?: Record<string, any>;
};

export type ControlSurgeryPreviewResponse = Record<string, any> & {
  control_id?: string;
  revision?: number;
  cursor?: string;
  surgery_live?: Record<string, any> | null;
  read_only_preview?: boolean;
  parent_untouched?: boolean;
};

export type ControlSurgeryApplyResponse = ControlSnapshot & {
  surgery?: Record<string, any> | null;
  surgery_result?: Record<string, any> | null;
};

export type StartRequest = {
  command_id: string;
  expected_revision: number;
  lease_seconds?: number;
  prompt?: string;
  prompt_mode?: "raw" | "chat";
  compose?: {
    mode?: "raw" | "chat";
    messages?: { role: string; content: string; open?: boolean }[];
    raw?: string;
    template?: Record<string, unknown>;
  };
  template?: Record<string, unknown>;
  generate?: boolean;
  prefill?: PrefillMode;
  max_tokens?: number;
  manual_tokens?: number[];
};

export type StatusRequest = {
  control_id: string;
  owner_capability: string;
  expected_revision?: number;
  cursor?: string;
  command_id?: string;
};

export type HistoryRequest = {
  control_id: string;
  owner_capability: string;
  event_start?: number | null;
  event_limit?: number;
};

export type SeekRequest = ControlRequestBase & { event_index: number };
export type BookmarkRequest = ControlRequestBase & {
  op: "add" | "remove" | "rename";
  bookmark_id?: string | null;
  event_index?: number | null;
  label?: string | null;
};
export type BreakpointRequest = ControlRequestBase & {
  op: "upsert" | "delete" | "toggle" | "clear_hits" | "skip_current";
  breakpoint_id?: string | null;
  label?: string | null;
  timing?: "before" | "after";
  predicate?: BreakpointPredicate | null;
  enabled?: boolean;
  skip_current_once?: boolean;
};
export type BranchRequest = ControlRequestBase & {
  event_index: number;
  name?: string | null;
};
export type BranchResumeRequest = {
  branch_id: string;
  command_id: string;
  expected_revision: number;
};

export type ControlRequestBase = {
  control_id: string;
  owner_capability: string;
  command_id: string;
  expected_revision: number;
  cursor: string;
};

export type StepRequest = ControlRequestBase;
export type PauseRequest = ControlRequestBase;
export type CancelRequest = ControlRequestBase;
export type CloseRequest = ControlRequestBase;

export type RunUntilTarget =
  | { kind: "complete" }
  | {
      kind: "operation";
      operation: string;
      slot?: number | null;
      source_layer?: number | null;
      occurrence?: number | null;
      phase?: string | null;
      stage?: string | null;
    }
  | {
      kind: "word";
      span: ControlSpan;
      phase?: string | null;
      stage?: string | null;
    }
  | {
      kind: "predicate";
      predicate: BreakpointPredicate;
      skip_current_once?: boolean;
    };

export type RunUntilRequest = ControlRequestBase & {
  until: RunUntilTarget;
  max_steps?: number;
};

// ------------------------------------------- read-only tensor descriptors/slices
export type SliceReductionOp = "sum" | "mean" | "min" | "max" | "norm" | "var" | "std";

export type SliceLimits = {
  max_slice_elements: number;
  max_response_bytes: number;
  max_tensor_elements: number;
  max_capture_bytes: number;
  max_replay_steps: number;
  max_recapture_ms: number;
  cache_bytes: number;
  max_search_matches: number;
};

export type SliceCacheSummary = {
  entries: number;
  bytes: number;
  max_bytes: number;
  hits: number;
  misses: number;
  inserts: number;
  evictions: number;
  evicted_bytes: number;
  purged_entries: number;
  purged_bytes: number;
  entry_list?: { snapshot_id: string; control_id: string; event_index: number; bytes: number; hits: number; age_ms: number }[];
  eviction_log?: Record<string, any>[];
};

export type SliceEventSummary = {
  index: number;
  step: number;
  operation: string;
  phase: string | null;
  stage: string | null;
  slot: number | null;
  source_layer: number | null;
  occurrence: number | null;
  address: string | null;
  dtype: string;
  axes: string[];
  shape: number[];
  token_uids: number[];
  fingerprint: string;
};

export type SliceTensorInfo = {
  dtype: string;
  shape: number[];
  axes: string[];
  units: string;
  numel: number;
  bytes: number;
  itemsize: number;
  strides: number[];
  byte_strides: number[];
  layout: { kind: string; is_contiguous: boolean; memory_format: string; storage_bytes: number };
  is_view?: boolean;
  is_reduction?: boolean;
  kind?: string;
  note?: string;
};

export type SliceMoments = {
  count: number;
  mean: number | null;
  variance: number | null;
  std: number | null;
  m2: number | null;
  m3: number | null;
  m4: number | null;
  skewness: number | null;
  kurtosis: number | null;
  excess_kurtosis: number | null;
};

export type SliceStats = {
  numel: number;
  finite: number;
  min: number | null;
  max: number | null;
  absmax: number | null;
  mean: number | null;
  moments: SliceMoments;
  quantiles: { probs: number[]; values: (number | null)[]; method: string; source: string };
  norms: { l1: number | null; l2: number | null; linf: number | null; rms: number | null };
  zeros: { count: number; fraction: number | null; all_zero: boolean | null };
  exact: {
    min: string | null;
    max: string | null;
    absmax: string | null;
    mean: string | null;
    quantiles: (string | null)[];
    norms: Record<string, string | null>;
    moments: Record<string, string | null>;
  };
};

export type SliceCaptureInfo = {
  mode: string;
  origin: string;
  origin_label: string;
  checkpoint_id: string;
  checkpoint_event: number;
  replayed_steps: number;
  matched_events: number;
  unverified_prefix_steps: number;
  elapsed_ms: number;
  read_only_isolation: boolean;
  fingerprint_verified: boolean;
  detached: boolean;
  requires_grad: boolean;
  no_grad: boolean;
  served_from_cache?: boolean;
};

export type SliceDescriptor = {
  schema: string;
  version: number;
  descriptor_version: number;
  kind: "tensor" | "metadata";
  available: boolean;
  reason?: string;
  message?: string;
  control_id: string;
  revision: number;
  session_revision: number;
  compute_revision: number;
  cursor: string;
  run_id: string;
  branch: number;
  sequence: string;
  closed: boolean;
  event: SliceEventSummary;
  tensor: SliceTensorInfo;
  value: {
    origin: string;
    origin_label?: string;
    snapshot_kind: string | null;
    immutable: boolean;
    detached: boolean;
    requires_grad: boolean;
    available?: boolean;
    snapshot_id?: string;
    snapshot_bytes?: number;
    cache_hit?: boolean;
    capture?: SliceCaptureInfo;
    cache?: { hit: boolean; snapshot_id: string; snapshot_hits: number };
    distinctions?: Record<string, string>;
  };
  flags: {
    empty?: boolean;
    finite?: number;
    nonfinite?: number;
    nan?: number;
    posinf?: number;
    neginf?: number;
    nonfinite_present?: boolean;
    masked?: boolean;
    masked_count?: number;
    masked_semantics?: string;
    [k: string]: any;
  };
  stats: SliceStats | null;
  sample_policy: {
    mode: string;
    sampled: boolean;
    complete: boolean;
    scope: string;
    elements_considered: number;
    finite_elements: number;
    notes: string;
  } | null;
  definitions: Record<string, string>;
  budgets: SliceLimits;
  cache?: SliceCacheSummary;
};

export type TensorAxisSelector = {
  axis: string;
  index?: number | null;
  start?: number | null;
  stop?: number | null;
  stride?: number;
};

export type TensorReduction = {
  op: SliceReductionOp;
  axes?: string[] | null;
};

export type TensorSelection = {
  axes?: TensorAxisSelector[];
  transpose?: string[] | null;
  reductions?: TensorReduction[];
};

export type TensorSearch = {
  query: string;
  mode?: "auto" | "coordinate" | "value";
  limit?: number;
  tolerance?: number | null;
};

export type TensorAccessRequest = {
  control_id: string;
  owner_capability: string;
  expected_revision: number;
  cursor: string;
  event_index: number;
};

export type TensorDescribeRequest = TensorAccessRequest;

export type TensorSliceRequest = TensorAccessRequest & {
  selection?: TensorSelection | null;
  offset?: number;
  limit?: number;
  search?: TensorSearch | null;
};

export type SliceCell = {
  flat_index: number;
  coord: number[];
  value: number | string;
  exact: string;
  masked: boolean;
  nonfinite: boolean;
};

export type SlicePage = {
  offset: number;
  limit: number;
  count: number;
  returned: number;
  total: number;
  next_offset: number | null;
  has_more: boolean;
  axes: string[];
  cells: SliceCell[];
  encoding: string;
};

export type SliceView = {
  kind: string;
  is_view: boolean;
  is_copy: boolean;
  derived_reduction: boolean;
  note: string;
  shape: number[];
  axes: string[];
  strides: number[];
  byte_strides: number[];
  itemsize: number;
  dtype: string;
  numel: number;
  bytes: number;
  is_contiguous: boolean;
  selection: TensorSelection;
  reductions: { op: string; axes: string[]; input_axes?: string[]; definition: string }[];
  units?: string;
};

export type SliceSearchResult = {
  query: string;
  mode: "coordinate" | "value";
  requested_mode: "auto" | "coordinate" | "value";
  limit: number;
  tolerance: number | null;
  total_matches: number;
  returned: number;
  truncated: boolean;
  matches: SliceCell[];
};

export type TensorDescribeResponse = {
  schema: string;
  version: number;
  ok: true;
  control_id: string;
  revision: number;
  session_revision: number;
  compute_revision: number;
  cursor: string;
  run_id: string;
  branch: number;
  sequence: string;
  closed: boolean;
  descriptor: SliceDescriptor;
};

export type TensorSliceResponse = TensorDescribeResponse & {
  selection: SliceView;
  page: SlicePage;
  search: SliceSearchResult | null;
  budgets: SliceLimits;
  cache: SliceCacheSummary;
  labels: Record<string, string>;
};

export type SliceChartKind = "heatmap" | "signed_bars" | "histogram" | "scatter" | "line";
export type SliceChartScale = "linear" | "log" | "symlog";
export type SliceChartOrder = "index" | "abs_desc" | "value_desc" | "value_asc";
export type SliceChartDrillGroup = "nonfinite" | "masked";

export type SliceChartDrillRequest = {
  bin_index?: number | null;
  group?: SliceChartDrillGroup | null;
  offset?: number;
  limit?: number;
};

export type SliceChartTraceRequest = {
  mode?: "axis";
  axis: string;
  fixed?: Record<string, number>;
};

export type SliceChartRequest = TensorAccessRequest & {
  selection?: TensorSelection | null;
  kind?: SliceChartKind;
  bins?: number;
  bin_range?: [number, number] | null;
  scale?: SliceChartScale;
  top_n?: number;
  order?: SliceChartOrder;
  offset?: number;
  limit?: number | null;
  drill?: SliceChartDrillRequest | null;
  trace?: SliceChartTraceRequest | null;
};

export type SliceChartPoint = SliceCell & {
  plot_value: number | null;
  trace_index?: number;
  trace_token_uid?: number | null;
};

export type SliceChartGap = {
  flat_index: number;
  coord: number[];
  reason: string;
  masked: boolean;
  trace_index?: number;
  trace_token_uid?: number | null;
};

export type SliceChartTraceInfo = {
  mode: "axis";
  axis: string;
  axis_index: number;
  axis_size: number;
  fixed: Record<string, number>;
  fixed_resolved?: Record<string, number>;
  event_index: number | null;
  token_uids: number[];
  token_axis: boolean;
  token_uids_matched: boolean;
  token_mapping_note: string;
  total_positions: number;
  finite_positions: number;
  nonfinite_positions: number;
  nan_positions: number;
  posinf_positions: number;
  neginf_positions: number;
  gaps_total: number;
  gaps_shown: number;
  gaps_truncated: boolean;
  bounded: boolean;
  label: string;
};

export type SliceChartBin = {
  index: number;
  lo: number | null;
  hi: number | null;
  count: number;
  cell_expression: string;
};

export type SliceChartAccounting = {
  sum_bin_counts: number;
  out_of_range: number;
  included_finite: number;
  excluded_nonfinite: number;
  total_entries: number;
  balanced: boolean;
  bins_match_finite: boolean;
};

export type SliceChartDrillResult = {
  group: "bin" | SliceChartDrillGroup;
  group_label: string;
  bin_index: number | null;
  bin: SliceChartBin | null;
  offset: number;
  limit: number;
  returned: number;
  total_members: number;
  next_offset: number | null;
  has_more: boolean;
  members_are_raw: boolean;
  cells: SliceChartPoint[];
  source: string;
};

export type SliceChartScaleInfo = {
  requested: SliceChartScale;
  effective: SliceChartScale;
  valid: boolean;
  fallback: boolean;
  fallback_reason: string | null;
  available: Record<SliceChartScale, boolean>;
  constant: boolean;
  symlog_c: number;
  nonpositive_count: number;
  clipped_inputs: number;
  domain: { min: number | null; max: number | null };
};

export type SliceChartDomainRange = { min: number | null; max: number | null };

export type SliceChartDomains = {
  data: SliceChartDomainRange;
  plot_data: SliceChartDomainRange;
  axis: SliceChartDomainRange;
  plot_axis: SliceChartDomainRange;
  baseline: { value: number; plot: number | null; plottable: boolean; in_axis: boolean };
  constant: boolean;
  degenerate: boolean;
  count?: { min: number; max: number; degenerate: boolean };
};

export type SliceChartWindow = {
  offset: number;
  limit: number;
  returned: number;
  total_cells?: number;
  selected_total?: number;
  matched_total?: number;
  total_points?: number;
  total_positions?: number;
  finite_positions?: number;
  nonfinite_positions?: number;
  next_offset: number | null;
  has_more: boolean;
  complete: boolean;
  truncated: boolean;
};

export type SliceChartRanking = {
  order: SliceChartOrder;
  top_n: number;
  ranked_over_total_finite: number;
  selected_total: number;
  truncated_by_top_n: boolean;
  ranked_order: string | null;
};

export type SliceChartLayout = {
  shape: number[];
  rank: number;
  rows: number;
  cols: number;
  total_cells: number;
  offset?: number;
  limit?: number;
  returned_cells?: number;
  truncated?: boolean;
  has_more?: boolean;
  next_offset?: number | null;
};

export type SliceChartData = {
  schema: string;
  version: number;
  kind: SliceChartKind;
  shape: number[];
  axes: string[];
  dtype: string;
  operation: string;
  units: string;
  raw: boolean;
  aggregated: boolean;
  sampled: boolean;
  labels: Record<string, string>;
  scale: SliceChartScaleInfo;
  totals: {
    total_entries: number;
    included_finite: number;
    excluded: {
      total: number;
      nan: number;
      posinf: number;
      neginf: number;
      out_of_range: number;
      binned_outside_range?: number;
    };
    masked: { count: number; semantics: string; included_in_finite: boolean; subset_of_nonfinite: boolean };
    empty: boolean;
    plotted_finite?: number;
    rendered_entries?: number;
    rendered_points?: number;
  };
  domains: SliceChartDomains;
  bins?: SliceChartBin[];
  binning?: {
    requested_bins: number;
    bin_count: number;
    method: string;
    range: [number | null, number | null] | null;
    width: number | null;
    auto_range: boolean;
    explicit_range: boolean;
    degenerate: boolean;
    edge_rule: string;
    empty: boolean;
  };
  accounting?: SliceChartAccounting;
  drill?: SliceChartDrillResult | null;
  aggregation?: Record<string, any> | null;
  cells?: SliceChartPoint[];
  layout?: SliceChartLayout | null;
  window?: SliceChartWindow | null;
  ranking?: SliceChartRanking | null;
  points?: SliceChartPoint[];
  gaps?: SliceChartGap[];
  gaps_total?: number;
  gaps_truncated?: boolean;
  trace?: SliceChartTraceInfo | null;
};

export type TensorChartResponse = TensorDescribeResponse & {
  selection: SliceView;
  chart: SliceChartData;
  budgets: SliceLimits;
  cache: SliceCacheSummary;
  labels: Record<string, string>;
};

export type TensorApiResponse = TensorDescribeResponse | TensorSliceResponse;

export const controlApi = {
  start: (req: StartRequest) => api.post<ControlResponse>("/control/start", req),
  status: (req: StatusRequest) => api.post<ControlResponse>("/control/status", req),
  step: (req: StepRequest) => api.post<ControlResponse>("/control/step", req),
  runUntil: (req: RunUntilRequest) => api.post<ControlResponse>("/control/run-until", req),
  pause: (req: PauseRequest) => api.post<ControlResponse>("/control/pause", req),
  cancel: (req: CancelRequest) => api.post<ControlResponse>("/control/cancel", req),
  close: (req: CloseRequest) => api.post<ControlResponse>("/control/close", req),
  history: (req: HistoryRequest) => api.post<ControlHistoryResponse | ControlErrorResponse>("/control/history", req),
  seek: (req: SeekRequest) => api.post<ControlResponse>("/control/seek", req),
  bookmark: (req: BookmarkRequest) => api.post<ControlResponse>("/control/bookmark", req),
  breakpoint: (req: BreakpointRequest) => api.post<ControlResponse>("/control/breakpoint", req),
  branch: (req: BranchRequest) => api.post<ControlResponse>("/control/branch", req),
  branchResume: (req: BranchResumeRequest) => api.post<ControlResponse>("/control/branch/resume", req),
  tensorDescribe: (req: TensorDescribeRequest, opts?: { signal?: AbortSignal }) =>
    api.post<TensorDescribeResponse>("/control/tensor/describe", req, opts),
  tensorSlice: (req: TensorSliceRequest, opts?: { signal?: AbortSignal }) =>
    api.post<TensorSliceResponse>("/control/tensor/slice", req, opts),
  tensorChart: (req: SliceChartRequest, opts?: { signal?: AbortSignal }) =>
    api.post<TensorChartResponse>("/control/tensor/chart", req, opts),
  editPreview: (req: EditPreviewRequest, opts?: { signal?: AbortSignal }) =>
    api.post<EditPreviewResponse>("/control/edit/preview", req, opts),
  editApply: (req: EditApplyRequest) => api.post<EditCommandResponse>("/control/edit/apply", req),
  editUndo: (req: EditUndoRequest) => api.post<EditCommandResponse>("/control/edit/undo", req),
  editRedo: (req: EditRedoRequest) => api.post<EditCommandResponse>("/control/edit/redo", req),
  editReset: (req: EditResetRequest) => api.post<EditCommandResponse>("/control/edit/reset", req),
  editStep: (req: EditStepRequest) => api.post<EditCommandResponse>("/control/edit/step", req),
  editRun: (req: EditRunRequest) => api.post<EditCommandResponse>("/control/edit/run", req),
  textPreview: (req: ControlTextRequest, opts?: { signal?: AbortSignal }) =>
    api.post<ControlTextPreviewResponse>("/control/text/preview", req, opts),
  textApply: (req: ControlTextRequest) => api.post<ControlTextApplyResponse>("/control/text/apply", req),
  embeddingPreview: (req: ControlEmbeddingRequest, opts?: { signal?: AbortSignal }) =>
    api.post<ControlEmbeddingPreviewResponse>("/control/embedding/preview", req, opts),
  embeddingApply: (req: ControlEmbeddingRequest) => api.post<ControlEmbeddingApplyResponse>("/control/embedding/apply", req),
  normPreview: (req: ControlNormRequest, opts?: { signal?: AbortSignal }) =>
    api.post<ControlNormPreviewResponse>("/control/norm/preview", req, opts),
  normApply: (req: ControlNormRequest) => api.post<ControlNormApplyResponse>("/control/norm/apply", req),
  qkvPreview: (req: ControlQkvRequest, opts?: { signal?: AbortSignal }) =>
    api.post<ControlQkvPreviewResponse>("/control/qkv/preview", req, opts),
  qkvApply: (req: ControlQkvRequest) => api.post<ControlQkvApplyResponse>("/control/qkv/apply", req),
  positionPreview: (req: ControlPositionRequest, opts?: { signal?: AbortSignal }) =>
    api.post<ControlPositionPreviewResponse>("/control/position/preview", req, opts),
  positionApply: (req: ControlPositionRequest) => api.post<ControlPositionApplyResponse>("/control/position/apply", req),
  scoresPreview: (req: ControlScoresRequest, opts?: { signal?: AbortSignal }) =>
    api.post<ControlScoresPreviewResponse>("/control/scores/preview", req, opts),
  scoresApply: (req: ControlScoresRequest) => api.post<ControlScoresApplyResponse>("/control/scores/apply", req),
  mixPreview: (req: ControlMixRequest, opts?: { signal?: AbortSignal }) =>
    api.post<ControlMixPreviewResponse>("/control/mix/preview", req, opts),
  mixApply: (req: ControlMixRequest) => api.post<ControlMixApplyResponse>("/control/mix/apply", req),
  mlpPreview: (req: ControlMlpRequest, opts?: { signal?: AbortSignal }) =>
    api.post<ControlMlpPreviewResponse>("/control/mlp/preview", req, opts),
  mlpApply: (req: ControlMlpRequest) => api.post<ControlMlpApplyResponse>("/control/mlp/apply", req),
  readoutPreview: (req: ControlReadoutRequest, opts?: { signal?: AbortSignal }) =>
    api.post<ControlReadoutPreviewResponse>("/control/readout/preview", req, opts),
  readoutApply: (req: ControlReadoutRequest) => api.post<ControlReadoutApplyResponse>("/control/readout/apply", req),
  samplingPreview: (req: ControlSamplingRequest, opts?: { signal?: AbortSignal }) =>
    api.post<ControlSamplingPreviewResponse>("/control/sampling/preview", req, opts),
  samplingApply: (req: ControlSamplingRequest) => api.post<ControlSamplingApplyResponse>("/control/sampling/apply", req),
  samplingApplyNext: (req: ControlSamplingApplyNextRequest) => api.post<ControlSamplingApplyNextResponse>("/control/sampling/apply-next", req),
  samplingRestoreLive: (req: ControlSamplingRestoreLiveRequest) => api.post<ControlSamplingRestoreLiveResponse>("/control/sampling/restore-live", req),
  cachePreview: (req: ControlCacheRequest, opts?: { signal?: AbortSignal }) =>
    api.post<ControlCachePreviewResponse>("/control/cache/preview", req, opts),
  cacheApply: (req: ControlCacheRequest) =>
    api.post<ControlCacheApplyResponse>("/control/cache/apply", req),
  weightsPreview: (req: ControlWeightsRequest, opts?: { signal?: AbortSignal }) =>
    api.post<ControlWeightsPreviewResponse>("/control/weights/preview", req, opts),
  weightsApply: (req: ControlWeightsRequest) =>
    api.post<ControlWeightsApplyResponse>("/control/weights/apply", req),
  surgeryPreview: (req: ControlSurgeryRequest, opts?: { signal?: AbortSignal }) =>
    api.post<ControlSurgeryPreviewResponse>("/control/surgery/preview", req, opts),
  surgeryApply: (req: ControlSurgeryRequest) =>
    api.post<ControlSurgeryApplyResponse>("/control/surgery/apply", req),
};

export function isControlError(res: ControlResponse): res is ControlErrorResponse {
  return !res.ok;
}
