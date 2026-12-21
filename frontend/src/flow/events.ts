/**
 * Typed frontend counterpart of backend/lab/events.py (schema version 1).
 *
 * Events are metadata only. They never contain tensor values; `fingerprint`
 * fields are derived SHA-256 digests of tensor bytes and `revision` binds every
 * event to the session state revision that produced it. Addresses exclude
 * transient run/pass/batch fields so the same per-token operation keeps the
 * same row address across full prompt processing, cached decoding and replay.
 */

export const EVENT_SCHEMA = "glassbox.v2.event" as const;
export const EVENT_SCHEMA_VERSION = 1 as const;

export type TraceEventPhase = "prefill" | "decode" | "trace" | "replay" | "full" | (string & {});

export interface TraceRowDescriptor {
  /** Flattened row index inside this event's selected token rows. */
  row: number;
  batch: number;
  token_index: number;
  token_uid: number;
  position: number;
  /** Stable per-token operation address (matches cached/replay passes). */
  address: string;
}

export interface TensorFingerprint {
  stage: string;
  /** Derived digest; computed when emitted, never a live tensor reference. */
  fingerprint: string;
  dtype: string;
  shape: number[];
}

export interface AppliedIntervention {
  id: number | null;
  type: string | null;
  [key: string]: unknown;
}

export interface InterventionProvenance {
  before: TensorFingerprint;
  after: TensorFingerprint;
  changed: boolean;
  applied: AppliedIntervention[];
  hook: string | null;
}

export interface TraceEventV1 {
  schema: typeof EVENT_SCHEMA;
  version: typeof EVENT_SCHEMA_VERSION;
  /** Unique stable address for this batched event (row address when one row). */
  address: string;
  run: string;
  branch: number;
  /** Session state revision this event was computed at. */
  revision: number;
  /** Revision of weights/knobs/interventions used in the address key. */
  compute_revision: number;
  sequence: string;
  phase: TraceEventPhase;
  pass: number;
  batch: number;
  batch_size: number;
  token_uids: number[];
  token_uid_range: [number, number] | [];
  positions: number[];
  slot: number;
  source_layer: number;
  operation: string;
  occurrence: number;
  input_parents: string[];
  dtype: string;
  axes: string[];
  shape: number[];
  rows: TraceRowDescriptor[];
  intervention: InterventionProvenance;
  /** Derived digest of the emitted tensor bytes (same as intervention.after). */
  fingerprint: string;
  details: Record<string, unknown>;
}

export interface EventCollectorSummary {
  schema: typeof EVENT_SCHEMA;
  version: typeof EVENT_SCHEMA_VERSION;
  events: number;
  bytes_used: number;
  dropped: number;
  truncated: boolean;
  max_events: number;
  max_bytes: number;
  max_event_bytes: number;
}

export const EVENT_SCHEMA_EXAMPLE: TraceEventV1 = {
  schema: EVENT_SCHEMA,
  version: EVENT_SCHEMA_VERSION,
  address: "v2b:5c1e0a9d7b3f2468c0de",
  run: "run-1",
  branch: 1,
  revision: 4,
  compute_revision: 2,
  sequence: "seq-9f8e7d6c5b4a",
  phase: "prefill",
  pass: 3,
  batch: 0,
  batch_size: 1,
  token_uids: [11, 14],
  token_uid_range: [11, 14],
  positions: [0.0, 1.0],
  slot: 0,
  source_layer: 1,
  operation: "scores",
  occurrence: 0,
  input_parents: [
    "v2:1:q:s0:l1:o0:b0:u14:p1:0a1b2c3d4e5f6071",
    "v2:1:kv_expand_k:s0:l1:o0:b0:u14:p1:8e7d6c5b4a392817",
  ],
  dtype: "float32",
  axes: ["batch", "head", "query", "key"],
  shape: [1, 4, 2, 2],
  rows: [
    {
      row: 0,
      batch: 0,
      token_index: 0,
      token_uid: 11,
      position: 0.0,
      address: "v2:1:scores:s0:l1:o0:b0:u11:p0:7f3a9c2d1e4b5a60",
    },
    {
      row: 1,
      batch: 0,
      token_index: 1,
      token_uid: 14,
      position: 1.0,
      address: "v2:1:scores:s0:l1:o0:b0:u14:p1:2b8e6f0a4c9d1375",
    },
  ],
  intervention: {
    before: {
      stage: "pre_intervention",
      fingerprint: "sha256:0123456789abcdef",
      dtype: "float32",
      shape: [1, 4, 2, 2],
    },
    after: {
      stage: "post_intervention",
      fingerprint: "sha256:0123456789abcdef",
      dtype: "float32",
      shape: [1, 4, 2, 2],
    },
    changed: false,
    applied: [],
    hook: "scores",
  },
  fingerprint: "sha256:0123456789abcdef",
  details: { scale: 0.5 },
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Runtime guard for an event decoded from the versioned event channel/JSON. */
export function isTraceEventV1(value: unknown): value is TraceEventV1 {
  if (!isRecord(value)) return false;
  if (value.schema !== EVENT_SCHEMA || value.version !== EVENT_SCHEMA_VERSION) return false;
  const requiredStrings = ["address", "run", "sequence", "phase", "operation", "dtype", "fingerprint"];
  const requiredNumbers = ["branch", "revision", "compute_revision", "pass", "batch", "batch_size", "slot", "source_layer", "occurrence"];
  if (!requiredStrings.every((k) => typeof value[k] === "string")) return false;
  if (!requiredNumbers.every((k) => typeof value[k] === "number")) return false;
  if (!Array.isArray(value.token_uids) || !Array.isArray(value.positions)) return false;
  if (!Array.isArray(value.input_parents) || !Array.isArray(value.axes) || !Array.isArray(value.shape)) return false;
  if (!Array.isArray(value.rows) || !value.rows.every((r) => isRecord(r) && typeof r.address === "string" && typeof r.token_uid === "number")) return false;
  if (!isRecord(value.intervention)) return false;
  const iv = value.intervention;
  if (!isRecord(iv.before) || !isRecord(iv.after) || typeof iv.changed !== "boolean") return false;
  if (!Array.isArray(iv.applied) || !isRecord(value.details)) return false;
  return true;
}
