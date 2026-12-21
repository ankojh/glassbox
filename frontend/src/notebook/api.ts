// Typed client for ticket 30: local experiment records, manifests and sweeps.
import { api } from "../api";

export const NOTEBOOK_SCHEMA = "glassbox.v2.notebook";
export const NOTEBOOK_VERSION = 1;
export const EXPERIMENT_SCHEMA = "glassbox.v2.experiment";
export const EXPERIMENT_VERSION = 1;
export const MANIFEST_SCHEMA = "glassbox.v2.experiment-manifest";
export const MANIFEST_VERSION = 1;
export const SWEEP_SCHEMA = "glassbox.v2.sweep";
export const SWEEP_VERSION = 1;

export type AnyObj = Record<string, any>;

export type RecordSummary = {
  schema: string;
  version: number;
  ok: boolean;
  id: string;
  name: string;
  created_at: number;
  updated_at: number;
  prompt_redacted: boolean;
  prompt_included: boolean;
  local_private_snapshot: boolean;
  reopen_supported: boolean;
  reopen_reason: string | null;
  output_token_count: number;
  compatibility: AnyObj;
  lineage: AnyObj;
  bookmarks: any[];
  camera: AnyObj;
  selections: AnyObj;
  metric_definitions: AnyObj;
  privacy: AnyObj;
  reopened?: ReopenedChild;
};

export type ReopenedChild = {
  record_id: string;
  name: string;
  prompt_redacted: boolean;
  include_prompt: boolean;
  supported: boolean;
  matches: boolean;
  parity: {
    output_match: boolean;
    selected_cells_match: boolean;
    expected_ids: number[];
    actual_ids: number[];
    expected_output_text: string;
    actual_output_text: string;
    view_state_digest: string;
  };
  output: { ids: number[]; text: string; tokens: { id: number; text: string }[]; count: number; stop_reason: string };
  selected_cells: any[];
  view_state: AnyObj;
  camera: AnyObj;
  selections: AnyObj;
  lineage: AnyObj;
  bookmarks: any[];
  compatibility: AnyObj;
  prompt?: { redacted?: boolean; included?: boolean; ids?: number[]; text?: string; tokens?: any[] };
  read_only: boolean;
  labels: AnyObj;
};

export type ManifestExport = {
  schema: string;
  version: number;
  ok: boolean;
  record_id: string;
  redacted: boolean;
  prompt_included: boolean;
  weights_included: boolean;
  filename: string;
  manifest: AnyObj;
  json_text: string;
};

export type SweepJobResponse = AnyObj;

export const notebookApi = {
  list: (opts?: { signal?: AbortSignal }): Promise<{ records: RecordSummary[]; count: number }> =>
    api.get("/notebook/records", undefined),
  save: (body: { name: string; output_tokens: number; view_state: AnyObj }): Promise<RecordSummary> =>
    api.post<RecordSummary>("/notebook/records/save", body),
  reopen: (body: { record_id: string; include_prompt?: boolean }): Promise<{ record: RecordSummary; reopened: ReopenedChild }> =>
    api.post("/notebook/records/reopen", body),
  exportManifest: (body: { record_id: string; include_prompt?: boolean; include_weights?: boolean }): Promise<ManifestExport> =>
    api.post<ManifestExport>("/notebook/records/export", body),
  importManifest: (body: { manifest: AnyObj; name?: string }): Promise<AnyObj> =>
    api.post("/notebook/records/import", body),
  deleteRecord: (body: { record_id: string }): Promise<AnyObj> =>
    api.post("/notebook/records/delete", body),
  sweepPreview: (body: { spec: AnyObj; limits?: AnyObj }): Promise<AnyObj> =>
    api.post("/notebook/sweeps/preview", body),
  sweepStart: (body: { spec: AnyObj; limits?: AnyObj; command_id?: string }): Promise<SweepJobResponse> =>
    api.post("/notebook/sweeps/start", body),
  sweepStatus: (body: { job_id: string }, opts?: { signal?: AbortSignal }): Promise<SweepJobResponse> =>
    api.post("/notebook/sweeps/status", body, opts),
  sweepCancel: (body: { job_id: string }): Promise<SweepJobResponse> =>
    api.post("/notebook/sweeps/cancel", body),
  sweepResume: (body: { job_id: string }): Promise<SweepJobResponse> =>
    api.post("/notebook/sweeps/resume", body),
  sweepResults: (body: { job_id: string; format: "json" | "csv" }): Promise<{ format: string; filename: string; mime: string; content: string; row_count: number }> =>
    api.post("/notebook/sweeps/results", body),
};

export function notebookErrText(e: any): string {
  const body = e?.data;
  const err = body?.error;
  if (err && typeof err === "object") {
    const reason = err.details?.reason ? ` (${err.details.reason})` : "";
    return `${err.code || "error"}: ${err.message || body?.detail || e?.message || "request failed"}${reason}`;
  }
  return String(body?.detail || e?.message || e || "request failed");
}
