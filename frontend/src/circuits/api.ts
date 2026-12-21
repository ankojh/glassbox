// Typed client for ticket 28: isolated patching, ablation and attribution experiments.
import { api } from "../api";

export const CIRCUITS_SCHEMA = "glassbox.v2.circuits";
export const CIRCUITS_VERSION = 1;

export type CircuitsAccess = {
  control_id: string;
  owner_capability: string;
  expected_revision: number;
  cursor: string;
};

export type CircuitsExperimentSpec = Record<string, any>;

export type CircuitJobStartRequest = CircuitsAccess & {
  command_id?: string;
  experiment: CircuitsExperimentSpec;
  max_runs?: number;
};

export type CircuitJobRequest = CircuitsAccess & { job_id: string };

export type CircuitJobResumeRequest = CircuitJobRequest & { command_id?: string };

export type CircuitsJobResponse = Record<string, any>;

export const circuitsApi = {
  start: (req: CircuitJobStartRequest, opts?: { signal?: AbortSignal }): Promise<CircuitsJobResponse> =>
    api.post<CircuitsJobResponse>("/control/circuits/start", req, opts),
  status: (req: CircuitJobRequest, opts?: { signal?: AbortSignal }): Promise<CircuitsJobResponse> =>
    api.post<CircuitsJobResponse>("/control/circuits/status", req, opts),
  cancel: (req: CircuitJobRequest, opts?: { signal?: AbortSignal }): Promise<CircuitsJobResponse> =>
    api.post<CircuitsJobResponse>("/control/circuits/cancel", req, opts),
  resume: (req: CircuitJobResumeRequest, opts?: { signal?: AbortSignal }): Promise<CircuitsJobResponse> =>
    api.post<CircuitsJobResponse>("/control/circuits/resume", req, opts),
};

export function circuitsErrText(e: any): string {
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

export function isTransientRace(e: any): boolean {
  const err = e?.data?.error || {};
  const status = Number(e?.status ?? err.status ?? 0);
  return status === 409 && (err.code === "busy" || err.code === "stale");
}
