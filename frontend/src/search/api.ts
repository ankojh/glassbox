// Typed client for ticket 29: isolated stepped branch search and 3D tree.
import { api } from "../api";

export const SEARCH_SCHEMA = "glassbox.v2.search";
export const SEARCH_VERSION = 1;

export type SearchAccess = {
  control_id: string;
  owner_capability: string;
  expected_revision: number;
  cursor: string;
};

export type SearchSpec = Record<string, any>;

export type SearchJobStartRequest = SearchAccess & {
  command_id?: string;
  search: SearchSpec;
};

export type SearchJobRequest = SearchAccess & { job_id: string };

export type SearchStepRequest = SearchJobRequest & { command_id?: string };

export type SearchPhaseAction = "next" | "expand" | "rank" | "prune" | "commit" | "depth";

export type SearchPhaseRequest = SearchJobRequest & {
  command_id?: string;
  action?: SearchPhaseAction;
};

export type SearchConfigureRequest = SearchJobRequest & {
  config: Record<string, any>;
  command_id?: string;
};

export type SearchRestoreRequest = SearchJobRequest & {
  node_id: string;
  command_id?: string;
};

export type SearchForkRequest = SearchJobRequest & {
  node_id: string;
  command_id?: string;
  max_tokens?: number;
  lease_seconds?: number;
};

export type SearchJobResponse = Record<string, any>;

export const searchApi = {
  start: (req: SearchJobStartRequest, opts?: { signal?: AbortSignal }): Promise<SearchJobResponse> =>
    api.post<SearchJobResponse>("/control/search/start", req, opts),
  status: (req: SearchJobRequest, opts?: { signal?: AbortSignal }): Promise<SearchJobResponse> =>
    api.post<SearchJobResponse>("/control/search/status", req, opts),
  step: (req: SearchStepRequest, opts?: { signal?: AbortSignal }): Promise<SearchJobResponse> =>
    api.post<SearchJobResponse>("/control/search/step", req, opts),
  phase: (req: SearchPhaseRequest, opts?: { signal?: AbortSignal }): Promise<SearchJobResponse> =>
    api.post<SearchJobResponse>("/control/search/phase", req, opts),
  configure: (req: SearchConfigureRequest, opts?: { signal?: AbortSignal }): Promise<SearchJobResponse> =>
    api.post<SearchJobResponse>("/control/search/configure", req, opts),
  restore: (req: SearchRestoreRequest, opts?: { signal?: AbortSignal }): Promise<SearchJobResponse> =>
    api.post<SearchJobResponse>("/control/search/restore", req, opts),
  fork: (req: SearchForkRequest, opts?: { signal?: AbortSignal }): Promise<SearchJobResponse> =>
    api.post<SearchJobResponse>("/control/search/fork", req, opts),
};

export function searchErrText(e: any): string {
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
