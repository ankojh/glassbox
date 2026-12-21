// Typed client for ticket 27's Python-authoritative 3D cache/parameter storage view.
import { api } from "../api";

export const MEMORY3D_SCHEMA = "glassbox.v2.memory3d";
export const MEMORY3D_VERSION = 1;

export type MemoryCacheLayout = "slot" | "head" | "position";
export type MemoryAddressMode = "physical" | "virtual";
export type MemoryParamLayout = "tensor" | "row" | "column";

export type Memory3DRequest = {
  control_id: string;
  owner_capability: string;
  expected_revision: number;
  cursor: string;
  cache_layout?: MemoryCacheLayout;
  address_mode?: MemoryAddressMode;
  param_layout?: MemoryParamLayout;
  param_tiles?: number;
  max_param_blocks?: number;
  include_cache?: boolean;
  include_params?: boolean;
};

export type MemoryBlock = Record<string, any>;
export type MemoryHole = Record<string, any>;
export type Memory3DResponse = Record<string, any>;

export const memory3dApi = {
  view: (req: Memory3DRequest, opts?: { signal?: AbortSignal }): Promise<Memory3DResponse> =>
    api.post<Memory3DResponse>("/control/memory3d", req, opts),
};

export function memory3dErrText(e: any): string {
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
