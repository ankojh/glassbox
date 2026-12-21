// Typed client for ticket 26's Python-authoritative embedding geometry and residual paths.
import { api } from "../api";

export const GEOMETRY3D_SCHEMA = "glassbox.v2.geometry3d";
export const GEOMETRY3D_VERSION = 1;

export type GeometrySpec = {
  projection?: "raw" | "pca" | "random";
  raw_dims?: number[] | null;
  seed?: number;
  vocab_start?: number;
  vocab_count?: number;
  vocab_ids?: number[] | null;
  include_vocab?: boolean;
  include_context?: boolean;
  fit_sample?: "displayed" | "vocab" | "context";
  basis_id?: string | null;
  lasso_ids?: string[] | null;
  token_start?: number | null;
  token_count?: number | null;
};

export type GeometryAccessRequest = {
  control_id: string;
  owner_capability: string;
  expected_revision: number;
  cursor: string;
};

export type Geometry3DRequest = GeometryAccessRequest & GeometrySpec;

export type Geometry3DBasisRequest = GeometryAccessRequest & GeometrySpec & {
  action?: "fit" | "reset";
};

export type GeometryPointRef = {
  kind: "vocab" | "embed" | "resid_post";
  token_id?: number | null;
  uid?: number | null;
  slot?: number | null;
};

export type Geometry3DNeighborsRequest = GeometryAccessRequest & {
  point: GeometryPointRef;
  k?: number;
  space?: "vocab" | "context";
};

export type Geometry3DDistanceRequest = GeometryAccessRequest & {
  a: GeometryPointRef;
  b: GeometryPointRef;
  basis_id?: string | null;
};

export type Geometry3DSearchRequest = GeometryAccessRequest & {
  query: string;
  limit?: number;
};

export type Geometry3DEditPreviewRequest = GeometryAccessRequest & {
  target: GeometryPointRef;
  delta_projected: number[];
  basis_id?: string | null;
};

export type Geometry3DEditApplyRequest = GeometryAccessRequest & {
  command_id: string;
  op: "apply_edit" | "undo" | "reset";
  params: Record<string, any>;
};

export type Geometry3DPoint = Record<string, any>;
export type Geometry3DResponse = Record<string, any>;
export type Geometry3DNeighborsResponse = Record<string, any>;
export type Geometry3DDistanceResponse = Record<string, any>;
export type Geometry3DSearchResponse = Record<string, any>;
export type Geometry3DEditPreviewResponse = Record<string, any>;
export type Geometry3DBasisResponse = Record<string, any>;

export const geometry3dApi = {
  view: (req: Geometry3DRequest, opts?: { signal?: AbortSignal }): Promise<Geometry3DResponse> =>
    api.post<Geometry3DResponse>("/control/geometry3d", req, opts),
  basis: (req: Geometry3DBasisRequest, opts?: { signal?: AbortSignal }): Promise<Geometry3DBasisResponse> =>
    api.post<Geometry3DBasisResponse>("/control/geometry3d/basis", req, opts),
  neighbors: (req: Geometry3DNeighborsRequest, opts?: { signal?: AbortSignal }): Promise<Geometry3DNeighborsResponse> =>
    api.post<Geometry3DNeighborsResponse>("/control/geometry3d/neighbors", req, opts),
  distance: (req: Geometry3DDistanceRequest, opts?: { signal?: AbortSignal }): Promise<Geometry3DDistanceResponse> =>
    api.post<Geometry3DDistanceResponse>("/control/geometry3d/distance", req, opts),
  search: (req: Geometry3DSearchRequest, opts?: { signal?: AbortSignal }): Promise<Geometry3DSearchResponse> =>
    api.post<Geometry3DSearchResponse>("/control/geometry3d/search", req, opts),
  editPreview: (req: Geometry3DEditPreviewRequest, opts?: { signal?: AbortSignal }): Promise<Geometry3DEditPreviewResponse> =>
    api.post<Geometry3DEditPreviewResponse>("/control/geometry3d/edit/preview", req, opts),
  editApply: (req: Geometry3DEditApplyRequest): Promise<Record<string, any>> =>
    api.post<Record<string, any>>("/control/geometry3d/edit/apply", req),
};

export function geometry3dErrText(e: any): string {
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
