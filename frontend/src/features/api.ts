import { api } from "../api";

export type AnyRec = Record<string, any>;
export type FeaturesState = AnyRec;

export function featuresErrText(e: any): string {
  const err = e?.data?.error || e?.error;
  if (!err) return String(e?.message || e || "request failed");
  const d = err?.details || {};
  const reason = d.reason ? ` (${d.reason})` : "";
  const field = d.field ? ` @ ${d.field}` : "";
  return `${err.code || "error"}${reason}${field}: ${err.message || e?.data?.detail || "request failed"}`;
}

export const featuresApi = {
  state: () => api.get<FeaturesState>("/features/state"),
  definitions: () => api.get<AnyRec>("/features/definitions"),
  corpusState: () => api.get<AnyRec>("/corpus/state"),
  capture: (body: AnyRec) => api.post<FeaturesState>("/features/capture", body),
  fit: (body: AnyRec) => api.post<FeaturesState>("/features/fit", body),
  select: (basis_id: string, feature_id: number) =>
    api.post<FeaturesState>("/features/select", { basis_id, feature_id }),
  hypothesis: (basis_id: string, feature_id: number, hypothesis: string) =>
    api.post<FeaturesState>("/features/hypothesis", { basis_id, feature_id, hypothesis }),
  steer: (body: AnyRec) => api.post<FeaturesState>("/features/steer", body),
  reset: () => api.post<FeaturesState>("/features/reset", {}),
  exportPayload: () => api.get<AnyRec>("/features/export"),
};
