// Thin client for the LLM Lab backend. Everything heavy happens on the server.

export type Enc = { shape: number[]; dtype: "f32" | "u8"; b64: string; lo?: number; hi?: number };
export type Arr = { shape: number[]; data: Float32Array };

export function decode(e: Enc | null | undefined): Arr | null {
  if (!e) return null;
  const bin = atob(e.b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  if (e.dtype === "u8") {
    const out = new Float32Array(bytes.length);
    const lo = e.lo ?? 0, hi = e.hi ?? 1;
    for (let i = 0; i < bytes.length; i++) out[i] = lo + (bytes[i] / 255) * (hi - lo);
    return { shape: e.shape, data: out };
  }
  return { shape: e.shape, data: new Float32Array(bytes.buffer) };
}

export class ApiError extends Error {
  status?: number;
  data?: any;
  constructor(message: string, status?: number, data?: any) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.data = data;
  }
}

/** Why nothing answers: every place is taken, no server can be reached, or the server itself failed. */
export type Trouble = "full" | "unreachable" | "failed";
const UNREACHABLE = "Glassbox can’t be reached right now.";
export function troubleOf(e: unknown): Trouble {
  const { status, data } = e instanceof ApiError ? e : new ApiError("");
  if (status === 429 && data?.error?.details?.reason === "workspace_quota_exceeded") return "full";
  // Without a status no answer came at all; 502 and up come from what stands in front of a server that is down.
  return status === undefined || status >= 502 ? "unreachable" : "failed";
}

const troubleReaders = new Set<(trouble: Trouble) => void>();
/** Hear at once when a request finds the server full or gone, instead of at the next regular check. */
export function onTrouble(listener: (trouble: Trouble) => void) {
  troubleReaders.add(listener);
  return () => { troubleReaders.delete(listener); };
}
function report(e: ApiError): ApiError {
  const trouble = troubleOf(e);
  if (trouble !== "failed") troubleReaders.forEach((reader) => reader(trouble));
  return e;
}

/** The page can't go on without these, or waits with other changes until they are done. An answer that never comes is given up. */
const NEEDED = ["/api/workspace/open", "/api/info", "/api/state", "/api/compose", "/api/context"];
export const patience = { ms: 30000 };
function limited(url: string, signal?: AbortSignal | null): AbortSignal | null | undefined {
  if (!NEEDED.includes(url) || !AbortSignal.timeout) return signal;
  const limit = AbortSignal.timeout(patience.ms);
  if (!signal) return limit;
  return AbortSignal.any ? AbortSignal.any([signal, limit]) : signal;
}

/** fetch, with a plain sentence instead of the browser's own when no answer comes. A cancelled request stays cancelled. */
async function reach(url: string, init: RequestInit): Promise<Response> {
  try {
    return await fetch(url, { ...init, signal: limited(url, init.signal) });
  } catch (e: any) {
    if (init.signal?.aborted || e?.name === "AbortError") throw e;
    throw report(new ApiError(UNREACHABLE));
  }
}

async function refused(r: Response): Promise<ApiError> {
  let data: any = undefined;
  try {
    data = await r.json();
    rememberModelRevisionFrom(data);
  } catch {}
  const said = data?.detail || data?.error?.message;
  const msg = said || (r.status >= 502 ? UNREACHABLE : r.status >= 500 ? "Something went wrong on the server. Please try again."
    : `The server refused this request (${r.status}).`);
  return report(new ApiError(typeof msg === "string" ? refusal(r.status, msg) : msg, r.status, data));
}

// ---------------------------------------------------------------- workspace
// Each browser tab gets its own opaque volatile workspace token kept in
// sessionStorage and sent in X-Lab-Workspace (the cookie fallback keeps v1/curl
// access working). Deliberate saves/files belong to a separate opaque owner
// capability held only in an HttpOnly cookie, so the same browser can recover
// them after idle runtime expiry or server restart while unrelated clients get
// their own private owner store. Existing legacy records are never inherited.
const WS_STORAGE_KEY = "glassbox.workspace";
let tabWorkspace: string | null = null;
let workspacePromise: Promise<string> | null = null;
// Last model revision acknowledged by the server. Mutating/revision-bound
// requests carry it in X-Lab-Model-Revision so stale tabs are rejected after a
// workspace model swap/unload instead of silently addressing another model.
let knownModelRevision: number | null = null;

export function setKnownModelRevision(rev: any): void {
  const n = typeof rev === "number" ? rev : (typeof rev === "string" && rev.trim() !== "" ? Number(rev) : NaN);
  if (Number.isInteger(n) && n >= 0) knownModelRevision = n;
}

export function getKnownModelRevision(): number | null {
  return knownModelRevision;
}

function rememberModelRevisionFrom(data: any): void {
  if (!data || typeof data !== "object") return;
  if (data.model_revision !== undefined) setKnownModelRevision(data.model_revision);
  if (data.active?.model_revision !== undefined) setKnownModelRevision(data.active.model_revision);
  if (data.model?.model_revision !== undefined) setKnownModelRevision(data.model.model_revision);
  if (data.state?.model_revision !== undefined) setKnownModelRevision(data.state.model_revision);
}

function readTabWorkspace(): string | null {
  try { return sessionStorage.getItem(WS_STORAGE_KEY); } catch { return null; }
}

function storeTabWorkspace(token: string): void {
  tabWorkspace = token;
  try { sessionStorage.setItem(WS_STORAGE_KEY, token); } catch {}
}

function clearTabWorkspace(): void {
  tabWorkspace = null;
  workspacePromise = null;
  try { sessionStorage.removeItem(WS_STORAGE_KEY); } catch {}
}

export async function ensureWorkspace(forceNew = false): Promise<string> {
  if (!forceNew) {
    if (tabWorkspace) return tabWorkspace;
    const stored = readTabWorkspace();
    if (stored) {
      tabWorkspace = stored;
      return stored;
    }
  }
  if (forceNew) clearTabWorkspace();
  if (!workspacePromise) {
    const opening = (async () => {
      const r = await reach("/api/workspace/open", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Lab-New-Workspace": "1" },
        body: JSON.stringify({}),
        credentials: "same-origin",
      });
      if (!r.ok) throw await refused(r);
      const data = await r.json();
      rememberModelRevisionFrom(data);
      const token = String(data?.workspace_id || "");
      if (!token) throw new ApiError("workspace open returned no workspace id");
      storeTabWorkspace(token);
      return token;
    })();
    workspacePromise = opening;
    // However it failed, the next request must be able to try again.
    opening.catch(() => { if (workspacePromise === opening) workspacePromise = null; });
  }
  return workspacePromise;
}

export function currentWorkspaceToken(): string | null {
  return tabWorkspace || readTabWorkspace();
}

/** Tell the server this tab is leaving, without opening anything and without waiting for an answer. */
export function sayGoodbye(): void {
  const token = currentWorkspaceToken();
  if (!token) return;
  try {
    void fetch("/api/workspace/leave", {
      method: "POST",
      headers: { "X-Lab-Workspace": token },
      credentials: "same-origin",
      keepalive: true,
    }).catch(() => {});
  } catch {}
}

/** Say goodbye when the page is put away; when a frozen page returns, ask at once. */
export function watchPageLifecycle(onReturn: () => void): () => void {
  const hide = () => sayGoodbye();
  const show = (event: PageTransitionEvent) => {
    if (event.persisted) onReturn();
  };
  window.addEventListener("pagehide", hide);
  window.addEventListener("pageshow", show);
  return () => {
    window.removeEventListener("pagehide", hide);
    window.removeEventListener("pageshow", show);
  };
}

function withWorkspaceHeaders(token: string, headers?: HeadersInit): Headers {
  const h = new Headers(headers || {});
  h.set("X-Lab-Workspace", token);
  if (knownModelRevision !== null && !h.has("X-Lab-Model-Revision")) {
    h.set("X-Lab-Model-Revision", String(knownModelRevision));
  }
  return h;
}

export async function workspaceFetch(path: string, init: RequestInit = {}): Promise<Response> {
  const url = path.startsWith("/api") ? path : `/api${path}`;
  let token = await ensureWorkspace();
  let r = await reach(url, {
    ...init,
    headers: withWorkspaceHeaders(token, init.headers),
    credentials: "same-origin",
  });
  if (r.status === 404) {
    let recover = false;
    try {
      const clone = r.clone();
      const body = await clone.json();
      recover = body?.error?.code === "not_found" && body?.error?.details?.reason === "workspace_not_found";
    } catch {}
    if (recover && !init.signal?.aborted) {
      if (token !== currentWorkspaceToken()) return r;
      clearTabWorkspace();
      token = await ensureWorkspace(true);
      if (new Headers(init.headers).has("X-Flow-Version")) return r;
      r = await reach(url, {
        ...init,
        headers: withWorkspaceHeaders(token, init.headers),
        credentials: "same-origin",
      });
    }
  }
  // Update the known revision from stale responses too, without retrying: a
  // mutation is not replayed automatically against a different model revision.
  if (r.status === 409) {
    try {
      const clone = r.clone();
      const body = await clone.json();
      const cur = body?.error?.details?.current_model_revision ?? body?.error?.recovery?.model_revision;
      if (cur !== undefined) setKnownModelRevision(cur);
    } catch {}
  }
  return r;
}

/** The server refuses a change while a Debug run holds the model. Said the way the page's own notice says it. */
export const refusal = (status: number, msg: string) =>
  status === 423 && /debug control/i.test(msg)
    ? "Nothing was changed: a run in Debug is using the model. Open Debug and press Stop, then try again."
    : msg;

async function handle(r: Response) {
  if (!r.ok) throw await refused(r);
  const data = await r.json();
  rememberModelRevisionFrom(data);
  return data;
}

export type FlowVersion = { workspace_id: string; model_revision: number; revision: number };
type RequestOptions = { signal?: AbortSignal; version?: FlowVersion };

const staleReaders = new Set<(version: FlowVersion) => void>();
export function onStaleFlow(listener: (version: FlowVersion) => void) {
  staleReaders.add(listener);
  return () => { staleReaders.delete(listener); };
}
export const staleDetail = (e: unknown) => e instanceof ApiError && e.status === 409;

async function request(path: string, init: RequestInit, opts?: RequestOptions) {
  const version = opts?.version;
  const headers = new Headers(init.headers);
  if (version) headers.set("X-Flow-Version", JSON.stringify(version));
  const r = await workspaceFetch(path, { ...init, headers, signal: opts?.signal });
  opts?.signal?.throwIfAborted();
  if (version && (r.status === 409 || version.workspace_id !== currentWorkspaceToken())) {
    staleReaders.forEach((reader) => reader(version));
    throw new ApiError("Waiting for the new answer…", 409);
  }
  return handle(r);
}

export const api = {
  async get<T = any>(path: string, params?: Record<string, any>, opts?: RequestOptions): Promise<T> {
    const q = params
      ? "?" + Object.entries(params).filter(([, v]) => v !== undefined && v !== null).map(([k, v]) => `${k}=${encodeURIComponent(String(v))}`).join("&")
      : "";
    return request(`/api${path}${q}`, {}, opts);
  },
  async post<T = any>(path: string, body?: any, opts?: RequestOptions): Promise<T> {
    return request(`/api${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body ?? {}),
    }, opts);
  },
  async del<T = any>(path: string): Promise<T> {
    return handle(await workspaceFetch(`/api${path}`, { method: "DELETE" }));
  },
  async stream(path: string, body: any, onLine: (o: any) => void) {
    const r = await workspaceFetch(`/api${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!r.ok || !r.body) throw await refused(r);
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, i).trim();
        buf = buf.slice(i + 1);
        if (line) onLine(JSON.parse(line));
      }
    }
  },
};

export { EVENT_SCHEMA, EVENT_SCHEMA_VERSION, EVENT_SCHEMA_EXAMPLE, isTraceEventV1 } from "./flow/events";
export type {
  AppliedIntervention,
  EventCollectorSummary,
  InterventionProvenance,
  TensorFingerprint,
  TraceEventPhase,
  TraceEventV1,
  TraceRowDescriptor,
} from "./flow/events";

export { CONTROL_SCHEMA, CONTROL_VERSION, controlApi, isControlError } from "./control";
export type {
  CancelRequest,
  CloseRequest,
  ControlAction,
  ControlAppendMeta,
  ControlBoundary,
  ControlCommand,
  ControlDecodeMeta,
  ControlErrorInfo,
  ControlErrorResponse,
  ControlLease,
  ControlOutput,
  ControlOutputToken,
  ControlPass,
  ControlPassDetail,
  ControlPassToken,
  ControlPhase,
  ControlRecovery,
  ControlRequestBase,
  ControlResponse,
  ControlRun,
  ControlSampleRecord,
  ControlSamplerDraw,
  ControlSamplerStageSnapshot,
  ControlSamplerTopToken,
  ControlSnapshot,
  ControlSourceSegment,
  ControlSourceSpanMapping,
  ControlSourceUnit,
  ControlSpan,
  ControlSpecialToken,
  ControlStartResponse,
  ControlState,
  ControlStopDetails,
  ControlTokenDescriptor,
  ErrorCode,
  PauseRequest,
  PrefillMode,
  RunUntilRequest,
  RunUntilTarget,
  StartRequest,
  StatusRequest,
  StepRequest,
} from "./control";
