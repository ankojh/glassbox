import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import { useLab } from "../store";

export const TEXT_WORKSPACE_EVENT = "glassbox-text-workspace-updated";

let textCmdSeq = 0;

function newTextCommandId(prefix: string): string {
  textCmdSeq += 1;
  let rand = "";
  try {
    if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
      rand = crypto.randomUUID().replace(/-/g, "").slice(0, 12);
    }
  } catch {}
  if (!rand) rand = `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`;
  return `${prefix}-${rand}-${textCmdSeq.toString(36)}`.slice(0, 120);
}

export type TextPending = {
  id: string;
  action: "text_command";
  payload: Record<string, any>;
  status: "inflight" | "lost";
  error?: string;
  startedAt: number;
};

export type TextSandboxHook = {
  data: any | null;
  preview: any | null;
  loading: boolean;
  busy: boolean;
  error: string | null;
  errorDetails: any | null;
  previewError: string | null;
  previewDetails: any | null;
  previewLoading: boolean;
  notice: string | null;
  pending: TextPending | null;
  refresh: () => Promise<void>;
  requestPreview: (op: string, params?: Record<string, any>) => Promise<any | null>;
  clearPreview: () => void;
  command: (op: string, params?: Record<string, any>) => Promise<any | null>;
  retryPending: () => Promise<any | null>;
  dismissPending: () => void;
  resetFromSession: () => Promise<any | null>;
};

function parseError(e: any): { message: string; details: any | null; status?: number } {
  const body = e?.data;
  const err = body?.error;
  if (err && typeof err === "object") {
    const reason = err.details?.reason ? ` (${err.details.reason})` : "";
    return {
      message: `${err.code || "error"}: ${err.message || body.detail || e?.message || "request failed"}${reason}`,
      details: err.details || null,
      status: typeof err.status === "number" ? err.status : e?.status,
    };
  }
  return { message: String(e?.message || e || "request failed"), details: null, status: e?.status };
}

function publishTextUpdate() {
  try {
    window.dispatchEvent(new CustomEvent(TEXT_WORKSPACE_EVENT));
  } catch {}
}

export function useTextSandbox(): TextSandboxHook {
  const [data, setData] = useState<any | null>(null);
  const [preview, setPreview] = useState<any | null>(null);
  const [loading, setLoading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [errorDetails, setErrorDetails] = useState<any | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [previewDetails, setPreviewDetails] = useState<any | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [pending, setPending] = useState<TextPending | null>(null);
  const dataRef = useRef<any | null>(null);
  const previewSeq = useRef(0);
  const pendingRef = useRef<TextPending | null>(null);
  const branch = useLab((s) => s.state?.branch ?? null);

  const setDataChecked = useCallback((next: any | null) => {
    dataRef.current = next;
    setData(next);
    if (next?.workspace?.revision != null) {
      setPreview((pv: any | null) => {
        if (pv && pv.workspace_revision != null && Number(pv.workspace_revision) !== Number(next.workspace.revision)) return null;
        return pv;
      });
    }
  }, []);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const next = await api.get("/text/workspace");
      setDataChecked(next);
      setError(null);
      setErrorDetails(null);
    } catch (e: any) {
      const p = parseError(e);
      setError(p.message);
      setErrorDetails(p.details);
    } finally {
      setLoading(false);
    }
  }, [setDataChecked]);

  useEffect(() => {
    void refresh();
  }, [refresh, branch]);

  useEffect(() => {
    const onUpdate = () => { void refresh(); };
    window.addEventListener(TEXT_WORKSPACE_EVENT, onUpdate);
    return () => window.removeEventListener(TEXT_WORKSPACE_EVENT, onUpdate);
  }, [refresh]);

  const requestPreview = useCallback(async (op: string, params: Record<string, any> = {}) => {
    const cur = dataRef.current;
    if (!cur?.workspace) return null;
    const seq = ++previewSeq.current;
    setPreviewLoading(true);
    setPreviewError(null);
    setPreviewDetails(null);
    try {
      const body = {
        op,
        params,
        workspace_id: cur.workspace.workspace_id,
        expected_revision: cur.workspace.revision,
      };
      const pv = await api.post("/text/workspace/preview", body);
      if (seq !== previewSeq.current) return null;
      if (pv?.workspace_id && cur.workspace.workspace_id && pv.workspace_id !== cur.workspace.workspace_id) {
        setPreviewError("Preview belonged to a different branch workspace and was discarded.");
        return null;
      }
      setPreview(pv);
      return pv;
    } catch (e: any) {
      if (seq !== previewSeq.current) return null;
      const p = parseError(e);
      setPreview(null);
      setPreviewError(p.message);
      setPreviewDetails(p.details);
      return null;
    } finally {
      if (seq === previewSeq.current) setPreviewLoading(false);
    }
  }, []);

  const clearPreview = useCallback(() => {
    previewSeq.current += 1;
    setPreview(null);
    setPreviewError(null);
    setPreviewDetails(null);
    setPreviewLoading(false);
  }, []);

  const sendCommandPayload = useCallback(async (payload: Record<string, any>, isRetry = false): Promise<any | null> => {
    setBusy(true);
    try {
      const res = await api.post("/text/workspace/command", payload);
      setPending(null);
      pendingRef.current = null;
      setError(null);
      setErrorDetails(null);
      const op = String(payload.op || "");
      if (op === "apply_to_context") {
        const st: any = (res as any)?.inspection;
        setNotice(`Applied sandbox context to live branch (${st?.ids?.length ?? 0} token(s), session revision ${res?.session_revision ?? "?"}).`);
        await useLab.getState().refresh();
      } else {
        setNotice(`${isRetry ? "Retried" : "Committed"} text sandbox command "${op}" · workspace revision ${res?.workspace_revision ?? res?.workspace?.revision ?? "?"}.`);
      }
      await refresh();
      publishTextUpdate();
      return res;
    } catch (e: any) {
      const p = parseError(e);
      if (p.status === undefined) {
        const lost: TextPending = {
          id: payload.command_id,
          action: "text_command",
          payload,
          status: "lost",
          error: p.message,
          startedAt: Date.now(),
        };
        setPending(lost);
        pendingRef.current = lost;
        setError(`Transport interrupted: ${p.message}. Command id kept for an idempotent retry.`);
        setErrorDetails(null);
      } else {
        setPending(null);
        pendingRef.current = null;
        setError(p.message);
        setErrorDetails(p.details);
      }
      return null;
    } finally {
      setBusy(false);
    }
  }, [refresh]);

  const command = useCallback(async (op: string, params: Record<string, any> = {}) => {
    const cur = dataRef.current;
    if (!cur?.workspace) return null;
    const id = newTextCommandId("text");
    const payload: Record<string, any> = {
      command_id: id,
      expected_revision: cur.workspace.revision,
      expected_session_revision: cur.session_revision,
      workspace_id: cur.workspace.workspace_id,
      op,
      params,
    };
    const inflight: TextPending = {
      id,
      action: "text_command",
      payload,
      status: "inflight",
      startedAt: Date.now(),
    };
    setPending(inflight);
    pendingRef.current = inflight;
    setNotice(null);
    return sendCommandPayload(payload, false);
  }, [sendCommandPayload]);

  const retryPending = useCallback(async () => {
    const p = pendingRef.current;
    if (!p || p.status !== "lost") return null;
    const inflight: TextPending = { ...p, status: "inflight", error: undefined };
    setPending(inflight);
    pendingRef.current = inflight;
    setNotice(`Retrying lost text command with the same command id (${p.id}); server replays an already executed command.`);
    return sendCommandPayload(p.payload, true);
  }, [sendCommandPayload]);

  const dismissPending = useCallback(() => {
    setPending(null);
    pendingRef.current = null;
  }, []);

  const resetFromSession = useCallback(async () => {
    setBusy(true);
    try {
      const res = await api.post("/text/workspace/reset_to_session", {
        command_id: newTextCommandId("reset"),
      });
      setError(null);
      setErrorDetails(null);
      setPreview(null);
      setNotice("Reset sandbox workspace from the live session compose (installed policy, no overrides).");
      await refresh();
      publishTextUpdate();
      return res;
    } catch (e: any) {
      const p = parseError(e);
      setError(p.message);
      setErrorDetails(p.details);
      return null;
    } finally {
      setBusy(false);
    }
  }, [refresh]);

  return {
    data,
    preview,
    loading,
    busy,
    error,
    errorDetails,
    previewError,
    previewDetails,
    previewLoading,
    notice,
    pending,
    refresh,
    requestPreview,
    clearPreview,
    command,
    retryPending,
    dismissPending,
    resetFromSession,
  };
}
