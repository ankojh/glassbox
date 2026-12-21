// Typed client for ticket 31: private workspace info and local file controls.
import { api, workspaceFetch } from "../api";

export type WorkspaceInfo = {
  ok: boolean;
  workspace_id: string;
  legacy: boolean;
  created_at: number;
  last_used: number;
  ttl_seconds: number;
  runtime_expires_at?: number | null;
  expires_at: number | null;
  limits: Record<string, any>;
  files: { count: number; total_bytes: number };
  persistence?: Record<string, any>;
  privacy: Record<string, any>;
  labels: Record<string, any>;
};

export type WorkspaceFile = {
  ok: boolean;
  id: string;
  file_id: string;
  name: string;
  size: number;
  sha256: string;
  content_type: string;
  created_at: number;
  updated_at: number;
  expires_at: number | null;
  retention?: string;
};

export type FilesResponse = {
  ok: boolean;
  files: WorkspaceFile[];
  count: number;
  total_bytes: number;
  quota: Record<string, any>;
  labels: Record<string, any>;
};

function bytesToB64(buf: ArrayBuffer): string {
  const bytes = new Uint8Array(buf);
  let bin = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}

export const workspaceApi = {
  info: (): Promise<WorkspaceInfo> => api.get<WorkspaceInfo>("/workspace"),
  open: (preferLegacy = false): Promise<WorkspaceInfo> =>
    api.post<WorkspaceInfo>("/workspace/open", { prefer_legacy: preferLegacy }),
  deleteWorkspace: (): Promise<any> => api.post("/workspace/delete", {}),
  listFiles: (): Promise<FilesResponse> => api.get<FilesResponse>("/files"),
  uploadFile: async (file: File, ttlSeconds?: number | null): Promise<WorkspaceFile> => {
    const buf = await file.arrayBuffer();
    const body: Record<string, any> = {
      name: file.name,
      content_b64: bytesToB64(buf),
      content_type: file.type || "application/octet-stream",
    };
    if (ttlSeconds !== undefined) body.ttl_seconds = ttlSeconds;
    return api.post<WorkspaceFile>("/files", body);
  },
  deleteFile: (fileId: string): Promise<any> => api.del(`/files/${encodeURIComponent(fileId)}`),
  setRetention: (fileId: string, ttlSeconds: number | null): Promise<any> =>
    api.post(`/files/${encodeURIComponent(fileId)}/retention`, { ttl_seconds: ttlSeconds }),
  exportFile: (fileId: string): Promise<any> =>
    api.post(`/files/${encodeURIComponent(fileId)}/export`, {}),
  downloadFile: async (file: WorkspaceFile): Promise<void> => {
    const r = await workspaceFetch(`/api/files/${encodeURIComponent(file.file_id)}/download`);
    if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
    const blob = await r.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = file.name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  },
};
