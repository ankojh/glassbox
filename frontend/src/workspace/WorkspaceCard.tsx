import { useCallback, useEffect, useRef, useState } from "react";
import { Card } from "../components/ui";
import { workspaceApi, type FilesResponse, type WorkspaceInfo } from "./api";

function when(ts: number | null | undefined): string {
  if (!ts) return "no expiry";
  try { return new Date(ts * 1000).toLocaleString(); } catch { return String(ts); }
}

function shortId(id: string): string {
  return id.length > 18 ? `${id.slice(0, 10)}…${id.slice(-4)}` : id;
}

function retentionLabel(f: { expires_at: number | null; retention?: string }): string {
  if (f.expires_at == null) return "forever (until deleted)";
  if (f.retention === "default") return "default TTL";
  return "explicit TTL";
}

export function WorkspaceCard() {
  const [info, setInfo] = useState<WorkspaceInfo | null>(null);
  const [files, setFiles] = useState<FilesResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const refresh = useCallback(async () => {
    try {
      const [i, f] = await Promise.all([workspaceApi.info(), workspaceApi.listFiles()]);
      setInfo(i);
      setFiles(f);
      setError(null);
    } catch (e: any) {
      setError(String(e?.message || e));
    }
  }, []);

  useEffect(() => { void refresh(); }, [refresh]);

  const upload = async () => {
    const input = inputRef.current;
    const file = input?.files?.[0];
    if (!file) return;
    setBusy(true);
    try {
      await workspaceApi.uploadFile(file);
      if (input) input.value = "";
      await refresh();
    } catch (e: any) {
      setError(String(e?.message || e));
    } finally {
      setBusy(false);
    }
  };

  const remove = async (fileId: string) => {
    setBusy(true);
    try {
      await workspaceApi.deleteFile(fileId);
      await refresh();
    } catch (e: any) {
      setError(String(e?.message || e));
    } finally {
      setBusy(false);
    }
  };

  const download = async (idx: number) => {
    const f = files?.files?.[idx];
    if (!f) return;
    try {
      await workspaceApi.downloadFile(f);
    } catch (e: any) {
      setError(String(e?.message || e));
    }
  };

  const setRetention = async (fileId: string, secs: number | null) => {
    setBusy(true);
    try {
      await workspaceApi.setRetention(fileId, secs);
      await refresh();
    } catch (e: any) {
      setError(String(e?.message || e));
    } finally {
      setBusy(false);
    }
  };

  const runtimeExpiry = info?.persistence?.workspace_runtime?.expires_at ?? info?.runtime_expires_at ?? info?.expires_at ?? null;
  const defaultFileTtl = info?.persistence?.saved_files?.default_ttl_seconds ?? info?.limits?.default_ttl_seconds;

  return (
    <Card
      title="Private workspace"
      hint="live model/cache/controls are scoped to this tab; saved records/files are owner-private"
      actions={<button type="button" className="btn sm" onClick={() => void refresh()}>Refresh</button>}
    >
      {error && <div className="error">{error}</div>}
      {!info ? (
        <p className="muted small">Loading workspace…</p>
      ) : (
        <>
          <p className="muted small" style={{ marginTop: 0 }}>
            Tab runtime <span className="mono">{shortId(info.workspace_id)}</span> (isolated live session).{" "}
            {info.privacy?.loopback_only
              ? "Private workflows are loopback-only by default; trusted LAN access requires explicit opt-in."
              : "Trusted LAN opt-in is active; same-origin authorization still applies."}
          </p>
          <p className="muted small">
            <b>Recovery:</b> saved notebook records and files belong to this browser's opaque owner capability
            (HttpOnly cookie, never in URLs or logs). They reopen automatically after idle runtime expiry or a
            server restart for this owner only; other clients cannot access them. Clearing browser cookies loses
            client access to this owner store (data remains on disk until explicitly deleted). Existing legacy
            local records remain untouched and are not inherited by new clients.
          </p>
          <p className="muted small">
            <b>Retention:</b> idle expiry at {when(runtimeExpiry)} releases only live model/cache/controls/jobs.
            Saved notebook records persist until explicitly deleted. Each file keeps its exact expiry below
            (default TTL {defaultFileTtl ?? "?"} s; “Keep” = forever); runtime expiry never shortens a file lifetime.
          </p>
          <div className="grid3">
            <div><div className="faint small">live runtime idle expiry</div><div className="small">{when(runtimeExpiry)}</div></div>
            <div><div className="faint small">saved records</div><div className="small">persistent until deleted</div></div>
            <div><div className="faint small">files</div><div className="small">{info.files?.count ?? 0} / {info.limits?.max_files ?? "?"} · {info.files?.total_bytes ?? 0} bytes</div></div>
          </div>
          <div className="row" style={{ marginTop: 10 }}>
            <input ref={inputRef} type="file" aria-label="Workspace file upload" />
            <button type="button" className="btn sm primary" disabled={busy} onClick={() => void upload()}>Upload</button>
            <span className="faint small">bounded, opaque IDs, atomic writes, no pickle/scripts; explicit lifetime preserved</span>
          </div>
          {files && files.files.length > 0 && (
            <div className="scroll-x"><table className="t" style={{ marginTop: 8 }}>
              <thead><tr><th>file</th><th>size</th><th>actual expiry</th><th></th></tr></thead>
              <tbody>
                {files.files.map((f, i) => (
                  <tr key={f.file_id}>
                    <td className="mono small" title={f.file_id}>{f.name}</td>
                    <td className="num">{f.size}</td>
                    <td className="small">{when(f.expires_at)}<br /><span className="faint">{retentionLabel(f)}</span></td>
                    <td>
                      <div className="row" style={{ gap: 4 }}>
                        <button type="button" className="btn sm ghost" onClick={() => void download(i)}>Download</button>
                        <button type="button" className="btn sm ghost" onClick={() => void setRetention(f.file_id, 3600)}>1h</button>
                        <button type="button" className="btn sm ghost" onClick={() => void setRetention(f.file_id, null)}>Keep</button>
                        <button type="button" className="btn sm ghost" disabled={busy} onClick={() => void remove(f.file_id)}>Delete</button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table></div>
          )}
        </>
      )}
    </Card>
  );
}
