import { useCallback, useEffect, useRef, useState } from "react";
import { trainingDataChanged } from "../data/changed";
import { api, setKnownModelRevision, workspaceFetch } from "../api";
import { useLab } from "../store";
import { Card, ErrorBox, Field, Loading } from "../components/ui";

type AnyRec = Record<string, any>;

function bytesText(v: any): string {
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  if (Math.abs(n) >= 1024 * 1024 * 1024) return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  if (Math.abs(n) >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(2)} MB`;
  if (Math.abs(n) >= 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${Math.round(n)} B`;
}

function numText(v: any, digits = 4): string {
  if (v === null || v === undefined) return "—";
  const n = Number(v);
  if (!Number.isFinite(n)) return String(v);
  if (n === 0) return "0";
  const a = Math.abs(n);
  if (a >= 1e6 || a < 1e-4) return n.toExponential(Math.max(2, digits - 3));
  return Number(n.toPrecision(digits)).toString();
}

function errText(e: any): string {
  const err = e?.data?.error || e?.error;
  const reason = err?.details?.reason ? ` (${err.details.reason})` : "";
  return `${err?.code || "error"}${reason}: ${err?.message || e?.data?.detail || e?.message || e || "request failed"}`;
}

async function readJsonOrThrow(r: Response): Promise<AnyRec> {
  let data: any = null;
  try { data = await r.json(); } catch {}
  if (!r.ok) {
    const err: any = new Error(data?.error?.message || data?.detail || `${r.status} ${r.statusText}`);
    err.data = data;
    throw err;
  }
  return data || {};
}

async function refreshInfoIntoStore() {
  try {
    const info = await api.get<AnyRec>("/info");
    useLab.getState().set({ info: info as any });
  } catch {}
}

export function CheckpointWorkbench({
  mode = "training",
  job = null,
  onJobRestored,
  onModelChanged,
}: {
  mode?: "training" | "debug";
  job?: AnyRec | null;
  onJobRestored?: (res: AnyRec) => void;
  onModelChanged?: () => void;
}) {
  const [state, setState] = useState<AnyRec | null>(null);
  const [name, setName] = useState("");
  const [retentionInput, setRetentionInput] = useState("8");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);

  const refresh = useCallback(async () => {
    try {
      const s = await api.get<AnyRec>("/checkpoints/state");
      setState(s);
      if (s?.retention?.max_snapshots) setRetentionInput(String(s.retention.max_snapshots));
      return s;
    } catch (e: any) {
      setError(errText(e));
      return null;
    }
  }, []);

  useEffect(() => { void refresh(); }, [refresh]);

  const run = useCallback(async (label: string, fn: () => Promise<AnyRec | void>, noticeFn?: (r: AnyRec) => string) => {
    if (busy) return;
    setBusy(label);
    setError(null);
    setNotice(null);
    try {
      const r: any = await fn();
      if (noticeFn) setNotice(noticeFn(r || {}));
      await refresh();
      trainingDataChanged();
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  }, [busy, refresh]);

  const snapshots: AnyRec[] = state?.checkpoints || [];
  const validSnapshots = snapshots.filter((c) => c.valid);
  const latestId = state?.latest_checkpoint_id || "";
  const bestId = state?.best_checkpoint_id || "";
  const disk = state?.disk_preview || {};
  const canSave = !!job && (job.status === "paused" || job.status === "completed") && !busy;
  const training = mode === "training";

  const doSave = () => run("save", async () => {
    if (!job?.job_id) throw new Error("start or restore a training job first");
    return api.post<AnyRec>("/checkpoints/save", { job_id: job.job_id, name: name.trim() || undefined });
  }, (r) => {
    setName("");
    const pruned = (r.pruned || []).length ? `; retention removed ${r.pruned.join(", ")}` : "";
    return `Saved ${r.checkpoint_id} (${bytesText(r.checkpoint?.size_bytes)}; ${r.source?.save_boundary})${pruned}.`;
  });

  const restore = (whichMode: "resume" | "fork", body: AnyRec) => run(whichMode, async () => {
    const r = await api.post<AnyRec>(`/checkpoints/${whichMode}`, body);
    if (r.state && onJobRestored) onJobRestored(r);
    await refreshInfoIntoStore();
    onModelChanged?.();
    return r;
  }, (r) => {
    const rest = r.restored || {};
    return `${r.action === "fork" ? "Forked" : "Resumed"} ${r.checkpoint_id} into job ${r.job_id} at step ${rest.step} (optimizer step ${rest.optimizer_step}); next batch #${rest.next_batch_seq}; ${rest.partial_accumulation ? `partial accumulation ${rest.accumulated_microbatches}/${rest.accumulation_steps} preserved` : "clean update boundary"}. Model revision is now ${rest.model_revision}.`;
  });

  const reopen = (cid: string) => run("reopen-" + cid, async () => {
    const r = await api.post<AnyRec>(`/checkpoints/${encodeURIComponent(cid)}/reopen`, {});
    await refreshInfoIntoStore();
    onModelChanged?.();
    return r;
  }, (r) => `Validated checkpoint ${r.checkpoint_id} weights loaded into the active model at revision ${r.model_revision}; open Debug to inspect them. Training resume/fork keeps full optimizer state.`);

  const del = (cid: string) => run("delete-" + cid, async () => {
    return api.post<AnyRec>(`/checkpoints/${encodeURIComponent(cid)}/delete`, {});
  }, (r) => `Deleted snapshot ${r.checkpoint_id}; other snapshots and the active model/job are untouched.`);

  const doExport = async (cid: string) => {
    if (busy) return;
    setBusy("export-" + cid);
    setError(null);
    setNotice(null);
    try {
      const r = await workspaceFetch(`/api/checkpoints/${encodeURIComponent(cid)}/export`);
      if (!r.ok) {
        let data: any = null;
        try { data = await r.json(); } catch {}
        const err: any = new Error(data?.error?.message || `${r.status} ${r.statusText}`);
        err.data = data;
        throw err;
      }
      const blob = await r.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${cid}-weights.zip`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      setNotice(`Exported weights-only zip for ${cid} (${bytesText(blob.size)}): config, tokenizer, model.safetensors and checksum provenance; optimizer/job state and prompts/samples/rows are excluded.`);
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  };

  const doRetention = () => run("retention", async () => {
    const n = Number(retentionInput);
    if (!Number.isInteger(n) || n < 1) throw new Error("retention must be an integer >= 1");
    return api.post<AnyRec>("/checkpoints/retention", { max_snapshots: n });
  }, (r) => {
    const removed = (r.removed || []).length ? `; removed ${r.removed.join(", ")}` : "";
    return `Retention set to keep ${r.max_snapshots} newest snapshot(s), preferring the best validation snapshot${removed}.`;
  });

  const doImport = () => run("import", async () => {
    const file = fileRef.current?.files?.[0];
    if (!file) throw new Error("choose a portable weights .zip first");
    const r = await workspaceFetch(`/api/checkpoints/import-weights?name=${encodeURIComponent(file.name)}`, {
      method: "POST",
      headers: { "Content-Type": "application/zip" },
      body: file,
    });
    const data = await readJsonOrThrow(r);
    if (data?.model_revision !== undefined) setKnownModelRevision(data.model_revision);
    if (fileRef.current) fileRef.current.value = "";
    await refreshInfoIntoStore();
    onModelChanged?.();
    return data;
  }, (r) => `Portable weights validated and loaded into the active model at revision ${r.model_revision}; no private text, optimizer state or scheduler/cursor was included.`);

  return (
    <Card
      title={training ? "Saved checkpoints · snapshots, resume/fork, portable weights" : "Checkpoint weights · reopen trained snapshot or load portable weights in Debug"}
      info="loss"
      hint="owner-private · versioned atomic snapshots · checksum-validated before replacing anything"
    >
      <div data-testid={training ? "checkpoint-panel" : "debug-checkpoint-panel"}>
        <p className="small" style={{ marginTop: 0 }}>
          Snapshots save the active paused/completed job at a clean boundary: weights, aliases, optimizer groups/moments, partial accumulated gradients, scheduler, plan cursor, sampler/generator state, CPU RNG, dropout seed state, tokenizer/config and corpus split fingerprints.
          Latest/best markers and disk figures are derived from stored manifests/metrics. Portable exports keep only weights/config/tokenizer + checksum provenance (no prompts, samples, rows, optimizer or job state).
        </p>

        <div className="row" style={{ flexWrap: "wrap", gap: 8 }} data-testid="checkpoint-disk-preview">
          <span className="pill">snapshots {disk.count ?? validSnapshots.length} · {bytesText(disk.total_snapshot_bytes)}</span>
          <span className="pill">retention keeps {state?.retention?.max_snapshots ?? "—"}</span>
          {disk.disk && <span className="pill">disk free {bytesText(disk.disk.free_bytes)} / {bytesText(disk.disk.total_bytes)}</span>}
          {latestId && <span className="pill accent">latest {latestId}</span>}
          {bestId && <span className="pill ok">best {bestId}</span>}
          {disk.estimated_next_snapshot_bytes && <span className="pill">next ≈ {bytesText(disk.estimated_next_snapshot_bytes)}</span>}
          <Field label="retention max snapshots">
            <input className="input num" style={{ width: 60 }} data-testid="checkpoint-retention-input" value={retentionInput} onChange={(e) => setRetentionInput(e.target.value)} />
          </Field>
          <button type="button" className="btn" data-testid="checkpoint-retention-button" disabled={!!busy} onClick={() => void doRetention()}>Apply retention</button>
          <button type="button" className="btn ghost" data-testid="checkpoint-refresh-button" disabled={!!busy} onClick={() => void refresh()}>Refresh checkpoints</button>
        </div>

        {training && (
          <div className="row" style={{ flexWrap: "wrap", gap: 6, marginTop: 8 }}>
            <Field label="snapshot name">
              <input className="input" style={{ width: 200 }} data-testid="checkpoint-name-input" value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. before-lr-change" />
            </Field>
            <button type="button" className="btn primary" data-testid="checkpoint-save-button" disabled={!!busy || !canSave} onClick={() => void doSave()}>Save named snapshot</button>
            <button type="button" className="btn" data-testid="checkpoint-resume-latest" disabled={!!busy || !latestId} onClick={() => void restore("resume", { which: "latest" })}>Resume latest</button>
            <button type="button" className="btn" data-testid="checkpoint-fork-best" disabled={!!busy || !bestId} onClick={() => void restore("fork", { which: "best" })}>Fork best</button>
            {!job && <span className="small faint">No live job after restart — Resume latest/best reopens it from the same next batch.</span>}
          </div>
        )}

        <div className="row" style={{ flexWrap: "wrap", gap: 6, marginTop: 8 }}>
          <Field label={training ? "Also load a portable weights .zip into the active model" : "Load portable weights-only .zip into the active model"}>
            <input ref={fileRef} type="file" accept=".zip,application/zip" data-testid="checkpoint-import-input" style={{ maxWidth: 240 }} />
          </Field>
          <button type="button" className="btn" data-testid="checkpoint-import-button" disabled={!!busy} onClick={() => void doImport()}>Validate &amp; load weights</button>
          <Loading on={!!busy} label={busy || "working…"} />
        </div>

        <ErrorBox error={error} />
        {notice && <div className="pill ok" role="status" data-testid="checkpoint-notice" style={{ display: "block", whiteSpace: "normal", marginTop: 6 }}>{notice}</div>}

        <div style={{ marginTop: 8 }} data-testid="checkpoint-list">
          {snapshots.length === 0 ? <p className="faint small">No checkpoints saved yet. Pause a training job and save a named snapshot; snapshots survive process restart in this owner-private workspace.</p> : (
            <div className="scroll-x"><table className="small" style={{ width: "100%", borderCollapse: "collapse" }}>
              <thead>
                <tr>
                  <th align="left">snapshot</th><th align="left">step</th><th align="right">selection loss</th><th align="right">size</th><th align="left">boundary</th><th align="left">status</th><th align="left">actions</th>
                </tr>
              </thead>
              <tbody>
                {snapshots.map((c) => c.valid ? (
                  <tr key={c.checkpoint_id} data-testid={`checkpoint-row-${c.checkpoint_id}`}>
                    <td>
                      <b>{c.name}</b>{" "}
                      {c.is_latest && <span className="pill accent">latest</span>}{" "}
                      {c.is_best && <span className="pill ok">best</span>}
                      <div className="mono faint" style={{ fontSize: 11 }}>{c.checkpoint_id}</div>
                      <div className="faint" style={{ fontSize: 11 }}>dataset {c.corpus?.dataset_id} rev {c.corpus?.dataset_revision} · split {c.corpus?.split_ready ? "ready" : "unknown"}{c.corpus?.split_stale ? " (stale)" : ""} · transforming/filtering {Number(c.corpus?.transforms_count ?? 0)}/{Number(c.corpus?.filters_count ?? 0)} · fp {String(c.corpus?.dataset_fingerprint || "").slice(0, 18)}… · alias groups {(c.aliases?.storage_alias_groups || []).length}</div>
                    </td>
                    <td className="mono">{c.step ?? "—"} / opt {c.optimizer_step ?? "—"}</td>
                    <td align="right" className="mono">{numText(c.selection_loss)}{c.selection_metric ? ` (${c.selection_metric})` : ""}</td>
                    <td align="right" className="mono">{bytesText(c.size_bytes)}</td>
                    <td className="mono" style={{ fontSize: 11 }}>{c.boundary}{c.partial_accumulation ? ` · partial ${c.accumulated_microbatches}/${c.accumulation_steps}` : ""}</td>
                    <td>{c.is_latest && c.is_best ? "latest + best" : c.is_latest ? "latest" : c.is_best ? "best" : "saved"}</td>
                    <td>
                      <div className="row" style={{ flexWrap: "wrap", gap: 4 }}>
                        {training && <>
                          <button type="button" className="btn sm primary" data-testid={`checkpoint-resume-${c.checkpoint_id}`} disabled={!!busy} onClick={() => void restore("resume", { checkpoint_id: c.checkpoint_id })}>Resume</button>
                          <button type="button" className="btn sm" data-testid={`checkpoint-fork-${c.checkpoint_id}`} disabled={!!busy} onClick={() => void restore("fork", { checkpoint_id: c.checkpoint_id })}>Fork</button>
                        </>}
                        <button type="button" className="btn sm" data-testid={`checkpoint-reopen-${c.checkpoint_id}`} disabled={!!busy} onClick={() => void reopen(c.checkpoint_id)}>Reopen in Debug</button>
                        <button type="button" className="btn sm" data-testid={`checkpoint-export-${c.checkpoint_id}`} disabled={!!busy} onClick={() => void doExport(c.checkpoint_id)}>Export weights</button>
                        <button type="button" className="btn sm danger" data-testid={`checkpoint-delete-${c.checkpoint_id}`} disabled={!!busy} onClick={() => void del(c.checkpoint_id)}>Delete</button>
                      </div>
                    </td>
                  </tr>
                ) : (
                  <tr key={c.checkpoint_id} data-testid={`checkpoint-row-${c.checkpoint_id}`}>
                    <td><b>{c.name || c.checkpoint_id}</b><div className="mono faint" style={{ fontSize: 11 }}>{c.checkpoint_id}</div></td>
                    <td colSpan={5}><span className="pill warn">corrupt / unreadable</span> <span className="small">{c.error?.reason || c.error?.code}: {c.error?.message}</span></td>
                    <td><button type="button" className="btn sm danger" disabled={!!busy} onClick={() => void del(c.checkpoint_id)}>Delete</button></td>
                  </tr>
                ))}
              </tbody>
            </table></div>
          )}
        </div>

        <details className="explain" style={{ marginTop: 8 }}>
          <summary>Save boundaries, validation &amp; reproducibility limits</summary>
          <div className="small">
            <p><b>Validation before replacement:</b> manifest version/schema, file sizes, sha256 checksums, registry config/tokenizer/shape/tie validation, tensor shapes/finiteness, alias layout, active model/tokenizer compatibility and corpus split fingerprints all pass before a snapshot restores model weights, plan cursor, optimizer or job state. Corrupt/truncated files, missing shards, bad shapes, stale datasets or incompatible versions reject with the active model/job/plan untouched.</p>
            <p><b>Partial accumulation:</b> saving while paused between accumulated microbatches preserves the exact numerator gradient sums, denominator, microbatch records and training-loss accumulators; no half-applied update is ever serialized.</p>
            <p><b>Reproducibility limits:</b> resume matches uninterrupted deterministic CPU training for the same torch build/thread count/device; other hardware, thread counts or library versions can differ by floating-point rounding. Resume needs the matching active model architecture/tokenizer and local corpus/split; absent rows/shards are refused rather than guessed. Portable weights exclude optimizer/scheduler/cursor/job state and private prompt/sample/row text, so they load weights only for Debug inspection.</p>
          </div>
        </details>
      </div>
    </Card>
  );
}
