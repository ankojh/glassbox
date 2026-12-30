import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { trainingDataChanged } from "./changed";
import { api } from "../api";
import { Card, Check, ErrorBox, Field, Loading } from "../components/ui";
import { fmt } from "../lib/color";

type AnyRec = Record<string, any>;

function errText(e: any): string {
  const err = e?.data?.error;
  const reason = err?.details?.reason ? ` (${err.details.reason})` : "";
  return `${err?.code || "error"}${reason}: ${err?.message || e?.data?.detail || e?.message || e || "request failed"}`;
}

function bytesToB64(buf: ArrayBuffer): string {
  const bytes = new Uint8Array(buf);
  let bin = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}

function shortHash(v: any, n = 22): string {
  const s = String(v ?? "");
  return s.length > n ? `${s.slice(0, n)}…` : (s || "—");
}

function when(ts: any): string {
  const n = Number(ts);
  if (!Number.isFinite(n) || n <= 0) return "—";
  try { return new Date(n * 1000).toLocaleString(); } catch { return String(n); }
}

function intf(v: any): string {
  const n = Number(v ?? 0);
  return Number.isFinite(n) ? Math.round(n).toLocaleString() : "—";
}

function numf(v: any, d = 3): string {
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  return fmt(n, d);
}

/** Visible whitespace rendering for raw/transformed previews. */
function vis(s: any): string {
  return String(s ?? "")
    .replace(/\r/g, "␍")
    .replace(/\t/g, "⇥")
    .replace(/\n/g, "↵\n");
}

function fieldsText(kind: string, fields: any): string {
  if (!fields) return "";
  if (kind === "document") return String(fields.text ?? "");
  return JSON.stringify(fields, null, 2);
}

function Pill({ tone, children, title, testId }: { tone?: string; children: React.ReactNode; title?: string; testId?: string }) {
  return <span className={`pill${tone ? ` ${tone}` : ""}`} title={title} data-testid={testId}>{children}</span>;
}

function sourceMappingText(src: any): string {
  const m = src?.field_mapping || {};
  const parts = Object.entries(m).map(([k, v]) => `${k} ← ${v}`);
  return parts.length ? parts.join(", ") : "—";
}

export function CorpusWorkbench() {
  const [st, setSt] = useState<AnyRec | null>(null);
  const [datasetId, setDatasetId] = useState<string>("");
  const [detail, setDetail] = useState<AnyRec | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  // preview pagination / filters
  const [offset, setOffset] = useState(0);
  const [limit, setLimit] = useState(10);
  const [includeExcluded, setIncludeExcluded] = useState(true);
  const [splitFilter, setSplitFilter] = useState("");
  const [sourceFilter, setSourceFilter] = useState("");

  // dataset creation
  const [newName, setNewName] = useState("Local corpus");
  const [pendingDatasetDelete, setPendingDatasetDelete] = useState(false);
  const [pendingSourceDelete, setPendingSourceDelete] = useState<{ sourceId: string; removeRows: boolean } | null>(null);

  // import form
  const [format, setFormat] = useState("bundled");
  const [bundledId, setBundledId] = useState("tiny-docs");
  const [pasteText, setPasteText] = useState("First local example about rivers and maps.\n\nSecond local example: café ☕ 日本語.");
  const [boundary, setBoundary] = useState("blank_line");
  const [delimiter, setDelimiter] = useState("\n---\n");
  const [fileName, setFileName] = useState("");
  const [fileB64, setFileB64] = useState("");
  const [fileSize, setFileSize] = useState(0);
  const [permissionNote, setPermissionNote] = useState("Synthetic or owned local example data; private workspace only.");
  const [mapText, setMapText] = useState("text");
  const [mapMessages, setMapMessages] = useState("messages");
  const [mapRole, setMapRole] = useState("role");
  const [mapContent, setMapContent] = useState("content");
  const [mapPrompt, setMapPrompt] = useState("prompt");
  const [mapChosen, setMapChosen] = useState("chosen");
  const [mapRejected, setMapRejected] = useState("rejected");
  const fileRef = useRef<HTMLInputElement>(null);

  // transforms / filters
  const [newTransformOp, setNewTransformOp] = useState("unicode_nfkc");
  const [newFilterType, setNewFilterType] = useState("exclude_empty");
  const [newFilterValue, setNewFilterValue] = useState("16");

  // weights drafts
  const [weightMode, setWeightMode] = useState("uniform");
  const [normalizeWeights, setNormalizeWeights] = useState(false);
  const [sourceWeightsDraft, setSourceWeightsDraft] = useState<Record<string, string>>({});
  const [rowWeightsDraft, setRowWeightsDraft] = useState<Record<string, string>>({});
  const [nearThreshold, setNearThreshold] = useState("0.8");

  // split drafts
  const [splitSeed, setSplitSeed] = useState("42");
  const [trainRatio, setTrainRatio] = useState("0.8");
  const [valRatio, setValRatio] = useState("0.1");
  const [testRatio, setTestRatio] = useState("0.1");
  const [grouping, setGrouping] = useState("exact");

  // explicit train rows handoff
  const [trainRows, setTrainRows] = useState<AnyRec | null>(null);

  const datasets: AnyRec[] = Array.isArray(st?.datasets) ? st.datasets : [];
  const bundles: AnyRec[] = Array.isArray(st?.bundled_corpora) ? st.bundled_corpora : [];
  const bundle = bundles.find((b) => b.id === bundledId) || bundles[0] || null;
  const isStructured = format === "jsonl" || format === "conversation" || format === "preference";
  const isTextImport = format === "paste" || format === "text";

  const applyDetail = useCallback((d: AnyRec) => {
    if (!d || !d.dataset_id) return;
    setDetail(d);
    setDatasetId(d.dataset_id);
    setTrainRows(null);
    if (d.rows && typeof d.rows.offset === "number") setOffset(d.rows.offset);
    if (d.rows && typeof d.rows.limit === "number" && d.rows.limit >= 1) setLimit(Math.min(50, d.rows.limit));
  }, []);

  const refreshState = useCallback(async (preferId?: string) => {
    try {
      const r = await api.get<AnyRec>("/corpus/state");
      setSt(r);
      const ids = (r.datasets || []).map((d: any) => String(d.id));
      setDatasetId((cur) => {
        if (preferId && ids.includes(preferId)) return preferId;
        if (cur && ids.includes(cur)) return cur;
        return ids[0] || "";
      });
      return r;
    } catch (e: any) {
      setError(errText(e));
      return null;
    }
  }, []);

  useEffect(() => {
    void refreshState();
  }, [refreshState]);

  useEffect(() => {
    if (!datasetId) {
      setDetail(null);
      return;
    }
    let alive = true;
    setDetailLoading(true);
    const params: AnyRec = { offset, limit, include_excluded: includeExcluded };
    if (splitFilter) params.split = splitFilter;
    if (sourceFilter) params.source_id = sourceFilter;
    api.get<AnyRec>(`/corpus/datasets/${datasetId}`, params)
      .then((d) => {
        if (!alive) return;
        setDetail(d);
      })
      .catch((e: any) => { if (alive) setError(errText(e)); })
      .finally(() => { if (alive) setDetailLoading(false); });
    return () => { alive = false; };
  }, [datasetId, offset, limit, includeExcluded, splitFilter, sourceFilter]);

  // Sync weight drafts from persisted config whenever dataset/revision changes.
  useEffect(() => {
    if (!detail) return;
    const cfg = detail.weights?.config || {};
    setWeightMode(String(cfg.mode || "uniform"));
    setNormalizeWeights(Boolean(cfg.normalize));
    const sw: Record<string, string> = {};
    for (const [k, v] of Object.entries(cfg.source_weights || {})) sw[k] = String(v);
    setSourceWeightsDraft(sw);
    const rw: Record<string, string> = {};
    for (const [k, v] of Object.entries(cfg.row_weights || {})) rw[k] = String(v);
    setRowWeightsDraft(rw);
  }, [detail?.dataset_id, detail?.dataset_revision]);

  // Sync split drafts when dataset changes or a new split is created.
  useEffect(() => {
    if (!detail) return;
    const cfg = detail.split?.config;
    if (cfg) {
      setSplitSeed(String(cfg.seed ?? 42));
      setTrainRatio(String(cfg.ratios?.train ?? 0.8));
      setValRatio(String(cfg.ratios?.validation ?? 0.1));
      setTestRatio(String(cfg.ratios?.test ?? 0.1));
      setGrouping(String(cfg.grouping || "exact"));
      setNearThreshold(String(cfg.near_threshold ?? 0.8));
    } else {
      setSplitSeed("42");
      setTrainRatio("0.8");
      setValRatio("0.1");
      setTestRatio("0.1");
      setGrouping("exact");
      setNearThreshold("0.8");
    }
  }, [detail?.dataset_id, detail?.split?.created_at]);

  const run = useCallback(async (label: string, fn: () => Promise<AnyRec | void>, noticeFor?: (r: AnyRec) => string) => {
    if (busy) return;
    setBusy(label);
    setError(null);
    setNotice(null);
    try {
      const r: any = await fn();
      if (r && r.dataset_id && r.rows && r.summary) {
        applyDetail(r);
        await refreshState(r.dataset_id);
        if (noticeFor) setNotice(noticeFor(r));
      } else if (r) {
        await refreshState();
        if (noticeFor) setNotice(noticeFor(r));
      }
      if (r) trainingDataChanged();
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  }, [busy, applyDetail, refreshState]);

  const createDataset = () => run("create", async () => {
    const r = await api.post<AnyRec>("/corpus/datasets", { name: newName });
    return r;
  }, (r) => `Created corpus ${r.dataset_id} at revision ${r.dataset_revision}.`);

  const deleteDataset = () => run("delete-dataset", async () => {
    const r = await api.post<AnyRec>(`/corpus/datasets/${datasetId}/delete`, {});
    setPendingDatasetDelete(false);
    setDetail(null);
    setTrainRows(null);
    setDatasetId("");
    return r;
  }, (r) => `Deleted dataset ${r.dataset_id}: workspace copy removed (${r.files_removed} files, ${r.bytes_removed} bytes).`);

  const handleFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    try {
      const buf = await f.arrayBuffer();
      setFileName(f.name);
      setFileSize(buf.byteLength);
      setFileB64(bytesToB64(buf));
    } catch (err: any) {
      setError(`could not read file: ${err?.message || err}`);
    }
  };

  const doImport = () => {
    if (!detail) return;
    const body: AnyRec = { expected_revision: detail.dataset_revision };
    if (format === "bundled") {
      body.format = "bundled";
      body.bundled_id = bundledId;
    } else if (format === "paste") {
      body.format = "paste";
      body.filename = "pasted.txt";
      body.content = pasteText;
      body.boundary = boundary;
      if (boundary === "custom") body.delimiter = delimiter;
      body.permission_note = permissionNote;
    } else {
      if (!fileB64) {
        setError("choose a local UTF-8 / JSONL file first");
        return;
      }
      body.format = format;
      body.filename = fileName || { text: "upload.txt", jsonl: "upload.jsonl", conversation: "conversation.jsonl", preference: "preference.jsonl" }[format];
      body.content_b64 = fileB64;
      body.permission_note = permissionNote;
      if (format === "text") {
        body.boundary = boundary;
        if (boundary === "custom") body.delimiter = delimiter;
      } else if (format === "jsonl") {
        body.field_mapping = { text: mapText };
      } else if (format === "conversation") {
        body.field_mapping = { messages: mapMessages, role: mapRole, content: mapContent };
      } else if (format === "preference") {
        body.field_mapping = { prompt: mapPrompt, chosen: mapChosen, rejected: mapRejected };
      }
    }
    void run("import", async () => api.post<AnyRec>(`/corpus/datasets/${datasetId}/import`, body),
      (r) => `Imported ${r.result?.source?.filename || "source"}: ${r.result?.accepted_rows ?? 0} accepted, ${r.result?.rejected_rows ?? 0} rejected; dataset rev ${r.dataset_revision}.`);
  };

  const addTransform = () => {
    if (!detail) return;
    void run("transform", async () => api.post<AnyRec>(`/corpus/datasets/${datasetId}/transforms`, {
      action: "add", transform: { op: newTransformOp }, expected_revision: detail.dataset_revision,
    }), (r) => `Added reversible transform ${newTransformOp}; dataset rev ${r.dataset_revision}.`);
  };

  const removeTransform = (id: string) => {
    if (!detail) return;
    void run("transform", async () => api.post<AnyRec>(`/corpus/datasets/${datasetId}/transforms`, {
      action: "remove", transform_id: id, expected_revision: detail.dataset_revision,
    }), (r) => `Removed transform; raw text retained, rows re-derived at rev ${r.dataset_revision}.`);
  };

  const addFilter = () => {
    if (!detail) return;
    const needsValue = newFilterType !== "exclude_empty" && newFilterType !== "exclude_very_short";
    const flt: AnyRec = { type: newFilterType };
    if (needsValue) {
      const v = Number(newFilterValue);
      if (!Number.isFinite(v) || v < 0) { setError("filter value must be a non-negative number"); return; }
      flt.value = Math.round(v);
    }
    void run("filter", async () => api.post<AnyRec>(`/corpus/datasets/${datasetId}/filters`, {
      action: "add", filter: flt, expected_revision: detail.dataset_revision,
    }), (r) => `Added reversible filter ${newFilterType}; ${r.summary?.excluded_rows ?? 0} row(s) excluded (kept).`);
  };

  const removeFilter = (id: string) => {
    if (!detail) return;
    void run("filter", async () => api.post<AnyRec>(`/corpus/datasets/${datasetId}/filters`, {
      action: "remove", filter_id: id, expected_revision: detail.dataset_revision,
    }), (r) => `Removed filter; matching rows restored (excluded now ${r.summary?.excluded_rows ?? 0}).`);
  };

  const toggleRowExclusion = (rowId: string, excluded: boolean) => {
    if (!detail) return;
    void run("row-exclusion", async () => api.post<AnyRec>(`/corpus/datasets/${datasetId}/row_exclusions`, {
      row_id: rowId, excluded, expected_revision: detail.dataset_revision,
    }), (r) => `${excluded ? "Excluded" : "Included"} row ${rowId} (reversible); excluded total ${r.summary?.excluded_rows ?? 0}.`);
  };

  const analyzeNear = () => {
    if (!detail) return;
    const th = Number(nearThreshold);
    if (!Number.isFinite(th)) { setError("near threshold must be a number"); return; }
    void run("near", async () => api.post<AnyRec>(`/corpus/datasets/${datasetId}/duplicates`, {
      near_enabled: true, threshold: th, expected_revision: detail.dataset_revision,
    }), (r) => `Near-duplicate grouping computed (threshold ${th}); ${r.duplicates?.near?.duplicate_group_count ?? 0} duplicate group(s).`);
  };

  const applyWeights = () => {
    if (!detail) return;
    const sw: Record<string, number> = {};
    const rw: Record<string, number> = {};
    for (const [k, raw] of Object.entries(sourceWeightsDraft)) {
      if (String(raw).trim() === "") continue;
      const v = Number(raw);
      if (!Number.isFinite(v) || v < 0) { setError(`source weight for ${k} must be a finite non-negative number`); return; }
      sw[k] = v;
    }
    for (const [k, raw] of Object.entries(rowWeightsDraft)) {
      if (String(raw).trim() === "") continue;
      const v = Number(raw);
      if (!Number.isFinite(v) || v < 0) { setError(`row weight for ${k} must be a finite non-negative number`); return; }
      rw[k] = v;
    }
    void run("weights", async () => api.post<AnyRec>(`/corpus/datasets/${datasetId}/weights`, {
      mode: weightMode, source_weights: sw, row_weights: rw, normalize: normalizeWeights,
      expected_revision: detail.dataset_revision,
    }), (r) => `Sampling weights updated (mode ${r.weights?.derived?.mode}, normalized ${String(r.weights?.derived?.normalized)}); rev ${r.dataset_revision}.`);
  };

  const generateSplit = () => {
    if (!detail) return;
    const seed = Number(splitSeed);
    if (!Number.isInteger(seed) || seed < 0) { setError("split seed must be a non-negative integer"); return; }
    const tr = Number(trainRatio), va = Number(valRatio), te = Number(testRatio);
    if (![tr, va, te].every((x) => Number.isFinite(x) && x >= 0) || tr + va + te <= 0) {
      setError("split ratios must be finite non-negative numbers with a positive total");
      return;
    }
    const nt = Number(nearThreshold);
    if (grouping === "near" && (!Number.isFinite(nt) || nt < 0.05 || nt > 1)) {
      setError("near threshold must be between 0.05 and 1.0");
      return;
    }
    void run("split", async () => api.post<AnyRec>(`/corpus/datasets/${datasetId}/split`, {
      seed, ratios: { train: tr, validation: va, test: te }, grouping,
      near_threshold: Number.isFinite(nt) ? nt : 0.8, expected_revision: detail.dataset_revision,
    }), (r) => {
      const c = r.split?.summary?.row_counts || {};
      return `Split generated (seed ${seed}, ${r.split?.config?.grouping} grouping): train ${c.train ?? 0}, validation ${c.validation ?? 0}, test ${c.test ?? 0}; leakage-safe ${String(r.split?.leakage?.safe)}; rev ${r.dataset_revision}.${r.split?.ready_for_training === false ? " It is not ready for training yet: the leakage checks below say why. Often “exact + near-duplicates” as the grouping fixes it." : ""}`;
    });
  };

  const undoLast = () => {
    if (!detail) return;
    void run("undo", async () => api.post<AnyRec>(`/corpus/datasets/${datasetId}/undo`, {
      expected_revision: detail.dataset_revision,
    }), (r) => `Undid ${r.result?.undone_edit?.op || "edit"}: ${r.result?.undone_edit?.summary || ""}; rev ${r.dataset_revision}.`);
  };

  const loadTrainRows = () => {
    if (!detail) return;
    setBusy("train-rows");
    setError(null);
    api.post<AnyRec>(`/corpus/datasets/${datasetId}/train_rows`, { expected_revision: detail.dataset_revision })
      .then((r) => {
        setTrainRows(r);
        setNotice(`Explicit train rows loaded: ${r.count} rows, fingerprint ${shortHash(r.train_rows_fingerprint)} at dataset rev ${r.dataset_revision}.`);
      })
      .catch((e: any) => setError(errText(e)))
      .finally(() => setBusy(null));
  };

  const confirmDeleteSource = () => {
    if (!detail || !pendingSourceDelete) return;
    const { sourceId, removeRows } = pendingSourceDelete;
    void run("delete-source", async () => {
      const r = await api.post<AnyRec>(`/corpus/datasets/${datasetId}/sources/delete`, {
        source_id: sourceId, remove_rows: removeRows, expected_revision: detail.dataset_revision,
      });
      setPendingSourceDelete(null);
      return r;
    }, (r) => `Source ${r.result?.source_id || sourceId} workspace copy deleted (${r.result?.workspace_copy_deleted}); rows removed ${r.result?.rows_removed ?? 0}.`);
  };

  const sourceLabel = (sid: string) => {
    const src = (detail?.sources || []).find((s: any) => s.id === sid);
    return src ? `${src.filename} (${src.kind}, ${sid})` : sid;
  };
  const filterLabel = (fid: string) => {
    if (fid === "manual") return "manual row exclusion";
    const f = (detail?.filters || []).find((x: any) => x.id === fid);
    return f ? `${f.type}${f.value != null ? ` ${f.value}` : ""}` : fid;
  };

  const rowsPage = detail?.rows?.rows || [];
  const rowsTotal = detail?.rows?.total ?? 0;
  const rowsOffset = detail?.rows?.offset ?? offset;
  const rowsLimit = detail?.rows?.limit ?? limit;
  const pageEnd = Math.min(rowsTotal, rowsOffset + rowsCount(rowsPage));
  const summary = detail?.summary;
  const split = detail?.split;
  const canUndo = Array.isArray(detail?.history) && detail.history.some((h: any) => h.reversible && !h.undone);
  const reversedHistory = useMemo(() => [...(detail?.history || [])].reverse(), [detail?.history]);

  return (
    <Card
      title="Training corpus"
      hint="curate local data before fitting: explicit imports, reversible transforms, duplicate-safe grouped split"
      actions={
        <div className="row">
          <button type="button" className="btn sm" disabled={!!busy || detailLoading} onClick={() => void refreshState(datasetId).then(() => { if (datasetId) { setOffset(0); setSourceFilter(""); setSplitFilter(""); } })}>Refresh</button>
        </div>
      }
      style={{ marginBottom: 16 }}
    >
      <div data-testid="corpus-workbench">
        {error && <ErrorBox error={error} />}
        {notice && <p className="small" data-testid="corpus-notice"><Pill tone="ok">ok</Pill> {notice}</p>}
        {busy && <p className="small faint"><Loading on={true} label={busy} /></p>}

        <div className="grid2" style={{ marginBottom: 12 }}>
          <div className="col">
            <div className="row" style={{ flexWrap: "wrap" }}>
              <span className="label-row"><label htmlFor="corpus-dataset-select">Corpus dataset</label></span>
              <select
                id="corpus-dataset-select"
                className="input"
                aria-label="Corpus dataset"
                style={{ minWidth: "min(220px, 100%)" }}
                value={datasetId}
                onChange={(e) => {
                  setDatasetId(e.target.value);
                  setOffset(0);
                  setSplitFilter("");
                  setSourceFilter("");
                  setTrainRows(null);
                  setPendingSourceDelete(null);
                  setPendingDatasetDelete(false);
                }}
              >
                {datasets.length === 0 && <option value="">— no saved corpora yet —</option>}
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} · rev {d.revision} · {d.row_count} rows{d.split_ready ? " · split ready" : ""}
                  </option>
                ))}
              </select>
              {datasetId && <Pill tone="ghost">rev {detail?.dataset_revision ?? "—"}</Pill>}
            </div>
            {st && (
              <p className="faint small" style={{ margin: 0 }}>
                Owner-private workspace store · {datasets.length} corpus/datasets · source limit {intf(st.limits?.max_source_bytes)} B · max {intf(st.limits?.max_rows)} rows · persisted across reloads/restarts for this owner only.
              </p>
            )}
          </div>
          <div className="col">
            <div className="row" style={{ flexWrap: "wrap" }}>
              <input className="input" style={{ maxWidth: 220 }} aria-label="New corpus name" value={newName} onChange={(e) => setNewName(e.target.value)} placeholder="New corpus name" />
              <button type="button" className="btn sm primary" data-testid="corpus-create" disabled={!!busy || !newName.trim()} onClick={createDataset}>Create corpus</button>
              {datasetId && <button type="button" className="btn sm danger" data-testid="corpus-delete" disabled={!!busy} onClick={() => setPendingDatasetDelete(true)}>Delete corpus</button>}
            </div>
            {pendingDatasetDelete && datasetId && (
              <div className="error row" style={{ flexWrap: "wrap" }}>
                <span className="small">Delete dataset <b>{detail?.name}</b> and its workspace directory copy (raw sources, rows, metadata)? This cannot be undone.</span>
                <button type="button" className="btn sm danger" data-testid="corpus-delete-confirm" disabled={!!busy} onClick={deleteDataset}>Confirm delete</button>
                <button type="button" className="btn sm ghost" onClick={() => setPendingDatasetDelete(false)}>Cancel</button>
              </div>
            )}
          </div>
        </div>

        {!datasetId && (
          <div className="empty" data-testid="corpus-empty">
            Create a local corpus to begin, or reopen a persisted one from the dataset menu above. Bundled original tiny corpora are available for a quick start; no private user data is included.
          </div>
        )}

        {datasetId && detail && (
          <>
            <div className="row" style={{ flexWrap: "wrap", marginBottom: 10 }}>
              <Pill tone="accent" testId="corpus-dataset-id">{detail.name}</Pill>
              <Pill testId="corpus-dataset-revision">dataset rev {detail.dataset_revision}</Pill>
              <Pill>model rev {detail.binding?.model_revision ?? detail.model_revision ?? "—"}</Pill>
              <span className="small faint">fingerprint <span className="mono" data-testid="corpus-fingerprint">{shortHash(detail.dataset_fingerprint, 28)}</span></span>
              <span className="small faint">updated {when(detail.updated_at)}</span>
            </div>

            {/* ------------------------------- import + summary */}
            <div className="grid2">
              <Card title="Import local data" hint="paste, bundled tiny corpus, UTF-8 text, JSONL document / conversation / preference">
                <Field label="Format">
                  <select className="input" aria-label="Import format" data-testid="corpus-format" value={format} onChange={(e) => setFormat(e.target.value)}>
                    <option value="bundled">Bundled original tiny corpus</option>
                    <option value="paste">Paste text</option>
                    <option value="text">UTF-8 text file</option>
                    <option value="jsonl">JSONL documents</option>
                    <option value="conversation">Conversation JSONL</option>
                    <option value="preference">Preference JSONL (chosen / rejected)</option>
                  </select>
                </Field>

                {format === "bundled" && (
                  <>
                    <Field label="Bundled corpus">
                      <select className="input" aria-label="Bundled corpus" value={bundledId} onChange={(e) => setBundledId(e.target.value)}>
                        {bundles.map((b) => <option key={b.id} value={b.id}>{b.name} · {b.format}</option>)}
                      </select>
                    </Field>
                    {bundle && (
                      <div className="small" style={{ marginBottom: 8 }}>
                        <p style={{ margin: "4px 0" }}>{bundle.description}</p>
                        <p className="faint" style={{ margin: "4px 0" }}>source note: {bundle.permission_note}</p>
                        <p className="faint" style={{ margin: "4px 0" }}>
                          format {bundle.format} · boundary {bundle.boundary || "JSONL row boundaries"} · mapping {sourceMappingText(bundle)} · {intf(bundle.size_bytes)} B
                        </p>
                      </div>
                    )}
                  </>
                )}

                {format === "paste" && (
                  <Field label="Paste text (UTF-8)">
                    <textarea className="input" rows={5} aria-label="Paste corpus text" data-testid="corpus-paste" value={pasteText} onChange={(e) => setPasteText(e.target.value)} />
                  </Field>
                )}

                {format !== "bundled" && format !== "paste" && (
                  <Field label="Local file (uploaded as bounded base64 bytes; invalid UTF-8/malformed rows are reported, never silent)">
                    <div className="row" style={{ flexWrap: "wrap" }}>
                      <input ref={fileRef} type="file" aria-label="Corpus file" data-testid="corpus-file" accept={format === "text" ? ".txt,text/plain" : ".jsonl,.json,application/x-ndjson"} onChange={(e) => void handleFile(e)} />
                      {fileName && <span className="small mono">{fileName} · {intf(fileSize)} B</span>}
                    </div>
                  </Field>
                )}

                {(isTextImport || (format === "bundled" && bundle?.format === "text")) && (
                  <div className="row" style={{ flexWrap: "wrap" }}>
                    <Field label="Document boundary">
                      <select className="input" aria-label="Document boundary" value={boundary} disabled={format === "bundled"} onChange={(e) => setBoundary(e.target.value)}>
                        <option value="blank_line">blank line separates documents</option>
                        <option value="newline">each newline is a document</option>
                        <option value="whole">whole text is one document</option>
                        <option value="custom">custom literal delimiter</option>
                      </select>
                    </Field>
                    {boundary === "custom" && format !== "bundled" && (
                      <Field label="Delimiter">
                        <input className="input mono" aria-label="Custom delimiter" value={delimiter} onChange={(e) => setDelimiter(e.target.value)} />
                      </Field>
                    )}
                  </div>
                )}

                {isStructured && (
                  <div className="grid3" style={{ marginBottom: 8 }}>
                    {format === "jsonl" && (
                      <Field label="text field">
                        <input className="input mono" aria-label="Text field mapping" value={mapText} onChange={(e) => setMapText(e.target.value)} />
                      </Field>
                    )}
                    {format === "conversation" && (
                      <>
                        <Field label="messages field"><input className="input mono" aria-label="Messages field mapping" value={mapMessages} onChange={(e) => setMapMessages(e.target.value)} /></Field>
                        <Field label="role field"><input className="input mono" aria-label="Role field mapping" value={mapRole} onChange={(e) => setMapRole(e.target.value)} /></Field>
                        <Field label="content field"><input className="input mono" aria-label="Content field mapping" value={mapContent} onChange={(e) => setMapContent(e.target.value)} /></Field>
                      </>
                    )}
                    {format === "preference" && (
                      <>
                        <Field label="prompt field"><input className="input mono" aria-label="Prompt field mapping" value={mapPrompt} onChange={(e) => setMapPrompt(e.target.value)} /></Field>
                        <Field label="chosen field"><input className="input mono" aria-label="Chosen field mapping" value={mapChosen} onChange={(e) => setMapChosen(e.target.value)} /></Field>
                        <Field label="rejected field"><input className="input mono" aria-label="Rejected field mapping" value={mapRejected} onChange={(e) => setMapRejected(e.target.value)} /></Field>
                      </>
                    )}
                  </div>
                )}

                {format !== "bundled" && (
                  <Field label="Source / permission note">
                    <input className="input" aria-label="Permission note" value={permissionNote} onChange={(e) => setPermissionNote(e.target.value)} />
                  </Field>
                )}

                <div className="row" style={{ flexWrap: "wrap" }}>
                  <button type="button" className="btn primary" data-testid="corpus-import-submit" disabled={!!busy || (format !== "bundled" && format !== "paste" && !fileB64)} onClick={doImport}>Import source</button>
                  <Loading on={busy === "import"} label="parsing source…" />
                  <span className="faint small">Parsing is bounded and streams lines; rejected rows and invalid UTF-8 are counted with line diagnostics.</span>
                </div>
              </Card>

              <Card title="Corpus diagnostics & length distribution" hint="derived summaries; private text stays in this workspace">
                <div data-testid="corpus-summary">
                  <div className="grid3">
                    <div><span className="faint small">accepted rows</span><div className="num" style={{ fontSize: 18, fontWeight: 600 }}>{intf(summary?.row_count)}</div><span className="faint small">included {intf(summary?.included_rows)} · excluded {intf(summary?.excluded_rows)}</span></div>
                    <div><span className="faint small">rejected rows (recorded)</span><div className="num" style={{ fontSize: 18, fontWeight: 600 }} data-testid="corpus-rejected-total">{intf(detail.diagnostics?.rejected_total)}</div><span className="faint small">{detail.diagnostics?.sources_with_rejections ?? 0} source(s) · never silent</span></div>
                    <div><span className="faint small">bytes raw → transformed</span><div className="num" style={{ fontSize: 15, fontWeight: 600 }}>{intf(summary?.raw_total_bytes)} → {intf(summary?.transformed_total_bytes)}</div><span className="faint small">included transformed {intf(summary?.included_transformed_bytes)} B</span></div>
                    <div><span className="faint small">duplicate groups (exact)</span><div className="num" style={{ fontSize: 18, fontWeight: 600 }} data-testid="corpus-dup-groups">{intf(detail.duplicates?.exact?.duplicate_group_count)}</div><span className="faint small">{intf(detail.duplicates?.exact?.rows_in_duplicate_groups)} row(s) kept and grouped</span></div>
                    <div><span className="faint small">empty / very short</span><div className="num" style={{ fontSize: 15, fontWeight: 600 }}>{intf(summary?.flags?.empty)} / {intf(summary?.flags?.very_short)}</div><span className="faint small">multilingual hint {intf(summary?.flags?.multilingual_hint)} · non-ASCII {intf(summary?.flags?.non_ascii)}</span></div>
                    <div><span className="faint small">mean sampling weight</span><div className="num" style={{ fontSize: 15, fontWeight: 600 }}>{numf(summary?.sampling_weight_mean, 4)}</div><span className="faint small">derived, total {numf(summary?.sampling_weight_total, 3)}</span></div>
                  </div>
                  {detail.diagnostics && detail.diagnostics.rejected_total > 0 && (
                    <div style={{ marginTop: 10 }}>
                      <span className="label-row"><span className="label">Rejected-row diagnostics (no row text)</span></span>
                      <div className="small">{Object.entries(detail.diagnostics.reasons || {}).map(([k, v]) => `${k}: ${v}`).join(" · ")}</div>
                      {(detail.diagnostics.samples || []).slice(0, 8).map((s: any, i: number) => (
                        <div key={i} className="small faint mono">line {s.line} · {s.reason}{s.field ? ` · field ${s.field}` : ""}{s.byte_offset != null ? ` · byte ${s.byte_offset}` : ""}</div>
                      ))}
                      {detail.diagnostics.samples_truncated > 0 && <div className="small faint">… {detail.diagnostics.samples_truncated} more diagnostics not shown</div>}
                    </div>
                  )}
                </div>
                <div className="grid2" style={{ marginTop: 12 }}>
                  <div>
                    <span className="label-row"><span className="label">Length distribution (included rows)</span></span>
                    <div className="scroll-x"><table className="t">
                      <thead><tr><th>bytes bucket</th><th>rows</th><th>chars bucket</th><th>rows</th></tr></thead>
                      <tbody>
                        {(summary?.length_distribution?.buckets || []).map((b: string) => (
                          <tr key={b}>
                            <td className="mono small">{b}</td><td className="num">{summary?.length_distribution?.by_transformed_bytes?.[b] ?? 0}</td>
                            <td className="mono small">{b}</td><td className="num">{summary?.length_distribution?.by_transformed_chars?.[b] ?? 0}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table></div>
                    <div className="small faint" style={{ marginTop: 4 }}>
                      bytes min/median/p90/max: {numf(summary?.length_stats?.by_transformed_bytes?.min, 0)} / {numf(summary?.length_stats?.by_transformed_bytes?.median, 1)} / {numf(summary?.length_stats?.by_transformed_bytes?.p90, 1)} / {numf(summary?.length_stats?.by_transformed_bytes?.max, 0)}
                    </div>
                  </div>
                  <div>
                    <span className="label-row"><span className="label">Whitespace (included rows)</span></span>
                    <div className="scroll-x"><table className="t">
                      <thead><tr><th>property</th><th>raw rows</th><th>transformed rows</th></tr></thead>
                      <tbody>
                        {["leading_whitespace", "trailing_whitespace", "tabs", "crlf", "multiple_spaces", "blank_lines"].map((k) => (
                          <tr key={k}>
                            <td className="small mono">{k}</td>
                            <td className="num">{summary?.whitespace?.raw?.[k] ?? 0}</td>
                            <td className="num">{summary?.whitespace?.transformed?.[k] ?? 0}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table></div>
                    <div className="small faint" style={{ marginTop: 4 }}>document boundaries are shown per source and row line numbers in preview.</div>
                  </div>
                </div>
                {(detail.warnings || []).length > 0 && (
                  <div style={{ marginTop: 10 }}>
                    <span className="label-row"><span className="label">Warnings</span></span>
                    <ul className="small" style={{ margin: "4px 0 0 16px", padding: 0 }}>
                      {(detail.warnings || []).map((w: any, i: number) => (
                        <li key={i} style={{ marginBottom: 2 }}>
                          <Pill tone={w.severity === "danger" ? "danger" : w.severity === "warn" ? "warn" : "ghost"}>{w.code || "warning"}</Pill>{" "}
                          {w.message}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </Card>
            </div>

            {/* --------------------------------------- sources + transforms + filters */}
            <div className="grid2" style={{ marginTop: 16 }}>
              <Card title="Sources & permission notes" hint="raw workspace copies are owner-private, mode 0600; delete on request">
                {(detail.sources || []).length === 0 ? <p className="faint small">No sources imported yet.</p> : (
                  <div className="col">
                    {(detail.sources || []).map((src: any) => (
                      <div key={src.id} style={{ border: "1px solid var(--border)", borderRadius: 8, padding: 10 }}>
                        <div className="row" style={{ flexWrap: "wrap" }}>
                          <Pill tone="accent">{src.kind}</Pill>
                          <b className="small">{src.filename}</b>
                          <Pill tone="ghost">{src.format}{src.parse_format && src.parse_format !== src.format ? ` → ${src.parse_format}` : ""}</Pill>
                          {src.deleted_at ? <Pill tone="warn">raw copy deleted</Pill> : <Pill tone="ok">raw copy stored</Pill>}
                          {src.rows_removed && <Pill tone="danger">rows removed {src.rows_removed_count ?? ""}</Pill>}
                        </div>
                        <div className="small faint" style={{ marginTop: 4 }}>
                          {intf(src.raw_bytes)} B · {shortHash(src.raw_sha256, 20)} · imported {when(src.imported_at)}
                        </div>
                        <div className="small" style={{ marginTop: 4 }}>
                          mapping: <span className="mono">{sourceMappingText(src)}</span>
                          {src.boundary ? ` · boundary: ${src.boundary}${src.delimiter ? ` (${JSON.stringify(src.delimiter)})` : ""}` : " · JSONL row boundaries"}
                        </div>
                        <div className="small" style={{ marginTop: 4 }}>permission note: {src.permission_note}</div>
                        <div className="small" style={{ marginTop: 4 }}>
                          accepted {src.accepted_rows} · rejected {src.rejected_rows} · blank lines ignored {src.blank_lines_ignored ?? 0}
                        </div>
                        {(src.diagnostics?.samples || []).length > 0 && (
                          <div className="small faint" style={{ marginTop: 4 }}>
                            diagnostics: {(src.diagnostics.samples || []).slice(0, 4).map((s: any) => `line ${s.line} ${s.reason}${s.field ? ` (${s.field})` : ""}`).join("; ")}
                            {(src.diagnostics.samples_truncated || 0) > 0 ? `; +${src.diagnostics.samples_truncated} more` : ""}
                          </div>
                        )}
                        {!src.raw_deleted_at ? (
                          <div className="row" style={{ marginTop: 6, flexWrap: "wrap" }}>
                            <button type="button" className="btn sm ghost" data-testid={`corpus-delete-source-${src.id}`} disabled={!!busy} onClick={() => setPendingSourceDelete({ sourceId: src.id, removeRows: true })}>Delete workspace copy + rows</button>
                            <button type="button" className="btn sm ghost" disabled={!!busy} onClick={() => setPendingSourceDelete({ sourceId: src.id, removeRows: false })}>Delete workspace copy only</button>
                          </div>
                        ) : (
                          <div className="small faint" style={{ marginTop: 4 }}>workspace raw copy deleted {when(src.raw_deleted_at)}; copy present: false</div>
                        )}
                      </div>
                    ))}
                  </div>
                )}
                {pendingSourceDelete && (
                  <div className="error" style={{ marginTop: 8 }} data-testid="corpus-delete-source-confirm-bar">
                    <div className="small" style={{ marginBottom: 4 }}>
                      Confirm source {pendingSourceDelete.sourceId}: {pendingSourceDelete.removeRows ? "delete workspace raw copy and remove its rows" : "delete workspace raw copy only (rows kept)"}? This deletion is explicit and cannot be undone.
                    </div>
                    <div className="row">
                      <button type="button" className="btn sm danger" data-testid="corpus-delete-source-confirm" disabled={!!busy} onClick={confirmDeleteSource}>Confirm source deletion</button>
                      <button type="button" className="btn sm ghost" onClick={() => setPendingSourceDelete(null)}>Cancel</button>
                    </div>
                  </div>
                )}
              </Card>

              <div className="col">
                <Card title="Reversible transforms" hint="raw rows retained; removing/reordering re-derives transformed text">
                  {(detail.transforms || []).length === 0 ? <p className="faint small">No transforms active. Rows currently equal raw mapped text.</p> : (
                    <div className="scroll-x"><table className="t">
                      <thead><tr><th>order</th><th>transform</th><th></th></tr></thead>
                      <tbody>
                        {(detail.transforms || []).map((t: any, i: number) => (
                          <tr key={t.id}>
                            <td className="num">{i + 1}</td>
                            <td><span className="mono small">{t.op}</span> <span className="faint small">{detail.available_transforms?.find((x: any) => x.op === t.op)?.label}</span></td>
                            <td><button type="button" className="btn sm ghost" disabled={!!busy} onClick={() => removeTransform(t.id)}>Remove</button></td>
                          </tr>
                        ))}
                      </tbody>
                    </table></div>
                  )}
                  <div className="row" style={{ marginTop: 8, flexWrap: "wrap" }}>
                    <select className="input" aria-label="New transform" value={newTransformOp} onChange={(e) => setNewTransformOp(e.target.value)} style={{ maxWidth: 240 }}>
                      {(detail.available_transforms || []).map((t: any) => <option key={t.op} value={t.op}>{t.op} — {t.label}</option>)}
                    </select>
                    <button type="button" className="btn sm primary" data-testid="corpus-add-transform" disabled={!!busy} onClick={addTransform}>Add transform</button>
                  </div>
                </Card>

                <Card title="Reversible filters & exclusions" hint="excluded rows stay stored and listed; removing a rule restores them">
                  {(detail.filters || []).length === 0 ? <p className="faint small">No filter rules active.</p> : (
                    <div className="scroll-x"><table className="t">
                      <thead><tr><th>rule</th><th></th></tr></thead>
                      <tbody>
                        {(detail.filters || []).map((f: any) => (
                          <tr key={f.id}>
                            <td><span className="mono small">{f.type}{f.value != null ? ` ${f.value}` : ""}</span> <span className="faint small">{f.id}</span></td>
                            <td><button type="button" className="btn sm ghost" disabled={!!busy} onClick={() => removeFilter(f.id)}>Remove</button></td>
                          </tr>
                        ))}
                      </tbody>
                    </table></div>
                  )}
                  <div className="row" style={{ marginTop: 8, flexWrap: "wrap" }}>
                    <select className="input" aria-label="New filter type" value={newFilterType} onChange={(e) => setNewFilterType(e.target.value)} style={{ maxWidth: 230 }}>
                      {(detail.available_filters || []).map((f: any) => <option key={f.type} value={f.type}>{f.type} — {f.label}</option>)}
                    </select>
                    {newFilterType !== "exclude_empty" && newFilterType !== "exclude_very_short" && (
                      <input className="input num" style={{ width: 100 }} aria-label="Filter value" type="number" min={0} value={newFilterValue} onChange={(e) => setNewFilterValue(e.target.value)} />
                    )}
                    <button type="button" className="btn sm primary" data-testid="corpus-add-filter" disabled={!!busy} onClick={addFilter}>Add filter</button>
                  </div>
                  <div className="small faint" style={{ marginTop: 6 }}>
                    excluded rows: {intf(summary?.excluded_rows)} · by reason: {Object.entries(summary?.excluded_by_reason || {}).map(([k, v]) => `${filterLabel(k)}: ${v}`).join(" · ") || "none"}
                  </div>
                </Card>
              </div>
            </div>

            {/* --------------------------------------- duplicates + weights */}
            <div className="grid2" style={{ marginTop: 16 }}>
              <Card title="Duplicate & near-duplicate grouping" hint="exact is authoritative; near-duplicates are optional derived estimates">
                <div className="small">
                  <b>Exact groups:</b> {intf(detail.duplicates?.exact?.duplicate_group_count)} duplicate group(s), {intf(detail.duplicates?.exact?.rows_in_duplicate_groups)} row(s), total groups {intf(detail.duplicates?.exact?.group_count)}.{" "}
                  <span className="faint">{detail.duplicates?.exact?.method}</span>
                </div>
                {(detail.duplicates?.exact?.groups || []).length > 0 && (
                  <div className="scroll-x"><table className="t" style={{ marginTop: 6 }}>
                    <thead><tr><th>group</th><th>rows</th><th>sources / kinds</th><th>members</th></tr></thead>
                    <tbody>
                      {(detail.duplicates.exact.groups || []).slice(0, 6).map((g: any) => (
                        <tr key={g.group_id}>
                          <td className="mono small">{g.group_id}</td>
                          <td className="num">{g.size}</td>
                          <td className="small">{g.sources?.join(", ")} · {g.kinds?.join(", ")}</td>
                          <td className="mono small">{g.row_ids?.slice(0, 4).join(", ")}{g.row_ids?.length > 4 ? "…" : ""}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table></div>
                )}
                <div className="row" style={{ marginTop: 10, flexWrap: "wrap" }}>
                  <label className="small" htmlFor="corpus-near-threshold">near threshold</label>
                  <input id="corpus-near-threshold" className="input num" style={{ width: 90 }} type="number" min={0.05} max={1} step={0.05} value={nearThreshold} onChange={(e) => setNearThreshold(e.target.value)} />
                  <button type="button" className="btn sm" data-testid="corpus-analyze-near" disabled={!!busy} onClick={analyzeNear}>Analyze near-duplicates</button>
                  <span className="faint small">bounded character 5-gram Jaccard estimate</span>
                </div>
                {detail.duplicates?.near && (
                  <div className="small" style={{ marginTop: 8 }} data-testid="corpus-near-result">
                    <b>Near-duplicate result</b> (threshold {detail.duplicates.near.threshold}):
                    {detail.duplicates.near.error ? (
                      <span className="error"> {detail.duplicates.near.message || detail.duplicates.near.reason}</span>
                    ) : (
                      <>
                        {" "}{intf(detail.duplicates.near.duplicate_group_count)} duplicate group(s), {intf(detail.duplicates.near.rows_in_duplicate_groups)} row(s), {intf(detail.duplicates.near.pair_count)} near pair(s).{" "}
                        <span className="faint">{detail.duplicates.near.method}{detail.duplicates.near.stale ? " · STALE after content change" : ""}</span>
                        {(detail.duplicates.near.groups || []).slice(0, 4).map((g: any) => (
                          <div key={g.group_id} className="mono faint">group {g.group_id}: rows {g.row_ids?.join(", ")} (near-linked {String(g.near_linked)})</div>
                        ))}
                      </>
                    )}
                  </div>
                )}
              </Card>

              <Card title="Sampling weights" hint="derived deterministically from config; never fitted; zero weights stay visible">
                <div className="grid3">
                  <Field label="Mode">
                    <select className="input" aria-label="Weight mode" value={weightMode} onChange={(e) => setWeightMode(e.target.value)}>
                      {(detail.weights?.available_modes || []).map((m: any) => <option key={m.mode} value={m.mode}>{m.mode}</option>)}
                    </select>
                  </Field>
                  <div className="col" style={{ justifyContent: "end" }}>
                    <Check label="normalize included rows to mean 1" checked={normalizeWeights} onChange={setNormalizeWeights} />
                  </div>
                  <button type="button" className="btn sm primary" data-testid="corpus-apply-weights" disabled={!!busy} onClick={applyWeights} style={{ alignSelf: "end" }}>Apply weights</button>
                </div>
                <p className="small faint">{detail.weights?.derived?.label}</p>
                {(detail.sources || []).length > 0 && (
                  <div style={{ marginTop: 6 }}>
                    <span className="label-row"><span className="label">Per-source weights (used in source mode)</span></span>
                    <div className="scroll-x"><table className="t">
                      <thead><tr><th>source</th><th>weight</th></tr></thead>
                      <tbody>
                        {(detail.sources || []).filter((s: any) => !s.rows_removed).map((s: any) => (
                          <tr key={s.id}>
                            <td className="small">{s.filename} <span className="mono faint">{s.id}</span></td>
                            <td>
                              <input
                                className="input num" style={{ width: 90 }} type="number" min={0} step={0.1}
                                aria-label={`Source weight ${s.id}`}
                                value={sourceWeightsDraft[s.id] ?? ""}
                                placeholder="1"
                                onChange={(e) => setSourceWeightsDraft((prev) => ({ ...prev, [s.id]: e.target.value }))}
                              />
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table></div>
                  </div>
                )}
                <div className="small faint" style={{ marginTop: 6 }}>
                  derived: mode {detail.weights?.derived?.mode} · normalized {String(detail.weights?.derived?.normalized)} · mean before normalize {numf(detail.weights?.derived?.mean_before_normalize, 4)} · zero-weight included rows {detail.weights?.derived?.zero_weight_rows ?? 0}
                </div>
              </Card>
            </div>

            {/* --------------------------------------- split */}
            <Card title="Grouped train / validation / test split" hint="seeded deterministic groups; split computed before tokenizer fitting" style={{ marginTop: 16 }}>
              <div className="grid3">
                <Field label="Seed">
                  <input className="input num" aria-label="Split seed" data-testid="corpus-split-seed" type="number" min={0} value={splitSeed} onChange={(e) => setSplitSeed(e.target.value)} />
                </Field>
                <Field label="Train ratio">
                  <input className="input num" aria-label="Train ratio" data-testid="corpus-ratio-train" type="number" min={0} step={0.05} value={trainRatio} onChange={(e) => setTrainRatio(e.target.value)} />
                </Field>
                <Field label="Validation ratio">
                  <input className="input num" aria-label="Validation ratio" data-testid="corpus-ratio-val" type="number" min={0} step={0.05} value={valRatio} onChange={(e) => setValRatio(e.target.value)} />
                </Field>
                <Field label="Test ratio">
                  <input className="input num" aria-label="Test ratio" data-testid="corpus-ratio-test" type="number" min={0} step={0.05} value={testRatio} onChange={(e) => setTestRatio(e.target.value)} />
                </Field>
                <Field label="Grouping">
                  <select className="input" aria-label="Split grouping" data-testid="corpus-grouping" value={grouping} onChange={(e) => setGrouping(e.target.value)}>
                    <option value="exact">exact duplicates (grouped)</option>
                    <option value="near">exact + near-duplicates (grouped)</option>
                  </select>
                </Field>
                <Field label="Near threshold (near grouping)">
                  <input className="input num" aria-label="Split near threshold" type="number" min={0.05} max={1} step={0.05} value={nearThreshold} onChange={(e) => setNearThreshold(e.target.value)} disabled={grouping !== "near"} />
                </Field>
              </div>
              <div className="row" style={{ marginBottom: 8, flexWrap: "wrap" }}>
                <button type="button" className="btn primary" data-testid="corpus-split-submit" disabled={!!busy} onClick={generateSplit}>Generate grouped split</button>
                <Loading on={busy === "split"} label="assigning groups…" />
                <span className="faint small">ratios are normalized; whole groups stay in one split; near-duplicate cross-split leaks are flagged and block training rows.</span>
              </div>
              <div data-testid="corpus-split-summary">
                {!split ? (
                  <p className="faint small">No split generated yet. Assignments are stored in this owner-private dataset and reopen with it.</p>
                ) : (
                  <>
                    <div className="row" style={{ flexWrap: "wrap", marginBottom: 8 }}>
                      <Pill tone={split.stale ? "warn" : "ok"} testId="corpus-split-fresh">{split.stale ? "STALE — regenerate" : "fresh"}</Pill>
                      <Pill tone={split.leakage?.safe ? "ok" : "danger"} testId="corpus-split-safe">leakage-safe {String(split.leakage?.safe)}</Pill>
                      <Pill tone={split.ready_for_training ? "ok" : "warn"} testId="corpus-split-ready">ready for train rows {String(split.ready_for_training)}</Pill>
                      <Pill>seed {split.config?.seed}</Pill>
                      <Pill>grouping {split.config?.grouping}{split.config?.grouping === "near" ? ` @ ${split.config?.near_threshold}` : ""}</Pill>
                      <span className="small faint">created {when(split.created_at)} · basis {shortHash(split.basis_digest, 18)}</span>
                    </div>
                    <div className="scroll-x"><table className="t" data-testid="corpus-split-counts">
                      <thead><tr><th>split</th><th>rows</th><th>groups</th><th>bytes</th><th>weight sum</th><th>target ratio</th><th>actual</th></tr></thead>
                      <tbody>
                        {["train", "validation", "test"].map((s) => (
                          <tr key={s}>
                            <td className="mono small">{s}</td>
                            <td className="num" data-testid={`corpus-split-count-${s}`}>{intf(split.summary?.row_counts?.[s])}</td>
                            <td className="num">{intf(split.summary?.group_counts?.[s])}</td>
                            <td className="num">{intf(split.summary?.bytes?.[s])}</td>
                            <td className="num">{numf(split.summary?.weight_sums?.[s], 3)}</td>
                            <td className="num">{numf(split.summary?.target_ratios?.[s], 3)}</td>
                            <td className="num">{numf(split.summary?.actual_fractions?.[s], 3)}</td>
                          </tr>
                        ))}
                        <tr>
                          <td className="mono small">unassigned / excluded-assigned / unknown</td>
                          <td className="num" colSpan={6}>
                            {intf(split.summary?.unassigned_rows)} / {intf(split.summary?.excluded_assigned_rows)} / {intf(split.summary?.unknown_assigned_rows)} included rows {intf(split.summary?.total_included_rows)}
                          </td>
                        </tr>
                      </tbody>
                    </table></div>
                    <div className="small" style={{ marginTop: 8 }}>
                      <b>Leakage checks:</b> group isolation ok {String(split.leakage?.group_isolation_ok)} · groups spanning splits {intf(split.leakage?.groups_spanning_count)} · exact duplicate cross-split groups {intf(split.leakage?.exact_duplicate_cross_split_groups)} · near-duplicate cross-split groups {intf(split.leakage?.near_duplicate_cross_split_groups)} · near check {String(split.leakage?.near_duplicate_check?.status)} · complete {String(split.leakage?.complete)}
                    </div>
                    {(split.warnings || []).length > 0 && (
                      <ul className="small" style={{ margin: "6px 0 0 16px", padding: 0 }}>
                        {(split.warnings || []).map((w: any, i: number) => (
                          <li key={i}><Pill tone={w.severity === "danger" ? "danger" : w.severity === "warn" ? "warn" : "ghost"}>{w.code}</Pill> {w.message}</li>
                        ))}
                      </ul>
                    )}
                    {split.assignments && (
                      <details style={{ marginTop: 6 }}>
                        <summary className="small">Stored reproducible assignments ({Object.keys(split.assignments).length} rows)</summary>
                        <div className="mono small faint" style={{ maxHeight: 140, overflow: "auto", marginTop: 4 }}>
                          {Object.entries(split.assignments).map(([rid, sp]) => `${rid} → ${sp}`).join(" · ")}
                        </div>
                      </details>
                    )}
                  </>
                )}
              </div>
            </Card>

            {/* --------------------------------------- history + handoff */}
            <div className="grid2" style={{ marginTop: 16 }}>
              <Card title="Edit history" hint="every edit is recorded; reversible edits can be undone one at a time">
                <div className="row" style={{ flexWrap: "wrap", marginBottom: 8 }}>
                  <button type="button" className="btn sm" data-testid="corpus-undo" disabled={!!busy || !canUndo} onClick={undoLast}>Undo last reversible edit</button>
                  <span className="faint small">{canUndo ? "undo restores transforms, filters, exclusions, weights, split or import" : "nothing reversible to undo"}</span>
                </div>
                {(detail.history || []).length === 0 ? <p className="faint small">No edits recorded yet.</p> : (
                  <div className="scroll-x"><table className="t">
                    <thead><tr><th>when</th><th>op</th><th>summary</th><th>state</th></tr></thead>
                    <tbody>
                      {reversedHistory.slice(0, 30).map((h: any) => (
                        <tr key={h.id}>
                          <td className="small">{when(h.at)}</td>
                          <td className="mono small">{h.op}</td>
                          <td className="small">{h.summary}</td>
                          <td>
                            {h.undone ? <Pill tone="ghost">undone</Pill> : h.reversible ? <Pill tone="ok">reversible</Pill> : <Pill tone="ghost">recorded</Pill>}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table></div>
                )}
              </Card>

              <Card title="Dataset fingerprint & handoff for tokenizer / batches" hint="authoritative train rows exclude validation, test and excluded rows">
                <div className="small">
                  <div><b>dataset fingerprint</b> <span className="mono" data-testid="corpus-fingerprint-full">{detail.dataset_fingerprint}</span></div>
                  <div className="faint" style={{ marginTop: 4 }}>stable sha256 over transforms, filters, exclusions, sampling weights, split config/assignments and row content hashes; reopen returns the same fingerprint at the same revision.</div>
                  <div style={{ marginTop: 6 }}>
                    row count {intf(summary?.row_count)} · included {intf(summary?.included_rows)} · excluded {intf(summary?.excluded_rows)} · split {split ? (split.stale ? "stale" : split.ready_for_training ? "ready" : "not ready") : "missing"}
                  </div>
                </div>
                <div className="row" style={{ marginTop: 8, flexWrap: "wrap" }}>
                  <button type="button" className="btn sm primary" data-testid="corpus-train-rows" disabled={!!busy || !split || split.stale || !split.ready_for_training} onClick={loadTrainRows}>Load explicit train rows</button>
                  <Loading on={busy === "train-rows"} />
                  <span className="faint small">returns train split only, ordered, with weights and row hashes for ticket 41</span>
                </div>
                {trainRows && (
                  <div className="small" data-testid="corpus-train-rows-result" style={{ marginTop: 8 }}>
                    <div className="row" style={{ flexWrap: "wrap" }}>
                      <Pill tone="ok">{trainRows.count} train rows</Pill>
                      <Pill>total weight {numf(trainRows.total_weight, 3)}</Pill>
                      <Pill tone="ghost">rev {trainRows.dataset_revision}</Pill>
                    </div>
                    <div className="mono faint" style={{ marginTop: 4 }}>rows fp {shortHash(trainRows.rows_fingerprint, 28)}</div>
                    <div className="mono faint">train fp {shortHash(trainRows.train_rows_fingerprint, 28)}</div>
                    {(trainRows.rows || []).slice(0, 8).map((r: any) => (
                      <div key={r.row_id} style={{ marginTop: 6, borderTop: "1px solid var(--border)", paddingTop: 4 }}>
                        <div className="mono faint">{r.row_id} · {r.kind} · weight {numf(r.sampling_weight, 4)} · group {r.group_id} · {shortHash(r.content_hash, 16)}</div>
                        <pre className="mono small" style={{ whiteSpace: "pre-wrap", margin: "2px 0 0" }}>{r.text}</pre>
                      </div>
                    ))}
                    {trainRows.count > 8 && <div className="faint">… showing 8 of {trainRows.count} explicit train rows</div>}
                  </div>
                )}
                <details style={{ marginTop: 8 }}>
                  <summary className="small">Labels & definitions</summary>
                  <ul className="small faint" style={{ margin: "4px 0 0 16px", padding: 0 }}>
                    {Object.entries(detail.labels || {}).map(([k, v]) => <li key={k}><b>{k}</b>: {String(v)}</li>)}
                  </ul>
                </details>
              </Card>
            </div>

            {/* --------------------------------------- preview rows */}
            <Card
              title="Preview rows (raw vs transformed)"
              hint={`showing ${rowsPage.length ? rowsOffset + 1 : 0}–${pageEnd} of ${rowsTotal} matching rows · row count ${intf(summary?.row_count)}`}
              style={{ marginTop: 16 }}
              actions={
                <div className="row" style={{ flexWrap: "wrap" }}>
                  <Check label="include excluded" checked={includeExcluded} onChange={(v) => { setIncludeExcluded(v); setOffset(0); }} />
                  <select className="input" aria-label="Preview split filter" value={splitFilter} onChange={(e) => { setSplitFilter(e.target.value); setOffset(0); }}>
                    <option value="">all splits</option>
                    <option value="train">train</option>
                    <option value="validation">validation</option>
                    <option value="test">test</option>
                    <option value="unassigned">unassigned</option>
                  </select>
                  <select className="input" aria-label="Preview source filter" value={sourceFilter} onChange={(e) => { setSourceFilter(e.target.value); setOffset(0); }}>
                    <option value="">all sources</option>
                    {(detail.sources || []).map((s: any) => <option key={s.id} value={s.id}>{s.filename} ({s.kind})</option>)}
                  </select>
                  <select className="input" aria-label="Preview page size" value={limit} onChange={(e) => { setLimit(Number(e.target.value)); setOffset(0); }}>
                    <option value={5}>5 / page</option>
                    <option value={10}>10 / page</option>
                    <option value={25}>25 / page</option>
                    <option value={50}>50 / page</option>
                  </select>
                </div>
              }
            >
              <div className="row" style={{ marginBottom: 8 }}>
                <button type="button" className="btn sm ghost" disabled={rowsOffset <= 0} onClick={() => setOffset(Math.max(0, rowsOffset - rowsLimit))}>← Previous</button>
                <button type="button" className="btn sm ghost" disabled={rowsOffset + rowsLimit >= rowsTotal} onClick={() => setOffset(rowsOffset + rowsLimit)}>Next →</button>
                <span className="small faint">offset {rowsOffset} · limit {rowsLimit} · total {rowsTotal}</span>
                {detailLoading && <Loading on={true} label="loading preview…" />}
              </div>
              {rowsPage.length === 0 ? (
                <div className="empty">No rows match this preview filter{summary?.row_count ? " (change filters or import more data)" : ""}.</div>
              ) : (
                rowsPage.map((row: any) => (
                  <div key={row.id} data-testid={`corpus-row-${row.id}`} style={{ border: "1px solid var(--border)", borderRadius: 8, padding: 10, marginBottom: 10 }}>
                    <div className="row" style={{ flexWrap: "wrap", marginBottom: 6 }}>
                      <Pill tone="accent">{row.id}</Pill>
                      <Pill tone="ghost">line {row.line_number} · {row.kind}</Pill>
                      <Pill tone="ghost">{row.source_id}</Pill>
                      {row.split ? <Pill tone={row.split === "train" ? "ok" : row.split === "validation" ? "warn" : "accent"}>split {row.split}</Pill> : <Pill tone="ghost">unassigned split</Pill>}
                      <Pill tone="ghost" title={row.group_id || ""}>group {row.group_id || "—"}</Pill>
                      {row.excluded && <Pill tone="danger">excluded: {(row.exclusion_reasons || []).map(filterLabel).join(", ")}</Pill>}
                      {row.flags?.empty && <Pill tone="warn">empty</Pill>}
                      {row.flags?.very_short && <Pill tone="warn">very short</Pill>}
                      {row.flags?.multilingual_hint && <Pill tone="accent">multilingual hint</Pill>}
                      {row.flags?.non_ascii && <Pill tone="ghost">non-ASCII</Pill>}
                      {row.preview_truncated && <Pill tone="warn">preview truncated</Pill>}
                      <span className="spacer" />
                      <button type="button" className="btn sm ghost" disabled={!!busy} onClick={() => toggleRowExclusion(row.id, !row.manual_exclusion)}>
                        {row.manual_exclusion ? "Include row" : "Exclude row"}
                      </button>
                    </div>
                    <div className="small faint" style={{ marginBottom: 6 }}>
                      raw {intf(row.raw_chars)} chars / {intf(row.raw_bytes)} B → transformed {intf(row.transformed_chars)} chars / {intf(row.transformed_bytes)} B · content chars {intf(row.content_chars)} · changed by transforms {String(row.changed_by_transforms)} · normalization {row.normalization?.join(" → ") || "none"} · weight {numf(row.sampling_weight, 4)}
                      <span style={{ marginLeft: 8 }}>
                        row weight <input
                          className="input num" style={{ width: 80, padding: "2px 4px" }} type="number" min={0} step={0.1}
                          aria-label={`Row weight ${row.id}`}
                          value={rowWeightsDraft[row.id] ?? ""}
                          placeholder="1"
                          onChange={(e) => setRowWeightsDraft((prev) => ({ ...prev, [row.id]: e.target.value }))}
                        />
                      </span>
                    </div>
                    <div className="grid2">
                      <div>
                        <span className="label-row"><span className="label">Raw (whitespace visible: ↵ newline · ␍ CR · ⇥ tab)</span></span>
                        <pre className="mono small" style={{ whiteSpace: "pre-wrap", margin: "4px 0 0", padding: 8, background: "var(--surface-2)", borderRadius: 6, maxHeight: 220, overflow: "auto" }}>{vis(fieldsText(row.kind, row.raw))}</pre>
                      </div>
                      <div>
                        <span className="label-row"><span className="label">Transformed</span></span>
                        <pre className="mono small" style={{ whiteSpace: "pre-wrap", margin: "4px 0 0", padding: 8, background: "var(--surface-2)", borderRadius: 6, maxHeight: 220, overflow: "auto" }}>{vis(fieldsText(row.kind, row.transformed))}</pre>
                      </div>
                    </div>
                    <div className="small faint" style={{ marginTop: 4 }}>
                      content hash <span className="mono">{shortHash(row.content_hash, 28)}</span> · raw hash <span className="mono">{shortHash(row.raw_sha256, 20)}</span>
                      {(row.whitespace_raw?.leading_whitespace || row.whitespace_raw?.trailing_whitespace || row.whitespace_raw?.multiple_spaces || row.whitespace_raw?.crlf || row.whitespace_raw?.tabs) && (
                        <> · raw whitespace flags: {Object.entries(row.whitespace_raw || {}).filter(([, v]) => typeof v === "boolean" && v).map(([k]) => k).join(", ")}</>
                      )}
                    </div>
                  </div>
                ))
              )}
            </Card>
          </>
        )}
      </div>
    </Card>
  );
}

function rowsCount(rows: any[]): number {
  return Array.isArray(rows) ? rows.length : 0;
}
