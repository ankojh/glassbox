import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { trainingDataChanged, useTrainingLists } from "../data/changed";
import { api } from "../api";
import { Card, Check, ErrorBox, Field, Loading } from "../components/ui";

type AnyRec = Record<string, any>;

function errText(e: any): string {
  const err = e?.data?.error;
  const reason = err?.details?.reason ? ` (${err.details.reason})` : "";
  return `${err?.code || "error"}${reason}: ${err?.message || e?.data?.detail || e?.message || e || "request failed"}`;
}

function shortHash(v: any, n = 24): string {
  const s = String(v ?? "");
  return s.length > n ? `${s.slice(0, n)}…` : (s || "—");
}

function intf(v: any): string {
  const n = Number(v ?? 0);
  return Number.isFinite(n) ? Math.round(n).toLocaleString() : "—";
}

function visText(s: any): string {
  return String(s ?? "").replace(/\n/g, "↵").replace(/\t/g, "⇥");
}

function rolePill(role: string): string {
  if (role === "assistant") return "pill accent";
  if (role === "user") return "pill ok";
  if (role === "system") return "pill ghost";
  if (role === "template") return "pill ghost";
  if (role === "special") return "pill warn";
  if (role === "padding") return "pill";
  return "pill";
}

function cellSizeFor(L: number): number {
  if (L <= 32) return 22;
  if (L <= 64) return 13;
  if (L <= 128) return 7;
  return 4;
}

function numOrNull(raw: string): number | null {
  const t = raw.trim();
  if (t === "") return null;
  const n = Number(t);
  return Number.isFinite(n) ? n : NaN;
}

function BatchHeat({
  title,
  testId,
  rows,
  cols,
  cellSize,
  renderCell,
  legend,
}: {
  title: string;
  testId: string;
  rows: number;
  cols: number;
  cellSize: number;
  renderCell: (r: number, c: number) => { bg: string; text?: ReactNode; title: string };
  legend?: ReactNode;
}) {
  return (
    <div data-testid={testId} style={{ marginTop: 8 }}>
      <div className="row" style={{ justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
        <span className="label" style={{ margin: 0 }}>{title}</span>
        {legend}
      </div>
      <div className="scroll-x" style={{ marginTop: 4 }}>
        <div style={{ display: "grid", gridTemplateColumns: `repeat(${cols}, ${cellSize}px)`, gap: 1, width: "max-content" }}>
          {Array.from({ length: rows }).map((_, r) =>
            Array.from({ length: cols }).map((__, c) => {
              const cell = renderCell(r, c);
              return (
                <div
                  key={`${r}-${c}`}
                  title={cell.title}
                  data-testid={`${testId}-cell-${r}-${c}`}
                  style={{
                    width: cellSize,
                    height: cellSize,
                    background: cell.bg,
                    borderRadius: 2,
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    overflow: "hidden",
                    fontSize: cellSize >= 13 ? 9 : 0,
                    lineHeight: 1,
                    color: "var(--accent-text)",
                    fontFamily: "var(--mono)",
                  }}
                >
                  {cell.text}
                </div>
              );
            }),
          )}
        </div>
      </div>
    </div>
  );
}

function ExampleInspector({
  example,
  vocabUsed,
  title,
  testId,
}: {
  example: AnyRec;
  vocabUsed: Record<string, { piece?: string; text?: string }>;
  title?: string;
  testId?: string;
}) {
  const [showAll, setShowAll] = useState(false);
  const L = (example?.input_ids || []).length;
  const rows = (example?.source_rows || []) as AnyRec[];
  const segments = (example?.segments || []) as AnyRec[];
  const roleSummary = example?.role_summary || {};
  const vocab = vocabUsed || {};
  const positions = Array.from({ length: L }, (_, i) => i);
  const visiblePositions = showAll || L <= 80 ? positions : positions.slice(0, 80);
  const matrix = example?.attention_matrix as number[][] | null | undefined;
  const matrixSize = L <= 64 ? 9 : L <= 128 ? 5 : 3;
  const baseTestId = testId || "batch-example-inspector";

  return (
    <div data-testid={baseTestId}>
      {title && <div className="small" style={{ fontWeight: 600, marginBottom: 4 }}>{title}</div>}
      <div className="small" style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center", marginBottom: 6 }}>
        <span className="pill accent">row(s) {example?.row_ids?.join(", ") || "—"}</span>
        <span className="pill">closed by {example?.closed_by || "—"}</span>
        <span className="pill">supervised {intf(example?.supervised_count)} / {intf(L)}</span>
        <span className="pill">real {intf(example?.real_tokens)} · padding {intf(example?.padding_tokens)}</span>
        {example?.ends_epoch && <span className="pill warn">ends epoch</span>}
      </div>

      <div className="small" style={{ marginBottom: 6 }}>
        <b>Source row(s) → rendered text</b>{" "}
        <span className="faint">(chat rows use the bound tokenizer template; template spans carry role “template”)</span>
        {rows.map((sr, i) => (
          <div key={`${sr.row_id}-${i}`} style={{ marginTop: 6, border: "1px solid var(--border)", borderRadius: 6, padding: 8, background: "var(--surface-2)" }}>
            <div className="row" style={{ gap: 6, flexWrap: "wrap", alignItems: "center" }}>
              <span className="pill mono">{sr.row_id}</span>
              <span className="pill">{sr.kind || "row"}</span>
              <span className="faint">source {sr.source_id || "—"}</span>
              {sr.window_index != null && <span className="pill">window {sr.window_index + 1}/{sr.window_count}</span>}
              {sr.piece_index != null && <span className="pill">piece {sr.piece_index + 1}/{sr.piece_count}</span>}
              {sr.dropped_tokens > 0 && <span className="pill warn">truncated {intf(sr.dropped_tokens)} token(s)</span>}
              {sr.rendered_text_truncated && <span className="pill">preview truncated</span>}
            </div>
            <pre className="mono small" style={{ margin: "6px 0 0", whiteSpace: "pre-wrap", wordBreak: "break-word", maxHeight: 160, overflow: "auto" }}>{visText(sr.rendered_text)}</pre>
          </div>
        ))}
      </div>

      <div className="small" style={{ marginBottom: 6 }}>
        <b>Segments & position resets</b>{" "}
        <span className="faint">(each segment is one isolated document/window/chunk with position ids starting at 0)</span>
        <div style={{ display: "flex", gap: 4, flexWrap: "wrap", marginTop: 4 }}>
          {segments.map((sg) => (
            <span key={sg.segment_id} className="pill mono" title={JSON.stringify(sg.role_counts)}>
              seg {sg.segment_id} · {sg.row_id} · {sg.token_count} tok · pos {sg.position_start}–{sg.position_end - 1} · {Object.entries(sg.role_counts || {}).map(([r, c]) => `${r}:${c}`).join(" ")}
            </span>
          ))}
        </div>
      </div>

      <div className="small" style={{ marginBottom: 6 }}>
        <b>Chat / token roles</b>{" "}
        {Object.entries(roleSummary).map(([r, c]) => (
          <span key={r} className={`${rolePill(r)} small`} style={{ marginRight: 4 }}>{r} {intf(c)}</span>
        ))}
      </div>

      <div className="scroll-x" style={{ maxHeight: showAll ? 520 : 300, overflowY: "auto", border: "1px solid var(--border)", borderRadius: 6 }}>
        <table className="t" style={{ fontSize: 12 }}>
          <thead>
            <tr>
              <th>pos</th>
              <th>source row</th>
              <th>input id / piece / text</th>
              <th>role · kind</th>
              <th title="position id resets at document/segment boundaries">pos id</th>
              <th>seg</th>
              <th>shifted target id / text</th>
              <th>target role</th>
              <th>label / loss mask</th>
              <th>ignored reason</th>
              <th>visible keys</th>
            </tr>
          </thead>
          <tbody>
            {visiblePositions.map((pos) => {
              const iid = example.input_ids[pos];
              const iinfo = vocab[String(iid)] || {};
              const shifted = example.shifted_target_ids[pos];
              const tinfo = shifted != null ? vocab[String(shifted)] || {} : {};
              const supervised = Number(example.loss_mask[pos]) === 1;
              const reason = example.ignored_reasons[pos];
              const role = example.roles[pos];
              const isPad = example.segment_ids[pos] < 0;
              return (
                <tr key={pos} style={isPad ? { opacity: 0.55 } : undefined}>
                  <td className="num">{pos}</td>
                  <td className="mono">{example.source_row_ids[pos] || "—"}{example.source_stream_indices[pos] != null ? `#${example.source_stream_indices[pos]}` : ""}</td>
                  <td className="mono">{iid} · {String(iinfo.piece ?? "—")} · {visText(iinfo.text ?? "—")}</td>
                  <td><span className={rolePill(role)}>{role}</span> <span className="faint">{example.token_kinds?.[pos]}</span></td>
                  <td className="num">{example.position_ids[pos]}</td>
                  <td className="num">{example.segment_ids[pos]}</td>
                  <td className="mono">{shifted == null ? "—" : `${shifted} · ${visText(tinfo.text ?? "—")}`}</td>
                  <td className="mono">{example.target_roles?.[pos] || "—"}</td>
                  <td className="mono" data-testid={`${baseTestId}-target-pos-${pos}`}>{example.labels[pos]} · {supervised ? <b>supervised</b> : "masked"}</td>
                  <td><span className={reason === "none" ? "pill ok" : "pill"} title={reason}>{reason}</span></td>
                  <td className="num">{example.visible_keys[pos]}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {L > 80 && (
        <button type="button" className="btn sm ghost" style={{ marginTop: 4 }} onClick={() => setShowAll((v) => !v)}>
          {showAll ? "Show first 80 positions" : `Show all ${L} positions`}
        </button>
      )}

      <div data-testid="batch-attention-mask" style={{ marginTop: 8 }}>
        <div className="label">Pinned / selected example attention mask (query rows × key columns)</div>
        {matrix ? (
          <div className="scroll-x" style={{ marginTop: 4 }}>
            <div style={{ display: "grid", gridTemplateColumns: `repeat(${L}, ${matrixSize}px)`, gap: 1, width: "max-content" }}>
              {matrix.map((row, qi) =>
                row.map((v, ki) => (
                  <div
                    key={`${qi}-${ki}`}
                    title={`query ${qi} → key ${ki}: ${v ? "visible" : "masked"}`}
                    style={{
                      width: matrixSize,
                      height: matrixSize,
                      borderRadius: 1,
                      background: v ? "var(--accent)" : "var(--surface-2)",
                      opacity: v ? 0.85 : 0.55,
                    }}
                  />
                )),
              )}
            </div>
          </div>
        ) : (
          <div className="small faint">{example?.attention_matrix_note || "attention matrix unavailable for this sequence length; visible_keys carries the authoritative per-query counts"}</div>
        )}
      </div>
    </div>
  );
}

/** Ticket 42 · reproducible training batch construction, stepping and inspection. */
export function BatchWorkbench() {
  const [bstate, setBstate] = useState<AnyRec | null>(null);
  const [corpusState, setCorpusState] = useState<AnyRec | null>(null);
  const [plan, setPlan] = useState<AnyRec | null>(null);
  const [lastStep, setLastStep] = useState<AnyRec | null>(null);
  const [planChoice, setPlanChoice] = useState("");
  const [datasetChoice, setDatasetChoice] = useState("");
  const [tokenizerSource, setTokenizerSource] = useState("active");
  const [exportChoice, setExportChoice] = useState("");
  const [seqLen, setSeqLen] = useState("64");
  const [stride, setStride] = useState("");
  const [microbatch, setMicrobatch] = useState("4");
  const [sampler, setSampler] = useState("shuffle");
  const [seed, setSeed] = useState("1337");
  const [truncation, setTruncation] = useState(false);
  const [packing, setPacking] = useState(false);
  const [addBos, setAddBos] = useState(false);
  const [addEos, setAddEos] = useState(true);
  const [padSide, setPadSide] = useState("right");
  const [chatLoss, setChatLoss] = useState("all");
  const [bosId, setBosId] = useState("");
  const [eosId, setEosId] = useState("");
  const [padId, setPadId] = useState("");
  const [previewIndex, setPreviewIndex] = useState(0);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const refreshState = useCallback(async (preferPlan?: string) => {
    try {
      const [bs, cs] = await Promise.all([api.get<AnyRec>("/batch/state"), api.get<AnyRec>("/corpus/state")]);
      setBstate(bs);
      setCorpusState(cs);
      const datasets: AnyRec[] = cs?.datasets || [];
      setDatasetChoice((cur) => {
        if (cur && datasets.some((d) => d.id === cur)) return cur;
        return datasets.find((d) => d.split_ready)?.id || datasets[0]?.id || "";
      });
      const active = bs?.active_tokenizer;
      setTokenizerSource((cur) => {
        if (cur === "vocab_export" && (bs?.vocab_exports || []).length > 0) return cur;
        return active?.available ? "active" : ((bs?.vocab_exports || []).length > 0 ? "vocab_export" : "active");
      });
      const exportsList = bs?.vocab_exports || [];
      setExportChoice((cur) => (cur && exportsList.some((e: AnyRec) => e.export_id === cur) ? cur : (exportsList[0]?.export_id || "")));
      const plans: AnyRec[] = bs?.plans || [];
      const target = preferPlan || planChoice;
      const nextId = target && plans.some((p) => p.plan_id === target) ? target : (plans[0]?.plan_id || "");
      setPlanChoice(nextId);
      return nextId;
    } catch (e: any) {
      setError(errText(e));
      return "";
    }
  }, [planChoice]);

  const loadPlan = useCallback(async (planId: string) => {
    if (!planId) { setPlan(null); return; }
    try {
      const res = await api.get<AnyRec>(`/batch/plans/${encodeURIComponent(planId)}`);
      setPlan(res);
      setPreviewIndex(0);
      setLastStep(null);
    } catch (e: any) {
      setError(errText(e));
    }
  }, []);

  // Again after a change in another part of the page, but a plan that is already open stays as it is.
  const readLists = useRef(async () => {});
  readLists.current = async () => {
    const id = await refreshState();
    if (id && id !== plan?.plan_id) await loadPlan(id);
  };
  useTrainingLists(useCallback(() => readLists.current(), []));

  const datasets: AnyRec[] = corpusState?.datasets || [];
  const chosenDataset = datasets.find((d) => d.id === datasetChoice) || null;
  const plans: AnyRec[] = bstate?.plans || [];
  const exportsList: AnyRec[] = bstate?.vocab_exports || [];
  const activeTok = bstate?.active_tokenizer || null;
  const chosenExport = exportsList.find((e) => e.export_id === exportChoice) || null;

  const runTask = async (label: string, fn: () => Promise<void>) => {
    setBusy(label);
    setError(null);
    setNotice(null);
    try { await fn(); if (label === "create") trainingDataChanged(); }
    catch (e: any) { setError(errText(e)); }
    finally { setBusy(null); }
  };

  const createPlan = () => runTask("create", async () => {
    if (!datasetChoice || !chosenDataset) throw new Error("Create and split a corpus dataset first.");
    if (tokenizerSource === "vocab_export" && !exportChoice) throw new Error("Choose a saved trained vocabulary export.");
    const sl = Number(seqLen);
    const mb = Number(microbatch);
    const sd = Number(seed);
    if (!Number.isInteger(sl) || sl < 2 || sl > 512) throw new Error("sequence_length must be an integer in [2, 512].");
    if (!Number.isInteger(mb) || mb < 1 || mb > 32) throw new Error("microbatch_size must be an integer in [1, 32].");
    if (!Number.isInteger(sd) || sd < 0) throw new Error("seed must be a non-negative integer.");
    const st = numOrNull(stride);
    if (st !== null && (!Number.isInteger(st) || st < 1 || st > sl)) throw new Error("stride must be blank or an integer in [1, sequence_length].");
    const bos = numOrNull(bosId), eos = numOrNull(eosId), pad = numOrNull(padId);
    for (const [name, val] of [["bos_id", bos], ["eos_id", eos], ["pad_id", pad]] as [string, number | null][]) {
      if (val !== null && (!Number.isInteger(val) || val < 0)) throw new Error(`${name} must be blank or a non-negative integer token id.`);
    }
    const tokenizer: AnyRec = tokenizerSource === "active"
      ? { source: "active", ...(activeTok?.fingerprint ? { fingerprint: activeTok.fingerprint } : {}) }
      : { source: "vocab_export", export_id: exportChoice, ...(chosenExport?.fingerprint ? { fingerprint: chosenExport.fingerprint } : {}) };
    const config: AnyRec = {
      sequence_length: sl,
      stride: st,
      truncation,
      packing,
      add_bos: addBos,
      add_eos: addEos,
      bos_id: bos,
      eos_id: eos,
      pad_id: pad,
      padding_side: padSide,
      microbatch_size: mb,
      sampler,
      seed: sd,
      chat_loss: chatLoss,
    };
    const res = await api.post<AnyRec>("/batch/plans", {
      dataset_id: datasetChoice,
      expected_revision: chosenDataset.revision,
      tokenizer,
      config,
    });
    setPlan(res);
    setPlanChoice(res.plan_id);
    setPreviewIndex(0);
    setLastStep(null);
    await refreshState(res.plan_id);
    setNotice(`Created batch plan ${res.plan_id} bound to dataset rev ${res.binding?.dataset?.dataset_revision}, tokenizer ${shortHash(res.binding?.tokenizer?.fingerprint, 20)}, plan fingerprint ${shortHash(res.binding_fingerprint, 22)}.`);
  });

  const selectPlan = (id: string) => runTask("load", async () => {
    setPlanChoice(id);
    await loadPlan(id);
  });

  const stepPlan = () => runTask("step", async () => {
    if (!plan) return;
    const res = await api.post<AnyRec>(`/batch/plans/${encodeURIComponent(plan.plan_id)}/step`, {
      expected_revision: plan.revision,
    });
    setLastStep(res.batch);
    setPlan(res.plan);
    setPreviewIndex(0);
    await refreshState(plan.plan_id);
    const b = res.batch;
    setNotice(`Stepped batch #${b.batch_index} (epoch ${b.epoch}, shape ${b.shape[0]}×${b.shape[1]}${b.partial ? ", partial" : ""}${b.ends_epoch ? ", ended epoch" : ""}): supervised ${b.supervised_count}, effective token budget ${intf(b.effective_token_budget)}.`);
  });

  const pinExample = (idx: number) => runTask("pin", async () => {
    if (!plan) return;
    const res = await api.post<AnyRec>(`/batch/plans/${encodeURIComponent(plan.plan_id)}/pin`, {
      expected_revision: plan.revision,
      example_index: idx,
    });
    setPlan(res);
    await refreshState(plan.plan_id);
    setNotice(`Pinned example #${idx} from preview batch #${res.pinned?.batch_index} at plan revision ${res.pinned?.pinned_at_revision}; it stays fixed while the cursor steps.`);
  });

  const unpin = () => runTask("unpin", async () => {
    if (!plan) return;
    const res = await api.post<AnyRec>(`/batch/plans/${encodeURIComponent(plan.plan_id)}/pin`, {
      expected_revision: plan.revision,
      example_index: null,
    });
    setPlan(res);
    await refreshState(plan.plan_id);
    setNotice("Unpinned example.");
  });

  const preview = plan?.preview || null;
  const stale = Boolean(plan?.stale);
  const examples: AnyRec[] = preview?.examples || [];
  const safePreviewIndex = examples.length > 0 ? Math.min(Math.max(0, previewIndex), examples.length - 1) : 0;
  const selectedExample = examples[safePreviewIndex] || null;
  const pinned = plan?.pinned || null;
  const maxVisible = useMemo(() => {
    let m = 1;
    for (const row of preview?.visible_keys || []) for (const v of row || []) m = Math.max(m, Number(v) || 0);
    return m;
  }, [preview]);
  const L = Number(preview?.sequence_length || plan?.config?.sequence_length || 0);
  const bsz = Number(preview?.shape?.[0] || 0);
  const heatCell = cellSizeFor(L);

  return (
    <div data-testid="batch-workbench">
      <Card
        title="Training batches: source → IDs → masks → targets"
        hint="seeded shuffle · weighted sampling · stride / packing / document isolation · visible keys · shifted labels"
      >
        <p className="faint small" style={{ marginTop: 0 }}>
          Authoritative Python batch preparation over the corpus dataset's explicit train rows only (validation/test rows stay read-only and are never sampled). Plans bind the dataset revision + train rows fingerprint and an exact tokenizer (active Tok or a ticket-41 trained export with sibling metadata); every preview, pin and step rechecks those bindings and marks stale data instead of guessing.
        </p>

        <div className="grid2" style={{ alignItems: "start" }}>
          <div className="col">
            <div className="grid3">
              <Field label="Corpus dataset">
                <select className="input" aria-label="Batch corpus dataset" data-testid="batch-dataset-select"
                  value={datasetChoice} onChange={(e) => { setDatasetChoice(e.target.value); setLastStep(null); }}>
                  {datasets.length === 0 && <option value="">— no corpus datasets —</option>}
                  {datasets.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.name} · rev {d.revision}{d.split_ready ? " · split ready" : " · split missing/stale"}
                    </option>
                  ))}
                </select>
              </Field>
              <Field label="Existing batch plans">
                <select className="input" aria-label="Load batch plan" data-testid="batch-plan-select"
                  value={planChoice} onChange={(e) => void selectPlan(e.target.value)}>
                  <option value="">— select a plan —</option>
                  {plans.map((p) => (
                    <option key={p.plan_id} value={p.plan_id}>
                      {p.plan_id} · rev {p.revision} · {p.config_summary?.sequence_length}×{p.config_summary?.microbatch_size} · batch {p.cursor?.batches_stepped}{p.has_pin ? " · pinned" : ""}
                    </option>
                  ))}
                </select>
              </Field>
              <Field label="Tokenizer source">
                <select className="input" aria-label="Batch tokenizer source" data-testid="batch-tokenizer-select"
                  value={tokenizerSource} onChange={(e) => setTokenizerSource(e.target.value)}>
                  <option value="active">active Tok{activeTok?.available ? ` (${activeTok.model_id || "model"})` : " (unavailable)"}</option>
                  <option value="vocab_export" disabled={exportsList.length === 0}>trained vocabulary export ({exportsList.length})</option>
                </select>
              </Field>
            </div>

            {tokenizerSource === "vocab_export" && (
              <Field label="Trained vocabulary export (ticket 41 sibling export.json + tokenizer.json)">
                <select className="input" aria-label="Vocab export" data-testid="batch-vocab-export-select"
                  value={exportChoice} onChange={(e) => setExportChoice(e.target.value)}>
                  {exportsList.length === 0 && <option value="">— no saved exports —</option>}
                  {exportsList.map((e) => (
                    <option key={e.export_id} value={e.export_id}>
                      {e.export_id} · {e.effective_vocab} ids · {shortHash(e.fingerprint, 18)}
                    </option>
                  ))}
                </select>
              </Field>
            )}

            <div className="grid3" style={{ marginTop: 6 }}>
              <Field label="Sequence length">
                <input className="input num" type="number" min={2} max={512} value={seqLen} onChange={(e) => setSeqLen(e.target.value)} aria-label="Sequence length" data-testid="batch-seq-input" />
              </Field>
              <Field label="Stride (blank = length)">
                <input className="input num" type="number" min={1} max={512} value={stride} onChange={(e) => setStride(e.target.value)} aria-label="Stride" data-testid="batch-stride-input" placeholder="= length" />
              </Field>
              <Field label="Microbatch size">
                <input className="input num" type="number" min={1} max={32} value={microbatch} onChange={(e) => setMicrobatch(e.target.value)} aria-label="Microbatch size" data-testid="batch-micro-input" />
              </Field>
              <Field label="Sampler">
                <select className="input" aria-label="Sampler" data-testid="batch-sampler-select" value={sampler} onChange={(e) => setSampler(e.target.value)}>
                  <option value="shuffle">seeded shuffle (epoch permutation)</option>
                  <option value="weighted">weighted sampling with replacement</option>
                  <option value="sequential">sequential (row id order)</option>
                </select>
              </Field>
              <Field label="Seed">
                <input className="input num" type="number" min={0} value={seed} onChange={(e) => setSeed(e.target.value)} aria-label="Seed" data-testid="batch-seed-input" />
              </Field>
              <Field label="Padding side">
                <select className="input" aria-label="Padding side" data-testid="batch-pad-side-select" value={padSide} onChange={(e) => setPadSide(e.target.value)}>
                  <option value="right">right padding</option>
                  <option value="left">left padding</option>
                </select>
              </Field>
              <Field label="Chat loss mask">
                <select className="input" aria-label="Chat loss mask" data-testid="batch-chat-loss-select" value={chatLoss} onChange={(e) => setChatLoss(e.target.value)}>
                  <option value="all">all tokens (structural mask only)</option>
                  <option value="assistant">assistant-only targets (conversation rows)</option>
                </select>
              </Field>
              <Field label="BOS id (blank = bound default)">
                <input className="input num" type="number" min={0} value={bosId} onChange={(e) => setBosId(e.target.value)} aria-label="BOS id" data-testid="batch-bos-input" placeholder={activeTok?.default_bos_id != null ? String(activeTok.default_bos_id) : "blank"} />
              </Field>
              <Field label="EOS id (blank = bound default)">
                <input className="input num" type="number" min={0} value={eosId} onChange={(e) => setEosId(e.target.value)} aria-label="EOS id" data-testid="batch-eos-input" placeholder={activeTok?.default_eos_id != null ? String(activeTok.default_eos_id) : "blank"} />
              </Field>
              <Field label="Pad id (blank = bound default)">
                <input className="input num" type="number" min={0} value={padId} onChange={(e) => setPadId(e.target.value)} aria-label="Pad id" data-testid="batch-pad-input" placeholder="eos / 0" />
              </Field>
            </div>
            <div className="row" style={{ flexWrap: "wrap", gap: 10, marginTop: 4 }}>
              <Check label="truncate to first sequence_length tokens" checked={truncation} onChange={setTruncation} />
              <Check label="pack documents into fixed slots" checked={packing} onChange={setPacking} />
              <Check label="add BOS" checked={addBos} onChange={setAddBos} />
              <Check label="add EOS" checked={addEos} onChange={setAddEos} />
            </div>
            <div className="row" style={{ flexWrap: "wrap", marginTop: 8 }}>
              <button type="button" className="btn primary" data-testid="batch-create" disabled={!!busy || !datasetChoice || !chosenDataset?.split_ready}
                onClick={createPlan}>
                Create batch plan
              </button>
              <Loading on={busy === "create"} label="encoding preview…" />
              {chosenDataset && !chosenDataset.split_ready && <span className="small faint">Generate a leakage-safe split in the training corpus workbench first.</span>}
              <button type="button" className="btn sm ghost" data-testid="batch-refresh" disabled={!!busy}
                onClick={() => void runTask("refresh", async () => { const id = await refreshState(); if (id) await loadPlan(id); })}>
                Refresh plans & tokenizers
              </button>
            </div>
            {packing && stride.trim() !== "" && Number(stride) !== Number(seqLen) && (
              <p className="small" style={{ color: "var(--warn)", marginTop: 4 }}>packing requires stride = sequence_length (the backend rejects stride &lt; length with packing).</p>
            )}
          </div>

          <div className="col">
            {plan ? (
              <div data-testid="batch-plan-view">
                <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
                  <span className="pill accent mono" data-testid="batch-plan-id">{plan.plan_id}</span>
                  <span className="pill" data-testid="batch-plan-revision">plan rev {plan.revision}</span>
                  <span className={`pill ${stale ? "warn" : "ok"}`} data-testid="batch-plan-status">{stale ? "STALE" : "fresh"}</span>
                  <span className="pill">dataset rev {plan.binding?.dataset?.dataset_revision}</span>
                  <span className="pill">train rows {intf(plan.binding?.dataset?.row_count)}</span>
                  <span className="pill">{plan.config?.sequence_length}×{plan.config?.microbatch_size} · {plan.config?.sampler}</span>
                </div>
                <div className="small faint" style={{ marginTop: 6 }}>
                  binding fp <span className="mono" data-testid="batch-binding-fp">{shortHash(plan.binding_fingerprint, 30)}</span> ·
                  train rows fp <span className="mono" data-testid="batch-train-fp">{shortHash(plan.binding?.dataset?.train_rows_fingerprint, 30)}</span> ·
                  dataset fp <span className="mono">{shortHash(plan.binding?.dataset?.dataset_fingerprint, 26)}</span>
                </div>
                <div className="small faint" style={{ marginTop: 3 }}>
                  tokenizer {plan.binding?.tokenizer?.source}{plan.binding?.tokenizer?.export_id ? ` ${plan.binding.tokenizer.export_id}` : ""} · codec {plan.binding?.tokenizer?.codec} · template {plan.binding?.tokenizer?.template_kind} · fp <span className="mono" data-testid="batch-tokenizer-fp">{shortHash(plan.binding?.tokenizer?.fingerprint, 28)}</span>
                </div>
                <div className="small faint" style={{ marginTop: 3 }}>
                  config: stride {plan.config?.stride} · truncation {String(plan.config?.truncation)} · packing {String(plan.config?.packing)} · BOS {plan.config?.add_bos ? plan.config?.bos_id : "off"} · EOS {plan.config?.add_eos ? plan.config?.eos_id : "off"} · pad id {plan.config?.pad_id} · pad side {plan.config?.padding_side} · chat loss {plan.config?.chat_loss} · seed {plan.config?.seed}
                </div>
                {Object.keys(plan.config_derivation || {}).length > 0 && (
                  <div className="small faint" style={{ marginTop: 3 }}>derived defaults: {Object.entries(plan.config_derivation).map(([k, v]) => `${k}: ${v}`).join(" · ")}</div>
                )}
              </div>
            ) : (
              <p className="faint small" data-testid="batch-no-plan">No batch plan selected. Create one from a split corpus dataset and a tokenizer, or reopen a persisted plan from the menu.</p>
            )}
            {plan && stale && (
              <div className="error" style={{ marginTop: 8 }} data-testid="batch-stale-banner">
                <b>Stale plan — stepping and pinning are blocked.</b>
                <ul style={{ margin: "4px 0 0 18px", padding: 0 }}>
                  {(plan.stale_reasons || []).map((r: AnyRec, i: number) => (
                    <li key={i} className="small">[{r.component}] {r.reason || r.code}: {r.message}</li>
                  ))}
                </ul>
                <div className="small faint" style={{ marginTop: 4 }}>Create a fresh plan against the current dataset revision/train rows fingerprint and tokenizer.</div>
              </div>
            )}
            {plan && !stale && (
              <div className="row" style={{ flexWrap: "wrap", gap: 6, marginTop: 10 }}>
                <button type="button" className="btn primary" data-testid="batch-step" disabled={!!busy} onClick={stepPlan}>Step data cursor (next batch)</button>
                <Loading on={busy === "step"} label="building batch…" />
                {pinned && <button type="button" className="btn sm" data-testid="batch-unpin" disabled={!!busy} onClick={unpin}>Unpin example</button>}
                {lastStep && <span className="pill ok">last step: batch #{lastStep.batch_index} · supervised {intf(lastStep.supervised_count)}</span>}
              </div>
            )}
          </div>
        </div>

        {error && <div style={{ marginTop: 8 }}><ErrorBox error={error} /></div>}
        {notice && <div className="pill ok" role="status" data-testid="batch-notice" style={{ display: "block", whiteSpace: "normal", marginTop: 8 }}>{notice}</div>}

        {plan && !stale && preview && (
          <>
            <Card title="Next batch preview" hint="derived on a copy — stored cursor, sampler position and generator states do not move until Step">
              <div className="row" style={{ flexWrap: "wrap", gap: 6 }} data-testid="batch-preview-summary">
                <span className="pill accent">batch #{preview.batch_index} · epoch {preview.epoch}</span>
                <span className="pill" data-testid="batch-preview-shape">shape {preview.shape[0]}×{preview.shape[1]}</span>
                {preview.partial && <span className="pill warn" data-testid="batch-partial-pill">partial final batch ({preview.shape[0]} of {preview.shape_full[0]} examples)</span>}
                {preview.ends_epoch && <span className="pill warn" data-testid="batch-epoch-end-pill">ends epoch {preview.epoch} → rollover to epoch {preview.epoch + 1}</span>}
                {!preview.ends_epoch && <span className="pill">continues epoch {preview.epoch}</span>}
                <span className="pill" data-testid="batch-supervised-count">supervised {intf(preview.supervised_count)} / {intf(preview.total_positions)} positions</span>
                <span className="pill" data-testid="batch-effective-budget">effective token budget {intf(preview.effective_token_budget)}</span>
                <span className="pill">before {intf(preview.budget_before)} · +{intf(preview.supervised_count)}</span>
                <span className="pill">padding {intf(preview.padding_positions)}</span>
                <span className="pill">ignored real {intf(preview.ignored_real_positions)}</span>
              </div>
              <div className="small faint" style={{ marginTop: 4 }}>
                ignored reasons: {Object.entries(preview.ignored_reason_summary || {}).map(([k, v]) => `${k} ${v}`).join(" · ") || "none"} ·
                partial remainder {preview_effectText(plan)} ·
                <span data-testid="batch-preview-label"> preview is bound to plan rev {preview.plan_revision}, dataset rev {plan.binding?.dataset?.dataset_revision}, train rows fp {shortHash(plan.binding?.dataset?.train_rows_fingerprint, 20)}</span>
              </div>

              <div className="grid2" style={{ marginTop: 10, alignItems: "start" }}>
                <div>
                  <BatchHeat
                    title="Visible keys heatmap · batch × time (count of causal keys visible to each query)"
                    testId="batch-visible-heatmap"
                    rows={bsz}
                    cols={L}
                    cellSize={heatCell}
                    renderCell={(r, c) => {
                      const v = Number(preview.visible_keys?.[r]?.[c] ?? 0);
                      const seg = Number(preview.segment_ids?.[r]?.[c] ?? -1);
                      const bg = seg < 0 ? "var(--surface-2)" : `rgba(45, 85, 200, ${0.12 + 0.62 * (v / maxVisible)})`;
                      return {
                        bg,
                        text: heatCell >= 13 ? (seg < 0 ? "" : String(v)) : undefined,
                        title: `example ${r} t=${c} · segment ${seg} · visible keys ${v}`,
                      };
                    }}
                    legend={<span className="small faint">padding = light · darker blue = more visible keys (max {maxVisible})</span>}
                  />
                  <div className="small faint" style={{ marginTop: 4 }}>
                    causal within each document/segment; packing isolates documents, padding keys/rows are invisible, position ids reset per segment.
                  </div>
                </div>
                <div>
                  <BatchHeat
                    title="Shifted labels heatmap · batch × time (supervised targets and ignored positions)"
                    testId="batch-shifted-heatmap"
                    rows={bsz}
                    cols={L}
                    cellSize={heatCell}
                    renderCell={(r, c) => {
                      const mask = Number(preview.loss_mask?.[r]?.[c] ?? 0);
                      const target = Number(preview.shifted_target_ids?.[r]?.[c] ?? -1);
                      const label = Number(preview.labels?.[r]?.[c] ?? -100);
                      const reason = preview.examples?.[r]?.ignored_reasons?.[c] || "—";
                      let bg = "var(--surface-2)";
                      if (mask === 1) bg = "rgba(45, 85, 200, 0.78)";
                      else if (target >= 0) bg = "rgba(154, 91, 0, 0.68)";
                      return {
                        bg,
                        text: heatCell >= 13 ? (mask === 1 ? String(target) : (target >= 0 ? "×" : "")) : undefined,
                        title: `example ${r} t=${c} · shifted target ${target >= 0 ? target : "none"} · label ${label} · mask ${mask} · ${reason}`,
                      };
                    }}
                    legend={<span className="small faint">blue = supervised target · amber = shifted but masked (e.g. role mask) · light = no next token / padding</span>}
                  />
                  <div className="small faint" style={{ marginTop: 4 }}>
                    labels[t] = input_ids[t+1] only inside the same document/segment and when the target loss mask passes; otherwise −100. Total supervised: <b data-testid="batch-supervised-count-2">{intf(preview.supervised_count)}</b>.
                  </div>
                </div>
              </div>

              <div style={{ marginTop: 12 }}>
                <div className="label" style={{ marginBottom: 4 }}>Examples in this batch · click to inspect source → IDs → model input → target; Pin keeps a snapshot while stepping</div>
                <div className="row" style={{ flexWrap: "wrap", gap: 6 }} data-testid="batch-example-tabs">
                  {examples.map((ex: AnyRec, i: number) => (
                    <span key={i} className="row" style={{ gap: 3 }}>
                      <button type="button" className={`btn sm ${safePreviewIndex === i ? "primary" : ""}`} data-testid={`batch-example-tab-${i}`}
                        onClick={() => setPreviewIndex(i)}>
                        #{i} · {ex.row_ids?.join(", ")} · sup {intf(ex.supervised_count)}
                      </button>
                      <button type="button" className="btn sm ghost" data-testid={`batch-pin-${i}`} disabled={!!busy}
                        onClick={() => pinExample(i)} title="Pin this preview example in plan state">
                        Pin
                      </button>
                    </span>
                  ))}
                </div>
                {selectedExample && (
                  <div style={{ marginTop: 10 }}>
                    <ExampleInspector
                      example={selectedExample}
                      vocabUsed={preview.vocab_used || {}}
                      title={`Preview batch #${preview.batch_index} · example ${safePreviewIndex} · row(s) ${selectedExample.row_ids?.join(", ")}`}
                      testId="batch-example-inspector"
                    />
                  </div>
                )}
              </div>
            </Card>

            <div className="grid2" style={{ marginTop: 14, alignItems: "start" }}>
              <Card title="Lookahead · rollover, remainder & epoch boundaries" hint="simulated from a copy of the sampler state; preview is first">
                <div className="scroll-x">
                  <table className="t" data-testid="batch-lookahead">
                    <thead>
                      <tr><th>batch</th><th>epoch</th><th>shape</th><th>supervised</th><th>budget after</th><th>boundaries</th><th>row ids</th></tr>
                    </thead>
                    <tbody>
                      {(plan.lookahead || []).map((lb: AnyRec, i: number) => (
                        <tr key={`${lb.batch_index}-${i}`} data-testid={`batch-lookahead-row-${i}`}>
                          <td className="num">#{lb.batch_index}</td>
                          <td className="num">{lb.epoch}{lb.starts_epoch ? " (start)" : ""}</td>
                          <td className="mono">{lb.shape?.[0]}×{lb.shape?.[1]}</td>
                          <td className="num">{intf(lb.supervised_count)}</td>
                          <td className="num">{intf(lb.effective_token_budget)}</td>
                          <td>
                            {lb.partial && <span className="pill warn" style={{ marginRight: 3 }}>partial</span>}
                            {lb.ends_epoch && <span className="pill accent">epoch boundary</span>}
                            {!lb.partial && !lb.ends_epoch && <span className="faint">—</span>}
                          </td>
                          <td className="mono small">{(lb.row_ids || []).map((rr: string[]) => rr.join("+")).join(" | ")}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div className="small faint" style={{ marginTop: 6 }}>
                  preview rollover: {preview.ends_epoch ? `yes — after this batch the cursor rolls to epoch ${preview.epoch + 1}` : "no — stays in current epoch"} ·
                  remainder: {preview.partial ? `${preview.shape_full[0] - preview.shape[0]} example slot(s) unfilled before epoch boundary` : "none in this batch"} ·
                  derived projection after preview: batches stepped {intf(plan.preview_effect?.cursor_after_preview?.batches_stepped)}, supervised tokens {intf(plan.preview_effect?.cursor_after_preview?.supervised_tokens)}.
                </div>
                <div className="small faint" style={{ marginTop: 4 }}>stored cursor does not advance on preview: batches stepped {intf(plan.cursor?.batches_stepped)} · supervised budget {intf(plan.cursor?.supervised_tokens)}.</div>
              </Card>

              <Card title="Serialized sampler position & generator states" hint="owner-private JSON state; restored plans reproduce the identical next batch">
                <div className="small" data-testid="batch-sampler-panel">
                  <div><b>sampler</b> {plan.sampler?.mode} · epoch {plan.sampler?.epoch} · position {plan.sampler?.position}/{plan.sampler?.draws_per_epoch} · pending_row {plan.sampler?.pending_row ? JSON.stringify(plan.sampler.pending_row) : "none"}</div>
                  <div className="faint">order: <span className="mono">{plan.sampler?.order ? plan.sampler.order.join(", ") : "(weighted draw sequence from generator)"}</span></div>
                  <div className="faint">pending piece: <span className="mono">{plan.sampler?.pending_piece ? JSON.stringify(plan.sampler.pending_piece) : "none"}</span> · open slot: <span className="mono">{JSON.stringify(plan.sampler?.open_slot || [])}</span></div>
                  <div style={{ marginTop: 4 }}><b>generators</b> {Object.entries(plan.generators || {}).map(([k, v]: [string, any]) => (
                    <span key={k} className="pill mono" style={{ marginRight: 4 }} data-testid={`batch-generator-${k}`}>{k}: {v?.algo || "?"} {String(v?.state ?? "")}</span>
                  ))}</div>
                  <div style={{ marginTop: 4 }}><b>cursor</b> batches {intf(plan.cursor?.batches_stepped)} · examples {intf(plan.cursor?.examples_consumed)} · supervised tokens {intf(plan.cursor?.supervised_tokens)} · input tokens {intf(plan.cursor?.input_tokens)} · padding {intf(plan.cursor?.padding_tokens)} · batch_in_epoch {intf(plan.cursor?.batch_in_epoch)}</div>
                  <div className="faint" style={{ marginTop: 4 }}>state JSON: workspace/batch/plans/{plan.plan_id}/state.json · mode 0700 dir / 0600 file · rechecked against dataset revision + train fingerprint + tokenizer fingerprint before each action.</div>
                  {lastStep && (
                    <div className="small" style={{ marginTop: 6 }}>
                      <b>Last stepped batch</b> #{lastStep.batch_index}: {lastStep.labels?.[0]?.slice(0, 12)?.join(" ") || "—"}… (full batch returned by the step response; see notice for counts).
                    </div>
                  )}
                </div>
              </Card>
            </div>
          </>
        )}

        {pinned && (
          <Card title={`Pinned example · batch #${pinned.batch_index} (epoch ${pinned.batch_epoch}) · pinned at plan rev ${pinned.pinned_at_revision}`}
            hint="stored snapshot in owner-private plan state; stays fixed while the cursor steps" style={{ marginTop: 14 }}>
            <div data-testid="batch-pinned-panel">
              {pinned.stale && (
                <div className="small" style={{ color: "var(--danger)", marginBottom: 6 }}>
                  pinned snapshot is stale relative to the current dataset/tokenizer: {pinned.stale_reasons?.map((r: AnyRec) => r.reason || r.code).join(", ") || "binding changed"}
                </div>
              )}
              <ExampleInspector
                example={pinned.example}
                vocabUsed={pinned.vocab_used || {}}
                title={`Pinned example #${pinned.example_index} · row(s) ${pinned.example?.row_ids?.join(", ")}`}
                testId="batch-pinned-inspector"
              />
            </div>
          </Card>
        )}
      </Card>
    </div>
  );
}

function preview_effectText(plan: AnyRec): string {
  const e = plan?.preview_effect;
  if (!e) return "—";
  return e.partial ? `partial (${e.remainder_examples_in_batch} unfilled)` : "full";
}
