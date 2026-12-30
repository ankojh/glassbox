import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { Card, ErrorBox, Field, Loading, Seg } from "../components/ui";
import { Info } from "../components/Info";
import { NeighborhoodPlot } from "./NeighborhoodPlot";
import "./retrieval.css";

type AnyRec = Record<string, any>;

function errText(e: any): string {
  const err = e?.data?.error || e?.error;
  if (!err) return String(e?.message || e || "request failed");
  const d = err?.details || {};
  const reason = d.reason ? ` (${d.reason})` : "";
  const inv = d.invalidation?.reason ? ` · invalidated: ${d.invalidation.reason}` : "";
  const field = d.field ? ` @ ${d.field}` : "";
  return `${err.code || "error"}${reason}${field}${inv}: ${err.message || e?.data?.detail || "request failed"}`;
}

function numf(v: any, digits = 4): string {
  if (v === null || v === undefined) return "—";
  const n = Number(v);
  if (!Number.isFinite(n)) return String(v);
  if (n === 0) return "0";
  const a = Math.abs(n);
  if (a >= 1e5 || a < 1e-4) return n.toExponential(Math.max(2, digits - 2));
  return Number(n.toPrecision(digits)).toString();
}

function probf(v: any): string {
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  return `${(n * 100).toFixed(2)}%`;
}

function shortId(v: any, n = 18): string {
  const s = String(v ?? "");
  return s.length > n ? `${s.slice(0, n)}…` : s || "—";
}

function Pill({ children, tone, testid, title }: { children: React.ReactNode; tone?: string; testid?: string; title?: string }) {
  return <span className={`pill${tone ? ` ${tone}` : ""}`} data-testid={testid} title={title}>{children}</span>;
}

function chunkText(chunk: AnyRec): string {
  return String(chunk?.text ?? "");
}

function ChunkExcerpt({ chunk }: { chunk: AnyRec }) {
  const t = chunkText(chunk);
  const shown = t.length > 170 ? `${t.slice(0, 170)}…` : t;
  return <span className="mono retr-excerpt">{shown}</span>;
}

type RankRow = AnyRec;

function RankingPanel({
  title,
  panel,
  testid,
  method,
  onSelectChunk,
  selectedChunkId,
}: {
  title: React.ReactNode;
  panel: AnyRec | null | undefined;
  testid: string;
  method: "lexical" | "embedding";
  onSelectChunk: (cid: string) => void;
  selectedChunkId: string | null;
}) {
  if (!panel) {
    return (
      <div className="retr-panel" data-testid={testid}>
        <div className="label">{title}</div>
        <div className="small faint">Retrieve a query to compute the {method} ranking.</div>
      </div>
    );
  }
  const rows: RankRow[] = panel.ranking || [];
  const tieGroups: AnyRec[] = panel.tie_groups || [];
  return (
    <div className="retr-panel" data-testid={testid} data-method={method}>
      <div className="label-row" style={{ justifyContent: "space-between" }}>
        <span className="label">{title}</span>
        <span className="faint small">top-k {panel.top_k} · threshold ≥ {numf(panel.min_score, 4)} · passed {panel.threshold_passed_count}/{panel.total_chunks}</span>
      </div>
      <div className="small faint" style={{ marginBottom: 4 }}>
        {panel.similarity} · range [{panel.range?.[0]}, {panel.range?.[1]}] · tie-break: score desc, chunk id asc
      </div>
      {method === "lexical" && (
        <div className="small faint" style={{ marginBottom: 4 }}>
          query terms: {(panel.query_terms || []).length ? (panel.query_terms || []).slice(0, 8).map((t: AnyRec) => `${t.term}(tf ${t.query_tf}, idf ${numf(t.idf, 3)})`).join(", ") : "none"} · query norm {numf(panel.query_norm, 4)}
        </div>
      )}
      {method === "embedding" && (
        <div className="small faint" style={{ marginBottom: 4 }}>
          pooling <b>{panel.pooling}</b> · dim {panel.embedding_dimension} · query tokens {panel.query_token_count} · query norm {numf(panel.query_norm, 4)}
        </div>
      )}
      {tieGroups.length > 0 && (
        <div className="small warn" style={{ marginBottom: 4 }} data-testid={`${testid}-ties`}>
          {tieGroups.length} equal-score tie group(s): {tieGroups.slice(0, 3).map((g) => `${g.chunk_ids.join(" = ")} @ ${numf(g.score, 5)}`).join(" · ")}
        </div>
      )}
      <div style={{ overflowX: "auto", maxHeight: 280, overflowY: "auto" }}>
        <table className="t small">
          <thead>
            <tr><th>#</th><th>chunk</th><th>source / offsets</th><th style={{ textAlign: "right" }}>score</th><th>transparent terms</th></tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr
                key={r.chunk_id}
                data-testid={`${testid}-row-${r.chunk_id}`}
                className={selectedChunkId === r.chunk_id ? "retr-row-sel" : undefined}
                onClick={() => onSelectChunk(r.chunk_id)}
                style={{ cursor: "pointer" }}
              >
                <td className="num">{r.rank}</td>
                <td className="mono" title={chunkText(r)}>{r.chunk_id}</td>
                <td className="small">{r.source}<br /><span className="faint">chars [{r.char_offsets?.[0]}, {r.char_offsets?.[1]})</span></td>
                <td className="num" style={{ textAlign: "right" }}>
                  {numf(r.score, 5)}<br /><span className="faint">dot {numf(r.dot, 4)}</span>
                </td>
                <td className="small">
                  {method === "lexical" ? (
                    <>
                      qnorm {numf(r.query_norm, 3)} · cnorm {numf(r.chunk_norm, 3)} · terms {r.matched_term_count}
                      {(r.matched_terms || []).length > 0 && (
                        <div className="faint mono">
                          {(r.matched_terms || []).slice(0, 3).map((m: AnyRec) => `${m.term}:${m.query_weight.toFixed(2)}×${m.chunk_weight.toFixed(2)}`).join(" ")}
                        </div>
                      )}
                    </>
                  ) : (
                    <>
                      qnorm {numf(r.query_norm, 3)} · cnorm {numf(r.chunk_norm, 3)} · pool {r.pooling}
                    </>
                  )}
                </td>
              </tr>
            ))}
            {rows.length === 0 && (
              <tr><td colSpan={5} className="faint">no chunks passed the threshold{panel.total_chunks === 0 ? " (empty corpus)" : ""}</td></tr>
            )}
          </tbody>
        </table>
      </div>
      <details className="small" style={{ marginTop: 6 }}>
        <summary>formula & raw components</summary>
        <div className="mono" style={{ whiteSpace: "pre-wrap" }}>{panel.formula}</div>
        <div className="faint" style={{ marginTop: 4 }}>ranking rows expose score, dot, query/chunk norms and matched-term weights; scores are computed in Python/PyTorch.</div>
      </details>
    </div>
  );
}

function AttentionPanel({ attention }: { attention: AnyRec | null | undefined }) {
  if (!attention) {
    return <div className="small faint" data-testid="retrieval-attention-result">Select a chunk in the plot or list and press “Measure selected source→attention links” after building the prompt (and entering a target).</div>;
  }
  const links = attention.selected_links;
  return (
    <div className="col" style={{ gap: 8 }} data-testid="retrieval-attention-result">
      <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
        <Pill>attention links</Pill>
        <Pill>selected <span className="mono">{attention.selected_chunk_id ?? "—"}</span></Pill>
        <Pill tone={attention.selected_in_prompt ? "ok" : "warn"} testid="retrieval-attention-in-prompt">
          {attention.selected_in_prompt ? "in submitted prompt" : "not in prompt"}
        </Pill>
        <Pill>target <span className="mono">{JSON.stringify(attention.target_text)}</span></Pill>
        <Pill>query positions {JSON.stringify(attention.query_positions)}</Pill>
        <Pill>layers captured {attention.capture?.layers_captured}</Pill>
      </div>
      {!attention.selected_in_prompt ? (
        <div className="small warn" data-testid="retrieval-attention-not-in-prompt">
          {attention.selected_reason === "no_chunks_in_prompt"
            ? "No chunk is included in the submitted prompt, so there are no source keys to link."
            : `Selected chunk ${attention.selected_chunk_id} is not included in the submitted prompt; no source-to-attention links were computed.`}
        </div>
      ) : links ? (
        <>
          <div className="small">
            <b>{links.source}</b> chars [{links.char_offsets?.[0]}, {links.char_offsets?.[1]}] · source keys {links.source_key_count} ({links.source_key_source}) · mean mass <b className="num">{numf(links.mean_mass, 6)}</b> · fraction of prompt attention <b className="num">{numf(links.mean_fraction_of_prompt_attention, 6)}</b> · max head mass <b className="num">{numf(links.max_head_mass, 6)}</b>
          </div>
          <div className="retr-grid2">
            <div>
              <span className="label">Top layer / head links</span>
              <div className="scroll-x"><table className="t small" data-testid="retrieval-attention-heads">
                <thead><tr><th>layer</th><th>head</th><th style={{ textAlign: "right" }}>mean mass</th><th style={{ textAlign: "right" }}>prompt fraction</th></tr></thead>
                <tbody>
                  {(links.top_heads || []).map((h: AnyRec, i: number) => (
                    <tr key={`${h.capture_index}-${h.layer}-${h.head}-${i}`}>
                      <td className="num">{h.layer}</td><td className="num">{h.head}</td>
                      <td className="num" style={{ textAlign: "right" }}>{numf(h.mean_mass, 6)}</td>
                      <td className="num" style={{ textAlign: "right" }}>{numf(h.fraction_of_prompt_attention, 6)}</td>
                    </tr>
                  ))}
                </tbody>
              </table></div>
            </div>
            <div>
              <span className="label">Top source key tokens</span>
              <div className="scroll-x"><table className="t small" data-testid="retrieval-attention-keys">
                <thead><tr><th>key</th><th>token in prompt</th><th style={{ textAlign: "right" }}>mean mass</th><th style={{ textAlign: "right" }}>source share</th></tr></thead>
                <tbody>
                  {(links.top_keys || []).map((k: AnyRec) => (
                    <tr key={k.key_index}>
                      <td className="num">{k.key_index}</td>
                      <td className="mono">{JSON.stringify(k.text ?? k.piece ?? "")}<br /><span className="faint">chars [{k.prompt_char_offsets?.[0]}, {k.prompt_char_offsets?.[1]})</span></td>
                      <td className="num" style={{ textAlign: "right" }}>{numf(k.mean_mass, 6)}</td>
                      <td className="num" style={{ textAlign: "right" }}>{numf(k.fraction_of_selected_source_mass, 4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table></div>
            </div>
          </div>
        </>
      ) : null}
      <div>
        <span className="label">Per-chunk attention mass (included prompt chunks)</span>
        <div className="scroll-x"><table className="t small" data-testid="retrieval-attention-chunks">
          <thead><tr><th>chunk</th><th>source / offsets</th><th style={{ textAlign: "right" }}>mean mass</th><th style={{ textAlign: "right" }}>prompt fraction</th><th>selected</th></tr></thead>
          <tbody>
            {(attention.per_chunk || []).map((c: AnyRec) => (
              <tr key={c.chunk_id} className={c.selected ? "retr-row-sel" : undefined}>
                <td className="mono">{c.chunk_id}</td>
                <td className="small">{c.source} · [{c.char_offsets?.[0]}, {c.char_offsets?.[1]})</td>
                <td className="num" style={{ textAlign: "right" }}>{numf(c.mean_mass, 6)}</td>
                <td className="num" style={{ textAlign: "right" }}>{numf(c.fraction_of_prompt_attention, 6)}</td>
                <td>{c.selected ? "yes" : ""}</td>
              </tr>
            ))}
            {(attention.per_chunk || []).length === 0 && <tr><td colSpan={5} className="faint">no chunks in submitted prompt</td></tr>}
          </tbody>
        </table></div>
      </div>
      <div className="small faint">
        {links?.formula || "captured attention pattern rows from the real model forward; masked future keys have zero weight"}
      </div>
      <div className="small faint">Attention mass is a derived read-out of where the model allocated attention to prompt positions; it does not prove the document supports an answer or constitutes a verified citation.</div>
    </div>
  );
}

export function RetrievalWorkbench() {
  const [data, setData] = useState<AnyRec | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [selectedFiles, setSelectedFiles] = useState<string[]>([]);
  const [chunkLength, setChunkLength] = useState(160);
  const [overlap, setOverlap] = useState(32);
  const [pooling, setPooling] = useState("mean");
  const [uploadName, setUploadName] = useState("notes.txt");
  const [uploadText, setUploadText] = useState("The Eiffel Tower is in Paris, the capital of France.\nThe Pacific Ocean is the deepest ocean on Earth.");
  const [question, setQuestion] = useState("Where is the Eiffel Tower?");
  const [method, setMethod] = useState<"lexical" | "embedding">("lexical");
  const [topK, setTopK] = useState(5);
  const [minScore, setMinScore] = useState(0);
  const [maxPromptTokens, setMaxPromptTokens] = useState(256);
  const [includedIds, setIncludedIds] = useState<string[]>([]);
  const [excludedIds, setExcludedIds] = useState<string[]>([]);
  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(null);
  const [target, setTarget] = useState(" Paris");
  const [maxNewTokens, setMaxNewTokens] = useState(16); // The bundled example says its answer after the sixth token.
  const [genMode, setGenMode] = useState<"greedy" | "sample">("greedy");
  const [temperature, setTemperature] = useState(0.7);
  const [seed, setSeed] = useState(42);
  const lastIndexId = useRef<string | null>(null);

  const available = !!data?.available;
  const files: AnyRec[] = Array.isArray(data?.workspace_files) ? data.workspace_files : [];
  const index: AnyRec | null = data?.index || null;
  const chunks: AnyRec[] = Array.isArray(index?.chunks) ? index.chunks : [];
  const chunkById: Map<string, AnyRec> = useMemo(() => new Map<string, AnyRec>(chunks.map((c) => [String(c.chunk_id), c as AnyRec])), [chunks]);
  const retrieval: AnyRec | null = data?.retrieval || null;
  const prompt: AnyRec | null = data?.prompt || null;
  const generation: AnyRec | null = data?.generation || null;
  const attention: AnyRec | null = data?.attention || null;
  const targetMeasurement: AnyRec | null = data?.target_measurement || generation?.target_measurement || null;
  const limits = data?.limits || {};

  const refreshState = useCallback(async (preferSelected?: string[]) => {
    const d = await api.get<AnyRec>("/retrieval/state");
    setData(d);
    return d;
  }, []);

  useEffect(() => {
    refreshState().catch((e) => setError(errText(e)));
  }, [refreshState]);

  // When a different index arrives, synchronize local selection with any server-side prompt or clear it.
  useEffect(() => {
    const id = index?.index_id ?? null;
    if (id === lastIndexId.current) return;
    lastIndexId.current = id;
    if (!id) {
      setIncludedIds([]);
      setExcludedIds([]);
      setSelectedChunkId(null);
      return;
    }
    if (prompt && prompt.index_version === index?.index_version) {
      setIncludedIds(Array.isArray(prompt.requested_chunk_ids) ? prompt.requested_chunk_ids : (prompt.included_chunk_ids || []));
      setExcludedIds(Array.isArray(prompt.excluded_chunk_ids) ? prompt.excluded_chunk_ids : []);
      setSelectedChunkId(prompt.selected_chunk_id ?? data?.selected_chunk_id ?? null);
    } else {
      setIncludedIds([]);
      setExcludedIds([]);
      setSelectedChunkId(null);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [index?.index_id, index?.index_version]);

  useEffect(() => {
    if (selectedChunkId && index && !chunkById.has(selectedChunkId)) setSelectedChunkId(null);
  }, [index, chunkById, selectedChunkId]);

  const busyRun = useCallback(async (name: string, fn: () => Promise<void>) => {
    setBusy(name);
    setError(null);
    setNotice(null);
    try {
      await fn();
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  }, []);

  const refresh = () => busyRun("refresh", async () => {
    await refreshState();
    setNotice("Refreshed retrieval state.");
  });

  const resetAll = () => busyRun("reset", async () => {
    const res = await api.post<AnyRec>("/retrieval/reset", {});
    setData(res);
    setIncludedIds([]);
    setExcludedIds([]);
    setSelectedChunkId(null);
    lastIndexId.current = null;
    setNotice("Cleared the retrieval workbench state.");
  });

  const uploadDoc = () => busyRun("upload", async () => {
    if (!uploadName.trim()) throw new Error("document name is required");
    if (!uploadText.trim()) throw new Error("document text is required");
    const saved = await api.post<AnyRec>("/files", {
      name: uploadName.trim(),
      content_text: uploadText,
      content_type: "text/plain",
    });
    setSelectedFiles((prev) => (prev.includes(saved.file_id) ? prev : [...prev, saved.file_id]));
    await refreshState();
    setNotice(`Saved workspace file ${saved.name} (${saved.file_id}) and ticked it for indexing.`);
  });

  const toggleFile = (fileId: string) => {
    setSelectedFiles((prev) => (prev.includes(fileId) ? prev.filter((x) => x !== fileId) : [...prev, fileId]));
  };

  const buildIndex = () => busyRun("index", async () => {
    const res = await api.post<AnyRec>("/retrieval/index", {
      file_ids: selectedFiles,
      chunk_length: chunkLength,
      overlap,
      pooling,
    });
    setData(res);
    lastIndexId.current = res.index?.index_id ?? null;
    setIncludedIds([]);
    setExcludedIds([]);
    setSelectedChunkId(null);
    setNotice(`Built ${res.index?.index_id}: ${res.index?.chunk_count} chunk(s) from ${res.index?.document_count} selected document(s), pooling ${res.index?.pooling}.`);
  });

  const retrieve = () => busyRun("retrieve", async () => {
    const res = await api.post<AnyRec>("/retrieval/retrieve", {
      query: question,
      method,
      top_k: topK,
      min_score: minScore,
    });
    setData(res);
    const inc: string[] = Array.isArray(res.retrieval?.active_ranking_chunk_ids) ? res.retrieval.active_ranking_chunk_ids : [];
    setIncludedIds(inc);
    setExcludedIds([]);
    setSelectedChunkId(inc[0] ?? null);
    const pr = await api.post<AnyRec>("/retrieval/prompt", {
      question,
      included_chunk_ids: inc,
      excluded_chunk_ids: [],
      max_prompt_tokens: maxPromptTokens,
      selected_chunk_id: inc[0] ?? undefined,
    });
    setData(pr);
    setIncludedIds(Array.isArray(pr.prompt?.requested_chunk_ids) ? pr.prompt.requested_chunk_ids : inc);
    setSelectedChunkId(pr.prompt?.selected_chunk_id ?? inc[0] ?? null);
    setNotice(`Retrieved and built exact prompt: ${pr.prompt?.token_count ?? 0}/${pr.prompt?.effective_budget ?? maxPromptTokens} tokens, ${pr.prompt?.included_chunk_ids?.length ?? 0} chunk(s) included${pr.prompt?.truncated ? " (tail truncated)" : ""}.`);
  });

  const buildPrompt = async (nextIncluded: string[], nextExcluded: string[], selected?: string | null) => {
    const chosen = selected === undefined ? selectedChunkId : selected;
    const res = await api.post<AnyRec>("/retrieval/prompt", {
      question,
      included_chunk_ids: nextIncluded,
      excluded_chunk_ids: nextExcluded,
      max_prompt_tokens: maxPromptTokens,
      selected_chunk_id: chosen ?? undefined,
    });
    setData(res);
    setIncludedIds(Array.isArray(res.prompt?.requested_chunk_ids) ? res.prompt.requested_chunk_ids : nextIncluded);
    setExcludedIds(nextExcluded);
    setSelectedChunkId(res.prompt?.selected_chunk_id ?? chosen ?? null);
    return res;
  };

  const applyPromptChange = (nextIncluded: string[], nextExcluded: string[], selected?: string | null) => busyRun("prompt", async () => {
    const res = await buildPrompt(nextIncluded, nextExcluded, selected);
    setNotice(`Updated exact prompt: ${res.prompt?.token_count ?? 0} tokens, ${res.prompt?.included_chunk_ids?.length ?? 0} chunk(s) included${res.prompt?.truncated ? `, ${res.prompt?.dropped_chunk_ids?.length ?? 0} dropped by budget` : ""}.`);
  });

  const includeChunk = (cid: string) => {
    if (includedIds.includes(cid)) return;
    const nextInc = [...includedIds, cid];
    const nextExc = excludedIds.filter((x) => x !== cid);
    void applyPromptChange(nextInc, nextExc);
  };

  const excludeChunk = (cid: string) => {
    const nextInc = includedIds.filter((x) => x !== cid);
    const nextExc = excludedIds.includes(cid) ? excludedIds : [...excludedIds, cid];
    void applyPromptChange(nextInc, nextExc);
  };

  const moveChunk = (idx: number, delta: number) => {
    const j = idx + delta;
    if (j < 0 || j >= includedIds.length) return;
    const next = [...includedIds];
    [next[idx], next[j]] = [next[j], next[idx]];
    void applyPromptChange(next, excludedIds);
  };

  const selectChunk = (cid: string) => {
    setSelectedChunkId(cid);
  };

  const rebuildPrompt = () => busyRun("prompt", async () => {
    const res = await buildPrompt(includedIds, excludedIds, selectedChunkId);
    setNotice(`Rebuilt exact prompt: ${res.prompt?.token_count ?? 0} tokens${res.prompt?.truncated ? ", truncated by token budget" : ""}.`);
  });

  const generatePair = () => busyRun("generate", async () => {
    const body: AnyRec = {
      max_new_tokens: maxNewTokens,
      mode: genMode,
      temperature,
      seed,
    };
    if (target.trim()) body.target = target;
    const res = await api.post<AnyRec>("/retrieval/generate", body);
    setData(res);
    setSelectedChunkId((prev) => prev ?? res.selected_chunk_id ?? res.prompt?.selected_chunk_id ?? null);
    const tm = res.generation?.target_measurement;
    setNotice(`Paired generation complete: with-context ${res.generation?.with_context?.generated_token_count ?? 0} token(s), without-context ${res.generation?.without_context?.generated_token_count ?? 0} token(s)${tm ? `; target Δ logprob ${numf(tm.delta_logprob_sum, 5)}` : ""}.`);
  });

  const scoreTarget = () => busyRun("score", async () => {
    const res = await api.post<AnyRec>("/retrieval/score", { target });
    setData(res);
    setNotice(`Measured target score change: Δ sum logprob ${numf(res.target_measurement?.delta_logprob_sum, 5)}.`);
  });

  const measureAttention = () => busyRun("attention", async () => {
    const body: AnyRec = { target };
    if (selectedChunkId) body.chunk_id = selectedChunkId;
    const res = await api.post<AnyRec>("/retrieval/attention", body);
    setData(res);
    const a = res.attention;
    setNotice(a?.selected_in_prompt
      ? `Measured selected source ${a.selected_chunk_id} → attention links (${a.capture?.layers_captured ?? 0} layers captured).`
      : `Selected chunk ${a?.selected_chunk_id ?? "—"} is not included in the submitted prompt; no source-to-attention links computed.`);
  });

  if (!data) {
    return <Card title="Retrieve local documents into a prompt" info="retrieval"><div className="small faint">Loading retrieval workbench…</div></Card>;
  }
  if (!available) {
    return (
      <Card title="Retrieve local documents into a prompt" info="retrieval">
        <div className="small warn" data-testid="retrieval-unavailable">
          Unavailable: {data.reason || "model not loaded"}. Load a compatible local model first; retrieval state is bound to the active model revision. Workspace files remain in the private owner store.
        </div>
        {data.invalidated && (
          <div className="small faint" style={{ marginTop: 6 }} data-testid="retrieval-invalidated">
            Previous retrieval state invalidated: <b>{data.invalidated.reason}</b>
            {data.invalidated.previous?.index_id ? ` (index ${data.invalidated.previous.index_id}, version ${data.invalidated.previous.index_version})` : ""}
          </div>
        )}
      </Card>
    );
  }

  const includedSet = new Set(includedIds);
  const excludedSet = new Set(excludedIds);
  const promptIncludedSet = new Set<string>(prompt?.included_chunk_ids || []);
  const droppedSet = new Set<string>(prompt?.dropped_chunk_ids || []);
  const activeRanking = retrieval ? (method === "embedding" ? retrieval.embedding : retrieval.lexical) : null;
  const activeScores: Record<string, number> = {};
  for (const r of (activeRanking?.ranking || [])) activeScores[r.chunk_id] = Number(r.score);
  const selectedChunk: AnyRec | null = selectedChunkId ? (chunkById.get(selectedChunkId) ?? null) : null;
  const omittedChunks = chunks.filter((c) => !includedSet.has(c.chunk_id));
  const enrichedSelected: AnyRec | null = selectedChunk
    ? {
        ...selectedChunk,
        lexical_score: retrieval?.lexical?.ranking?.find((r: AnyRec) => r.chunk_id === selectedChunk.chunk_id)?.score,
        embedding_score: retrieval?.embedding?.ranking?.find((r: AnyRec) => r.chunk_id === selectedChunk.chunk_id)?.score,
      }
    : null;

  return (
    <div className="retr-workbench" data-testid="retrieval-workbench" data-index-version={index?.index_version ?? ""} data-revision={data.revision}>
      <Card
        title="Retrieve local documents into a prompt"
        hint="ticket 54 · workspace-scoped index · compare lexical vs embedding rankings · paired with/without context · source attention links"
        info="retrieval"
        actions={
          <>
            <button type="button" className="btn sm ghost" disabled={!!busy} onClick={() => void refresh()} data-testid="retrieval-refresh">Refresh</button>
            <button type="button" className="btn sm" disabled={!!busy} onClick={() => void resetAll()} data-testid="retrieval-reset">Clear workbench</button>
          </>
        }
      >
        <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="retrieval-model">
          <Pill tone="accent">model {data.target?.model_id ?? data.model_id ?? "—"}</Pill>
          <Pill>model revision {data.target?.model_revision ?? data.model_revision}</Pill>
          <Pill>context limit {data.target?.context_limit ?? "—"}</Pill>
          <Pill>vocab {data.target?.vocab_size}</Pill>
          <Pill>embedding dim {data.target?.embedding_dimension}</Pill>
          <Pill tone="warn" testid="retrieval-not-citation-badge">retrieval ≠ verified citation</Pill>
          <Pill>document text = untrusted data</Pill>
          {index && <Pill testid="retrieval-index-version-pill">index {index.index_id} · v{index.index_version}</Pill>}
          {data.invalidated && <Pill tone="warn" testid="retrieval-invalidated-pill">invalidated: {data.invalidated.reason}</Pill>}
        </div>
        <ErrorBox error={error} />
        {notice && <p className="small" data-testid="retrieval-notice"><Pill tone="ok">ok</Pill> {notice}</p>}
        {busy && <Loading on label={`retrieval: ${busy}…`} />}
        <div className="small faint" style={{ marginTop: 6 }} data-testid="retrieval-labels">
          Authoritative: chunk offsets, token-embedding pooling, TF-IDF/embedding cosine, exact prompt tokenization, paired model forwards, target log-probabilities and captured attention patterns in Python/PyTorch. Derived: rankings, tie groups, PCA plot coordinates, escaping summaries and attention aggregates. Document text is untrusted JSON-escaped data; retrieval is not a verified citation.
        </div>
      </Card>

      {data.invalidated && (
        <Card title="Stale index invalidated" info="workspace_scope">
          <div className="small warn" data-testid="retrieval-invalidated">
            {data.invalidated.reason}
            {data.invalidated.previous?.index_id ? ` · previous index ${data.invalidated.previous.index_id} (version ${data.invalidated.previous.index_version})` : ""}
            {data.invalidated.file_ids?.length ? ` · files: ${data.invalidated.file_ids.join(", ")}` : ""}
            . Rebuild the index from currently selected workspace documents.
          </div>
        </Card>
      )}

      <Card
        title="1 · Choose local documents and build a versioned index"
        hint="only explicitly ticked workspace files are read; chunk length, overlap and pooling are editable"
        info="chunking"
      >
        <div className="col" style={{ gap: 8 }}>
          <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
            <span className="label">Workspace files ({files.length})</span>
            {files.length === 0 && <span className="small faint">No private workspace files yet — save a local text document below, or in Overview under “Your saved work”.</span>}
          </div>
          {files.length > 0 && (
            <div className="retr-file-list" data-testid="retrieval-file-list">
              {files.map((f) => (
                <label key={f.file_id} className="check small retr-file-row">
                  <input
                    type="checkbox"
                    checked={selectedFiles.includes(f.file_id)}
                    onChange={() => toggleFile(f.file_id)}
                    data-testid={`retrieval-file-${f.file_id}`}
                    aria-label={`Select workspace file ${f.name}`}
                  />
                  <span className="mono">{f.name}</span>
                  <span className="faint">{f.size} bytes · {f.file_id}</span>
                  {f.expires_at != null && <span className="faint">· expires {new Date(Number(f.expires_at) * 1000).toLocaleTimeString()}</span>}
                </label>
              ))}
            </div>
          )}
          <div className="retr-upload-row">
            <input className="input" aria-label="New local document name" data-testid="retrieval-upload-name" value={uploadName} onChange={(e) => setUploadName(e.target.value)} placeholder="notes.txt" />
            <textarea className="input mono" rows={2} aria-label="New local document text" data-testid="retrieval-upload-text" value={uploadText} onChange={(e) => setUploadText(e.target.value)} />
            <button type="button" className="btn sm primary" disabled={!!busy} onClick={() => void uploadDoc()} data-testid="retrieval-upload-submit">Save local document</button>
          </div>
          <div className="retr-params-row">
            <Field label={`chunk length (${limits.min_chunk_length}–${limits.max_chunk_length} chars)`} info="chunking">
              <input className="input num" type="number" min={limits.min_chunk_length ?? 16} max={limits.max_chunk_length ?? 800} value={chunkLength} onChange={(e) => setChunkLength(Math.max(1, parseInt(e.target.value) || 1))} aria-label="Chunk length characters" data-testid="retrieval-chunk-length" />
            </Field>
            <Field label="overlap (chars)" info="chunking">
              <input className="input num" type="number" min={0} max={Math.max(0, chunkLength - 1)} value={overlap} onChange={(e) => setOverlap(Math.max(0, parseInt(e.target.value) || 0))} aria-label="Chunk overlap characters" data-testid="retrieval-overlap" />
            </Field>
            <Field label="pooling" info="pooling">
              <select className="input" value={pooling} onChange={(e) => setPooling(e.target.value)} aria-label="Embedding pooling" data-testid="retrieval-pooling">
                {(limits.poolings || ["mean", "max", "first", "last"]).map((p: string) => <option key={p} value={p}>{p}</option>)}
              </select>
            </Field>
            <button type="button" className="btn sm primary" disabled={!!busy || selectedFiles.length > (limits.max_documents ?? 12)} onClick={() => void buildIndex()} data-testid="retrieval-index-build">
              {index ? "Rebuild index" : "Build index"} ({selectedFiles.length} selected)
            </button>
          </div>
          {selectedFiles.length === 0 && <div className="small faint">Tick one or more files (or explicitly build an empty index with 0 files) — an empty corpus is allowed and produces 0 chunks.</div>}
          {index && (
            <div className="small" data-testid="retrieval-index-summary">
              <b>index</b> <span className="mono">{index.index_id}</span> · version {index.index_version} · {index.chunk_count} chunk(s) · {index.document_count} document(s) · chunk length {index.chunk_parameters?.chunk_length}, overlap {index.chunk_parameters?.overlap}, stride {index.chunk_parameters?.stride}, pooling <b>{index.pooling}</b>
              {index.empty_corpus && <span className="warn"> · empty corpus</span>}
              <div className="faint">scope {index.workspace_id} · model revision {index.binding?.model_revision} · binding weights {shortId(index.binding?.weights_fingerprint, 16)} · tokenizer {shortId(index.binding?.tokenizer_fingerprint, 16)}</div>
              <div className="faint">selected files: {index.selected_file_ids?.length ? index.selected_file_ids.join(", ") : "none"}</div>
            </div>
          )}
        </div>
      </Card>

      <Card
        title="2 · Compare lexical and embedding retrieval"
        hint="same query, transparent similarity, threshold and top-k"
        info="lexical_retrieval"
      >
        <div className="col" style={{ gap: 8 }}>
          <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
            <label className="small" style={{ flex: "1 1 280px" }}>Question / query
              <input className="input" value={question} onChange={(e) => setQuestion(e.target.value)} aria-label="Retrieval question" data-testid="retrieval-question" />
            </label>
          </div>
          <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
            <Seg
              value={method}
              onChange={setMethod}
              label="Active ranking method"
              options={[{ v: "lexical", l: "lexical" }, { v: "embedding", l: "embedding" }]}
            />
            <label className="small">top-k <input className="input num" type="number" min={limits.min_top_k ?? 1} max={limits.max_top_k ?? 20} value={topK} onChange={(e) => setTopK(Math.max(1, parseInt(e.target.value) || 1))} aria-label="Top-k" data-testid="retrieval-top-k" /></label>
            <label className="small">min score <input className="input num" type="number" step={0.01} min={-1} max={1} value={minScore} onChange={(e) => setMinScore(Number.isFinite(parseFloat(e.target.value)) ? parseFloat(e.target.value) : 0)} aria-label="Minimum similarity score" data-testid="retrieval-min-score" /></label>
            <button type="button" className="btn sm primary" disabled={!!busy || !index} onClick={() => void retrieve()} data-testid="retrieval-retrieve">Retrieve &amp; build prompt</button>
          </div>
          <div className="small faint">
            Active method <b>{method}</b> decides which ranking pre-fills the prompt; both rankings are always computed below for comparison. <Info term="embedding_retrieval" />
          </div>
          {retrieval && (
            <div className="small" data-testid="retrieval-summary">
              <Pill>query {JSON.stringify(retrieval.query)}</Pill>{" "}
              <Pill>active {retrieval.active_method}</Pill>{" "}
              <Pill>total chunks {retrieval.total_chunks}</Pill>{" "}
              <Pill>tie-break score desc, id asc</Pill>
              {retrieval.empty_corpus && <span className="warn"> · empty corpus: no chunks to rank</span>}
            </div>
          )}
          <div className="retr-grid2">
            <RankingPanel title={<>Lexical ranking <Info term="lexical_retrieval" /></>} panel={retrieval?.lexical} testid="retrieval-lexical-ranking" method="lexical" onSelectChunk={selectChunk} selectedChunkId={selectedChunkId} />
            <RankingPanel title={<>Embedding ranking <Info term="embedding_retrieval" /></>} panel={retrieval?.embedding} testid="retrieval-embedding-ranking" method="embedding" onSelectChunk={selectChunk} selectedChunkId={selectedChunkId} />
          </div>
        </div>
      </Card>

      <Card
        title="3 · Clickable chunk neighborhood plot"
        hint="2D PCA projection of pooled chunk embeddings — click a point to select a source chunk"
        info="embedding_retrieval"
      >
        <div className="col" style={{ gap: 8 }} data-testid="retrieval-neighborhood">
          <NeighborhoodPlot
            neighborhood={index?.neighborhood}
            chunks={chunks}
            includedIds={includedIds}
            excludedIds={excludedIds}
            selectedChunkId={selectedChunkId}
            onSelect={selectChunk}
            activeScores={activeScores}
          />
          <div className="small" data-testid="retrieval-selected-chunk">
            <b>Selected chunk:</b>{" "}
            {enrichedSelected ? (
              <>
                <span className="mono">{enrichedSelected.chunk_id}</span> · <b>{enrichedSelected.source}</b> · chars [{enrichedSelected.char_start}, {enrichedSelected.char_end}) · bytes [{enrichedSelected.byte_start}, {enrichedSelected.byte_end}) · {enrichedSelected.token_count} token(s) · vector norm {numf(enrichedSelected.vector_norm, 4)}
                {enrichedSelected.lexical_score !== undefined && <> · lexical score {numf(enrichedSelected.lexical_score, 5)}</>}
                {enrichedSelected.embedding_score !== undefined && <> · embedding score {numf(enrichedSelected.embedding_score, 5)}</>}
                <div className="mono retr-chunk-text" style={{ marginTop: 4, maxHeight: 120, overflow: "auto" }}>{enrichedSelected.text}</div>
                <div className="faint" style={{ marginTop: 2 }}>Document text is untrusted data (rendered as plain text).</div>
              </>
            ) : (
              <span className="faint">click a plot point or a chunk row to select a source chunk</span>
            )}
          </div>
        </div>
      </Card>

      <Card
        title="4 · Include, exclude, reorder chunks and inspect the exact serialized prompt"
        hint="only included chunks enter the prompt; untrusted document text is escaped as JSON data; over-budget tail chunks are dropped"
        info="untrusted_context"
      >
        <div className="col" style={{ gap: 10 }}>
          <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
            <label className="small">max prompt tokens <input className="input num" type="number" min={limits.min_prompt_tokens ?? 8} max={limits.max_prompt_tokens ?? 1024} value={maxPromptTokens} onChange={(e) => setMaxPromptTokens(Math.max(1, parseInt(e.target.value) || 1))} aria-label="Maximum prompt tokens" data-testid="retrieval-max-prompt-tokens" /></label>
            <button type="button" className="btn sm" disabled={!!busy || !index} onClick={() => void rebuildPrompt()} data-testid="retrieval-build-prompt">Build / rebuild exact prompt</button>
            <span className="small faint">editing include/exclude/reorder also rebuilds the prompt immediately.</span>
          </div>
          <div className="retr-grid2">
            <div data-testid="retrieval-included-list">
              <div className="label">Included order ({includedIds.length} requested · {prompt?.included_chunk_ids?.length ?? 0} in submitted prompt)</div>
              {includedIds.length === 0 && <div className="small faint">No chunks requested. Use “Include” below or “Retrieve &amp; build prompt” to fill the prompt.</div>}
              <div className="col" style={{ gap: 6, maxHeight: 320, overflowY: "auto" }}>
                {includedIds.map((cid, idx) => {
                  const c = chunkById.get(cid);
                  if (!c) return null;
                  const dropped = droppedSet.has(cid);
                  const inPrompt = promptIncludedSet.has(cid);
                  return (
                    <div key={cid} className={`retr-chunk-row${selectedChunkId === cid ? " sel" : ""}`} data-testid={`retrieval-included-${cid}`}>
                      <div className="row" style={{ gap: 4, flexWrap: "wrap" }}>
                        <span className="pill">{idx + 1}</span>
                        <button type="button" className="mono btn sm ghost" onClick={() => selectChunk(cid)} data-testid={`retrieval-select-${cid}`}>{cid}</button>
                        {inPrompt ? <Pill tone="ok">in prompt</Pill> : dropped ? <Pill tone="warn">dropped by token budget</Pill> : <Pill tone="warn">not in prompt</Pill>}
                        <span className="small faint">{c.source} · [{c.char_start}, {c.char_end}) · {c.token_count} tok</span>
                        <span className="spacer" />
                        <button type="button" className="btn sm ghost" disabled={!!busy || idx === 0} onClick={() => moveChunk(idx, -1)} aria-label={`Move ${cid} earlier`} data-testid={`retrieval-move-up-${cid}`}>↑</button>
                        <button type="button" className="btn sm ghost" disabled={!!busy || idx === includedIds.length - 1} onClick={() => moveChunk(idx, 1)} aria-label={`Move ${cid} later`} data-testid={`retrieval-move-down-${cid}`}>↓</button>
                        <button type="button" className="btn sm ghost" disabled={!!busy} onClick={() => excludeChunk(cid)} data-testid={`retrieval-exclude-${cid}`}>Exclude</button>
                      </div>
                      <ChunkExcerpt chunk={c} />
                    </div>
                  );
                })}
              </div>
            </div>
            <div data-testid="retrieval-omitted-list">
              <div className="label">Omitted / excluded chunks ({omittedChunks.length})</div>
              {omittedChunks.length === 0 && <div className="small faint">{chunks.length === 0 ? "No chunks in index." : "All indexed chunks are in the requested list."}</div>}
              <div className="col" style={{ gap: 6, maxHeight: 320, overflowY: "auto" }}>
                {omittedChunks.map((c) => {
                  const cid = c.chunk_id;
                  return (
                    <div key={cid} className={`retr-chunk-row${selectedChunkId === cid ? " sel" : ""}`} data-testid={`retrieval-omitted-${cid}`}>
                      <div className="row" style={{ gap: 4, flexWrap: "wrap" }}>
                        <button type="button" className="mono btn sm ghost" onClick={() => selectChunk(cid)} data-testid={`retrieval-select-omitted-${cid}`}>{cid}</button>
                        {excludedSet.has(cid) && <Pill tone="warn">excluded</Pill>}
                        <span className="small faint">{c.source} · [{c.char_start}, {c.char_end}) · {c.token_count} tok</span>
                        <span className="spacer" />
                        <button type="button" className="btn sm" disabled={!!busy} onClick={() => includeChunk(cid)} data-testid={`retrieval-include-${cid}`}>Include</button>
                      </div>
                      <ChunkExcerpt chunk={c} />
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
          {prompt ? (
            <div className="col" style={{ gap: 6 }} data-testid="retrieval-prompt-summary">
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                <Pill tone="accent">exact serialized prompt</Pill>
                <Pill testid="retrieval-prompt-tokens">tokens {prompt.token_count} / budget {prompt.effective_budget}</Pill>
                <Pill>remaining {prompt.remaining_tokens}</Pill>
                <Pill>requested max {prompt.requested_max_prompt_tokens}</Pill>
                <Pill tone={prompt.truncated ? "warn" : "ok"} testid="retrieval-prompt-truncated">truncated: {String(prompt.truncated)}</Pill>
                <Pill>encoder {prompt.encoder}</Pill>
                <Pill>included {prompt.included_chunk_ids?.length ?? 0} · omitted {prompt.omitted_chunk_ids?.length ?? 0} · dropped {prompt.dropped_chunk_ids?.length ?? 0}</Pill>
                <Pill tone="warn" testid="retrieval-prompt-citation-status">{prompt.citation_status}</Pill>
              </div>
              <div className="small" data-testid="retrieval-prompt-selection">
                <b>included</b>: {prompt.included_chunk_ids?.length ? prompt.included_chunk_ids.join(", ") : "none"} · <b>excluded</b>: {prompt.excluded_chunk_ids?.length ? prompt.excluded_chunk_ids.join(", ") : "none"} · <b>dropped by budget</b>: {prompt.dropped_chunk_ids?.length ? prompt.dropped_chunk_ids.join(", ") : "none"} · <b>omitted</b>: {prompt.omitted_chunk_ids?.length ? prompt.omitted_chunk_ids.join(", ") : "none"}
              </div>
              <div className="small faint" data-testid="retrieval-prompt-escaping">
                escaping: changed fields {prompt.escaping?.changed_field_count ?? 0} · decodes identical {String(prompt.escaping?.decodes_to_same_value)} · escaped {(prompt.escaping?.escaped_sequences || []).map((x: AnyRec) => `${JSON.stringify(x.raw)}→${x.escaped}`).join(", ") || "none"} · raw dangerous sequences present only inside data: {(prompt.escaping?.dangerous_sequences_raw || []).join(", ") || "none"}
              </div>
              {prompt.chunks?.some((c: AnyRec) => c.changed_by_escaping) && (
                <div className="small warn">Escaping changed at least one chunk field: markup and tokenizer special strings are written as JSON \uXXXX escapes and still decode to the same data. Check tokenization has no special ids.</div>
              )}
              <div className="small faint">token spans per chunk (used for source-to-attention links):</div>
              <div className="small" style={{ maxHeight: 90, overflowY: "auto" }}>
                {(prompt.chunks || []).map((c: AnyRec) => (
                  <div key={c.chunk_id} className="mono">
                    {c.chunk_id}: entry tokens {c.entry_token_indices?.length ?? 0} [{c.entry_token_indices?.slice(0, 8).join(",")}{(c.entry_token_indices?.length ?? 0) > 8 ? ",…" : ""}] · text tokens {c.text_token_indices?.length ?? 0} · serialized chars [{c.entry_start}, {c.entry_end}) · text chars [{c.text_start}, {c.text_end})
                  </div>
                ))}
                {(!prompt.chunks || prompt.chunks.length === 0) && <span className="faint">no chunks included; prompt is header + question only</span>}
              </div>
              <pre className="mono small retr-prompt" data-testid="retrieval-prompt-exact">{prompt.text}</pre>
              <div className="small faint">This exact text is serialized, tokenized and submitted to the model. It never contains omitted, excluded or dropped chunk text.</div>
            </div>
          ) : (
            <div className="small faint" data-testid="retrieval-prompt-missing">No prompt built yet. Retrieve a query or press “Build / rebuild exact prompt”.</div>
          )}
        </div>
      </Card>

      <Card
        title="5 · Paired generation with/without context, target score change and source attention links"
        hint="same question, config and isolated forwards; target score is measured model log-probability, not factual verification"
        info="paired_generation"
      >
        <div className="col" style={{ gap: 10 }}>
          <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
            <label className="small">target text (token sequence to score) <input className="input" value={target} onChange={(e) => setTarget(e.target.value)} aria-label="Target text" data-testid="retrieval-target" /></label>
            <label className="small">max new tokens <input className="input num" type="number" min={limits.min_new_tokens ?? 1} max={limits.max_new_tokens ?? 32} value={maxNewTokens} onChange={(e) => setMaxNewTokens(Math.max(1, parseInt(e.target.value) || 1))} aria-label="Max new tokens" data-testid="retrieval-max-new-tokens" /></label>
            <Seg value={genMode} onChange={setGenMode} label="Generation mode" options={[{ v: "greedy", l: "greedy" }, { v: "sample", l: "sample" }]} />
            {genMode === "sample" && (
              <>
                <label className="small">temperature <input className="input num" type="number" step={0.05} min={0.05} max={2} value={temperature} onChange={(e) => setTemperature(Number.isFinite(parseFloat(e.target.value)) ? parseFloat(e.target.value) : 0.7)} aria-label="Temperature" data-testid="retrieval-temperature" /></label>
                <label className="small">seed <input className="input num" type="number" min={0} value={seed} onChange={(e) => setSeed(Math.max(0, parseInt(e.target.value) || 0))} aria-label="Seed" data-testid="retrieval-seed" /></label>
              </>
            )}
            <button type="button" className="btn sm primary" disabled={!!busy || !prompt} onClick={() => void generatePair()} data-testid="retrieval-generate">Compare generation with vs without context</button>
            <button type="button" className="btn sm" disabled={!!busy || !prompt || !target.trim()} onClick={() => void scoreTarget()} data-testid="retrieval-score">Measure target score only</button>
            <button type="button" className="btn sm" disabled={!!busy || !prompt || !target.trim()} onClick={() => void measureAttention()} data-testid="retrieval-attention">Measure selected source→attention links</button>
          </div>
          <div className="small faint">Scores use the exact target string tokenized by the active tokenizer. <Info term="target_logprob_change" /> Only retrieved text is shown; retrieval is not a verified citation.</div>

          {targetMeasurement && (
            <div className="col" style={{ gap: 6 }} data-testid="retrieval-target-measurement">
              <div className="label-row"><span className="label">Measured target score change</span><span className="small faint">target {JSON.stringify(targetMeasurement.target_text)} · {targetMeasurement.target_token_count} token(s)</span></div>
              <div className="retr-grid2">
                <div className="scroll-x"><table className="t small">
                  <thead><tr><th>measurement</th><th style={{ textAlign: "right" }}>with context</th><th style={{ textAlign: "right" }}>without context</th><th style={{ textAlign: "right" }}>delta (with − without)</th></tr></thead>
                  <tbody>
                    <tr><td>sum log-probability</td><td className="num" style={{ textAlign: "right" }}>{numf(targetMeasurement.with_context?.logprob_sum, 6)}</td><td className="num" style={{ textAlign: "right" }}>{numf(targetMeasurement.without_context?.logprob_sum, 6)}</td><td className="num" style={{ textAlign: "right" }} data-testid="retrieval-target-delta"><b>{numf(targetMeasurement.delta_logprob_sum, 6)}</b></td></tr>
                    <tr><td>mean log-probability / token</td><td className="num" style={{ textAlign: "right" }}>{numf(targetMeasurement.with_context?.logprob_mean, 6)}</td><td className="num" style={{ textAlign: "right" }}>{numf(targetMeasurement.without_context?.logprob_mean, 6)}</td><td className="num" style={{ textAlign: "right" }}>{numf(targetMeasurement.delta_logprob_mean, 6)}</td></tr>
                    <tr><td>first token probability</td><td className="num" style={{ textAlign: "right" }}>{probf(targetMeasurement.first_token?.prob_with)}</td><td className="num" style={{ textAlign: "right" }}>{probf(targetMeasurement.first_token?.prob_without)}</td><td className="num" style={{ textAlign: "right" }}>{numf(targetMeasurement.first_token?.delta_logprob, 6)} logprob</td></tr>
                  </tbody>
                </table></div>
                <div className="small">
                  <div><b>target token ids</b>: <span className="mono">{JSON.stringify(targetMeasurement.target_token_ids)}</span></div>
                  <div className="faint">{targetMeasurement.formula}</div>
                  <div className="warn" style={{ marginTop: 4 }}>{targetMeasurement.interpretation}</div>
                </div>
              </div>
            </div>
          )}

          {generation && (
            <div className="col" style={{ gap: 6 }} data-testid="retrieval-generation-result">
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                <Pill tone="accent">paired generation</Pill>
                <Pill>max new {generation.config?.max_new_tokens} → effective {generation.config?.effective_max_new_tokens}</Pill>
                <Pill tone={generation.config?.capped_by_context_limit ? "warn" : "ok"}>capped by context: {String(generation.config?.capped_by_context_limit)}</Pill>
                <Pill>mode {generation.config?.mode} · seed {generation.config?.seed}</Pill>
                <Pill>with prompt tokens {generation.with_context?.prompt_token_count} · without {generation.without_context?.prompt_token_count}</Pill>
                <Pill>identical outputs: {String(generation.paired?.output_text_identical)}</Pill>
                <Pill>measured {numf(generation.measured_ms, 1)} ms</Pill>
              </div>
              <div className="retr-grid2">
                <div className="retr-gen-box">
                  <div className="label">With retrieved context (exact escaped prompt)</div>
                  <pre className="mono small retr-gen-out" data-testid="retrieval-gen-with">{generation.with_context?.output_text || ""}</pre>
                  <div className="small faint">stop {generation.with_context?.stop_reason} · generated tokens {generation.with_context?.generated_token_count} · requested chunks {generation.with_context?.included_chunk_ids?.join(", ") || "none"}</div>
                </div>
                <div className="retr-gen-box">
                  <div className="label">Without document context (same question)</div>
                  <pre className="mono small retr-gen-out" data-testid="retrieval-gen-without">{generation.without_context?.output_text || ""}</pre>
                  <div className="small faint">stop {generation.without_context?.stop_reason} · generated tokens {generation.without_context?.generated_token_count}</div>
                </div>
              </div>
              <div className="small faint">Both sides ran isolated forwards with identical question, mode, seed and effective max new tokens; your live session, its cache and its random numbers were not touched. Prompt token difference: {generation.paired?.context_tokens_difference}.</div>
            </div>
          )}

          <div className="col" style={{ gap: 6 }} data-testid="retrieval-attention-section">
            <div className="label-row">
              <span className="label">Selected source → attention links <Info term="attention_links" /></span>
              <span className="small faint">selected: <span className="mono">{selectedChunkId ?? "none"}</span></span>
            </div>
            <AttentionPanel attention={attention} />
          </div>
        </div>
      </Card>
    </div>
  );
}
