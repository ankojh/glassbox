import { useCallback, useEffect, useMemo, useState } from "react";
import { trainingDataChanged, useTrainingLists } from "../data/changed";
import { api } from "../api";
import { Card, ErrorBox, Field, Loading } from "../components/ui";
import { useLab } from "../store";
import { fmt } from "../lib/color";

type AnyRec = Record<string, any>;

function errText(e: any): string {
  const err = e?.data?.error;
  const reason = err?.details?.reason ? ` (${err.details.reason})` : "";
  return `${err?.code || "error"}${reason}: ${err?.message || e?.message || e || "request failed"}`;
}

function intf(v: any): string {
  const n = Number(v ?? 0);
  return Number.isFinite(n) ? Math.round(n).toLocaleString() : "—";
}

function numf(v: any, d = 4): string {
  const n = Number(v);
  if (v === null || v === undefined || !Number.isFinite(n)) return "—";
  return fmt(n, d);
}

function shortHash(v: any, n = 26): string {
  const s = String(v ?? "");
  return s.length > n ? `${s.slice(0, n)}…` : (s || "—");
}

function pairText(pair: any): string {
  if (!Array.isArray(pair) || pair.length !== 2) return String(pair ?? "—");
  const left = String(pair[0]).replace(/ /g, "␠");
  const right = String(pair[1]).replace(/ /g, "␠");
  return `${left} + ${right}`;
}

/** Ticket 41 · byte baseline + trainable byte-level BPE workbench. */
export function VocabWorkbench() {
  const [vstate, setVstate] = useState<AnyRec | null>(null);
  const [corpusState, setCorpusState] = useState<AnyRec | null>(null);
  const [run, setRun] = useState<AnyRec | null>(null);
  const [datasetChoice, setDatasetChoice] = useState("");
  const [reserved, setReserved] = useState("<|endoftext|>");
  const [normalization, setNormalization] = useState("none");
  const [pretok, setPretok] = useState("whitespace");
  const [vocabTarget, setVocabTarget] = useState("300");
  const [minFreq, setMinFreq] = useState("2");
  const [steps, setSteps] = useState("5");
  const [compareText, setCompareText] = useState("the quick brown fox 😀 café <|endoftext|>");
  const [compare, setCompare] = useState<AnyRec | null>(null);
  const [lastApplied, setLastApplied] = useState<AnyRec | null>(null);
  const [exportData, setExportData] = useState<AnyRec | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const [vs, cs] = await Promise.all([api.get<AnyRec>("/vocab/state"), api.get<AnyRec>("/corpus/state")]);
      setVstate(vs);
      setCorpusState(cs);
      const datasets: AnyRec[] = cs?.datasets || [];
      setDatasetChoice((cur) => {
        if (cur && datasets.some((d) => d.id === cur)) return cur;
        return datasets.find((d) => d.split_ready)?.id || datasets[0]?.id || "";
      });
      return { vs, cs };
    } catch (e: any) {
      setError(errText(e));
      return null;
    }
  }, []);

  useTrainingLists(refresh);

  const datasets: AnyRec[] = corpusState?.datasets || [];
  const chosenDataset = datasets.find((d) => d.id === datasetChoice) || null;
  const runs: AnyRec[] = vstate?.runs || [];
  const exportsList: AnyRec[] = vstate?.exports || [];

  const runTask = async (label: string, fn: () => Promise<void>) => {
    setBusy(label);
    setError(null);
    setNotice(null);
    try {
      await fn();
      trainingDataChanged();
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  };

  const createRun = () => runTask("create", async () => {
    if (!datasetChoice || !chosenDataset) throw new Error("Create and split a corpus dataset first.");
    const config = {
      reserved_symbols: reserved.split(",").map((s) => s.trim()).filter((s) => s.length > 0),
      normalization,
      pretokenization: pretok,
      vocab_target: Number(vocabTarget),
      min_frequency: Number(minFreq),
      tie_break: "lexicographic",
    };
    const res = await api.post<AnyRec>("/vocab/runs", {
      dataset_id: datasetChoice,
      expected_revision: chosenDataset.revision,
      config,
    });
    setRun(res.run);
    setCompare(null);
    setLastApplied(null);
    setExportData(null);
    setNotice(`Created vocab run ${res.run.run_id} fitted only on ${res.run.binding.train_row_count} explicit train row(s).`);
    await refresh();
  });

  const loadRun = (runId: string) => runTask("load", async () => {
    if (!runId) return;
    const res = await api.get<AnyRec>(`/vocab/runs/${encodeURIComponent(runId)}`);
    setRun(res.run);
    setCompare(null);
    setLastApplied(null);
    setExportData(null);
  });

  const runAction = (label: string, suffix: string, extra: AnyRec, onDone?: (res: AnyRec) => void) =>
    runTask(label, async () => {
      if (!run) return;
      const res = await api.post<AnyRec>(`/vocab/runs/${encodeURIComponent(run.run_id)}/${suffix}`, {
        expected_revision: run.revision,
        ...extra,
      });
      if (res.run) setRun(res.run);
      if (onDone) onDone(res);
      await refresh();
    });

  const step = () => runAction("step", "step", { steps: Math.max(1, Math.min(64, Number(steps) || 1)) }, (res) => {
    setLastApplied(res);
    setExportData(null);
    setNotice(res.applied_count > 0
      ? `Applied ${res.applied_count} merge(s); winning pair ${pairText(res.merge?.pair)} (count ${intf(res.merge?.count)}).`
      : `No merge applied (${res.stopped_reason || res.run?.stop_reason || "stopped"}).`);
  });
  const pause = () => runAction("pause", "pause", {}, () => setNotice("Run paused. Step is blocked until Resume."));
  const resume = () => runAction("resume", "resume", {}, () => setNotice("Run resumed with identical merge state."));
  const undo = () => runAction("undo", "undo", { steps: 1 }, (res) => {
    setLastApplied(null);
    setExportData(null);
    setNotice(`Undid ${res.undone_count} merge(s); vocabulary restored deterministically.`);
  });

  const doCompare = () => runTask("compare", async () => {
    if (!run) return;
    const res = await api.post<AnyRec>(`/vocab/runs/${encodeURIComponent(run.run_id)}/compare`, {
      text: compareText,
      expected_revision: run.revision,
    });
    setCompare(res);
  });

  const doExport = () => runTask("export", async () => {
    if (!run) return;
    const res = await api.post<AnyRec>(`/vocab/runs/${encodeURIComponent(run.run_id)}/export`, {
      expected_revision: run.revision,
    });
    setExportData(res.export);
    setNotice(`Exported tokenizer ${res.export.export_id} with fingerprint ${shortHash(res.export.fingerprint, 24)}; durable in this workspace.`);
    await refresh();
  });

  const lastMerge = lastApplied?.merge || run?.merges?.[run.merges.length - 1] || null;
  const targetBase = 256 + (run?.reserved_symbols?.length ?? 0);
  const mergeRows = useMemo(() => {
    const ms: AnyRec[] = run?.merges || [];
    return ms.slice(-40).reverse();
  }, [run]);

  return (
    <div data-testid="vocab-workbench">
    <Card
      title="Byte-level BPE tokenizer lab"
      hint="train only on explicit train rows · step / pause / resume / undo · inspect every merge"
    >
      <p className="faint small" style={{ marginTop: 0 }}>
        The byte baseline maps every UTF-8 byte to token id 0–255 (unseen bytes are always representable). Trainable byte-level BPE starts from those bytes plus reserved symbols and learns frequent adjacent merges strictly from the corpus dataset's explicit train rows. Validation/test rows are used only for read-only held-out coverage and never fit counts or merges.
      </p>

      <div className="grid2" style={{ alignItems: "start" }}>
        <div className="col">
          <div className="grid3">
            <Field label="Training corpus dataset">
              <select
                className="input"
                aria-label="Vocab training corpus dataset"
                data-testid="vocab-dataset-select"
                value={datasetChoice}
                onChange={(e) => { setDatasetChoice(e.target.value); setCompare(null); setExportData(null); }}
              >
                {datasets.length === 0 && <option value="">— no corpus datasets —</option>}
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} · rev {d.revision}{d.split_ready ? " · split ready" : " · split missing/stale"}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Existing vocab runs">
              <select
                className="input"
                aria-label="Load vocab run"
                data-testid="vocab-run-select"
                value={run?.run_id || ""}
                onChange={(e) => void loadRun(e.target.value)}
              >
                <option value="">— select a run —</option>
                {runs.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    {r.run_id} · rev {r.revision} · {r.merge_count} merges{r.paused ? " · paused" : ""}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Tie rule (deterministic)">
              <input className="input mono" readOnly value="highest count → lexicographic pair" aria-label="Tie break rule" data-testid="vocab-tie-break" />
            </Field>
            <Field label="Reserved symbols (comma separated; literal, never merged)">
              <input className="input mono" value={reserved} onChange={(e) => setReserved(e.target.value)} aria-label="Reserved symbols" data-testid="vocab-reserved-input" />
            </Field>
            <Field label="Normalization">
              <select className="input" value={normalization} onChange={(e) => setNormalization(e.target.value)} aria-label="Normalization" data-testid="vocab-normalization-select">
                {(vstate?.available_config?.normalizations || [
                  { value: "none", label: "no normalization" },
                  { value: "nfc", label: "Unicode NFC" },
                  { value: "nfkc", label: "Unicode NFKC" },
                ]).map((n: AnyRec) => <option key={n.value} value={n.value}>{n.value} — {n.label}</option>)}
              </select>
            </Field>
            <Field label="Pre-tokenization">
              <select className="input" value={pretok} onChange={(e) => setPretok(e.target.value)} aria-label="Pre-tokenization" data-testid="vocab-pretokenization-select">
                {(vstate?.available_config?.pretokenizations || [
                  { value: "raw", label: "raw" },
                  { value: "whitespace", label: "whitespace runs" },
                  { value: "word_piece", label: "word/punctuation runs" },
                ]).map((p: AnyRec) => <option key={p.value} value={p.value}>{p.value} — {p.label}</option>)}
              </select>
            </Field>
            <Field label="Vocabulary target (total ids)">
              <input className="input num" type="number" min={targetBase} max={131072} value={vocabTarget} onChange={(e) => setVocabTarget(e.target.value)} aria-label="Vocabulary target" data-testid="vocab-target-input" />
            </Field>
            <Field label="Minimum pair frequency">
              <input className="input num" type="number" min={1} value={minFreq} onChange={(e) => setMinFreq(e.target.value)} aria-label="Minimum frequency" data-testid="vocab-minfreq-input" />
            </Field>
          </div>
          <div className="row" style={{ flexWrap: "wrap", marginTop: 8 }}>
            <button
              type="button"
              className="btn primary"
              data-testid="vocab-create-run"
              disabled={!!busy || !datasetChoice || !chosenDataset?.split_ready}
              onClick={createRun}
            >
              Fit BPE on explicit train rows
            </button>
            <Loading on={busy === "create"} label="fitting pair counts…" />
            {chosenDataset && !chosenDataset.split_ready && <span className="small faint">Generate a leakage-safe split in the corpus workbench first.</span>}
            {vstate && <span className="small faint">base {intf(vstate.available_config?.base_byte_tokens ?? 256)} bytes + reserved symbols; target below base is rejected explicitly (base here {intf(targetBase)}).</span>}
            <button type="button" className="btn sm ghost" data-testid="vocab-refresh" disabled={!!busy} onClick={() => void refresh()}>Refresh datasets & runs</button>
          </div>
        </div>

        <div className="col">
          {run ? (
            <div data-testid="vocab-run-view">
              <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
                <span className="pill accent" data-testid="vocab-run-id">{run.run_id}</span>
                <span className="pill" data-testid="vocab-run-revision">run rev {run.revision}</span>
                <span className={`pill ${run.paused ? "warn" : run.stop_reason ? (run.stop_reason === "target_reached" ? "ok" : "warn") : "accent"}`} data-testid="vocab-run-status">{run.status}</span>
                <span className="pill" data-testid="vocab-vocab-size">{run.vocab_size} / {run.vocab_target} ids</span>
                <span className="pill" data-testid="vocab-merge-count">{run.merge_count} merges</span>
              </div>
              <div className="small faint" style={{ marginTop: 6 }}>
                dataset rev {run.binding?.dataset_revision} · train rows {intf(run.binding?.train_row_count)} · dataset fp <span className="mono" data-testid="vocab-dataset-fp">{shortHash(run.binding?.dataset_fingerprint, 30)}</span>
                {" "}· train rows fp <span className="mono" data-testid="vocab-train-fp">{shortHash(run.binding?.train_rows_fingerprint, 30)}</span>
              </div>
              <div className="small" style={{ marginTop: 4 }}>
                config: reserved [{run.reserved_symbols?.join(", ") || "none"}] · norm {run.config?.normalization} · pre-token {run.config?.pretokenization} · min freq {run.config?.min_frequency} · tie {run.config?.tie_break}
              </div>
              <div className="row" style={{ flexWrap: "wrap", gap: 6, marginTop: 10 }}>
                <input className="input num" style={{ width: 78 }} type="number" min={1} max={64} value={steps} onChange={(e) => setSteps(e.target.value)} aria-label="Steps per click" data-testid="vocab-steps-input" />
                <button type="button" className="btn primary" data-testid="vocab-step" disabled={!!busy || run.paused || !!run.stop_reason} onClick={step}>Step merges</button>
                <button type="button" className="btn sm" data-testid="vocab-pause" disabled={!!busy || run.paused} onClick={pause}>Pause</button>
                <button type="button" className="btn sm" data-testid="vocab-resume" disabled={!!busy || !run.paused} onClick={resume}>Resume</button>
                <button type="button" className="btn sm" data-testid="vocab-undo" disabled={!!busy || !run.merge_count} onClick={undo}>Undo merge</button>
                <button type="button" className="btn sm" data-testid="vocab-export" disabled={!!busy} onClick={doExport}>Export tokenizer</button>
              </div>
              {lastApplied && <div className="small" style={{ marginTop: 6 }} data-testid="vocab-last-step-result">last click: requested {lastApplied.steps_requested}, applied {lastApplied.applied_count}, stopped reason {lastApplied.stopped_reason || "—"}</div>}
            </div>
          ) : (
            <p className="faint small" data-testid="vocab-no-run">No vocab run selected. Create one from a split corpus dataset, or reload a persisted run from the menu.</p>
          )}
        </div>
      </div>

      {error && <div style={{ marginTop: 8 }}><ErrorBox error={error} /></div>}
      {notice && <div className="pill ok" role="status" data-testid="vocab-notice" style={{ display: "block", whiteSpace: "normal", marginTop: 8 }}>{notice}</div>}

      {run && (
        <>
          <div className="grid2" style={{ marginTop: 14, alignItems: "start" }}>
            <Card title="Pair counts & winning merge" hint="derived in Python from the current tokenized training segments">
              <div className="small" data-testid="vocab-next-merge">
                {run.next_merge ? (
                  <>Next winning merge: <b className="mono">{pairText(run.next_merge.pair)}</b> → <span className="mono">{run.next_merge.merged}</span> · count <b className="num">{intf(run.next_merge.count)}</b> · would be id <b className="num">{run.next_merge.piece_id}</b> · {intf(run.next_merge.merges_remaining)} merge(s) remaining to target.</>
                ) : (
                  <>No next merge: <b>{run.stop_reason || run.status}</b>{run.blocked_collisions?.length ? ` · ${run.blocked_collisions.length} blocked collision candidate(s)` : ""}.</>
                )}
              </div>
              {(run.blocked_collisions || []).length > 0 && (
                <div className="small" style={{ color: "var(--warn, #b45309)", marginTop: 4 }}>
                  blocked collisions: {(run.blocked_collisions || []).map((c: AnyRec, i: number) => `${pairText(c.pair)} (${c.reason})`).join(" · ")}
                </div>
              )}
              <div className="small faint" style={{ marginTop: 4 }}>distinct pairs {intf(run.pair_count_distinct)} · total adjacent pair occurrences {intf(run.pair_count_total)}</div>
              <div className="scroll-x" style={{ marginTop: 8 }}>
                <table className="t" data-testid="vocab-pair-counts">
                  <thead><tr><th>pair (left + right)</th><th style={{ textAlign: "right" }}>count</th></tr></thead>
                  <tbody>
                    {(run.pair_counts_top || []).map((p: AnyRec, i: number) => (
                      <tr key={i}>
                        <td className="mono small">{pairText(p.pair)}</td>
                        <td className="num" style={{ textAlign: "right" }}>{intf(p.count)}</td>
                      </tr>
                    ))}
                    {(run.pair_counts_top || []).length === 0 && <tr><td colSpan={2} className="faint small">No adjacent pairs remain.</td></tr>}
                  </tbody>
                </table>
              </div>
            </Card>

            <Card title="Compression & held-out coverage" hint="compression = train bytes / tokens; held-out rows are read-only">
              <div className="grid3" data-testid="vocab-compression">
                <div><span className="faint small">train tokens</span><div className="num" style={{ fontSize: 18, fontWeight: 600 }} data-testid="vocab-train-tokens">{intf(run.compression?.train_tokens)}</div><span className="faint small">byte baseline {intf(run.compression?.byte_baseline_tokens)} tokens</span></div>
                <div><span className="faint small">bytes / token</span><div className="num" style={{ fontSize: 18, fontWeight: 600 }}>{numf(run.compression?.bytes_per_token, 4)}</div><span className="faint small">savings {numf((run.compression?.token_savings_vs_byte_baseline ?? 0) * 100, 2)}%</span></div>
                <div><span className="faint small">merge-derived tokens</span><div className="num" style={{ fontSize: 18, fontWeight: 600 }}>{numf((run.compression?.merge_token_fraction ?? 0) * 100, 1)}%</div><span className="faint small">special {numf((run.compression?.special_token_fraction ?? 0) * 100, 2)}%</span></div>
              </div>
              <div className="small" style={{ marginTop: 10 }} data-testid="vocab-heldout">
                {run.held_out?.available ? (
                  <>
                    <b>Held-out coverage</b> ({run.held_out.row_count} validation/test row(s); {run.held_out.split_counts?.validation ?? 0} val · {run.held_out.split_counts?.test ?? 0} test):{" "}
                    {run.held_out.row_count > 0 ? (
                      <>
                        {intf(run.held_out.bytes)} bytes → {intf(run.held_out.tokens)} tokens · {numf(run.held_out.bytes_per_token, 4)} bytes/token · savings {numf((run.held_out.token_savings_vs_byte_baseline ?? 0) * 100, 2)}% · merge tokens {numf((run.held_out.merge_token_fraction ?? 0) * 100, 1)}% · seen-in-train token coverage <b className="num" data-testid="vocab-heldout-coverage">{numf((run.held_out.seen_in_train_token_coverage ?? 0) * 100, 1)}%</b>.
                      </>
                    ) : (
                      <>no validation/test rows in this split; held-out coverage is unavailable (never fabricated).</>
                    )}
                    <div className="faint" style={{ marginTop: 4 }}>held-out rows fp {shortHash(run.held_out.evaluation_rows_fingerprint, 28)} · derived evaluation only, never fit.</div>
                  </>
                ) : (
                  <span className="faint">held-out coverage unavailable: {run.held_out?.reason || "no corpus store"}.</span>
                )}
              </div>
            </Card>
          </div>

          {lastMerge && (
            <Card title="Last merge inspection" hint={`rank ${lastMerge.rank} · id ${lastMerge.piece_id}`}>
              <div data-testid="vocab-last-merge">
                <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
                  <span className="pill accent mono">{pairText(lastMerge.pair)} → {lastMerge.merged}</span>
                  <span className="pill">winner count {intf(lastMerge.count)}</span>
                  <span className="pill">id {lastMerge.piece_id}</span>
                  <span className="pill">tokens {intf(lastMerge.before_tokens)} → {intf(lastMerge.after_tokens)} (−{intf(lastMerge.tokens_removed)})</span>
                </div>
                <div className="small" style={{ marginTop: 8 }}>
                  <b>Frequency changes</b>:{" "}
                  {(lastMerge.frequency_changes?.increased || []).slice(0, 4).map((c: AnyRec, i: number) => (
                    <span key={`i${i}`} className="pill ok small mono" style={{ marginRight: 4 }}>{pairText(c.pair)} {c.before}→{c.after} (+{c.delta})</span>
                  ))}
                  {(lastMerge.frequency_changes?.decreased || []).slice(0, 4).map((c: AnyRec, i: number) => (
                    <span key={`d${i}`} className="pill warn small mono" style={{ marginRight: 4 }}>{pairText(c.pair)} {c.before}→{c.after} ({c.delta})</span>
                  ))}
                  {!(lastMerge.frequency_changes?.increased?.length) && !(lastMerge.frequency_changes?.decreased?.length) && <span className="faint">no pair-count changes besides the merge itself</span>}
                </div>
                <div className="small" style={{ marginTop: 8 }}>
                  <b>Examples from training segments</b>:
                  <div className="scroll-x"><table className="t" style={{ marginTop: 4 }}>
                    <thead><tr><th>segment text</th><th>freq</th><th>before tokens</th><th>after tokens</th></tr></thead>
                    <tbody>
                      {(lastMerge.examples || []).map((ex: AnyRec, i: number) => (
                        <tr key={i}>
                          <td className="mono small" data-testid={`vocab-example-${i}`}>{ex.text}</td>
                          <td className="num">{intf(ex.frequency)}</td>
                          <td className="mono small">{ex.before_count} tokens</td>
                          <td className="mono small">{ex.after_count} tokens</td>
                        </tr>
                      ))}
                      {(lastMerge.examples || []).length === 0 && <tr><td colSpan={4} className="faint small">No example segment available.</td></tr>}
                    </tbody>
                  </table></div>
                </div>
              </div>
            </Card>
          )}

          <Card title="Merge history" hint={run.merges_truncated ? "showing the most recent 2,000 merges" : `${run.merge_count} merge(s) in rank order`}>
            <div className="scroll-x">
              <table className="t" data-testid="vocab-merges-table">
                <thead><tr><th>rank</th><th>pair</th><th>merged piece</th><th>id</th><th style={{ textAlign: "right" }}>count at merge</th><th style={{ textAlign: "right" }}>tokens removed</th></tr></thead>
                <tbody>
                  {mergeRows.map((m: AnyRec) => (
                    <tr key={m.rank}>
                      <td className="num">{m.rank}</td>
                      <td className="mono small">{pairText(m.pair)}</td>
                      <td className="mono small">{m.merged}</td>
                      <td className="num">{m.piece_id}</td>
                      <td className="num" style={{ textAlign: "right" }}>{intf(m.count)}</td>
                      <td className="num" style={{ textAlign: "right" }}>{intf(m.tokens_removed)}</td>
                    </tr>
                  ))}
                  {mergeRows.length === 0 && <tr><td colSpan={6} className="faint small">No merges yet — step the run to learn the first winning pair.</td></tr>}
                </tbody>
              </table>
            </div>
          </Card>

          <div className="grid2" style={{ marginTop: 14, alignItems: "start" }}>
            <Card title="Compare tokenizations on custom text" hint="byte baseline vs current trained BPE">
              <textarea className="input" rows={3} value={compareText} onChange={(e) => setCompareText(e.target.value)} aria-label="Custom comparison text" data-testid="vocab-compare-text" />
              <div className="row" style={{ marginTop: 8, flexWrap: "wrap" }}>
                <button type="button" className="btn primary" data-testid="vocab-compare-btn" disabled={!!busy || compareText.length === 0} onClick={doCompare}>Compare tokenizations</button>
                <Loading on={busy === "compare"} label="tokenizing…" />
                <span className="faint small">uses the run's normalization {run.config?.normalization} and pre-tokenization {run.config?.pretokenization}</span>
              </div>
              {compare && (
                <div data-testid="vocab-compare-result" style={{ marginTop: 10 }}>
                  <div className="small">
                    byte baseline: <b className="num">{intf(compare.baseline?.count)}</b> tokens ({intf(compare.baseline?.bytes)} bytes) · trained BPE: <b className="num">{intf(compare.bpe?.count)}</b> tokens · {numf(compare.bpe?.bytes_per_token, 4)} bytes/token · savings <b className="num" data-testid="vocab-compare-savings">{numf((compare.bpe?.token_savings_vs_byte_baseline ?? 0) * 100, 2)}%</b> · roundtrip <b data-testid="vocab-compare-roundtrip">{compare.bpe?.roundtrip_ok ? "ok" : "FAILED"}</b>{compare.baseline?.roundtrip_ok ? " · baseline roundtrip ok" : " · baseline roundtrip failed"}
                  </div>
                  <div className="small" style={{ marginTop: 6 }}>
                    <b>BPE tokens</b>{compare.bpe?.truncated ? " (first 2,000 shown)" : ""}:
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 4, marginTop: 4 }} data-testid="vocab-compare-bpe-tokens">
                      {(compare.bpe?.tokens || []).slice(0, 160).map((t: AnyRec, i: number) => (
                        <span key={i} className={`pill ${t.special ? "warn" : t.merged ? "accent" : "ghost"} mono small`} title={`id ${t.id} · ${t.kind} · ${t.byte_len} byte(s)`}>
                          {String(t.text ?? "").replace(/\n/g, "↵") || t.piece} <span className="faint">{t.id}</span>
                        </span>
                      ))}
                    </div>
                  </div>
                  <details className="small" style={{ marginTop: 6 }}>
                    <summary>Byte baseline tokens ({intf(compare.baseline?.count)})</summary>
                    <div className="mono small" style={{ wordBreak: "break-all" }}>
                      {(compare.baseline?.tokens || []).slice(0, 240).map((t: AnyRec) => `${t.id}:${t.piece}`).join(" ")}
                    </div>
                  </details>
                  <div className="small faint" style={{ marginTop: 4 }}>decoded: <span className="mono">{String(compare.bpe?.decoded ?? "").replace(/\n/g, "↵")}</span></div>
                </div>
              )}
            </Card>

            <Card title="Export vocabulary" hint="vocabulary · merge order · decoder · special IDs · fingerprint">
              <div className="row" style={{ marginBottom: 8, flexWrap: "wrap" }}>
                <button type="button" className="btn primary" data-testid="vocab-export-inline" disabled={!!busy} onClick={doExport}>Export vocabulary + tokenizer</button>
                <span className="faint small">stored owner-private in this workspace for builder binding</span>
              </div>
              {exportData ? (
                <div data-testid="vocab-export-result">
                  <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
                    <span className="pill accent mono" data-testid="vocab-export-id">{exportData.export_id}</span>
                    <span className="pill">vocab {intf(exportData.effective_vocab)}</span>
                    <span className="pill">{intf(exportData.merge_count)} merges</span>
                  </div>
                  <div className="small" style={{ marginTop: 6 }}>
                    fingerprint <span className="mono" data-testid="vocab-export-fingerprint">{exportData.fingerprint}</span>
                  </div>
                  <div className="small faint">export fingerprint <span className="mono">{exportData.export_fingerprint}</span></div>
                  <div className="small" style={{ marginTop: 4 }}>special IDs: <span className="mono">{JSON.stringify(exportData.special_ids)}</span> · decoder entries {Object.keys(exportData.decoder?.pieces || {}).length} · merge order entries {exportData.merge_order?.length ?? 0}</div>
                  <div className="small faint" style={{ marginTop: 4 }}>binding dataset fp {shortHash(exportData.binding?.dataset_fingerprint, 28)} · train rows fp {shortHash(exportData.binding?.train_rows_fingerprint, 28)}</div>
                  <div className="row" style={{ marginTop: 8, flexWrap: "wrap" }}>
                    <button type="button" className="btn sm primary" data-testid="vocab-open-builder" onClick={() => useLab.getState().setTab("builder")}>Bind in Model builder</button>
                  </div>
                </div>
              ) : (
                <p className="faint small" data-testid="vocab-export-empty">No export created from this run yet. Exports stay saved in the workspace and are listed in the Model builder vocabulary binding panel.</p>
              )}
              {(exportsList.length > 0 || exportData) && (
                <details className="small" style={{ marginTop: 8 }}>
                  <summary>Saved exports in this workspace ({exportsList.length})</summary>
                  <div className="col" style={{ gap: 4, marginTop: 4 }}>
                    {exportsList.map((e: AnyRec) => (
                      <div key={e.export_id} className="mono small">
                        {e.export_id} · {e.effective_vocab} ids · {e.merge_count} merges · {shortHash(e.fingerprint, 22)}
                      </div>
                    ))}
                  </div>
                </details>
              )}
            </Card>
          </div>
        </>
      )}
    </Card>
    </div>
  );
}
