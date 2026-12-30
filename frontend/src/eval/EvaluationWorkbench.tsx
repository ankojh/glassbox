import { useCallback, useEffect, useMemo, useState } from "react";
import { splitReady, splitTrouble, useTrainingLists } from "../data/changed";
import { api, workspaceFetch } from "../api";
import { openSection, sectionById } from "../shell/sections";
import { useLab } from "../store";
import { Card, Check, ErrorBox, Field, Loading } from "../components/ui";

type AnyRec = Record<string, any>;

function numText(v: any, digits = 5): string {
  if (v === null || v === undefined) return "—";
  const n = Number(v);
  if (!Number.isFinite(n)) return String(v);
  if (n === 0) return "0";
  const a = Math.abs(n);
  if (a >= 1e6 || a < 1e-4) return n.toExponential(Math.max(2, digits - 3));
  return Number(n.toPrecision(digits)).toString();
}

function intText(v: any): string {
  if (v === null || v === undefined) return "—";
  const n = Number(v);
  return Number.isFinite(n) ? Math.round(n).toLocaleString() : "—";
}

function pct(v: any, digits = 2): string {
  if (v === null || v === undefined) return "—";
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  return `${(n * 100).toFixed(digits)}%`;
}

function shortHash(v: any, n = 18): string {
  const s = String(v || "");
  if (!s) return "—";
  return s.length > n ? `${s.slice(0, n)}…` : s;
}

function errText(e: any): string {
  const err = e?.data?.error || e?.error;
  const reason = err?.details?.reason ? ` (${err.details.reason})` : "";
  return `${err?.code || "error"}${reason}: ${err?.message || e?.data?.detail || e?.message || e || "request failed"}`;
}

function parseNum(s: string, field: string, opts?: { allowBlank?: boolean; min?: number; max?: number; integer?: boolean }): number | null {
  const txt = String(s ?? "").trim();
  if (txt === "") {
    if (opts?.allowBlank) return null;
    throw new Error(`${field} is required`);
  }
  const n = Number(txt);
  if (!Number.isFinite(n)) throw new Error(`${field} must be a finite number`);
  if (opts?.integer && !Number.isInteger(n)) throw new Error(`${field} must be an integer`);
  if (opts?.min !== undefined && n < opts.min) throw new Error(`${field} must be >= ${opts.min}`);
  if (opts?.max !== undefined && n > opts.max) throw new Error(`${field} must be <= ${opts.max}`);
  return n;
}

function parseIntList(s: string, field: string): number[] {
  const txt = String(s ?? "").trim();
  if (!txt) return [];
  const out: number[] = [];
  for (const part of txt.split(/[,\s]+/)) {
    if (!part) continue;
    const n = Number(part);
    if (!Number.isInteger(n) || n < 1) throw new Error(`${field} must contain positive integers`);
    if (!out.includes(n)) out.push(n);
  }
  return out;
}

/** What has to exist before anything can be evaluated, which of it does, and the way to each. */
export function EvalNeeds({ env, error, onRetry }: { env: AnyRec | null; error: string | null; onRetry: () => void }) {
  if (!env) return error ? <button type="button" className="btn sm" onClick={onRetry}>Try again</button> : <Loading on label="reading the saved snapshots…" />;
  const texts: AnyRec[] = env.datasets || [];
  const split = texts.some(splitReady), trouble = splitTrouble(texts);
  const steps: { done: boolean; text: string; to: "corpus" | "fit" }[] = [
    { done: split, text: "A text of yours, split so that some of it is kept aside", to: "corpus" },
    { done: false, text: "A training job on that text: start it, train a few updates, and pause it or let it finish", to: "fit" },
    { done: false, text: "A saved snapshot of that job: press “Save named snapshot” under its saved checkpoints", to: "fit" },
  ];
  return (
    <div className="need" data-testid="eval-no-checkpoints">
      <p><b>There is nothing to evaluate yet.</b> Evaluation measures a saved snapshot of a model you trained, on text it has not seen. It needs, in this order:</p>
      <ol>
        {steps.map((s) => (
          <li key={s.text}>{s.text}. {s.done ? <b>Done ✓</b> : <button type="button" className="link-btn" onClick={() => openSection(s.to)}>{sectionById(s.to).label} →</button>}</li>
        ))}
      </ol>
      {trouble && <p className="small">{trouble}</p>}
      <button type="button" className="btn sm" data-testid="eval-refresh" onClick={onRetry}>Look for snapshots again</button>
    </div>
  );
}

export function EvaluationWorkbench() {
  const setTab = useLab((s) => s.setTab);
  const setEvalDrilldown = useLab((s) => s.setEvalDrilldown);
  const [env, setEnv] = useState<AnyRec | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [result, setResult] = useState<AnyRec | null>(null);
  const [compareResult, setCompareResult] = useState<AnyRec | null>(null);
  const [loadedRunId, setLoadedRunId] = useState<string>("");

  const [baselineId, setBaselineId] = useState("");
  const [candidateIds, setCandidateIds] = useState<string[]>([]);
  const [datasetId, setDatasetId] = useState("");
  const [split, setSplit] = useState<"validation" | "test" | "train">("validation");
  const [confirmFinal, setConfirmFinal] = useState(false);

  const [seqLen, setSeqLen] = useState("32");
  const [stride, setStride] = useState("");
  const [truncation, setTruncation] = useState(false);
  const [addBos, setAddBos] = useState(false);
  const [addEos, setAddEos] = useState(true);
  const [chatLoss, setChatLoss] = useState("all");
  const [maxExamples, setMaxExamples] = useState("4");
  const [weighting, setWeighting] = useState("token");
  const [calBins, setCalBins] = useState("10");
  const [topKText, setTopKText] = useState("1, 3, 5");
  const [worstPositions, setWorstPositions] = useState("8");

  const [includeSamples, setIncludeSamples] = useState(true);
  const [samplePrompts, setSamplePrompts] = useState("1");
  const [sampleMaxNew, setSampleMaxNew] = useState("8");
  const [sampleTemp, setSampleTemp] = useState("0");
  const [sampleSeed, setSampleSeed] = useState("42");
  const [stopStrings, setStopStrings] = useState("");

  const [customPromptsText, setCustomPromptsText] = useState("");
  const [ablateUnigram, setAblateUnigram] = useState(true);
  const [ablateUniform, setAblateUniform] = useState(true);
  const [probeLengths, setProbeLengths] = useState("1, 2, 4, 8");
  const [probeMaxPositions, setProbeMaxPositions] = useState("4");
  const [includeTrainGap, setIncludeTrainGap] = useState(true);
  const [bootstrapResamples, setBootstrapResamples] = useState("200");

  const refreshEnv = useCallback(async () => {
    try {
      const s = await api.get<AnyRec>("/eval/state");
      setEnv(s);
      const cps: AnyRec[] = ((s.checkpoints as AnyRec[]) || []).filter((c) => c.valid);
      const datasets: AnyRec[] = s.datasets || [];
      setBaselineId((cur) => {
        if (cur && cps.some((c) => c.checkpoint_id === cur)) return cur;
        const best = cps.find((c) => c.is_best) || cps[0];
        return best?.checkpoint_id || "";
      });
      setCandidateIds((cur) => cur.filter((id) => cps.some((c) => c.checkpoint_id === id)));
      setDatasetId((cur) => {
        if (cur && datasets.some((d) => d.id === cur)) return cur;
        const ready = datasets.find((d) => d.split_ready && !d.split_stale) || datasets[0];
        return ready?.id || "";
      });
      return s;
    } catch (e: any) {
      setError(errText(e));
      return null;
    }
  }, []);

  useTrainingLists(refreshEnv);

  const checkpoints: AnyRec[] = (env?.checkpoints || []).filter((c: AnyRec) => c.valid);
  const datasets: AnyRec[] = env?.datasets || [];
  const chosenDataset = datasets.find((d) => d.id === datasetId) || null;
  const baselineCp = checkpoints.find((c) => c.checkpoint_id === baselineId) || null;
  const candidateCps = candidateIds.filter((id) => id !== baselineId).slice(0, 3);

  const toggleCandidate = (id: string) => {
    setCandidateIds((cur) => cur.includes(id) ? cur.filter((x) => x !== id)
      : (cur.filter((x) => x !== baselineId).length >= 3 ? cur : [...cur, id]));
  };

  const buildConfig = (): AnyRec => {
    const seq = parseNum(seqLen, "sequence_length", { integer: true, min: 2, max: 512 }) as number;
    const strideVal = parseNum(stride, "stride", { allowBlank: true, integer: true, min: 1, max: seq });
    return {
      sequence_length: seq,
      stride: strideVal === null ? null : strideVal,
      truncation,
      add_bos: addBos,
      add_eos: addEos,
      chat_loss: chatLoss,
      padding_side: "right",
    };
  };

  const buildMetricBody = (): AnyRec => {
    const config = buildConfig();
    const maxEx = parseNum(maxExamples, "max_examples", { integer: true, min: 1, max: 32 }) as number;
    const bins = parseNum(calBins, "calibration_bins", { integer: true, min: 2, max: 20 }) as number;
    const worst = parseNum(worstPositions, "worst_positions", { integer: true, min: 1, max: 25 }) as number;
    const topK = parseIntList(topKText, "top_k");
    if (!topK.length) throw new Error("top_k must include at least 1");
    const probes = {
      context_lengths: parseIntList(probeLengths, "probe context lengths"),
      max_positions: parseNum(probeMaxPositions, "probe max_positions", { integer: true, min: 1, max: 24 }) as number,
    };
    const ablations: string[] = [];
    if (ablateUnigram) ablations.push("unigram_context");
    if (ablateUniform) ablations.push("uniform_logits");
    const stopList = String(stopStrings || "").split(/\r?\n/).map((x) => x.trim()).filter(Boolean).slice(0, 8);
    const sample_config = {
      max_prompts: parseNum(samplePrompts, "sample max_prompts", { integer: true, min: 1, max: 4 }) as number,
      max_new_tokens: parseNum(sampleMaxNew, "sample max_new_tokens", { integer: true, min: 1, max: 32 }) as number,
      temperature: parseNum(sampleTemp, "sample temperature", { min: 0, max: 2 }) as number,
      seed: parseNum(sampleSeed, "sample seed", { integer: true, min: 0 }) as number,
      stop_strings: stopList,
      stop_on_eos: true,
    };
    if (!chosenDataset) throw new Error("Choose a corpus dataset first.");
    return {
      dataset_id: chosenDataset.id,
      expected_revision: chosenDataset.revision,
      split,
      ...(split === "test" ? { confirm_final_test: confirmFinal } : {}),
      config,
      max_examples: maxEx,
      weighting,
      calibration_bins: bins,
      top_k: topK,
      worst_positions: worst,
      include_samples: includeSamples,
      sample_config,
      ablations,
      probes,
      include_train_gap: includeTrainGap,
    };
  };

  const parseCustomPrompts = (): AnyRec[] | null => {
    const lines = String(customPromptsText || "").split(/\r?\n/).map((x) => x.trim()).filter(Boolean);
    if (!lines.length) return null;
    if (lines.length > 16) throw new Error("custom prompts are bounded to 16 lines");
    const out: AnyRec[] = [];
    for (const line of lines) {
      const idx = line.indexOf("=>");
      if (idx >= 0) {
        out.push({ text: line.slice(0, idx).trim(), expected: line.slice(idx + 2).trim() });
      } else {
        out.push({ text: line });
      }
    }
    return out;
  };

  const doRun = async () => {
    if (busy) return;
    setBusy("run");
    setError(null);
    setNotice(null);
    try {
      if (!baselineId) throw new Error("Save a checkpoint snapshot first (Run Training → Save named snapshot).");
      if (split === "test" && !confirmFinal) throw new Error("Explicit final test requires ticking the confirmation checkbox.");
      const body: AnyRec = { ...buildMetricBody(), checkpoint_id: baselineId };
      const custom = parseCustomPrompts();
      if (custom) body.custom_prompts = custom;
      const res = await api.post<AnyRec>("/eval/run", body);
      setResult(res);
      setCompareResult(null);
      setLoadedRunId(res.run_id || "");
      setNotice(res.available
        ? `Evaluated ${res.subject?.name || baselineId} on ${split} rows (${res.dataset?.windows_evaluated} window(s)); bound to checkpoint step ${res.subject?.step ?? "—"}, dataset rev ${res.dataset?.dataset_revision}, fp ${shortHash(res.dataset?.evaluation_rows_fingerprint, 18)}.${res.split?.explicit_final_test ? " Explicit final test recorded in the workspace ledger." : " Validation is separate from final test."}`
        : `Evaluation unavailable: ${res.reason}. No metrics were fabricated.`);
      await refreshEnv();
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  };

  const doCompare = async () => {
    if (busy) return;
    setBusy("compare");
    setError(null);
    setNotice(null);
    try {
      if (!baselineId) throw new Error("Choose a baseline checkpoint.");
      if (!candidateCps.length) throw new Error("Check at least one candidate checkpoint to compare against the baseline.");
      if (split === "test" && !confirmFinal) throw new Error("Explicit final test comparison requires ticking the confirmation checkbox.");
      const resamps = parseNum(bootstrapResamples, "bootstrap_resamples", { integer: true, min: 10, max: 1000 }) as number;
      const body: AnyRec = {
        ...buildMetricBody(),
        checkpoint_ids: [baselineId, ...candidateCps],
        include_samples: false,
        bootstrap_resamples: resamps,
        uncertainty_seed: 42,
      };
      const res = await api.post<AnyRec>("/eval/compare", body);
      setCompareResult(res);
      setResult(null);
      setLoadedRunId(res.run_id || "");
      setNotice(res.available
        ? `Compared ${[baselineId, ...candidateCps].length} checkpoints on the same aligned examples (${res.dataset?.windows_evaluated} window(s)); paired deltas and uncertainty are bound to example fp ${shortHash(res.aligned_examples_fingerprint, 18)}.`
        : `Comparison unavailable: ${res.reason}.`);
      await refreshEnv();
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  };

  const openRun = async (runId: string) => {
    if (busy) return;
    setBusy("loadrun");
    setError(null);
    setNotice(null);
    try {
      const r = await api.get<AnyRec>(`/eval/runs/${encodeURIComponent(runId)}`);
      const rec = r.run || {};
      const res = rec.result || {};
      setLoadedRunId(runId);
      if (rec.record_type === "comparison") { setCompareResult(res); setResult(null); }
      else { setResult(res); setCompareResult(null); }
      if (res.subject?.checkpoint_id) {
        setBaselineId(res.subject.checkpoint_id);
        if (res.dataset?.dataset_id) setDatasetId(res.dataset.dataset_id);
      }
      if (res.split?.name) setSplit(res.split.name as any);
      setNotice(`Loaded saved ${rec.record_type} run ${runId} bound to its stored checkpoint/dataset/config binding.`);
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  };

  const exportDefinitions = async () => {
    try {
      const r = await workspaceFetch("/api/eval/definitions?download=1");
      if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
      const text = await r.text();
      const blob = new Blob([text], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "glassbox-v2-eval-metric-definitions.json";
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      setNotice("Exported metric definitions JSON (definitions only, no private rows or prompts).");
    } catch (e: any) {
      setError(errText(e));
    }
  };

  const openDrilldown = (cpId: string, res: AnyRec, w: AnyRec, source: "evaluation" | "comparison", extra?: AnyRec) => {
    const cfg = res.config || {};
    const config: AnyRec = {
      sequence_length: cfg.sequence_length,
      stride: cfg.stride ?? null,
      truncation: Boolean(cfg.truncation),
      add_bos: Boolean(cfg.add_bos),
      add_eos: Boolean(cfg.add_eos),
      chat_loss: cfg.chat_loss || "all",
      padding_side: cfg.padding_side || "right",
    };
    setEvalDrilldown({
      checkpoint_id: cpId,
      checkpoint_name: extra?.checkpoint_name || null,
      run_id: res.run_id || null,
      dataset_id: res.dataset?.dataset_id,
      expected_revision: res.dataset?.dataset_revision,
      split: (res.split?.name || "validation") as any,
      confirm_final_test: Boolean(res.split?.final_test_confirmed),
      config,
      example_index: Number(w.example_index),
      position: Number(w.position),
      row_id: w.row_id,
      window_index: w.window_index,
      label_id: w.label_id,
      nll: w.nll,
      delta_nll: w.delta_nll_candidate_minus_baseline,
      baseline_checkpoint_id: extra?.baseline_checkpoint_id || null,
      candidate_checkpoint_id: extra?.candidate_checkpoint_id || cpId,
      source,
    });
    setTab("debug");
  };

  const runs: AnyRec[] = env?.runs || [];
  const finalTests: AnyRec[] = env?.final_tests || [];

  const res = result;
  const cmp = compareResult;

  const subjectPill = (res: AnyRec) => (
    <div className="row small" style={{ flexWrap: "wrap", gap: 6, marginTop: 6 }} data-testid="eval-binding">
      <span className="pill accent">checkpoint {res.subject?.name || "—"} · {res.subject?.checkpoint_id}</span>
      <span className="pill">step {res.subject?.step ?? "—"} / opt {res.subject?.optimizer_step ?? "—"}</span>
      <span className="pill mono" title={res.subject?.weights_digest}>weights {shortHash(res.subject?.weights_digest, 20)}</span>
      <span className="pill">dataset rev {res.dataset?.dataset_revision} · fp {shortHash(res.dataset?.evaluation_rows_fingerprint, 20)}</span>
      <span className={`pill ${res.split?.explicit_final_test ? "warn" : "ok"}`}>
        {res.split?.explicit_final_test ? "EXPLICIT FINAL TEST" : res.split?.name === "validation" ? "validation held-out" : "train fit diagnostic"}
      </span>
      <span className="pill">windows {res.dataset?.windows_evaluated ?? 0} · split rows used {res.dataset?.rows_used ?? 0}/{res.dataset?.rows_total ?? res.dataset?.rows_read ?? 0}</span>
      {res.config?.limited_subset && <span className="pill warn">capped at max_examples</span>}
      {res.state_safety?.rng_unchanged && <span className="pill ok">RNG unchanged</span>}
      {res.live_state_safety?.live_weights_unchanged && <span className="pill ok">live weights unchanged</span>}
    </div>
  );

  return (
    <Card
      title="Held-out evaluation & checkpoint comparison"
      hint="teacher forcing · exact match · top-k · NLL · perplexity · bits/byte · calibration · confusion · probes · paired deltas"
      actions={<button type="button" className="btn sm" data-testid="eval-export-defs" onClick={() => void exportDefinitions()}>Export metric definitions</button>}
    >
      <div data-testid="eval-workbench">
        <p className="small" style={{ marginTop: 0 }}>
          Evaluates saved checkpoints through <span className="mono">CheckpointStore.load_snapshot</span> on a private shadow model and held-out rows through{" "}
          <span className="mono">CorpusStore.evaluation_rows</span> (never train rows for held-out; train is read only for a labelled gap diagnostic). Per-token losses, ranks and probabilities come from{" "}
          <span className="mono">LossEngine</span>; scored UTF-8 byte denominators use ticket 39 byte-interval coverage. Evaluation never changes live weights, optimizer/sampler state or RNG. Validation may guide tuning; test requires explicit confirmation and is logged.
        </p>
        <ErrorBox error={error} />
        {notice && <div className="pill ok" role="status" data-testid="eval-notice" style={{ display: "block", whiteSpace: "normal", marginTop: 6 }}>{notice}</div>}

        {checkpoints.length === 0 ? (
          <EvalNeeds env={env} error={error} onRetry={() => { setError(null); void refreshEnv(); }} />
        ) : (
          <>
            <div className="grid3" style={{ marginTop: 10, alignItems: "start" }}>
              <Field label="Baseline / evaluated checkpoint">
                <select className="input" data-testid="eval-baseline-select" aria-label="Baseline checkpoint" value={baselineId} onChange={(e) => { setBaselineId(e.target.value); setCandidateIds((cur) => cur.filter((x) => x !== e.target.value)); }}>
                  {checkpoints.map((c) => (
                    <option key={c.checkpoint_id} value={c.checkpoint_id}>
                      {c.name} · step {c.step ?? 0} · {c.checkpoint_id}{c.is_latest ? " · latest" : ""}{c.is_best ? " · best" : ""}
                    </option>
                  ))}
                </select>
              </Field>
              <Field label="Dataset (owner-private corpus split)">
                <select className="input" data-testid="eval-dataset-select" aria-label="Evaluation dataset" value={datasetId} onChange={(e) => setDatasetId(e.target.value)}>
                  {datasets.length === 0 && <option value="">— no corpus datasets —</option>}
                  {datasets.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.name} · rev {d.revision} · {d.split_ready ? `train ${d.split_counts?.train ?? 0} / val ${d.split_counts?.validation ?? 0} / test ${d.split_counts?.test ?? 0}` : "no split"}{d.split_stale ? " · stale" : ""}
                    </option>
                  ))}
                </select>
              </Field>
              <Field label="Split (validation tuning vs explicit final test)">
                <select className="input" data-testid="eval-split-select" aria-label="Evaluation split" value={split} onChange={(e) => { setSplit(e.target.value as any); setConfirmFinal(false); }}>
                  <option value="validation">validation — held-out, may guide tuning</option>
                  <option value="test">test — EXPLICIT FINAL TEST (requires confirmation)</option>
                  <option value="train">train — fit diagnostic only (not held-out)</option>
                </select>
              </Field>
            </div>
            <div className="row small" style={{ flexWrap: "wrap", gap: 8, marginTop: 6 }}>
              {split === "test" && (
                <Check label={<span data-testid="eval-confirm-label">I confirm this is an explicit final test on the held-out test split (it will be recorded in the workspace ledger)</span>} checked={confirmFinal} onChange={setConfirmFinal} />
              )}
              {chosenDataset && (
                <span className="faint">
                  dataset binding: <span className="mono">{chosenDataset.id}</span> rev {chosenDataset.revision} · fp {shortHash(chosenDataset.fingerprint, 20)}
                </span>
              )}
            </div>

            <div style={{ marginTop: 10 }}>
              <span className="label">Compare candidates (checked against baseline; 1–3)</span>
              <div className="row small" style={{ flexWrap: "wrap", gap: 10, marginTop: 4 }} role="group" aria-label="Compare candidates" data-testid="eval-candidates">
                {checkpoints.filter((c) => c.checkpoint_id !== baselineId).map((c) => (
                  <span key={c.checkpoint_id} className="row" style={{ gap: 4 }}>
                    <input
                      type="checkbox" id={`eval-cand-${c.checkpoint_id}`} data-testid={`eval-candidate-${c.checkpoint_id}`}
                      checked={candidateIds.includes(c.checkpoint_id)}
                      onChange={() => toggleCandidate(c.checkpoint_id)}
                    />
                    <label htmlFor={`eval-cand-${c.checkpoint_id}`}>{c.name} · step {c.step ?? 0} <span className="faint mono">{c.checkpoint_id}</span></label>
                  </span>
                ))}
                {checkpoints.length < 2 && <span className="faint">Save a second snapshot to enable paired comparison.</span>}
              </div>
            </div>

            <div className="grid4" style={{ marginTop: 10 }}>
              <Field label="sequence_length (2–512)"><input className="input num" data-testid="eval-seq-len" value={seqLen} onChange={(e) => setSeqLen(e.target.value)} /></Field>
              <Field label="stride (blank = sequence_length)"><input className="input num" data-testid="eval-stride" value={stride} onChange={(e) => setStride(e.target.value)} placeholder="blank = seq len" /></Field>
              <Field label="max_examples (1–32)"><input className="input num" data-testid="eval-max-examples" value={maxExamples} onChange={(e) => setMaxExamples(e.target.value)} /></Field>
              <Field label="weighting">
                <select className="input" data-testid="eval-weighting" value={weighting} onChange={(e) => setWeighting(e.target.value)}>
                  <option value="token">token (each scored token weight 1)</option>
                  <option value="sampling_weight">sampling_weight (corpus row weight)</option>
                </select>
              </Field>
            </div>
            <div className="row small" style={{ flexWrap: "wrap", gap: 12, marginTop: 6 }}>
              <Check label="truncation (keep first seq_len tokens, report dropped)" checked={truncation} onChange={setTruncation} />
              <Check label="add_bos" checked={addBos} onChange={setAddBos} />
              <Check label="add_eos" checked={addEos} onChange={setAddEos} />
              <label className="row" style={{ gap: 4 }}>
                <span className="faint">chat_loss</span>
                <select className="input" style={{ width: 110 }} value={chatLoss} onChange={(e) => setChatLoss(e.target.value)}>
                  <option value="all">all</option>
                  <option value="assistant">assistant</option>
                </select>
              </label>
            </div>

            <div className="grid4" style={{ marginTop: 8 }}>
              <Field label="calibration bins (2–20)"><input className="input num" data-testid="eval-cal-bins" value={calBins} onChange={(e) => setCalBins(e.target.value)} /></Field>
              <Field label="top_k list (comma)"><input className="input" data-testid="eval-top-k" value={topKText} onChange={(e) => setTopKText(e.target.value)} /></Field>
              <Field label="worst_positions (1–25)"><input className="input num" data-testid="eval-worst-count" value={worstPositions} onChange={(e) => setWorstPositions(e.target.value)} /></Field>
              <Field label="probe context lengths (comma, blank off)"><input className="input" data-testid="eval-probe-lengths" value={probeLengths} onChange={(e) => setProbeLengths(e.target.value)} /></Field>
            </div>
            <div className="grid4" style={{ marginTop: 8 }}>
              <Field label="probe max positions (1–24)"><input className="input num" data-testid="eval-probe-max" value={probeMaxPositions} onChange={(e) => setProbeMaxPositions(e.target.value)} /></Field>
              <Field label="sample max prompts (1–4)"><input className="input num" data-testid="eval-sample-prompts" value={samplePrompts} onChange={(e) => setSamplePrompts(e.target.value)} /></Field>
              <Field label="sample max new tokens (1–32)"><input className="input num" data-testid="eval-sample-max-new" value={sampleMaxNew} onChange={(e) => setSampleMaxNew(e.target.value)} /></Field>
              <Field label="sample temperature (0 = greedy)"><input className="input num" data-testid="eval-sample-temp" value={sampleTemp} onChange={(e) => setSampleTemp(e.target.value)} /></Field>
            </div>
            <div className="grid4" style={{ marginTop: 8 }}>
              <Field label="sample seed"><input className="input num" data-testid="eval-sample-seed" value={sampleSeed} onChange={(e) => setSampleSeed(e.target.value)} /></Field>
              <Field label="bootstrap resamples (10–1000)"><input className="input num" data-testid="eval-bootstrap" value={bootstrapResamples} onChange={(e) => setBootstrapResamples(e.target.value)} /></Field>
              <Field label="custom stop strings (one per line, max 8)"><input className="input" data-testid="eval-stop-strings" value={stopStrings} onChange={(e) => setStopStrings(e.target.value)} placeholder={"e.g. fill in one stop string per line"} /></Field>
              <div className="col small" style={{ gap: 4 }}>
                <Check label="include completion samples" checked={includeSamples} onChange={setIncludeSamples} />
                <Check label="context ablation: unigram_context" checked={ablateUnigram} onChange={setAblateUnigram} />
                <Check label="analytic baseline: uniform_logits" checked={ablateUniform} onChange={setAblateUniform} />
                <Check label="compare train/validation gap (fit diagnostic)" checked={includeTrainGap} onChange={setIncludeTrainGap} />
              </div>
            </div>
            <Field label="Custom bounded prompt set (one per line, optional ' => expected' for completion exact match; max 16 lines, 2000 chars each)">
              <textarea
                className="input mono" rows={2} data-testid="eval-custom-prompts"
                value={customPromptsText} onChange={(e) => setCustomPromptsText(e.target.value)}
                placeholder="Example: row 0: alpha =>  beta"
              />
            </Field>

            <div className="row" style={{ flexWrap: "wrap", gap: 8, marginTop: 10 }}>
              <button
                type="button" className={`btn ${split === "test" ? "danger" : "primary"}`} data-testid="eval-run-button"
                disabled={!!busy || !baselineId || !chosenDataset || (split === "test" && !confirmFinal)}
                onClick={() => void doRun()}
              >
                {split === "test" ? "Run explicit final test" : split === "validation" ? "Evaluate held-out validation" : "Evaluate train (diagnostic)"}
              </button>
              <button type="button" className="btn" data-testid="eval-compare-button" disabled={!!busy || !baselineId || !candidateCps.length || !chosenDataset || (split === "test" && !confirmFinal)} onClick={() => void doCompare()}>
                Compare baseline vs {candidateCps.length} candidate{candidateCps.length === 1 ? "" : "s"}
              </button>
              <Loading on={!!busy} label={busy === "compare" ? "comparing checkpoints…" : busy === "loadrun" ? "loading saved run…" : "evaluating…"} />
              <span className="faint small">Explicit final test button is red and disabled until confirmation is ticked.</span>
            </div>
          </>
        )}

        {res && (
          <div style={{ marginTop: 14 }} data-testid="eval-result">
            <div className="card-head" style={{ marginBottom: 4 }}>
              <h3 style={{ margin: 0 }}>Evaluation result <span className="pill mono">{res.run_id || loadedRunId || "unsaved"}</span></h3>
              <SparklineNote label="authoritative Python/PyTorch; derived values labelled" />
            </div>
            {subjectPill(res)}
            {!res.available ? (
              <div className="pill warn" data-testid="eval-empty" style={{ display: "block", whiteSpace: "normal", padding: 10, marginTop: 8 }}>
                <b>Unavailable:</b> {res.reason}. {res.reason === "empty_evaluation_split" || res.reason === "split_missing" ? "This split has no held-out rows; no metrics, calibration or samples are fabricated." : "No metrics are shown."}
                {" "}split counts: {JSON.stringify(res.dataset?.split_counts || null)} · rows read {res.dataset?.rows_read ?? 0}.
              </div>
            ) : (
              <>
                <div className="grid4" style={{ marginTop: 8 }}>
                  <MetricTile label="NLL (weighted mean)" value={numText(res.metrics?.nll_mean)} sub={`denominator ${intText(res.metrics?.effective_count)} · tokens ${intText(res.metrics?.token_count)}`} info="eval_nll" />
                  <MetricTile label="Perplexity" value={numText(res.metrics?.perplexity)} sub="exp(NLL), overflow guarded" info="perplexity" />
                  <MetricTile label="Bits per byte" value={res.bytes?.available ? numText(res.bytes?.bits_per_byte) : "unavailable"} sub={res.bytes?.available ? `${intText(res.bytes?.scored_utf8_bytes)} scored B · ${intText(res.bytes?.scored_token_count)} tokens` : res.bytes?.reason} info="bits_per_byte" />
                  <MetricTile label="Top-1 / exact match" value={pct(res.metrics?.top_k_accuracy?.["1"])} sub={`seq exact ${pct(res.metrics?.exact_match?.sequence_exact_match)} (${res.metrics?.exact_match?.sequence_correct_examples ?? 0}/${res.metrics?.exact_match?.sequence_example_count ?? 0} windows)`} />
                </div>
                <div className="grid4" style={{ marginTop: 8 }}>
                  <MetricTile label="Bits per byte (content only)" value={res.bytes?.content_only?.available ? numText(res.bytes?.content_only?.bits_per_byte) : "unavailable"} sub={res.bytes?.content_only?.available ? `${intText(res.bytes?.content_only?.scored_utf8_bytes)} B scored · template-only ${intText(res.bytes?.content_only?.excluded_template_bytes)} B excluded` : res.bytes?.content_only?.reason} />
                  <MetricTile label="Calibration ECE / MCE" value={`${numText(res.calibration?.ece)} / ${numText(res.calibration?.mce)}`} sub={`${res.calibration?.bins ?? 0} equal-width confidence bins`} info="calibration" />
                  <MetricTile label="Representation weights" value={intText(res.metrics?.weight_sum)} sub={`effective_count ${intText(res.metrics?.effective_count)} · skipped ${intText(res.metrics?.skipped_count)}`} />
                  <MetricTile label="Ignored / padding" value={intText(res.token_accounting?.total_positions)} sub={`scored ${intText(res.token_accounting?.included_scored)} · ignored reasons ${JSON.stringify(Object.fromEntries(Object.entries(res.token_accounting || {}).filter(([k]) => !["total_positions", "included_scored", "included_nonfinite_or_unranked"].includes(k))))}`} />
                </div>

                <div className="grid2" style={{ marginTop: 10, alignItems: "start" }}>
                  <Card title="Top-k accuracy & exact match" hint="deterministic rank with lowest-id tie break">
                    <div className="scroll-x"><table className="small" style={{ width: "100%", borderCollapse: "collapse" }} data-testid="eval-topk-table">
                      <thead><tr><th align="left">metric</th><th align="right">accuracy</th><th align="right">correct</th><th align="right">weight</th></tr></thead>
                      <tbody>
                        {Object.entries(res.metrics?.top_k_accuracy || {}).map(([k, v]) => (
                          <tr key={k}>
                            <td>top-{k} {k === "1" ? "(exact match)" : ""}</td>
                            <td align="right" className="mono">{pct(v)}</td>
                            <td align="right" className="mono">{intText(res.metrics?.top_k?.correct_tokens?.[k])}</td>
                            <td align="right" className="mono">{intText(res.metrics?.weight_sum)}</td>
                          </tr>
                        ))}
                        <tr>
                          <td>sequence exact match (all scored tokens top-1)</td>
                          <td align="right" className="mono">{pct(res.metrics?.exact_match?.sequence_exact_match)}</td>
                          <td align="right" className="mono">{intText(res.metrics?.exact_match?.sequence_correct_examples)}</td>
                          <td align="right" className="mono">{intText(res.metrics?.exact_match?.sequence_example_count)} windows</td>
                        </tr>
                      </tbody>
                    </table></div>
                    <p className="faint small" style={{ marginTop: 6 }}>
                      Bytes accounting: rendered {intText(res.bytes?.rendered_utf8_bytes)} B = template-only {intText(res.bytes?.template_only_utf8_bytes)} B + content {intText(res.bytes?.content_utf8_bytes)} B; scored union {intText(res.bytes?.scored_utf8_bytes)} B; unscored rendered {intText(res.bytes?.unscored_rendered_utf8_bytes)} B; zero-span scored tokens (BOS/EOS/special) {intText(res.bytes?.zero_span_target_tokens)} contribute NLL but no byte span; invalid offsets {intText(res.bytes?.invalid_span_target_tokens)}.
                    </p>
                    <details className="explain">
                      <summary>Per-example summaries ({res.examples?.length ?? 0} windows)</summary>
                      <div className="scroll-x"><table className="small" style={{ width: "100%", borderCollapse: "collapse" }}>
                        <thead><tr><th align="left">#</th><th align="left">row</th><th align="right">tokens</th><th align="right">NLL</th><th align="right">acc</th><th align="right">BPB</th><th align="right">dropped</th></tr></thead>
                        <tbody>
                          {(res.examples || []).map((e: AnyRec) => (
                            <tr key={e.example_index}>
                              <td className="mono">{e.example_index}</td>
                              <td className="mono">{e.row_id} <span className="faint">w{e.window_index}</span></td>
                              <td align="right" className="mono">{e.token_count}</td>
                              <td align="right" className="mono">{numText(e.mean_nll)}</td>
                              <td align="right" className="mono">{pct(e.top1_accuracy)}</td>
                              <td align="right" className="mono">{numText(e.bits_per_byte)}</td>
                              <td align="right" className="mono">{e.dropped_tokens ?? "—"}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table></div>
                    </details>
                  </Card>

                  <Card title="Calibration bins" hint={`ECE ${numText(res.calibration?.ece)} · MCE ${numText(res.calibration?.mce)}`}>
                    <div className="scroll-x"><table className="small" style={{ width: "100%", borderCollapse: "collapse" }} data-testid="eval-calibration-table">
                      <thead><tr><th align="left">confidence bin</th><th align="right">count</th><th align="right">weight</th><th align="right">mean conf</th><th align="right">accuracy</th><th align="right">gap</th></tr></thead>
                      <tbody>
                        {(res.calibration?.bins_detail || []).map((b: AnyRec) => (
                          <tr key={b.index} className={b.empty ? "faint" : ""}>
                            <td className="mono">[{Number(b.lo).toFixed(2)}, {Number(b.hi).toFixed(2)}{b.upper_inclusive ? "]" : ")"}</td>
                            <td align="right" className="mono">{b.count}</td>
                            <td align="right" className="mono">{numText(b.weight, 4)}</td>
                            <td align="right" className="mono">{numText(b.mean_confidence, 4)}</td>
                            <td align="right" className="mono">{numText(b.accuracy, 4)}</td>
                            <td align="right" className="mono">{numText(b.gap, 4)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table></div>
                    <p className="faint small">Equal-width bins over [0,1], top-1 predicted probability vs top-1 correctness, weighted by token weights; ECE = Σ (W_b/W)·|accuracy_b − confidence_b|.</p>
                  </Card>
                </div>

                <div className="grid2" style={{ marginTop: 10, alignItems: "start" }}>
                  <Card title="Confusion by token" hint="target id vs top-1 prediction (bounded top pairs)">
                    <div className="row small" style={{ flexWrap: "wrap", gap: 4 }}>
                      {(res.confusion?.pairs || []).slice(0, 16).map((p: AnyRec, i: number) => (
                        <span key={i} className="pill mono" title={`target ${p.label} ${JSON.stringify(p.label_text)} → pred ${p.pred} ${JSON.stringify(p.pred_text)}`}>
                          {JSON.stringify(p.label_text)}→{JSON.stringify(p.pred_text)} ×{p.count}
                        </span>
                      ))}
                      {(!res.confusion?.pairs || res.confusion.pairs.length === 0) && <span className="faint">No scored tokens.</span>}
                    </div>
                    <details className="explain" style={{ marginTop: 6 }}>
                      <summary>Per-target token accuracy ({res.confusion?.by_target?.length ?? 0} shown)</summary>
                      <div className="scroll-x"><table className="small" style={{ width: "100%", borderCollapse: "collapse" }}>
                        <thead><tr><th align="left">target token</th><th align="right">count</th><th align="right">correct</th><th align="right">acc</th><th align="right">mean NLL</th></tr></thead>
                        <tbody>
                          {(res.confusion?.by_target || []).map((t: AnyRec) => (
                            <tr key={t.label}>
                              <td><span className="mono">{t.label}</span> {JSON.stringify(t.label_text)}</td>
                              <td align="right" className="mono">{t.count}</td>
                              <td align="right" className="mono">{t.correct_count}</td>
                              <td align="right" className="mono">{pct(t.accuracy)}</td>
                              <td align="right" className="mono">{numText(t.mean_nll)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table></div>
                    </details>
                  </Card>
                  <Card title="Context retention probes & deterministic ablations" hint="positions reset to 0; no RNG">
                    {res.probes?.available ? (
                      <div className="scroll-x"><table className="small" style={{ width: "100%", borderCollapse: "collapse" }} data-testid="eval-probes-table">
                        <thead><tr><th align="left">context K</th><th align="right">count</th><th align="right">mean NLL</th><th align="right">Δ vs full</th><th align="right">retention</th></tr></thead>
                        <tbody>
                          {(res.probes?.table || []).map((row: AnyRec) => (
                            <tr key={row.context_length}>
                              <td className="mono">{row.context_length}</td>
                              <td align="right" className="mono">{row.count}</td>
                              <td align="right" className="mono">{numText(row.mean_nll)}</td>
                              <td align="right" className="mono">{numText(row.delta_vs_full_nll)}</td>
                              <td align="right" className="mono">{numText(row.retention_fraction)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table></div>
                    ) : <p className="faint small">Probes unavailable: {res.probes?.reason || "not requested"} (full-window mean NLL {numText(res.probes?.full_window_mean_nll)}).</p>}
                    <p className="faint small">Selected {res.probes?.selected_positions ?? 0}/{res.probes?.eligible_positions ?? 0} deterministic positions; Δ = probe NLL − full-window NLL (positive means less context is worse).</p>
                    <div className="scroll-x"><table className="small" style={{ width: "100%", borderCollapse: "collapse" }}>
                      <thead><tr><th align="left">ablation</th><th align="left">kind</th><th align="right">mean NLL</th><th align="right">Δ vs full</th><th align="left">note</th></tr></thead>
                      <tbody>
                        {(res.ablations || []).map((a: AnyRec) => (
                          <tr key={a.name}>
                            <td className="mono">{a.name}</td>
                            <td>{a.kind}</td>
                            <td align="right" className="mono">{numText(a.mean_nll)}</td>
                            <td align="right" className="mono">{numText(a.delta_nll_vs_full)}</td>
                            <td className="faint">{a.available === false ? a.reason : a.description}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table></div>
                    <details className="explain" style={{ marginTop: 6 }}>
                      <summary>Position buckets (available input context length inside each window)</summary>
                      <div className="scroll-x"><table className="small" style={{ width: "100%", borderCollapse: "collapse" }}>
                        <thead><tr><th align="left">context bucket</th><th align="right">tokens</th><th align="right">mean NLL</th></tr></thead>
                        <tbody>
                          {(res.position_buckets || []).map((b: AnyRec) => (
                            <tr key={b.bucket}><td>{b.bucket}</td><td align="right" className="mono">{b.token_count}</td><td align="right" className="mono">{numText(b.mean_nll)}</td></tr>
                          ))}
                        </tbody>
                      </table></div>
                    </details>
                  </Card>
                </div>

                <Card title="Worst scored positions" hint="click to drill down to the exact logits/tokens in Debug" style={{ marginTop: 10 }}>
                  <div style={{ overflowX: "auto" }}>
                    <table className="small" style={{ width: "100%", borderCollapse: "collapse" }} data-testid="eval-worst-table">
                      <thead><tr><th align="left">#</th><th align="left">row / window</th><th align="left">pos</th><th align="right">NLL</th><th align="right">p(target)</th><th align="right">rank</th><th align="left">input → target</th><th align="left">top prediction</th><th align="left">drilldown</th></tr></thead>
                      <tbody>
                        {(res.worst_positions || []).map((w: AnyRec, i: number) => (
                          <tr key={`${w.example_index}-${w.position}`}>
                            <td className="mono">{i + 1}</td>
                            <td className="mono">{w.row_id} <span className="faint">ex{w.example_index} w{w.window_index}</span></td>
                            <td className="mono">{w.position} <span className="faint">local {w.local_position}</span></td>
                            <td align="right" className="mono"><b>{numText(w.nll)}</b></td>
                            <td align="right" className="mono">{numText(w.target_probability)}</td>
                            <td align="right" className="mono">{w.target_rank ?? "—"}</td>
                            <td>{JSON.stringify(w.input_text)} → {JSON.stringify(w.label_text)} <span className="faint mono">({w.input_id}→{w.label_id})</span></td>
                            <td>{JSON.stringify(w.top_text)} <span className="faint">p={numText(w.top_probability)}</span></td>
                            <td>
                              <button type="button" className="btn sm" data-testid={`eval-open-debug-${i}`} onClick={() => openDrilldown(res.subject?.checkpoint_id, res, w, "evaluation", { checkpoint_name: res.subject?.name })}>
                                Open in Debug
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <p className="faint small">Worst positions are sorted by target NLL over included scored tokens; opening one switches to Debug and recomputes the exact position with the saved checkpoint snapshot (no live state mutation).</p>
                </Card>

                {res.samples && (
                  <Card title="Completion samples" hint={res.samples.available ? `${res.samples.count} sample(s) · ${res.samples.method}` : res.samples.reason} style={{ marginTop: 10 }}>
                    {res.samples.available ? (res.samples.samples || []).map((s: AnyRec, i: number) => (
                      <div key={i} className="small" data-testid={`eval-sample-${i}`} style={{ borderTop: i ? "1px solid var(--border)" : undefined, paddingTop: i ? 6 : 0, marginTop: i ? 6 : 0 }}>
                        <div className="row" style={{ flexWrap: "wrap", gap: 4 }}>
                          <span className={`pill ${s.sampled ? "warn" : ""}`}>{s.sampled ? "SAMPLED (local seeded generator)" : "GREEDY (deterministic argmax)"}</span>
                          <span className="pill">row {s.row_id} w{s.window_index}</span>
                          <span className="pill mono">seed {s.seed_used}</span>
                          <span className="pill">temp {s.temperature}</span>
                          <span className="pill">stop: {s.stop_reason}{s.matched_stop ? ` (${JSON.stringify(s.matched_stop)})` : ""}</span>
                        </div>
                        <div style={{ marginTop: 4 }}><span className="faint">prompt:</span> <span className="mono">{JSON.stringify(s.prompt_text)}</span></div>
                        <div><span className="faint">reference:</span> <span className="mono">{JSON.stringify(s.reference_text)}</span> <span className="faint">(derived from held-out row tokens)</span></div>
                        <div><span className="faint">generated (raw decode):</span> <span className="mono">{JSON.stringify(s.generated_text)}</span></div>
                        <div><span className="faint">output (stop markers excluded):</span> <span className="mono">{JSON.stringify(s.output_text)}</span></div>
                      </div>
                    )) : <p className="faint small">Samples unavailable: {res.samples.reason}.</p>}
                  </Card>
                )}

                {res.prompt_set && (
                  <Card title="Custom bounded prompt set" hint={res.prompt_set.available ? `${res.prompt_set.prompt_count} prompt(s) teacher-forced + completed` : `unavailable: ${res.prompt_set.reason}`} style={{ marginTop: 10 }}>
                    {res.prompt_set.available ? (
                      <>
                        <div className="row small" style={{ flexWrap: "wrap", gap: 6 }}>
                          <span className="pill">NLL <b className="num">{numText(res.prompt_set.metrics?.nll_mean)}</b></span>
                          <span className="pill">perplexity <b className="num">{numText(res.prompt_set.metrics?.perplexity)}</b></span>
                          <span className="pill">top1 {pct(res.prompt_set.metrics?.top_k_accuracy?.["1"])}</span>
                          <span className="pill">BPB <b className="num">{numText(res.prompt_set.bytes?.bits_per_byte)}</b> ({intText(res.prompt_set.bytes?.scored_utf8_bytes)} B)</span>
                          {res.prompt_set.exact_match?.available && <span className="pill accent">completion exact match {res.prompt_set.exact_match.correct}/{res.prompt_set.exact_match.checked}</span>}
                        </div>
                        <p className="faint small" style={{ marginTop: 4 }}>{res.prompt_set.exact_match?.definition}</p>
                        {(res.prompt_set.completions || []).map((c: AnyRec, i: number) => (
                          <div key={i} className="small" data-testid={`eval-prompt-completion-${i}`} style={{ borderTop: i ? "1px solid var(--border)" : undefined, paddingTop: i ? 6 : 0, marginTop: i ? 6 : 0 }}>
                            <div className="row" style={{ flexWrap: "wrap", gap: 4 }}>
                              <span className={`pill ${c.sampled ? "warn" : ""}`}>{c.sampled ? "SAMPLED" : "GREEDY"}</span>
                              <span className="pill">prompt #{c.index}</span>
                              <span className="pill">stop: {c.stop_reason || c.reason || "—"}{c.matched_stop ? ` (${JSON.stringify(c.matched_stop)})` : ""}</span>
                              {c.expected !== null && c.expected !== undefined && <span className={`pill ${c.exact_match_expected ? "ok" : "warn"}`}>exact match: {String(c.exact_match_expected)}</span>}
                            </div>
                            <div><span className="faint">prompt:</span> <span className="mono">{JSON.stringify(c.prompt_text)}</span></div>
                            {c.expected !== null && c.expected !== undefined && <div><span className="faint">expected:</span> <span className="mono">{JSON.stringify(c.expected)}</span></div>}
                            <div><span className="faint">generated:</span> <span className="mono">{JSON.stringify(c.generated_text ?? "")}</span></div>
                            <div><span className="faint">output:</span> <span className="mono">{JSON.stringify(c.output_text ?? "")}</span></div>
                          </div>
                        ))}
                      </>
                    ) : <p className="faint small">Prompt set unavailable: {res.prompt_set.reason} ({res.prompt_set.error_message}).</p>}
                  </Card>
                )}

                <details className="explain" style={{ marginTop: 10 }}>
                  <summary>Metric definitions, window & denominator rules, binding safety</summary>
                  <div className="small">
                    <p><b>Split:</b> {res.split?.label}. Validation may guide tuning; explicit final test is recorded in the workspace ledger. Train is never held-out evidence.</p>
                    <p><b>Window config:</b> sequence_length {res.config?.sequence_length} · stride {res.config?.stride} · truncation {String(res.config?.truncation)} · add_bos {String(res.config?.add_bos)} · add_eos {String(res.config?.add_eos)} · chat_loss {res.config?.chat_loss} · weighting {res.config?.weighting} · objective {res.config?.objective}.</p>
                    <p><b>Denominator:</b> {res.metrics?.token_nll?.formula}; effective_count {numText(res.metrics?.token_nll?.denominator)} · token_count {res.metrics?.token_count}. LossEngine main_loss {numText(res.metrics?.token_nll?.loss_engine_main_loss)} · agreement {JSON.stringify(res.metrics?.token_nll?.agreement_with_loss_engine)}.</p>
                    <p><b>Bytes:</b> {res.bytes?.coverage_method}. {res.bytes?.reason ? `Unavailable: ${res.bytes.reason}.` : `Available: ${numText(res.bytes?.bits_per_byte)} bits/byte = (${numText(res.bytes?.nats_scored)} nats / ln 2) / ${intText(res.bytes?.scored_utf8_bytes)} scored UTF-8 bytes.`}</p>
                    <p><b>Isolation:</b> {res.state_safety?.note}. RNG proof: {res.labels?.rng_proof}. Live state: {JSON.stringify(res.live_state_safety?.before || null)} → {JSON.stringify(res.live_state_safety?.after || null)}.</p>
                    <p><b>Definitions:</b> export the full JSON via “Export metric definitions” for exact formulas for stride, BOS/EOS, truncation, stop rules, denominators, calibration, paired deltas and probes.</p>
                  </div>
                </details>
              </>
            )}
          </div>
        )}

        {cmp && (
          <div style={{ marginTop: 14 }} data-testid="eval-compare-result">
            <div className="card-head" style={{ marginBottom: 4 }}>
              <h3 style={{ margin: 0 }}>Checkpoint comparison <span className="pill mono">{cmp.run_id || loadedRunId || "unsaved"}</span></h3>
              <span className="faint small">paired on the same aligned examples; negative NLL/BPB/ECE delta = candidate better</span>
            </div>
            {cmp.split && (
              <div className="row small" style={{ flexWrap: "wrap", gap: 6 }}>
                <span className={`pill ${cmp.split.explicit_final_test ? "warn" : "ok"}`}>{cmp.split.explicit_final_test ? "EXPLICIT FINAL TEST" : cmp.split.name === "validation" ? "validation held-out" : "train fit diagnostic"}</span>
                <span className="pill">dataset rev {cmp.dataset?.dataset_revision} · fp {shortHash(cmp.dataset?.evaluation_rows_fingerprint, 20)}</span>
                <span className="pill mono">aligned examples fp {shortHash(cmp.aligned_examples_fingerprint, 20)}</span>
                <span className="pill">windows {cmp.dataset?.windows_evaluated ?? "—"}</span>
                {cmp.state_safety?.rng_unchanged && <span className="pill ok">RNG unchanged</span>}
                {cmp.live_state_safety?.live_weights_unchanged && <span className="pill ok">live weights unchanged</span>}
              </div>
            )}
            {!cmp.available ? (
              <div className="pill warn" style={{ display: "block", whiteSpace: "normal", padding: 10, marginTop: 8 }}>
                Comparison unavailable: {cmp.reason}. No paired deltas were invented.
              </div>
            ) : (
              <>
                {(cmp.pairs || []).map((p: AnyRec, pi: number) => (
                  <Card
                    key={p.candidate_checkpoint_id}
                    title={`${p.baseline_subject?.name || p.baseline_checkpoint_id} → ${p.candidate_subject?.name || p.candidate_checkpoint_id}`}
                    hint={`baseline step ${p.baseline_subject?.step ?? "—"} vs candidate step ${p.candidate_subject?.step ?? "—"}`}
                    style={{ marginTop: 10 }}
                  >
                    <div data-testid={`eval-pair-${pi}`}>
                      <div className="row small" style={{ flexWrap: "wrap", gap: 6 }}>
                        <span className={`pill ${Number(p.deltas?.nll_mean) < 0 ? "ok" : Number(p.deltas?.nll_mean) > 0 ? "warn" : ""}`}>Δ NLL <b className="num">{numText(p.deltas?.nll_mean)}</b></span>
                        <span className="pill">Δ perplexity <b className="num">{numText(p.deltas?.perplexity)}</b></span>
                        <span className="pill">Δ BPB <b className="num">{numText(p.deltas?.bits_per_byte)}</b></span>
                        <span className="pill">Δ top1 <b className="num">{numText(p.deltas?.top1_accuracy)}</b></span>
                        <span className="pill">Δ ECE <b className="num">{numText(p.deltas?.calibration_ece)}</b></span>
                        <span className="pill">Δ seq exact <b className="num">{numText(p.deltas?.sequence_exact_match)}</b></span>
                        <span className="pill mono">weights {shortHash(p.candidate_subject?.weights_digest, 16)} vs {shortHash(p.baseline_subject?.weights_digest, 16)}</span>
                      </div>
                      <div className="scroll-x"><table className="small" style={{ width: "100%", borderCollapse: "collapse", marginTop: 6 }} data-testid="eval-pair-deltas">
                        <thead><tr><th align="left">top-k delta</th><th align="right">Δ accuracy (candidate − baseline)</th></tr></thead>
                        <tbody>
                          {Object.entries(p.deltas?.top_k_accuracy || {}).map(([k, v]) => (
                            <tr key={k}><td>top-{k}</td><td align="right" className="mono">{numText(v)}</td></tr>
                          ))}
                        </tbody>
                      </table></div>
                      <div className="grid2" style={{ marginTop: 8, alignItems: "start" }}>
                        <div>
                          <span className="label">Paired example deltas & uncertainty</span>
                          <div className="row small" style={{ flexWrap: "wrap", gap: 6, marginTop: 4 }}>
                            <span className="pill">examples {p.uncertainty?.count ?? 0} · tokens {p.paired?.token_count ?? 0}</span>
                            <span className="pill">mean Δ <b className="num">{numText(p.uncertainty?.mean_delta)}</b></span>
                            <span className="pill">median Δ {numText(p.uncertainty?.median_delta)}</span>
                            <span className="pill">SE {numText(p.uncertainty?.standard_error)}</span>
                            <span className="pill accent">95% CI [{numText(p.uncertainty?.ci95_lower)}, {numText(p.uncertainty?.ci95_upper)}]</span>
                            <span className="pill ok">improved {p.uncertainty?.improved_examples}</span>
                            <span className="pill warn">regressed {p.uncertainty?.regressed_examples}</span>
                            <span className="pill">tied {p.uncertainty?.tied_examples}</span>
                            <span className="pill mono">bootstrap {p.uncertainty?.resamples} seed {p.uncertainty?.seed}</span>
                          </div>
                          <p className="faint small">Paired delta = candidate mean NLL − baseline mean NLL per aligned window; deterministic bootstrap uses an isolated local RNG (global training RNG untouched).</p>
                          <details className="explain">
                            <summary>Paired examples ({p.paired?.examples?.length ?? 0})</summary>
                            <div className="scroll-x"><table className="small" style={{ width: "100%", borderCollapse: "collapse" }}>
                              <thead><tr><th align="left">#</th><th align="left">row / w</th><th align="right">baseline NLL</th><th align="right">candidate NLL</th><th align="right">Δ</th></tr></thead>
                              <tbody>
                                {(p.paired?.examples || []).map((e: AnyRec) => (
                                  <tr key={e.example_index}>
                                    <td className="mono">{e.example_index}</td>
                                    <td className="mono">{e.row_id} <span className="faint">w{e.window_index}</span></td>
                                    <td align="right" className="mono">{numText(e.baseline_mean_nll)}</td>
                                    <td align="right" className="mono">{numText(e.candidate_mean_nll)}</td>
                                    <td align="right" className="mono">{numText(e.delta_nll_candidate_minus_baseline)}</td>
                                  </tr>
                                ))}
                              </tbody>
                            </table></div>
                          </details>
                        </div>
                        <div>
                          <span className="label">Train / validation gap (fit diagnostic, NOT held-out)</span>
                          {cmp.train_validation_gap?.available ? (
                            <div className="scroll-x"><table className="small" style={{ width: "100%", borderCollapse: "collapse", marginTop: 4 }} data-testid="eval-gap-table">
                              <thead><tr><th align="left">checkpoint</th><th align="right">train NLL</th><th align="right">validation NLL</th><th align="right">gap (val − train)</th><th align="right">train top1</th><th align="right">val top1</th></tr></thead>
                              <tbody>
                                {(cmp.train_validation_gap.rows || []).map((g: AnyRec) => (
                                  <tr key={g.checkpoint_id}>
                                    <td className="mono">{g.name || g.checkpoint_id} <span className="faint">step {g.step ?? "—"}</span></td>
                                    <td align="right" className="mono">{numText(g.train_nll_mean)}</td>
                                    <td align="right" className="mono">{numText(g.validation_nll_mean)}</td>
                                    <td align="right" className="mono"><b>{numText(g.gap_nll_validation_minus_train)}</b></td>
                                    <td align="right" className="mono">{pct(g.train_top1_accuracy)}</td>
                                    <td align="right" className="mono">{pct(g.validation_top1_accuracy)}</td>
                                  </tr>
                                ))}
                              </tbody>
                            </table></div>
                          ) : <p className="faint small">Gap unavailable: {cmp.train_validation_gap?.reason}. (Only computed on validation split with include_train_gap.)</p>}
                          <p className="faint small">{cmp.train_validation_gap?.definition}</p>
                        </div>
                      </div>
                      <div className="grid2" style={{ marginTop: 8, alignItems: "start" }}>
                        <div>
                          <span className="label">Worst regressions (candidate worse than baseline, click to inspect in Debug)</span>
                          <div className="scroll-x"><table className="small" style={{ width: "100%", borderCollapse: "collapse" }} data-testid="eval-worst-regressions">
                            <thead><tr><th align="left">row / pos</th><th align="left">input→target</th><th align="right">baseline</th><th align="right">candidate</th><th align="right">Δ NLL</th><th align="left"></th></tr></thead>
                            <tbody>
                              {(p.worst_regressions || []).map((w: AnyRec, wi: number) => (
                                <tr key={`${w.example_index}-${w.position}`}>
                                  <td className="mono">{w.row_id} <span className="faint">ex{w.example_index} p{w.position}</span></td>
                                  <td>{JSON.stringify(w.input_text)} → {JSON.stringify(w.label_text)}</td>
                                  <td align="right" className="mono">{numText(w.baseline_nll)}</td>
                                  <td align="right" className="mono">{numText(w.candidate_nll)}</td>
                                  <td align="right" className="mono"><b>{numText(w.delta_nll_candidate_minus_baseline)}</b></td>
                                  <td><button type="button" className="btn sm" data-testid={`eval-compare-open-debug-reg-${pi}-${wi}`} onClick={() => openDrilldown(p.candidate_checkpoint_id, cmp, w, "comparison", { checkpoint_name: p.candidate_subject?.name, baseline_checkpoint_id: p.baseline_checkpoint_id, candidate_checkpoint_id: p.candidate_checkpoint_id })}>Open in Debug</button></td>
                                </tr>
                              ))}
                            </tbody>
                          </table></div>
                        </div>
                        <div>
                          <span className="label">Best improvements (candidate better than baseline, click to inspect in Debug)</span>
                          <div className="scroll-x"><table className="small" style={{ width: "100%", borderCollapse: "collapse" }} data-testid="eval-best-improvements">
                            <thead><tr><th align="left">row / pos</th><th align="left">input→target</th><th align="right">baseline</th><th align="right">candidate</th><th align="right">Δ NLL</th><th align="left"></th></tr></thead>
                            <tbody>
                              {(p.best_improvements || []).map((w: AnyRec, wi: number) => (
                                <tr key={`${w.example_index}-${w.position}`}>
                                  <td className="mono">{w.row_id} <span className="faint">ex{w.example_index} p{w.position}</span></td>
                                  <td>{JSON.stringify(w.input_text)} → {JSON.stringify(w.label_text)}</td>
                                  <td align="right" className="mono">{numText(w.baseline_nll)}</td>
                                  <td align="right" className="mono">{numText(w.candidate_nll)}</td>
                                  <td align="right" className="mono"><b>{numText(w.delta_nll_candidate_minus_baseline)}</b></td>
                                  <td><button type="button" className="btn sm" data-testid={`eval-compare-open-debug-best-${pi}-${wi}`} onClick={() => openDrilldown(p.candidate_checkpoint_id, cmp, w, "comparison", { checkpoint_name: p.candidate_subject?.name, baseline_checkpoint_id: p.baseline_checkpoint_id, candidate_checkpoint_id: p.candidate_checkpoint_id })}>Open in Debug</button></td>
                                </tr>
                              ))}
                            </tbody>
                          </table></div>
                        </div>
                      </div>
                    </div>
                  </Card>
                ))}
                <details className="explain" style={{ marginTop: 10 }}>
                  <summary>All-checkpoint metrics snapshots & comparison definitions</summary>
                  <div className="small">
                    <p>Only checkpoints with identical tokenizer fingerprint, example alignment fingerprint and evaluation_rows fingerprint are paired; otherwise comparison is refused. Deltas are candidate − baseline. Uncertainty is a deterministic paired bootstrap over aligned windows using an isolated seeded RNG; this is a local sample-based interval, not a guarantee.</p>
                    {(cmp.evaluation_run_summaries || []).map((s: AnyRec) => (
                      <div key={s.checkpoint_id} className="mono small" style={{ marginTop: 4 }}>
                        {s.checkpoint_id}: NLL {numText(s.metrics?.nll_mean)} · acc@1 {pct(s.metrics?.top_k_accuracy?.["1"])} · BPB {numText(s.bytes?.bits_per_byte)} · windows {s.dataset?.windows_evaluated}
                      </div>
                    ))}
                  </div>
                </details>
              </>
            )}
          </div>
        )}

        <div className="grid2" style={{ marginTop: 12, alignItems: "start" }}>
          <Card title="Saved evaluation runs" hint="owner-private bounded history; click to reopen stored binding/results">
            {runs.length === 0 ? <p className="faint small">No evaluation runs saved yet.</p> : (
              <div style={{ maxHeight: 220, overflow: "auto" }} data-testid="eval-history">
                <table className="small" style={{ width: "100%", borderCollapse: "collapse" }}>
                  <thead><tr><th align="left">run</th><th align="left">type / split</th><th align="left">checkpoint(s)</th><th align="right">NLL</th><th align="right">BPB</th><th align="left">when</th><th></th></tr></thead>
                  <tbody>
                    {runs.map((r: AnyRec) => (
                      <tr key={r.run_id} className={r.run_id === loadedRunId ? "sel-row" : ""}>
                        <td className="mono">{r.run_id}</td>
                        <td><span className="pill">{r.record_type}</span> <span className={`pill ${r.explicit_final_test ? "warn" : ""}`}>{r.split || "—"}{r.explicit_final_test ? " · FINAL" : ""}</span>{!r.available && <span className="pill warn"> unavailable</span>}</td>
                        <td className="mono">{r.checkpoint_name || (r.checkpoint_ids || []).join(", ")}</td>
                        <td align="right" className="mono">{numText(r.nll_mean)}</td>
                        <td align="right" className="mono">{numText(r.bits_per_byte)}</td>
                        <td className="faint">{new Date(Number(r.created_at || 0) * 1000).toLocaleString()}</td>
                        <td><button type="button" className="btn sm" data-testid={`eval-load-${r.run_id}`} disabled={!!busy} onClick={() => void openRun(r.run_id)}>View</button></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Card>
          <Card title="Explicit final-test ledger" hint="successful split=test runs requiring confirmation">
            {finalTests.length === 0 ? <p className="faint small">No explicit final test has been run in this workspace yet. Validation runs do not appear here.</p> : (
              <div className="scroll-x"><table className="small" style={{ width: "100%", borderCollapse: "collapse" }} data-testid="eval-final-ledger">
                <thead><tr><th align="left">when</th><th align="left">run</th><th align="left">checkpoint(s)</th><th align="left">dataset</th><th align="right">NLL</th></tr></thead>
                <tbody>
                  {finalTests.slice().reverse().map((e: AnyRec, i: number) => (
                    <tr key={`${e.run_id}-${i}`}>
                      <td className="faint">{new Date(Number(e.at || 0) * 1000).toLocaleString()}</td>
                      <td className="mono">{e.run_id}</td>
                      <td className="mono">{(e.checkpoint_ids || []).join(", ")}</td>
                      <td className="mono">{e.dataset_id} rev {e.dataset_revision} · fp {shortHash(e.evaluation_rows_fingerprint, 12)}</td>
                      <td align="right" className="mono">{numText(e.summary?.nll_mean)}</td>
                    </tr>
                  ))}
                </tbody>
              </table></div>
            )}
          </Card>
        </div>
      </div>
    </Card>
  );
}

function MetricTile({ label, value, sub, info }: { label: string; value: string; sub?: string; info?: string }) {
  return (
    <div className="card" style={{ padding: 10 }}>
      <div className="label-row"><span className="label">{label}</span></div>
      <div className="num" style={{ fontSize: 20, fontWeight: 650 }}>{value}</div>
      {sub && <div className="faint small" style={{ whiteSpace: "normal" }}>{sub}</div>}
      {info && <span className="faint small"> ({info})</span>}
    </div>
  );
}

function SparklineNote({ label }: { label: string }) {
  return <span className="faint small">{label}</span>;
}
