import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { create } from "zustand";
import { trainingDataChanged, useTrainingLists } from "../data/changed";
import { api } from "../api";
import { useLab } from "../store";
import { Card, Check, ErrorBox, Field, Loading } from "../components/ui";
import { LineChart } from "../components/charts";
import { CheckpointWorkbench } from "../checkpoint/CheckpointWorkbench";

type AnyRec = Record<string, any>;

function errText(e: any): string {
  const err = e?.data?.error;
  const reason = err?.details?.reason ? ` (${err.details.reason})` : "";
  return `${err?.code || "error"}${reason}: ${err?.message || e?.data?.detail || e?.message || e || "request failed"}`;
}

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
  const n = Number(v ?? 0);
  return Number.isFinite(n) ? Math.round(n).toLocaleString() : "—";
}

function parseNum(s: any, field: string, opts?: { allowBlank?: boolean; min?: number }): number | null {
  const txt = String(s ?? "").trim();
  if (txt === "") {
    if (opts?.allowBlank) return null;
    throw new Error(`${field} is required`);
  }
  const n = Number(txt);
  if (!Number.isFinite(n)) throw new Error(`${field} must be a finite number`);
  if (opts?.min !== undefined && n < opts.min) throw new Error(`${field} must be >= ${opts.min}`);
  return n;
}

function parseIntVal(s: any, field: string, opts?: { allowBlank?: boolean; min?: number }): number | null {
  const txt = String(s ?? "").trim();
  if (txt === "") {
    if (opts?.allowBlank) return null;
    throw new Error(`${field} is required`);
  }
  const n = Number(txt);
  if (!Number.isInteger(n)) throw new Error(`${field} must be an integer`);
  if (opts?.min !== undefined && n < opts.min) throw new Error(`${field} must be >= ${opts.min}`);
  return n;
}

function buildSeries(points: AnyRec[], val: (p: AnyRec) => number | null | undefined) {
  const byStep = new Map<number, number | null>();
  for (const p of points) {
    const s = Number(p.step);
    const v = val(p);
    if (Number.isFinite(s)) byStep.set(s, v === null || v === undefined || !Number.isFinite(Number(v)) ? null : Number(v));
  }
  const steps = Array.from(new Set(Array.from(byStep.keys()))).sort((a, b) => a - b);
  return { steps, values: steps.map((s) => byStep.get(s) ?? null) };
}

function alignSeries(points: AnyRec[], steps: number[], val: (p: AnyRec) => number | null | undefined) {
  const byStep = new Map<number, number | null>();
  for (const p of points) {
    const s = Number(p.step);
    const v = val(p);
    if (Number.isFinite(s)) byStep.set(s, v === null || v === undefined || !Number.isFinite(Number(v)) ? null : Number(v));
  }
  return steps.map((s) => byStep.get(s) ?? null);
}

/** Whether the training job on the server was still going when it was last seen. */
export const useFitRunning = create<{ running: boolean }>(() => ({ running: false }));

export function FitWorkbench() {
  const [env, setEnv] = useState<AnyRec | null>(null);
  const [job, setJob] = useState<AnyRec | null>(null);
  const [jobId, setJobId] = useState<string>("");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [compareRows, setCompareRows] = useState<AnyRec[] | null>(null);
  const [pinLabel, setPinLabel] = useState("");

  // start form
  const [datasetId, setDatasetId] = useState("");
  const [planId, setPlanId] = useState("");
  const [seqLen, setSeqLen] = useState("32");
  const [microbatch, setMicrobatch] = useState("2");
  const [optimizer, setOptimizer] = useState("adamw");
  const [lr, setLr] = useState("0.01");
  const [weightDecay, setWeightDecay] = useState("0.0");
  const [clipNorm, setClipNorm] = useState("1.0");
  const [accum, setAccum] = useState("1");
  const [scheduleType, setScheduleType] = useState("constant");
  const [warmup, setWarmup] = useState("0");
  const [totalSteps, setTotalSteps] = useState("");
  const [maxUpdates, setMaxUpdates] = useState("20");
  const [evalEvery, setEvalEvery] = useState("1");
  const [evalMaxExamples, setEvalMaxExamples] = useState("4");
  const [targetLoss, setTargetLoss] = useState("");
  const [patience, setPatience] = useState("");
  const [detailedTrace, setDetailedTrace] = useState(false);
  const [samplePrompts, setSamplePrompts] = useState("Once upon a time,");
  const [sampleMaxNew, setSampleMaxNew] = useState("8");
  const [sampleTemp, setSampleTemp] = useState("0.0");
  const [sampleEvery, setSampleEvery] = useState("1");
  const [threads, setThreads] = useState("");
  const [memoryMB, setMemoryMB] = useState("512");
  const [trainCount, setTrainCount] = useState("");

  // paused edit form
  const [editLr, setEditLr] = useState("");
  const [editClip, setEditClip] = useState("");
  const [editWeightDecay, setEditWeightDecay] = useState("");
  const [editThreads, setEditThreads] = useState("");
  const [editMemoryMB, setEditMemoryMB] = useState("");
  const [editTargetLoss, setEditTargetLoss] = useState("");
  const [resetChoice, setResetChoice] = useState("moments");

  const inflight = useRef(false);

  const applyJob = useCallback((s: AnyRec | null | undefined) => {
    if (!s || !s.job_id) return;
    setJob(s);
    setJobId(s.job_id);
    if (s.status !== "running") {
      const oc = s.optimizer_config || {};
      const tc = s.training_config || {};
      setEditLr((cur) => cur || String(oc.lr ?? ""));
      setEditClip((cur) => cur || (oc.clip_norm === null || oc.clip_norm === undefined ? "" : String(oc.clip_norm)));
      setEditWeightDecay((cur) => cur || String(oc.weight_decay ?? "0"));
      setEditThreads((cur) => cur || (tc.threads === null || tc.threads === undefined ? "" : String(tc.threads)));
      setEditMemoryMB((cur) => cur || (s.memory?.memory_limit_bytes ? String(Math.round(Number(s.memory.memory_limit_bytes) / (1024 * 1024))) : ""));
      setEditTargetLoss((cur) => cur || (tc.target_loss === null || tc.target_loss === undefined ? "" : String(tc.target_loss)));
    }
  }, []);

  const refreshEnv = useCallback(async () => {
    try {
      const e = await api.get<AnyRec>("/fit/state");
      setError(null);
      setEnv(e);
      const datasets: AnyRec[] = e.datasets || [];
      setDatasetId((cur) => {
        if (cur && datasets.some((d) => d.id === cur)) return cur;
        return (datasets.find((d) => d.split_ready && !d.split_stale) || datasets[0])?.id || "";
      });
      const jobs: AnyRec[] = e.jobs || [];
      setJobId((cur) => cur || jobs[0]?.job_id || "");
      if (e.default_training_config) {
        const tc = e.default_training_config;
        setMaxUpdates((cur) => (cur === "20" && tc.max_updates ? String(tc.max_updates) : cur));
        setEvalEvery((cur) => (cur === "1" ? String(tc.eval_every ?? 1) : cur));
      }
      return e;
    } catch (e: any) {
      setError(errText(e));
      return null;
    }
  }, []);

  const refreshJob = useCallback(async (id?: string) => {
    const jid = id || jobId;
    if (!jid) return null;
    try {
      const r = await api.post<AnyRec>("/fit/status", { job_id: jid });
      applyJob(r.state);
      return r.state;
    } catch (e: any) {
      setError(errText(e));
      return null;
    }
  }, [jobId, applyJob]);

  useTrainingLists(refreshEnv);
  useEffect(() => {
    if (!jobId) return;
    void refreshJob(jobId);
  }, [jobId]);

  // Keep the app-wide model status truthful after committed updates or reset choices.
  useEffect(() => {
    if (!job) return;
    let alive = true;
    api.get<AnyRec>("/info").then((info) => {
      if (alive) useLab.getState().set({ info: info as any });
    }).catch(() => {});
    return () => { alive = false; };
  }, [job?.binding?.model_version, job?.status, job?.progress?.updates_completed]);

  const running = !!job && (job.status === "running" || job.progress?.running);
  // Only what this workbench has seen: a job goes on by itself after the reader leaves the page.
  useEffect(() => { if (job) useFitRunning.setState({ running }); }, [job, running]);
  useEffect(() => {
    if (!running || !jobId) return;
    const t = setInterval(() => {
      if (inflight.current) return;
      void refreshJob(jobId);
    }, 250);
    return () => clearInterval(t);
  }, [running, jobId, refreshJob]);

  const run = useCallback(async (label: string, fn: () => Promise<AnyRec | void>, noticeFn?: (r: AnyRec) => string) => {
    if (busy) return;
    setBusy(label);
    setError(null);
    setNotice(null);
    inflight.current = true;
    try {
      const r: any = await fn();
      if (r?.state) applyJob(r.state);
      else if (r?.job_id) await refreshJob(r.job_id);
      if (noticeFn) setNotice(noticeFn(r || {}));
    } catch (e: any) {
      setError(errText(e));
    } finally {
      inflight.current = false;
      setBusy(null);
    }
  }, [busy, applyJob, refreshJob]);

  const datasets: AnyRec[] = env?.datasets || [];
  const plans: AnyRec[] = env?.plans || [];
  const chosenDataset = datasets.find((d) => d.id === datasetId) || null;
  const stepsUnion = useMemo(() => {
    if (!job) return [];
    const pts = [...(job.raw_points || []), ...(job.validation_points || [])];
    return Array.from(new Set(pts.map((p: AnyRec) => Number(p.step)).filter((n) => Number.isFinite(n)))).sort((a, b) => a - b);
  }, [job]);
  const xLabels = useMemo(() => stepsUnion.map((s) => String(s)), [stepsUnion]);
  const trainPts: AnyRec[] = job?.raw_points || [];
  const valPts: AnyRec[] = job?.validation_points || [];
  const trainLossVals = alignSeries(trainPts, stepsUnion, (p) => p.train_loss);
  const valLossVals = alignSeries(valPts, stepsUnion, (p) => p.loss);
  const trainPplVals = alignSeries(trainPts, stepsUnion, (p) => p.train_perplexity);
  const valPplVals = alignSeries(valPts, stepsUnion, (p) => p.perplexity);
  const gradVals = alignSeries(trainPts, stepsUnion, (p) => p.grad_norm);
  const updateVals = alignSeries(trainPts, stepsUnion, (p) => p.update_norm);
  const lrVals = alignSeries(trainPts, stepsUnion, (p) => p.lr);
  const throughputVals = alignSeries(trainPts, stepsUnion, (p) => p.tokens_per_second);
  const noisyValCount = valPts.filter((p) => p.noisy).length;
  const noisyTrainCount = trainPts.filter((p) => p.loss_noisy).length;
  const paused = !!job && job.status === "paused" && !job.progress?.running && !busy;

  const startJob = () => run("start", async () => {
    if (!datasetId && !planId) throw new Error("choose a corpus dataset or an existing batch plan");
    const batchConfig = {
      sequence_length: parseIntVal(seqLen, "sequence length", { min: 2 }),
      microbatch_size: parseIntVal(microbatch, "microbatch size", { min: 1 }),
      add_eos: true,
      truncation: true,
      sampler: "shuffle",
      seed: 7,
    };
    const optimizerConfig: AnyRec = {
      optimizer,
      lr: parseNum(lr, "learning rate", { min: 1e-12 }),
      weight_decay: parseNum(weightDecay, "weight decay", { min: 0 }),
      clip_norm: parseNum(clipNorm, "clip norm", { allowBlank: true, min: 1e-12 }),
      accumulation_steps: parseIntVal(accum, "accumulation steps", { min: 1 }),
      schedule: {
        type: scheduleType,
        warmup_steps: parseIntVal(warmup || "0", "warmup steps", { min: 0 }),
        total_steps: parseIntVal(totalSteps, "total steps", { allowBlank: true, min: 1 }),
        min_lr_ratio: 0.0,
      },
    };
    const prompts = samplePrompts.split("\n").map((s) => s.trim()).filter(Boolean);
    const training: AnyRec = {
      max_updates: parseIntVal(maxUpdates, "max updates", { min: 1 }),
      target_loss: parseNum(targetLoss, "target loss", { allowBlank: true, min: 0 }),
      early_stop_patience: parseIntVal(patience, "early stop patience", { allowBlank: true, min: 1 }),
      eval_every: parseIntVal(evalEvery, "eval every", { min: 1 }),
      eval_max_examples: parseIntVal(evalMaxExamples, "eval max examples", { min: 1 }),
      detailed_trace: detailedTrace,
      sample_prompts: prompts,
      sample_max_new_tokens: parseIntVal(sampleMaxNew, "sample max new tokens", { min: 1 }),
      sample_temperature: parseNum(sampleTemp, "sample temperature", { min: 0 }),
      sample_every: parseIntVal(sampleEvery, "sample every", { min: 1 }),
      threads: parseIntVal(threads, "threads", { allowBlank: true, min: 1 }),
      memory_limit_bytes: parseNum(memoryMB, "memory limit MB", { min: 16 })! * 1024 * 1024,
    };
    const body: AnyRec = {
      name: `fit-${new Date().toLocaleTimeString()}`,
      optimizer_config: optimizerConfig,
      training,
    };
    if (planId) {
      body.plan_id = planId;
    } else {
      body.dataset_id = datasetId;
      body.expected_revision = Number(chosenDataset?.revision ?? 0);
      body.batch_config = batchConfig;
    }
    const r = await api.post<AnyRec>("/fit/start", body);
    setCompareRows(null);
    trainingDataChanged();
    return r;
  }, (r) => `Started training job ${r.job_id}; initial validation and fixed-prompt samples are bound to model rev ${r.model_revision}.`);

  const action = (label: string, path: string, body: AnyRec = {}, noticeFn?: (r: AnyRec) => string) => run(label, async () => {
    if (!jobId) throw new Error("start or select a training job first");
    return api.post<AnyRec>(path, { job_id: jobId, ...body });
  }, noticeFn);

  const doEdit = () => run("edit", async () => {
    if (!jobId) throw new Error("no job selected");
    const optimizer_config: AnyRec = {};
    const lrV = parseNum(editLr || String(job?.optimizer_config?.lr ?? ""), "lr", { min: 1e-12 });
    optimizer_config.lr = lrV;
    optimizer_config.clip_norm = parseNum(editClip, "clip norm", { allowBlank: true, min: 1e-12 });
    optimizer_config.weight_decay = parseNum(editWeightDecay || "0", "weight decay", { min: 0 });
    const training: AnyRec = {
      threads: parseIntVal(editThreads, "threads", { allowBlank: true, min: 1 }),
      target_loss: parseNum(editTargetLoss, "target loss", { allowBlank: true, min: 0 }),
    };
    if (String(editMemoryMB).trim() !== "") {
      training.memory_limit_bytes = parseNum(editMemoryMB, "memory limit MB", { min: 16 })! * 1024 * 1024;
    }
    return api.post<AnyRec>("/fit/edit", { job_id: jobId, action: "config", optimizer_config, training });
  }, () => "Paused edit applied with provenance; live weights and step counters are unchanged until the next update.");

  const doReset = () => run("reset", async () => {
    if (!jobId) throw new Error("no job selected");
    const r = await api.post<AnyRec>("/fit/reset", { job_id: jobId, choice: resetChoice });
    setCompareRows(null);
    return r;
  }, (r) => `Reset applied: ${r.choice}. Provenance recorded in edit log.`);

  const doPin = () => run("pin", async () => {
    if (!jobId) throw new Error("no job selected");
    const r = await api.post<AnyRec>("/fit/pin", { job_id: jobId, label: pinLabel.trim() || undefined });
    setPinLabel("");
    return r;
  }, (r) => `Pinned ${r.pin?.pin_id} at step ${r.pin?.step}${r.pin?.validation_loss !== null && r.pin?.validation_loss !== undefined ? ` (validation loss ${numText(r.pin.validation_loss)})` : ""}.`);

  const comparePins = () => run("compare-pins", async () => {
    if (!jobId) throw new Error("no job selected");
    const r = await api.post<AnyRec>("/fit/pins/compare", { job_id: jobId });
    setCompareRows(r.comparison || []);
    return r;
  }, (r) => `Compared ${r.count} pinned checkpoint(s) on the same isolated validation rows and fixed prompts.`);

  const toggleGroup = (g: AnyRec) => run(`group-${g.group_id}`, async () => {
    if (!jobId) throw new Error("no job selected");
    return api.post<AnyRec>("/fit/edit", { job_id: jobId, action: "group", group_id: g.group_id, frozen: !g.frozen });
  }, (r) => `Updated optimizer group with provenance.`);

  const runTrain = (resume: boolean) => run(resume ? "resume" : "train", async () => {
    if (!jobId) throw new Error("no job selected");
    const body: AnyRec = { job_id: jobId };
    const c = String(trainCount).trim();
    if (c !== "") body.count = parseIntVal(c, "train count", { min: 1 });
    return api.post<AnyRec>(resume ? "/fit/resume" : "/fit/train", body);
  }, (r) => `${resume ? "Resumed" : "Started"} worker toward ${r.goal_updates} updates; polled status stays responsive.`);

  const statusTone = job?.status === "running" ? "warn" : job?.status === "completed" ? "ok" : job?.status === "cancelled" ? "ghost" : job?.status === "failed" ? "warn" : "accent";

  return (
    <Card title="Fit a tiny model · controllable CPU training job" info="loss"
      hint="from scratch · fresh real backprop · pause/resume/step · validation curves · pinned checkpoints">
      <div data-testid="fit-workbench">
        <p className="small" style={{ marginTop: 0 }}>
          Train the active local model on a split corpus with real PyTorch CPU gradients and the ticket-45 optimizer session.
          Every batch creates a fresh shadow graph, every update commits through the optimizer's normal precommit/commit path.
          Validation uses held-out rows only and never advances training sampler/RNG state. Curves, norms, throughput and noise flags are derived displays; fixed-prompt continuations are labelled samples.
        </p>

        <div className="grid2" style={{ gap: 12 }}>
          <div>
            <div className="label">1 · Start a job (dataset + batch plan + optimizer + finite budget)</div>
            <div className="row" style={{ flexWrap: "wrap", gap: 8, marginTop: 4 }}>
              <Field label="Corpus dataset (split ready)">
                <select className="input" aria-label="Fit corpus dataset" data-testid="fit-dataset-select"
                  value={datasetId} onChange={(e) => { setDatasetId(e.target.value); setPlanId(""); }} style={{ minWidth: "min(220px, 100%)" }}>
                  {datasets.length === 0 && <option value="">— no datasets yet —</option>}
                  {datasets.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.name} · rev {d.revision} · {d.split_ready ? `train ${d.split_counts?.train ?? "?"}, val ${d.split_counts?.validation ?? "?"}` : "split not ready"}
                    </option>
                  ))}
                </select>
              </Field>
              <Field label="or existing batch plan (blank = create fresh plan)">
                <select className="input" aria-label="Fit batch plan" data-testid="fit-plan-select"
                  value={planId} onChange={(e) => setPlanId(e.target.value)} style={{ minWidth: "min(200px, 100%)" }}>
                  <option value="">— create fresh plan from dataset —</option>
                  {plans.map((p) => (
                    <option key={p.plan_id} value={p.plan_id}>
                      {p.plan_id} rev {p.revision} · {p.dataset_id} · {p.stale ? "stale" : "fresh"}
                    </option>
                  ))}
                </select>
              </Field>
            </div>
            <div className="row" style={{ flexWrap: "wrap", gap: 6, marginTop: 6 }}>
              <span className="small faint">batch config (only used when creating a fresh plan):</span>
              <Field label="seq len"><input className="input num" style={{ width: 62 }} data-testid="fit-seq-input" value={seqLen} onChange={(e) => setSeqLen(e.target.value)} /></Field>
              <Field label="microbatch"><input className="input num" style={{ width: 62 }} data-testid="fit-microbatch-input" value={microbatch} onChange={(e) => setMicrobatch(e.target.value)} /></Field>
              <Field label="accumulation"><input className="input num" style={{ width: 62 }} data-testid="fit-accum-input" value={accum} onChange={(e) => setAccum(e.target.value)} /></Field>
            </div>
            <div className="row" style={{ flexWrap: "wrap", gap: 6, marginTop: 6 }}>
              <Field label="optimizer">
                <select className="input" data-testid="fit-optimizer-select" value={optimizer} onChange={(e) => setOptimizer(e.target.value)}>
                  <option value="adamw">AdamW</option><option value="sgd">SGD + momentum</option>
                </select>
              </Field>
              <Field label="lr"><input className="input mono" style={{ width: 82 }} data-testid="fit-lr-input" value={lr} onChange={(e) => setLr(e.target.value)} /></Field>
              <Field label="weight decay"><input className="input mono" style={{ width: 68 }} data-testid="fit-wd-input" value={weightDecay} onChange={(e) => setWeightDecay(e.target.value)} /></Field>
              <Field label="clip norm"><input className="input mono" style={{ width: 68 }} data-testid="fit-clip-input" value={clipNorm} onChange={(e) => setClipNorm(e.target.value)} /></Field>
              <Field label="schedule">
                <select className="input" data-testid="fit-schedule-select" value={scheduleType} onChange={(e) => setScheduleType(e.target.value)}>
                  <option value="constant">constant</option><option value="linear">linear</option><option value="cosine">cosine</option>
                </select>
              </Field>
              <Field label="warmup"><input className="input num" style={{ width: 54 }} value={warmup} onChange={(e) => setWarmup(e.target.value)} /></Field>
              <Field label="total steps"><input className="input num" style={{ width: 62 }} value={totalSteps} onChange={(e) => setTotalSteps(e.target.value)} /></Field>
            </div>
            <div className="row" style={{ flexWrap: "wrap", gap: 6, marginTop: 6 }}>
              <Field label="max updates (budget)"><input className="input num" style={{ width: 68 }} data-testid="fit-max-updates-input" value={maxUpdates} onChange={(e) => setMaxUpdates(e.target.value)} /></Field>
              <Field label="eval every"><input className="input num" style={{ width: 54 }} data-testid="fit-eval-every-input" value={evalEvery} onChange={(e) => setEvalEvery(e.target.value)} /></Field>
              <Field label="eval max examples"><input className="input num" style={{ width: 58 }} value={evalMaxExamples} onChange={(e) => setEvalMaxExamples(e.target.value)} /></Field>
              <Field label="target loss (blank off)"><input className="input mono" style={{ width: 82 }} data-testid="fit-target-loss-input" value={targetLoss} onChange={(e) => setTargetLoss(e.target.value)} /></Field>
              <Field label="early-stop patience"><input className="input num" style={{ width: 58 }} value={patience} onChange={(e) => setPatience(e.target.value)} /></Field>
              <Field label="threads"><input className="input num" style={{ width: 54 }} data-testid="fit-threads-input" value={threads} onChange={(e) => setThreads(e.target.value)} /></Field>
              <Field label="memory MB"><input className="input num" style={{ width: 68 }} data-testid="fit-memory-input" value={memoryMB} onChange={(e) => setMemoryMB(e.target.value)} /></Field>
            </div>
            <Field label="fixed sample prompts (one per line; continuations are sampled, deterministic by seed)">
              <textarea className="input mono" rows={2} data-testid="fit-prompts-input" value={samplePrompts} onChange={(e) => setSamplePrompts(e.target.value)} />
            </Field>
            <div className="row" style={{ flexWrap: "wrap", gap: 6, marginTop: 4 }}>
              <Field label="sample temp (0 = greedy)"><input className="input num" style={{ width: 62 }} value={sampleTemp} onChange={(e) => setSampleTemp(e.target.value)} /></Field>
              <Field label="max new tokens"><input className="input num" style={{ width: 58 }} value={sampleMaxNew} onChange={(e) => setSampleMaxNew(e.target.value)} /></Field>
              <Field label="sample every"><input className="input num" style={{ width: 54 }} value={sampleEvery} onChange={(e) => setSampleEvery(e.target.value)} /></Field>
              <Check label="detailed per-step trace (opt-in, slower)" checked={detailedTrace} onChange={setDetailedTrace} />
            </div>
            <div className="row" style={{ flexWrap: "wrap", gap: 8, marginTop: 8 }}>
              <button type="button" className="btn primary" data-testid="fit-start-button"
                disabled={!!busy || !env?.available || (!datasetId && !planId)} onClick={() => void startJob()}>
                Start training job
              </button>
              <button type="button" className="btn" data-testid="fit-refresh-button" disabled={!!busy} onClick={() => void refreshEnv()}>Refresh environment</button>
              <Loading on={busy === "start"} label="preparing snapshots + baseline eval…" />
            </div>
            <div className="small faint" style={{ marginTop: 6 }} data-testid="fit-env-status">
              {env?.available ? (
                <>active model {env.model?.architecture} · {intText(env.model?.numel)} params · {intText(env.model?.weights_bytes)} bytes · status {env.model?.training_status} · tokenizer {String(env.tokenizer?.fingerprint || "").slice(0, 18)}… · model rev {env.binding?.model_revision}</>
              ) : (
                <>job environment unavailable: {env?.reason || "loading"} {env?.supported_reason ? `(${env.supported_reason})` : ""}</>
              )}
            </div>
            <ErrorBox error={error} />
            {notice && <div className="pill ok" data-testid="fit-notice" role="status" style={{ display: "block", whiteSpace: "normal", marginTop: 6 }}>{notice}</div>}
          </div>

          <div>
            <div className="label">2 · Active job & controls</div>
            {!job ? <p className="faint small" data-testid="fit-no-job">No training job selected yet. Start one from a split dataset above (the Corpus and Batch workbenches above can prepare data/plans).</p> : (
              <div data-testid="fit-job" data-job-id={job.job_id}>
                <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
                  <span className="pill accent mono" data-testid="fit-job-id">{job.job_id}</span>
                  <span className={`pill ${statusTone}`} data-testid="fit-status">{job.status}{job.stop_reason ? ` · ${job.stop_reason}` : ""}</span>
                  <span className="pill" data-testid="fit-progress-updates">updates {job.progress?.updates_completed ?? 0} / {job.budget?.max_updates ?? "?"}</span>
                  <span className="pill">scheduler step {job.progress?.scheduler_step ?? 0}</span>
                  <span className="pill" data-testid="fit-progress-batches">batches {job.progress?.batches_used ?? 0}</span>
                  <span className="pill">tokens {intText(job.progress?.tokens_used)}</span>
                  <span className="pill" data-testid="fit-ready-badge">accum {job.progress?.accumulated_microbatches ?? 0}/{job.progress?.accumulation_steps ?? 1} {job.progress?.ready_for_update ? "· ready" : ""}</span>
                  <span className="pill">model v{job.binding?.model_version} · rev {job.binding?.model_revision}</span>
                  {job.resources_released && <span className="pill warn">resources released</span>}
                </div>
                <div className="mono small" style={{ marginTop: 4 }} data-testid="fit-binding">
                  plan {job.binding?.plan_id} rev {job.binding?.plan_revision} · dataset {job.binding?.dataset_id} rev {job.binding?.dataset_revision} · optimizer session {job.binding?.optimizer_session_id} · live fp {String(job.binding?.live_fingerprint || "").slice(0, 22)}…
                </div>
                <div className="mono small" style={{ marginTop: 2 }} data-testid="fit-memory-threads">
                  memory {intText(job.memory?.estimated_working_bytes)} / {intText(job.memory?.memory_limit_bytes)} B (fits {String(job.memory?.fits_limit)}) · optimizer state {intText(job.memory?.optimizer_state_bytes)} B · threads {job.threads?.requested_threads ?? "auto"} (now {job.threads?.torch_threads_now})
                </div>
                <div className="small" style={{ marginTop: 4 }}>
                  optimizer lr {numText(job.optimizer_config?.lr)} · {job.optimizer_config?.optimizer} · clip {job.optimizer_config?.clip_norm ?? "off"} · accum {job.optimizer_config?.accumulation_steps} · schedule {job.optimizer_config?.schedule?.type}
                </div>
                <div className="row" style={{ flexWrap: "wrap", gap: 6, marginTop: 8 }}>
                  <button type="button" className="btn" data-testid="fit-step-batch-button" disabled={!!busy || !paused} onClick={() => action("step-batch", "/fit/step/batch")}>Step batch</button>
                  <button type="button" className="btn" data-testid="fit-step-update-button" disabled={!!busy || !paused || !(job.progress?.accumulated_microbatches > 0)} onClick={() => action("step-update", "/fit/step/update")}>Step update</button>
                  <Field label="count (blank = remaining budget)"><input className="input num mono" style={{ width: 74 }} data-testid="fit-train-count-input" value={trainCount} onChange={(e) => setTrainCount(e.target.value)} /></Field>
                  <button type="button" className="btn primary" data-testid="fit-train-button" disabled={!!busy || !paused} onClick={() => runTrain(false)}>Train to count</button>
                  <button type="button" className="btn" data-testid="fit-resume-button" disabled={!!busy || !paused} onClick={() => runTrain(true)}>Resume</button>
                  <button type="button" className="btn" data-testid="fit-pause-button" disabled={!!busy || !running} onClick={() => action("pause", "/fit/pause", {}, () => "Pause acknowledged at the next safe unit boundary; partial accumulation is preserved.")}>Pause</button>
                  <button type="button" className="btn danger" data-testid="fit-cancel-button" disabled={!!busy || job.status === "cancelled"} onClick={() => action("cancel", "/fit/cancel", { reason: "user_cancel" }, () => "Cancelled safely at a boundary; live weights remain at the last committed update.")}>Cancel</button>
                </div>
                <div className="row" style={{ flexWrap: "wrap", gap: 6, marginTop: 6 }}>
                  <Field label="pin label"><input className="input" style={{ width: 130 }} data-testid="fit-pin-label-input" value={pinLabel} onChange={(e) => setPinLabel(e.target.value)} /></Field>
                  <button type="button" className="btn" data-testid="fit-pin-button" disabled={!!busy || running || (job.status !== "paused" && job.status !== "completed")} onClick={() => void doPin()}>Pin checkpoint</button>
                  <button type="button" className="btn" data-testid="fit-pin-compare-button" disabled={!!busy || !(job.pins?.length > 0)} onClick={() => void comparePins()}>Compare pinned</button>
                  <Loading on={!!busy && ["start", "step-batch", "step-update", "train", "resume", "pause", "cancel", "pin", "compare-pins", "edit", "reset"].includes(busy)} label={busy || "working…"} />
                </div>
                {job.error && (
                  <div className="error" data-testid="fit-job-error" style={{ marginTop: 6 }}>
                    job error {job.error.code}{job.error.reason && job.error.reason !== job.error.code ? ` (${job.error.reason})` : ""}: {job.error.message}
                  </div>
                )}
                {job.stop_reason && <div className="small faint" style={{ marginTop: 3 }}>stop reason: {job.stop_reason}</div>}
                {job.early_stopping?.target_loss !== null && job.early_stopping?.target_loss !== undefined && (
                  <div className="small" style={{ marginTop: 3 }} data-testid="fit-early-stop">
                    target loss {job.early_stopping.target_loss} ({job.early_stopping.target_metric}) · best {numText(job.early_stopping.best_loss)} @ step {job.early_stopping.best_step ?? "—"} · bad validations {job.early_stopping.bad_validations}
                  </div>
                )}
                {job.validation_status?.available === false && (
                  <div className="pill warn" style={{ display: "block", marginTop: 4 }} data-testid="fit-validation-unavailable">
                    validation unavailable: {job.validation_status.reason || "empty split"}; training points are still recorded but no held-out curve exists
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        <div style={{ height: 12 }} />
        <CheckpointWorkbench
          mode="training"
          job={job}
          onJobRestored={(res) => {
            if (res?.state) applyJob(res.state);
            setCompareRows(null);
            void refreshEnv();
          }}
          onModelChanged={() => { void refreshEnv(); if (jobId) void refreshJob(jobId); }}
        />

        {job && (
          <>
            <hr style={{ border: 0, borderTop: "1px solid var(--border)", margin: "12px 0" }} />
            <div className="grid2" style={{ gap: 12 }}>
              <div data-testid="fit-charts">
                <div className="label">3 · Training & validation curves (raw points saved; aligned by update step)</div>
                <div className="small" data-testid="fit-loss-chart">
                  <b>Loss (nats per token)</b>{" "}
                  <span className="faint">train points {trainPts.length} · validation points {valPts.length} · noisy flags: train {noisyTrainCount}, validation {noisyValCount} (derived display of authoritative raw points)</span>
                  {stepsUnion.length > 0 ? (
                    <LineChart height={170} markers series={[
                      { name: "train loss", values: trainLossVals },
                      { name: "validation loss", values: valLossVals, dashed: true },
                    ]} xLabels={xLabels} yLabel="loss" />
                  ) : <div className="faint small">No points yet. Run Step batch + Step update or Train to count.</div>}
                </div>
                {noisyValCount + noisyTrainCount > 0 && (
                  <div className="pill warn" data-testid="fit-noisy-warning" style={{ display: "block", whiteSpace: "normal", marginTop: 4 }}>
                    Noisy estimates: {noisyValCount} validation and {noisyTrainCount} training point(s) have fewer than {env?.limits?.noisy_token_threshold ?? 32} supervised tokens; shown as estimates, not precise measurements.
                  </div>
                )}
                <div className="small" style={{ marginTop: 6 }} data-testid="fit-perplexity-chart">
                  <b>Perplexity</b> <span className="faint">(derived exp(loss); overflow shown as missing)</span>
                  {stepsUnion.length > 0 && (
                    <LineChart height={130} series={[
                      { name: "train perplexity", values: trainPplVals },
                      { name: "validation perplexity", values: valPplVals, dashed: true },
                    ]} xLabels={xLabels} yLabel="perplexity" log />
                  )}
                </div>
                <div className="grid2" style={{ gap: 10, marginTop: 6 }}>
                  <div className="small" data-testid="fit-grad-chart">
                    <b>Gradient & update norms</b>
                    {stepsUnion.length > 0 && (
                      <LineChart height={120} series={[
                        { name: "gradient norm", values: gradVals },
                        { name: "update norm", values: updateVals, dashed: true },
                      ]} xLabels={xLabels} yLabel="norm" log />
                    )}
                  </div>
                  <div className="small" data-testid="fit-lr-chart">
                    <b>Learning rate</b>
                    {stepsUnion.length > 0 && <LineChart height={120} series={[{ name: "scheduled lr", values: lrVals }]} xLabels={xLabels} yLabel="lr" log />}
                  </div>
                </div>
                <div className="small" style={{ marginTop: 6 }} data-testid="fit-throughput-chart">
                  <b>Throughput</b> <span className="faint">(supervised tokens / second per committed update; derived from wall time — machine-dependent)</span>
                  {stepsUnion.length > 0 && <LineChart height={110} series={[{ name: "tokens/sec", values: throughputVals }]} xLabels={xLabels} yLabel="tokens/s" />}
                </div>
              </div>

              <div data-testid="fit-pins-panel">
                <div className="label">4 · Pinned checkpoints for comparison</div>
                {!job.pins || job.pins.length === 0 ? <p className="faint small">No pins yet. Pause at a step and Pin checkpoint to snapshot weights, isolated validation loss and fixed-prompt samples.</p> : (
                  <div style={{ maxHeight: 210, overflowY: "auto", border: "1px solid var(--border)", borderRadius: 6, padding: 4 }}>
                    <div className="scroll-x"><table className="small" style={{ width: "100%", borderCollapse: "collapse" }} data-testid="fit-pins-table">
                      <thead><tr><th align="left">pin</th><th>step</th><th align="right">val loss</th><th align="right">ppl</th><th align="left">sample</th><th /></tr></thead>
                      <tbody>
                        {(job.pins || []).map((p: AnyRec) => (
                          <tr key={p.pin_id} data-testid={`fit-pin-row-${p.pin_id}`}>
                            <td><b>{p.label}</b><div className="faint mono">{p.pin_id}</div></td>
                            <td align="center">{p.step}</td>
                            <td align="right" className="mono">{numText(p.validation_loss)}{p.noisy ? " · noisy" : ""}</td>
                            <td align="right" className="mono">{numText(p.validation_perplexity)}</td>
                            <td className="mono" style={{ maxWidth: 130, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={p.samples?.[0]?.continuation_text}>{p.samples?.[0]?.continuation_text ?? "—"}</td>
                            <td><button type="button" className="btn sm ghost" disabled={!!busy || running} onClick={() => action("delete-pin", "/fit/pin/delete", { pin_id: p.pin_id })}>delete</button></td>
                          </tr>
                        ))}
                      </tbody>
                    </table></div>
                  </div>
                )}
                {compareRows && (
                  <div className="small" style={{ marginTop: 6 }} data-testid="fit-pins-comparison">
                    <b>Comparison</b> <span className="faint">{compareRows.length} pin(s) evaluated on identical isolated rows; sampled continuations labelled.</span>
                    <pre className="mono" style={{ whiteSpace: "pre-wrap", margin: "4px 0" }}>{JSON.stringify(compareRows.map((r) => ({
                      label: r.label, step: r.step, val_loss: r.validation_loss, ppl: r.validation_perplexity,
                      noisy: r.noisy, sample: r.samples?.[0]?.continuation_text,
                    })), null, 2)}</pre>
                  </div>
                )}
              </div>
            </div>

            <hr style={{ border: 0, borderTop: "1px solid var(--border)", margin: "12px 0" }} />
            <div className="grid2" style={{ gap: 12 }}>
              <div data-testid="fit-edit-panel">
                <div className="label">5 · Paused edits, reset choices & provenance</div>
                <p className="faint small" style={{ marginTop: 2 }}>
                  Edits are accepted only while paused (not running). Optimizer config/group/moment edits go through the existing ticket-45 session; every change is logged with before/after provenance. Reset choices are explicit about what they preserve.
                </p>
                <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
                  <Field label="lr"><input className="input mono" style={{ width: 78 }} data-testid="fit-edit-lr-input" value={editLr} onChange={(e) => setEditLr(e.target.value)} /></Field>
                  <Field label="clip norm (blank off)"><input className="input mono" style={{ width: 68 }} data-testid="fit-edit-clip-input" value={editClip} onChange={(e) => setEditClip(e.target.value)} /></Field>
                  <Field label="weight decay"><input className="input mono" style={{ width: 64 }} value={editWeightDecay} onChange={(e) => setEditWeightDecay(e.target.value)} /></Field>
                  <Field label="threads"><input className="input num" style={{ width: 54 }} data-testid="fit-edit-threads-input" value={editThreads} onChange={(e) => setEditThreads(e.target.value)} /></Field>
                  <Field label="memory MB"><input className="input num" style={{ width: 64 }} data-testid="fit-edit-memory-input" value={editMemoryMB} onChange={(e) => setEditMemoryMB(e.target.value)} /></Field>
                  <Field label="target loss"><input className="input mono" style={{ width: 70 }} data-testid="fit-edit-target-input" value={editTargetLoss} onChange={(e) => setEditTargetLoss(e.target.value)} /></Field>
                  <button type="button" className="btn primary" data-testid="fit-edit-apply-button" disabled={!!busy || !paused} onClick={() => void doEdit()}>Apply paused edit</button>
                </div>
                <div className="row" style={{ flexWrap: "wrap", gap: 8, marginTop: 8 }}>
                  <Field label="reset choice">
                    <select className="input" data-testid="fit-reset-select" value={resetChoice} onChange={(e) => setResetChoice(e.target.value)} style={{ minWidth: "min(160px, 100%)" }}>
                      <option value="moments">moments only</option>
                      <option value="optimizer_state">optimizer state (step 0)</option>
                      <option value="curves">curves / samples</option>
                      <option value="start">start (weights + plan + curves)</option>
                    </select>
                  </Field>
                  <button type="button" className="btn danger" data-testid="fit-reset-button" disabled={!!busy || !paused} onClick={() => void doReset()}>Apply reset</button>
                  <button type="button" className="btn" data-testid="fit-reset-moments-button" disabled={!!busy || !paused} onClick={() => action("reset-moments", "/fit/edit", { action: "reset_moments", scope: "all" }, () => "Reset optimizer moments only; step counter and scheduler preserved.")}>Reset moments</button>
                </div>
                <div className="small faint" style={{ marginTop: 4 }}>{job.reset_choices?.[resetChoice]}</div>
                {job.groups?.length > 0 && (
                  <div className="row" style={{ flexWrap: "wrap", gap: 4, marginTop: 6 }}>
                    <span className="small faint">groups (freeze editable while paused):</span>
                    {job.groups.map((g: AnyRec) => (
                      <button key={g.group_id} type="button" className={`btn sm ${g.frozen ? "warn" : ""}`}
                        data-testid={`fit-group-${g.group_id}`} disabled={!!busy || !paused}
                        onClick={() => void toggleGroup(g)}>
                        {g.group_id}: {g.frozen ? "frozen" : "trainable"} ({g.members?.length ?? 0} params)
                      </button>
                    ))}
                  </div>
                )}
                <div className="small" style={{ marginTop: 8 }} data-testid="fit-edit-log">
                  <b>Edit provenance</b> ({job.edit_log?.length ?? 0} entries)
                  {(!job.edit_log || job.edit_log.length === 0) ? <div className="faint">No paused edits or resets yet.</div> : (
                    <div style={{ maxHeight: 130, overflowY: "auto", border: "1px solid var(--border)", borderRadius: 6, padding: 4, marginTop: 3 }}>
                      {[...(job.edit_log || [])].slice(-10).reverse().map((e: AnyRec, i: number) => (
                        <div key={i} className="mono" style={{ fontSize: 11 }}>
                          step {e.step} · {e.kind} · rev {e.revision_before}→{e.revision_before + 1} · {e.source} · {e.training_patch ? `training fields ${Object.keys(e.training_patch).join(",") || "—"}` : ""}{e.optimizer_config_patch ? ` optimizer fields ${Object.keys(e.optimizer_config_patch).join(",") || "—"}` : ""}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>

              <div data-testid="fit-samples-panel">
                <div className="label">6 · Fixed-prompt continuations & raw points</div>
                <div className="small" data-testid="fit-samples">
                  <b>Sampled continuations</b> <span className="faint">(sampled, deterministic local generator; prompt text is fixed per job; bound to step/model version)</span>
                  {(!job.samples || job.samples.length === 0) ? <div className="faint">No samples recorded (configure fixed prompts at start or check non-empty prompt).</div> : (
                    <div style={{ maxHeight: 135, overflowY: "auto", border: "1px solid var(--border)", borderRadius: 6, padding: 4, marginTop: 3 }}>
                      {[...(job.samples || [])].slice(-8).reverse().map((s: AnyRec, i: number) => (
                        <div key={i} className="mono" style={{ fontSize: 11, marginBottom: 3 }}>
                          step {s.step} · v{s.model_version} · seed {s.seed} · {s.method} · <span className="faint">prompt</span> {JSON.stringify(s.prompt)} → <b>{JSON.stringify(s.continuation_text)}</b>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
                <div className="small" style={{ marginTop: 8 }} data-testid="fit-training-points">
                  <b>Raw training points</b> ({trainPts.length} saved)
                  {trainPts.length > 0 && (
                    <div style={{ maxHeight: 155, overflowY: "auto", border: "1px solid var(--border)", borderRadius: 6, padding: 4, marginTop: 3 }}>
                      <div className="scroll-x"><table className="small" style={{ width: "100%", borderCollapse: "collapse" }}>
                        <thead><tr><th align="left">step</th><th align="right">loss</th><th align="right">grad</th><th align="right">update</th><th align="right">lr</th><th align="right">tok/s</th><th align="left">noisy</th></tr></thead>
                        <tbody>
                          {[...trainPts].slice(-30).reverse().map((p: AnyRec) => (
                            <tr key={p.step}>
                              <td className="mono">{p.step}</td>
                              <td align="right" className="mono">{numText(p.train_loss, 5)}</td>
                              <td align="right" className="mono">{numText(p.grad_norm, 4)}</td>
                              <td align="right" className="mono">{numText(p.update_norm, 4)}</td>
                              <td align="right" className="mono">{numText(p.lr, 4)}</td>
                              <td align="right" className="mono">{numText(p.tokens_per_second, 4)}</td>
                              <td>{p.loss_noisy ? "noisy" : ""}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table></div>
                    </div>
                  )}
                </div>
                <div className="small" style={{ marginTop: 8 }} data-testid="fit-validation-points">
                  <b>Raw validation points</b> ({valPts.length} saved)
                  {valPts.length > 0 && (
                    <div style={{ maxHeight: 120, overflowY: "auto", border: "1px solid var(--border)", borderRadius: 6, padding: 4, marginTop: 3 }}>
                      <div className="scroll-x"><table className="small" style={{ width: "100%", borderCollapse: "collapse" }}>
                        <thead><tr><th align="left">step</th><th align="right">loss</th><th align="right">ppl</th><th align="right">tokens</th><th align="right">examples</th><th align="left">noisy</th></tr></thead>
                        <tbody>
                          {[...valPts].slice(-30).reverse().map((p: AnyRec, i: number) => (
                            <tr key={`${p.step}-${i}`}>
                              <td className="mono">{p.step}</td>
                              <td align="right" className="mono">{numText(p.loss, 5)}</td>
                              <td align="right" className="mono">{numText(p.perplexity, 5)}</td>
                              <td align="right" className="mono">{p.active_tokens}</td>
                              <td align="right" className="mono">{p.examples}</td>
                              <td>{p.noisy ? "noisy" : ""}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table></div>
                    </div>
                  )}
                </div>
                <details className="explain" style={{ marginTop: 8 }}>
                  <summary>Dataset & plan binding used by this job</summary>
                  <div className="small mono" style={{ whiteSpace: "pre-wrap" }}>{JSON.stringify(job.binding, null, 2)}</div>
                  <div className="small faint" style={{ marginTop: 4 }}>{job.labels?.training_status}</div>
                </details>
              </div>
            </div>
          </>
        )}
      </div>
    </Card>
  );
}
