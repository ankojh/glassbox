import { useCallback, useEffect, useMemo, useState } from "react";
import { useTrainingLists } from "../data/changed";
import { api, workspaceFetch } from "../api";
import { Card, Check, ErrorBox, Field, Loading } from "../components/ui";
import { LineChart } from "../components/charts";
import { bytes, fmt } from "../lib/color";

type AnyRec = Record<string, any>;

function errText(e: any): string {
  const err = e?.data?.error || e?.error;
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

function shortHash(v: any, n = 16): string {
  const s = String(v || "");
  if (!s) return "—";
  return s.length > n ? `${s.slice(0, n)}…` : s;
}

function parseNum(s: string, field: string, opts?: { min?: number; max?: number; integer?: boolean }): number {
  const txt = String(s ?? "").trim();
  const n = Number(txt);
  if (txt === "" || !Number.isFinite(n)) throw new Error(`${field} must be a finite number`);
  if (opts?.integer && !Number.isInteger(n)) throw new Error(`${field} must be an integer`);
  if (opts?.min !== undefined && n < opts.min) throw new Error(`${field} must be >= ${opts.min}`);
  if (opts?.max !== undefined && n > opts.max) throw new Error(`${field} must be <= ${opts.max}`);
  return n;
}

function pct(v: any, digits = 1): string {
  const n = Number(v);
  if (v === null || v === undefined || !Number.isFinite(n)) return "—";
  return `${(n * 100).toFixed(digits)}%`;
}

function tokenLabel(t: string): string {
  return JSON.stringify(String(t ?? "")).slice(0, 28);
}

function BarRow({ label, value, max, tone }: { label: string; value: number | null | undefined; max: number; tone: string }) {
  const v = value === null || value === undefined || !Number.isFinite(Number(value)) ? 0 : Math.max(0, Number(value));
  const w = max > 0 ? Math.min(100, (v / max) * 100) : 0;
  return (
    <div className="row small" style={{ gap: 6, flexWrap: "nowrap", margin: "2px 0" }}>
      <span className="mono" style={{ width: 150, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={label}>{label}</span>
      <span style={{ flex: 1, height: 9, background: "var(--border)", borderRadius: 3, overflow: "hidden" }}>
        <span style={{ display: "block", height: "100%", width: `${w}%`, background: tone }} />
      </span>
      <span className="num" style={{ width: 66, textAlign: "right" }}>{numText(v, 4)}</span>
    </div>
  );
}

function DistributionView({ token }: { token: AnyRec | null }) {
  if (!token) return <div className="small faint">Select a token row to inspect teacher and student distributions.</div>;
  const teacher: AnyRec[] = token.teacher_top || [];
  const student: AnyRec[] = token.student_top || [];
  const ids: number[] = [];
  for (const r of [...teacher, ...student]) if (!ids.includes(r.token_id)) ids.push(r.token_id);
  const tMap = new Map(teacher.map((r) => [r.token_id, r]));
  const sMap = new Map(student.map((r) => [r.token_id, r]));
  const max = Math.max(1e-9, ...ids.flatMap((id) => [Number(tMap.get(id)?.prob ?? 0), Number(sMap.get(id)?.prob ?? 0)]),
    Number(token.omitted_tail_teacher ?? 0), Number(token.omitted_tail_student ?? 0));
  return (
    <div data-testid="distill-distribution">
      <div className="row small" style={{ marginBottom: 4 }}>
        <span className="label">Teacher vs student distribution</span>
        <span className="pill">target {tokenLabel(token.target_text ?? String(token.target_id))}</span>
        {token.temperature !== undefined && <span className="pill">T={numText(token.temperature, 3)}</span>}
        {token.kl_direction && <span className="pill">{token.kl_direction} KL</span>}
      </div>
      {ids.map((id) => {
        const t = tMap.get(id);
        const s = sMap.get(id);
        return (
          <div key={id} style={{ marginBottom: 4 }}>
            <div className="small mono">#{id} {tokenLabel((t || s)?.text || "")}</div>
            {teacher.length > 0 && <BarRow label="teacher" value={t?.prob ?? 0} max={max} tone="var(--accent)" />}
            {student.length > 0 && <BarRow label="student" value={s?.prob ?? 0} max={max} tone="#16a34a" />}
          </div>
        );
      })}
      {token.omitted_tail_teacher !== null && token.omitted_tail_teacher !== undefined && (
        <BarRow label="teacher omitted tail" value={token.omitted_tail_teacher} max={max} tone="#d97706" />
      )}
      {token.omitted_tail_student !== null && token.omitted_tail_student !== undefined && (
        <BarRow label="student omitted tail" value={token.omitted_tail_student} max={max} tone="#d97706" />
      )}
      <div className="row small" style={{ marginTop: 4 }}>
        {token.omitted_tail_teacher !== null && token.omitted_tail_teacher !== undefined && (
          <span className="pill warn" data-testid="distill-omitted-tail-teacher">teacher tail {numText(token.omitted_tail_teacher, 4)}</span>
        )}
        {token.omitted_tail_student !== null && token.omitted_tail_student !== undefined && (
          <span className="pill warn" data-testid="distill-omitted-tail-student">student tail {numText(token.omitted_tail_student, 4)}</span>
        )}
        <span className="pill">top-{token.top_k ?? Math.max(teacher.length, student.length)} shown; tail = 1 − shown mass</span>
        {token.token_kl !== undefined && <span className="pill">KL <b className="num">{numText(token.token_kl, 5)}</b></span>}
        {token.token_hard_ce !== undefined && <span className="pill">CE <b className="num">{numText(token.token_hard_ce, 5)}</b></span>}
      </div>
    </div>
  );
}

function TokenErrorTable({ tokens, selected, onSelect }: { tokens: AnyRec[]; selected: number; onSelect: (i: number) => void }) {
  if (!tokens.length) return null;
  return (
    <div style={{ maxHeight: 190, overflow: "auto", marginTop: 6 }} data-testid="distill-token-errors">
      <table className="table small">
        <thead>
          <tr><th>#</th><th>window</th><th>pos</th><th>target token</th><th>mask</th><th>KL</th><th>CE</th><th>p_T(y)</th><th>p_S(y)</th></tr>
        </thead>
        <tbody>
          {tokens.map((t, i) => (
            <tr key={i} className={i === selected ? "chosen" : ""} style={{ cursor: "pointer" }} onClick={() => onSelect(i)} data-testid={`distill-token-error-${i}`}>
              <td className="num">{i + 1}</td>
              <td className="num">{t.window_index}</td>
              <td className="num">{t.position}</td>
              <td className="mono">{tokenLabel(t.target_text ?? String(t.target_id))}</td>
              <td className="num">{t.mask}</td>
              <td className="num">{t.token_kl !== undefined ? numText(t.token_kl, 4) : "—"}</td>
              <td className="num">{t.token_hard_ce !== undefined ? numText(t.token_hard_ce, 4) : "—"}</td>
              <td className="num">{t.teacher_target_prob !== undefined ? numText(t.teacher_target_prob, 4) : "—"}</td>
              <td className="num">{t.student_target_prob !== undefined ? numText(t.student_target_prob, 4) : "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function SequenceSamples({ samples }: { samples: AnyRec[] }) {
  if (!samples || !samples.length) return null;
  return (
    <div style={{ marginTop: 8 }} data-testid="distill-sequence-provenance">
      <div className="label">Sequence distillation · sampled generated text with provenance</div>
      <div style={{ overflowX: "auto" }}>
        <table className="table small">
          <thead>
            <tr><th>#</th><th>prompt</th><th>generated (sampled)</th><th>teacher ids</th><th>student completion</th><th>mask (0/1)</th><th>seed</th><th>teacher rev / digest</th></tr>
          </thead>
          <tbody>
            {samples.map((s: AnyRec, i: number) => (
              <tr key={i} data-testid={`distill-sample-${i}`}>
                <td className="num">{i}</td>
                <td className="mono small">{JSON.stringify(String(s.prompt_text || "").slice(0, 90))}</td>
                <td className="mono small">{JSON.stringify(String(s.generated_text || ""))}</td>
                <td className="num">{s.teacher_generated_tokens ?? s.teacher_generated_token_ids?.length ?? 0}{s.stopped_on_eos ? " (EOS)" : ""}</td>
                <td className="num">{s.student?.completion_tokens ?? 0} tokens · {s.student?.prefix_masked ?? 0} masked prefix{s.student?.eos_appended ? " · EOS" : ""}</td>
                <td className="mono small">{s.student?.mask_ones ?? 0} scored / {s.student?.mask_zeros ?? 0} masked</td>
                <td className="num">{s.seed_used}</td>
                <td className="small">rev {s.teacher?.teacher_revision} · {shortHash(s.teacher?.tensor_digest, 12)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="small faint" style={{ marginTop: 3 }}>
        Label: sampled continuations from the frozen teacher via local seeded multinomial; not ground truth. Teacher prompt/generated ids: {JSON.stringify(samples[0]?.teacher_generated_token_ids || [])}. Generated hashes are stored in history/ledger provenance; text is not.
      </div>
    </div>
  );
}

export function DistillWorkbench() {
  const [env, setEnv] = useState<AnyRec | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const [checkpointId, setCheckpointId] = useState("");
  const [datasetId, setDatasetId] = useState("");
  const [mode, setMode] = useState<"direct" | "sequence">("direct");
  const [updateMode, setUpdateMode] = useState<"selective" | "lora">("selective");
  const [groups, setGroups] = useState("layer:0.mlp");
  const [adapterId, setAdapterId] = useState("");
  const [optimizer, setOptimizer] = useState("sgd");
  const [lr, setLr] = useState("0.01");
  const [steps, setSteps] = useState("1");
  const [pauseAfter, setPauseAfter] = useState(false);

  const [sequenceLength, setSequenceLength] = useState("32");
  const [stride, setStride] = useState("32");
  const [addEos, setAddEos] = useState(true);
  const [dropLast, setDropLast] = useState(false);
  const [maxWindows, setMaxWindows] = useState("4");
  const [teacherChunk, setTeacherChunk] = useState("2");
  const [maskMode, setMaskMode] = useState<"all" | "prefix">("all");
  const [maskPrefix, setMaskPrefix] = useState("0");

  const [temperature, setTemperature] = useState("2");
  const [klDirection, setKlDirection] = useState<"forward" | "reverse">("forward");
  const [tempSquared, setTempSquared] = useState(true);
  const [hardMixture, setHardMixture] = useState("0.5");
  const [topK, setTopK] = useState("4");
  const [featureEnabled, setFeatureEnabled] = useState(false);
  const [featureWeight, setFeatureWeight] = useState("1");
  const [studentLayer, setStudentLayer] = useState("0");
  const [teacherLayer, setTeacherLayer] = useState("0");
  const [projSeed, setProjSeed] = useState("42");

  const [promptsText, setPromptsText] = useState("The capital of");
  const [maxSequences, setMaxSequences] = useState("2");
  const [maxNewTokens, setMaxNewTokens] = useState("4");
  const [genTemp, setGenTemp] = useState("0.9");
  const [seed, setSeed] = useState("42");

  const [previewResult, setPreviewResult] = useState<AnyRec | null>(null);
  const [selectedToken, setSelectedToken] = useState(0);
  const [stepResult, setStepResult] = useState<AnyRec | null>(null);
  const [trainResult, setTrainResult] = useState<AnyRec | null>(null);
  const [freezeResult, setFreezeResult] = useState<AnyRec | null>(null);
  const [controlResult, setControlResult] = useState<AnyRec | null>(null);

  const [evalSplit, setEvalSplit] = useState<"validation" | "test">("validation");
  const [confirmFinal, setConfirmFinal] = useState(false);
  const [evalMaxWindows, setEvalMaxWindows] = useState("8");
  const [evalResult, setEvalResult] = useState<AnyRec | null>(null);
  const [exportResult, setExportResult] = useState<AnyRec | null>(null);

  const refreshEnv = useCallback(async () => {
    try {
      const s = await api.get<AnyRec>("/distill/state");
      setEnv(s);
      const cps: AnyRec[] = s.checkpoints || [];
      setCheckpointId((cur) => (cur && cps.some((c) => c.checkpoint_id === cur)) ? cur : (cps[0]?.checkpoint_id || ""));
      const ds: AnyRec[] = s.datasets || [];
      setDatasetId((cur) => {
        if (cur && ds.some((d) => d.id === cur)) return cur;
        return (ds.find((d) => d.split_ready && !d.split_stale) || ds[0])?.id || "";
      });
      const adapters: AnyRec[] = s.adapters || [];
      setAdapterId((cur) => {
        if (cur && adapters.some((a) => a.adapter_id === cur)) return cur;
        return (adapters.find((a) => a.compatible && a.enabled) || adapters.find((a) => a.compatible))?.adapter_id || "";
      });
      return s;
    } catch (e: any) {
      setError(errText(e));
      return null;
    }
  }, []);

  useTrainingLists(refreshEnv);

  const run = useCallback(async (label: string, fn: () => Promise<AnyRec | void>, okMsg?: (r?: AnyRec) => string) => {
    if (busy) return;
    setBusy(label);
    setError(null);
    setNotice(null);
    try {
      const r: any = await fn();
      if (okMsg) setNotice(okMsg(r));
      await refreshEnv();
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  }, [busy, refreshEnv]);

  const datasets: AnyRec[] = env?.datasets || [];
  const checkpoints: AnyRec[] = env?.checkpoints || [];
  const adapters: AnyRec[] = env?.adapters || [];
  const selectedDataset = datasets.find((d) => d.id === datasetId) || null;
  const teacher = env?.teacher || {};
  const compat = teacher?.compatibility || {};
  const bindings = env?.bindings || {};
  const student = env?.student || {};
  const sizes = env?.sizes || {};
  const cache = env?.cache || {};
  const tracking = env?.tracking || {};
  const timeline: AnyRec[] = tracking.timeline || [];
  const persistedExports: AnyRec[] = env?.exports || [];
  const paused = !!env?.paused;
  const updatesCompleted = Number(env?.updates_completed || 0);

  const previewBindings = previewResult?.bindings || {};
  const previewStale = !!previewResult && (
    Number(previewBindings.model_version ?? -1) !== Number(bindings.model_version ?? -2)
    || Number(previewBindings.distill_revision ?? -1) !== Number(bindings.distill_revision ?? -2)
    || Number(previewBindings.teacher_revision ?? -1) !== Number(bindings.teacher_revision ?? -2)
    || String(previewBindings.live_fingerprint || "") !== String(bindings.live_fingerprint || "")
  );

  const objectiveBody = () => {
    const b: AnyRec = {
      mode,
      sequence_length: parseNum(sequenceLength, "sequence length", { integer: true, min: 2, max: 128 }),
      stride: parseNum(stride, "stride", { integer: true, min: 1, max: 128 }),
      add_eos: addEos,
      drop_last: dropLast,
      max_windows: parseNum(maxWindows, "max windows", { integer: true, min: 1, max: 16 }),
      teacher_chunk_size: parseNum(teacherChunk, "teacher chunk size", { integer: true, min: 1, max: 8 }),
      mask_mode: maskMode,
      mask_prefix_tokens: parseNum(maskPrefix, "mask prefix tokens", { integer: true, min: 0, max: 128 }),
      top_k: parseNum(topK, "top k", { integer: true, min: 1, max: 8 }),
    };
    if (mode === "direct") {
      b.temperature = parseNum(temperature, "temperature", { min: 0.05, max: 10 });
      b.kl_direction = klDirection;
      b.temperature_squared = tempSquared;
      b.hard_mixture = parseNum(hardMixture, "hard mixture", { min: 0, max: 1 });
      b.feature_projection = featureEnabled ? {
        enabled: true,
        weight: parseNum(featureWeight, "feature weight", { min: 0, max: 100 }),
        student_layer: parseNum(studentLayer, "student layer", { integer: true, min: 0, max: Math.max(0, Number(student.layer ?? 0) - 1 || 0) }),
        teacher_layer: parseNum(teacherLayer, "teacher layer", { integer: true, min: 0, max: Math.max(0, Number(teacher.layers ?? 1) - 1 || 0) }),
        seed: parseNum(projSeed, "projection seed", { integer: true, min: 0 }),
      } : { enabled: false };
    } else {
      b.generation_temperature = parseNum(genTemp, "generation temperature", { min: 0.05, max: 5 });
      b.max_sequences = parseNum(maxSequences, "max sequences", { integer: true, min: 1, max: 4 });
      b.max_new_tokens = parseNum(maxNewTokens, "max new tokens", { integer: true, min: 1, max: 16 });
      b.seed = parseNum(seed, "seed", { integer: true, min: 0 });
      const ps = promptsText.split(/\r?\n/).map((x) => x.trim()).filter(Boolean);
      if (ps.length) b.prompts = ps.slice(0, 4);
    }
    return b;
  };

  const baseTrainBody = () => {
    if (!datasetId) throw new Error("Choose a local corpus dataset first.");
    const b: AnyRec = {
      ...objectiveBody(),
      dataset_id: datasetId,
      expected_revision: selectedDataset?.revision,
      update_mode: updateMode,
      optimizer,
      lr: parseNum(lr, "learning rate", { min: 1e-8, max: 10 }),
    };
    if (updateMode === "lora") {
      if (!adapterId) throw new Error("Choose a LoRA adapter in the Adapt workbench above first.");
      b.adapter_id = adapterId;
    } else {
      const gs = groups.split(/[\n,]+/).map((x) => x.trim()).filter(Boolean);
      if (!gs.length) throw new Error("Enter at least one selective tensor group.");
      b.trainable_groups = gs;
    }
    return b;
  };

  const doFreezeCheckpoint = () => run("freeze-teacher", async () => {
    if (!checkpointId) throw new Error("Choose a local checkpoint (ticket 47) first.");
    const r = await api.post<AnyRec>("/distill/teacher/freeze", { source: "checkpoint", checkpoint_id: checkpointId });
    setFreezeResult(r);
    setPreviewResult(null);
    setStepResult(null);
    setTrainResult(null);
    return r;
  }, (r) => r ? `Froze checkpoint teacher ${r.teacher?.checkpoint_id} as snapshot rev ${r.teacher?.teacher_revision} (${r.teacher?.params ?? "—"} params); compatibility: ${r.compatibility?.compatible ? "matching vocabulary" : r.compatibility?.reason}.` : "");

  const doFreezeLive = () => run("freeze-live", async () => {
    const r = await api.post<AnyRec>("/distill/teacher/freeze", { source: "live" });
    setFreezeResult(r);
    setPreviewResult(null);
    setStepResult(null);
    setTrainResult(null);
    return r;
  }, (r) => r ? `Froze current live model as teacher rev ${r.teacher?.teacher_revision} (${shortHash(r.teacher?.tensor_digest, 18)}); compatibility: ${r.compatibility?.compatible ? "matching vocabulary" : r.compatibility?.reason}.` : "");

  const previewNow = () => run("preview", async () => {
    if (!datasetId && mode === "direct") throw new Error("Choose a local corpus dataset first.");
    const b: AnyRec = { ...objectiveBody(), dataset_id: datasetId || undefined, expected_revision: selectedDataset?.revision };
    if (mode === "sequence") {
      const ps = promptsText.split(/\r?\n/).map((x) => x.trim()).filter(Boolean);
      if (!ps.length && !datasetId) throw new Error("Provide at least one prompt line or choose a corpus dataset.");
      if (ps.length) b.prompts = ps.slice(0, 4);
    }
    const r = await api.post<AnyRec>("/distill/preview", b);
    setPreviewResult(r);
    setSelectedToken(0);
    return r;
  }, (r) => {
    if (!r) return "";
    if (r.mode === "sequence") return `Sequence preview: ${r.samples?.length || 0} teacher sample(s), ${r.loss?.valid_tokens} scored generated tokens, hard CE ${numText(r.loss?.hard_ce_mean, 5)}; prefix tokens masked.`;
    return `Direct preview: total ${numText(r.loss?.total, 6)}, soft KL ${numText(r.loss?.soft_kl_mean, 6)} (${r.zero_kl ? "zero KL" : r.kl_direction}), hard CE ${numText(r.loss?.hard_ce_mean, 6)}, feature ${r.loss?.feature_loss === null || r.loss?.feature_loss === undefined ? "off" : numText(r.loss?.feature_loss, 6)} over ${r.loss?.valid_tokens} scored / ${r.loss?.masked_tokens} masked tokens.`;
  });

  const doStep = () => run("step", async () => {
    const b = { ...baseTrainBody(), steps: 1 };
    const r = await api.post<AnyRec>("/distill/step", b);
    setStepResult(r);
    setSelectedToken(0);
    return r;
  }, (r) => {
    const p = r?.point;
    if (!p) return "";
    return `Applied one inspectable update (${p.mode}): loss ${numText(p.loss, 5)}, grad L2 ${numText(p.grad_norm, 4)}, update L2 ${numText(p.update_norm, 5)}; frozen teacher unchanged=${String(p.teacher?.unchanged)}; base snapshot unchanged=${String(p.frozen?.base_snapshot_unchanged)}${p.projection_update?.applied ? `; projection updated (L2 ${numText(p.projection_update.update_l2, 5)})` : ""}.`;
  });

  const doTrain = () => run("train", async () => {
    const b = { ...baseTrainBody(), steps: parseNum(steps, "steps", { integer: true, min: 1, max: 8 }), pause_after_step: pauseAfter };
    const r = await api.post<AnyRec>("/distill/train", b);
    setTrainResult(r);
    if (r.points?.length) { setStepResult({ point: r.points[r.points.length - 1] }); setSelectedToken(0); }
    return r;
  }, (r) => {
    if (!r) return "";
    const p = r.points?.[r.points.length - 1] || {};
    return `Ran ${r.steps_completed}/${r.steps_requested} update(s) (${r.mode}): last loss ${numText(p.loss, 5)}, grad L2 ${numText(p.grad_norm, 4)}, update L2 ${numText(p.update_norm, 5)}; paused=${String(r.paused)}${r.pause_boundary ? ` at ${r.pause_boundary}` : ""}; teacher unchanged=${String(p.teacher?.unchanged)}.`;
  });

  const doControl = (action: "pause" | "resume" | "clear_cache") => run(`control-${action}`, async () => {
    const r = await api.post<AnyRec>("/distill/control", { action });
    setControlResult(r);
    return r;
  }, (r) => r ? (r.action === "clear_cache" ? `Cleared teacher forward cache (entries ${r.cache?.entries}, bytes ${r.cache?.bytes}).` : `Training ${r.action === "pause" ? "paused (stops at next clean update boundary)" : "resumed"}.`) : "");

  const doEvaluate = () => run("evaluate", async () => {
    if (!datasetId) throw new Error("Choose a local corpus dataset first.");
    if (evalSplit === "test" && !confirmFinal) throw new Error("Explicit final test requires ticking the confirmation checkbox.");
    const r = await api.post<AnyRec>("/distill/evaluate", {
      ...objectiveBody(), mode,
      dataset_id: datasetId, expected_revision: selectedDataset?.revision,
      split: evalSplit, confirm_final_test: confirmFinal,
      max_windows: parseNum(evalMaxWindows, "max evaluation windows", { integer: true, min: 1, max: 16 }),
    });
    setEvalResult(r);
    return r;
  }, (r) => {
    if (!r) return "";
    if (!r.available) return `Held-out evaluation unavailable (${r.reason}).`;
    return `Held-out ${r.split?.name}: student NLL ${numText(r.student?.nll_mean, 5)}${r.teacher_metrics ? `, teacher NLL ${numText(r.teacher_metrics?.nll_mean, 5)}, gap ${numText(r.drift?.student_minus_teacher_nll, 5)}` : ""}, drift vs baseline ${numText(r.drift?.student_drift_vs_baseline_nll, 5)}${r.final_test_record ? `; recorded in shared ledger ${r.final_test_record.run_id}` : ""}.`;
  });

  const doExport = () => run("export", async () => {
    const r = await api.post<AnyRec>("/distill/export", { name: "distilled-student" });
    setExportResult(r);
    return r;
  }, (r) => r ? `Exported standalone student ${r.export?.export_id} (${bytes(Number(r.export?.weights_bytes || 0))}); independent reload parity exact=${String(r.parity?.exact_equal)} max_abs=${numText(r.parity?.max_abs_diff, 6)} teacher_loaded=${String(r.parity?.teacher_loaded)}.` : "");

  const downloadZip = async (url: string, name: string) => {
    try {
      setError(null);
      const r = await workspaceFetch(url);
      if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
      const blob = await r.blob();
      const u = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = u; a.download = name;
      document.body.appendChild(a); a.click(); a.remove();
      URL.revokeObjectURL(u);
      setNotice(`Downloaded ${name}.`);
    } catch (e: any) { setError(String(e?.message || e)); }
  };

  const downloadDefinitions = async () => {
    try {
      setError(null);
      const r = await workspaceFetch("/api/distill/definitions?download=1");
      if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
      const blob = await r.blob();
      const u = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = u; a.download = "glassbox-v2-distill-definitions.json";
      document.body.appendChild(a); a.click(); a.remove();
      URL.revokeObjectURL(u);
      setNotice("Exported distillation definitions (objective, endpoints, masks, feature projection, sequence provenance, cache bounds, held-out/final-test rules, export contents).");
    } catch (e: any) { setError(String(e?.message || e)); }
  };

  const inspectPoint = stepResult?.point || trainResult?.points?.[trainResult.points.length - 1] || env?.last_update || null;
  const previewTokens: AnyRec[] = previewResult?.tokens || previewResult?.sequence_samples || [];
  const tokenRows: AnyRec[] = previewResult?.mode === "sequence" ? (previewResult?.tokens || []) : (previewResult?.tokens || []);
  const activeToken = tokenRows[Math.min(selectedToken, Math.max(0, tokenRows.length - 1))] || null;
  const inspectTokens: AnyRec[] = inspectPoint?.tokens || [];
  const inspectToken = inspectTokens[Math.min(selectedToken, Math.max(0, inspectTokens.length - 1))] || null;
  const timelineSteps = timeline.filter((t: AnyRec) => t.kind === "distill_step");
  const timelineLabels = timelineSteps.map((t: AnyRec) => String(t.step ?? ""));
  const heldoutPoints = timeline.filter((t: AnyRec) => t.kind === "heldout_eval");

  const curve = useMemo(() => {
    return {
      total: timelineSteps.map((t: AnyRec) => t.loss ?? null),
      soft: timelineSteps.map((t: AnyRec) => t.soft_kl_mean ?? null),
      hard: timelineSteps.map((t: AnyRec) => t.hard_ce_mean ?? null),
    };
  }, [timelineSteps]);

  const layerLimitStudent = Math.max(0, Number(student.layers ?? 1) - 1);
  const layerLimitTeacher = Math.max(0, Number(teacher.layers ?? 1) - 1);

  return (
    <>
      <Card title="Distillation · frozen teacher → trainable student" hint="local frozen teacher · temperature KL + hard labels · sequence mode for mismatched tokenizers">
        <div className="small" data-testid="distill-status">
          <span className={`pill ${teacher.frozen ? "ok" : "warn"}`} data-testid="distill-teacher-pill">
            teacher {teacher.frozen ? `frozen rev ${teacher.teacher_revision} · unchanged ${String(teacher.unchanged)}` : "not frozen"} {shortHash(teacher.tensor_digest, 14)}
          </span>{" "}
          <span className={`pill ${teacher.frozen ? (compat.compatible ? "ok" : "warn") : "warn"}`} data-testid="distill-compat-pill">
            {!teacher.frozen ? "no frozen teacher yet — freeze a checkpoint or the live model"
              : (compat.compatible ? "vocabulary aligned · direct logit KL available"
                : `incompatible vocabulary (${compat.reason || "mismatch"}) · use sequence distillation`)}
          </span>{" "}
          <span className="pill">student v{bindings.model_version ?? "—"} · rev {bindings.model_revision ?? "—"} · distill rev {bindings.distill_revision ?? "—"}</span>{" "}
          <span className={`pill ${paused ? "warn" : ""}`} data-testid="distill-pause-pill">{paused ? "paused" : "running/ready"}</span>{" "}
          <span className="pill">cache {cache.entries ?? 0} entries · {bytes(Number(cache.bytes || 0))} / {bytes(Number(cache.max_bytes || 0))} · teacher rev {cache.teacher_revision ?? "—"} · hits {cache.hits ?? 0} / misses {cache.misses ?? 0} / evictions {cache.evictions ?? 0}</span>
        </div>
        <div className="small faint" style={{ marginTop: 4 }}>
          Authoritative math in Python/PyTorch. Teacher snapshot {teacher.frozen ? `rev ${teacher.teacher_revision} from ${teacher.source}${teacher.checkpoint_id ? ` (${teacher.checkpoint_id})` : ""}, digest ${shortHash(teacher.tensor_digest, 20)}` : "not frozen"}.
          {" "}Student live {shortHash(bindings.live_fingerprint, 14)}, base {shortHash(bindings.base_key, 12)}, updates {updatesCompleted}.
        </div>
        {!env?.available && (
          <div className="small faint" style={{ marginTop: 6 }}>
            {env?.reason === "model_unloaded" ? "Load a compatible local model to use distillation." : `Distillation unavailable: ${env?.reason || "unknown"}`}
          </div>
        )}

        <div className="grid3" style={{ marginTop: 10 }}>
          <Field label="Frozen local teacher">
            <select className="input" aria-label="Teacher checkpoint" value={checkpointId} onChange={(e) => setCheckpointId(e.target.value)} data-testid="distill-teacher-select">
              {checkpoints.length === 0 && <option value="">No saved ticket-47 checkpoints yet — freeze live model below</option>}
              {checkpoints.map((c) => (
                <option key={c.checkpoint_id} value={c.checkpoint_id}>{c.name || c.checkpoint_id} · {c.checkpoint_id}{c.params ? ` (${c.params} params)` : ""}</option>
              ))}
            </select>
          </Field>
          <Field label="Corpus dataset (ticket 40)">
            <select className="input" aria-label="Distillation dataset" value={datasetId} onChange={(e) => setDatasetId(e.target.value)} data-testid="distill-dataset-select">
              {datasets.length === 0 && <option value="">No local datasets yet — import tiny docs above</option>}
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>{d.name} · {d.id} (rev {d.revision}; split {d.split_ready && !d.split_stale ? JSON.stringify(d.split_counts) : "not ready"})</option>
              ))}
            </select>
          </Field>
          <Field label="Distillation mode">
            <select className="input" aria-label="Distillation mode" value={mode} onChange={(e) => setMode(e.target.value as any)} data-testid="distill-mode">
              <option value="direct">direct logit KL + hard labels (aligned vocab)</option>
              <option value="sequence">sequence distillation from generated text (mismatched tokenizers)</option>
            </select>
          </Field>
        </div>
        <div className="row" style={{ marginTop: 8 }}>
          <button className="btn" disabled={!!busy} onClick={doFreezeCheckpoint} data-testid="distill-freeze-checkpoint-btn">Freeze checkpoint teacher</button>
          <button className="btn" disabled={!!busy} onClick={doFreezeLive} data-testid="distill-freeze-live-btn">Freeze current live model as teacher</button>
          <button className="btn" disabled={!!busy} onClick={() => doControl("clear_cache")} data-testid="distill-clear-cache-btn">Clear teacher cache</button>
          <button className="btn" onClick={downloadDefinitions} data-testid="distill-definitions-btn">Definitions JSON</button>
          <Loading on={!!busy} label={busy ? `distill ${busy}…` : undefined} />
        </div>
        <ErrorBox error={error} />
        {notice && <div className="small" style={{ marginTop: 6 }} data-testid="distill-notice">{notice}</div>}

        {mode === "direct" ? (
          <div style={{ marginTop: 10, paddingTop: 8, borderTop: "1px solid var(--border)" }} data-testid="distill-direct-config">
            <div className="grid3">
              <Field label="Temperature T (editable)">
                <input className="input" aria-label="Distillation temperature" value={temperature} onChange={(e) => setTemperature(e.target.value)} data-testid="distill-temperature" />
              </Field>
              <Field label="KL direction">
                <select className="input" aria-label="KL direction" value={klDirection} onChange={(e) => setKlDirection(e.target.value as any)} data-testid="distill-kl-direction">
                  <option value="forward">forward KL(teacher || student)</option>
                  <option value="reverse">reverse KL(student || teacher)</option>
                </select>
              </Field>
              <Field label="Hard-label mixture α (0 = soft KL, 1 = hard CE)">
                <input className="input" aria-label="Hard label mixture" value={hardMixture} onChange={(e) => setHardMixture(e.target.value)} data-testid="distill-hard-mixture" />
              </Field>
            </div>
            <div className="row" style={{ marginTop: 6 }}>
              <Check label="temperature-squared factor T² on soft KL" checked={tempSquared} onChange={setTempSquared} />
              <Check label="optional intermediate feature projection" checked={featureEnabled} onChange={setFeatureEnabled} />
              <Field label="top-k distribution"><input className="input" style={{ width: 60 }} value={topK} onChange={(e) => setTopK(e.target.value)} /></Field>
              {featureEnabled && <>
                <Field label="feature weight"><input className="input" style={{ width: 70 }} value={featureWeight} onChange={(e) => setFeatureWeight(e.target.value)} data-testid="distill-feature-weight" /></Field>
                <Field label={`student layer (0–${layerLimitStudent})`}><input className="input" style={{ width: 70 }} value={studentLayer} onChange={(e) => setStudentLayer(e.target.value)} /></Field>
                <Field label={`teacher layer (0–${layerLimitTeacher})`}><input className="input" style={{ width: 70 }} value={teacherLayer} onChange={(e) => setTeacherLayer(e.target.value)} /></Field>
                <Field label="projection seed"><input className="input" style={{ width: 70 }} value={projSeed} onChange={(e) => setProjSeed(e.target.value)} /></Field>
              </>}
            </div>
          </div>
        ) : (
          <div style={{ marginTop: 10, paddingTop: 8, borderTop: "1px solid var(--border)" }} data-testid="distill-sequence-config">
            <div className="grid3">
              <Field label="Prompts (one per line; blank = first corpus train rows)">
                <textarea className="input mono" rows={2} value={promptsText} onChange={(e) => setPromptsText(e.target.value)} data-testid="distill-prompts" />
              </Field>
              <div className="grid3">
                <Field label="Max sequences (1–4)"><input className="input" value={maxSequences} onChange={(e) => setMaxSequences(e.target.value)} /></Field>
                <Field label="Max new tokens (1–16)"><input className="input" value={maxNewTokens} onChange={(e) => setMaxNewTokens(e.target.value)} /></Field>
                <Field label="Generation temperature"><input className="input" value={genTemp} onChange={(e) => setGenTemp(e.target.value)} /></Field>
                <Field label="Seed"><input className="input" value={seed} onChange={(e) => setSeed(e.target.value)} /></Field>
              </div>
              <div className="small faint">
                Sequence mode samples completions from the frozen teacher with a local seeded multinomial generator (temperature scaling, stop on EOS or max new tokens), decodes text, tokenizes it with the student tokenizer and trains hard cross-entropy on masked completion targets. Every sample carries provenance (teacher revision/digest, seed, ids, hashes, masks). Soft KL/T² do not apply across mismatched vocabularies.
              </div>
            </div>
          </div>
        )}

        <div className="grid3" style={{ marginTop: 8 }}>
          <Field label="Sequence length (2–128)"><input className="input" value={sequenceLength} onChange={(e) => setSequenceLength(e.target.value)} /></Field>
          <Field label="Stride"><input className="input" value={stride} onChange={(e) => setStride(e.target.value)} /></Field>
          <Field label="Max windows (1–16)"><input className="input" value={maxWindows} onChange={(e) => setMaxWindows(e.target.value)} data-testid="distill-max-windows" /></Field>
          <Field label="Teacher chunk size (1–8)"><input className="input" value={teacherChunk} onChange={(e) => setTeacherChunk(e.target.value)} /></Field>
          <Field label="Token mask mode">
            <select className="input" value={maskMode} onChange={(e) => setMaskMode(e.target.value as any)} data-testid="distill-mask-mode">
              <option value="all">all shifted targets</option>
              <option value="prefix">mask leading prefix tokens</option>
            </select>
          </Field>
          <Field label="Mask prefix tokens"><input className="input" value={maskPrefix} onChange={(e) => setMaskPrefix(e.target.value)} data-testid="distill-mask-prefix" /></Field>
        </div>
        <div className="row" style={{ marginTop: 4 }}>
          <Check label="add EOS to row/window" checked={addEos} onChange={setAddEos} />
          <Check label="drop incomplete trailing windows" checked={dropLast} onChange={setDropLast} />
        </div>

        <div className="grid3" style={{ marginTop: 8 }}>
          <Field label="Student update binding (ticket 49/50)">
            <select className="input" aria-label="Student update mode" value={updateMode} onChange={(e) => setUpdateMode(e.target.value as any)} data-testid="distill-update-mode">
              <option value="selective">Selective trainable tensors</option>
              <option value="lora">LoRA adapter factors</option>
            </select>
          </Field>
          {updateMode === "selective" ? (
            <Field label="Trainable groups (comma/newline separated)">
              <input className="input mono" value={groups} onChange={(e) => setGroups(e.target.value)} data-testid="distill-groups" />
            </Field>
          ) : (
            <Field label="LoRA adapter">
              <select className="input" value={adapterId} onChange={(e) => setAdapterId(e.target.value)}>
                {adapters.length === 0 && <option value="">No adapters yet</option>}
                {adapters.map((a) => <option key={a.adapter_id} value={a.adapter_id}>{a.name || a.adapter_id} · r{a.rank} · {a.step_count} steps{a.enabled ? " · enabled" : ""}</option>)}
              </select>
            </Field>
          )}
          <div className="row">
            <Field label="Optimizer">
              <select className="input" value={optimizer} onChange={(e) => setOptimizer(e.target.value)} data-testid="distill-optimizer">
                <option value="sgd">SGD</option>
                <option value="adamw">AdamW</option>
              </select>
            </Field>
            <Field label="Learning rate"><input className="input" style={{ width: 90 }} value={lr} onChange={(e) => setLr(e.target.value)} data-testid="distill-lr" /></Field>
            <Field label="Steps (1–8)"><input className="input" style={{ width: 65 }} value={steps} onChange={(e) => setSteps(e.target.value)} data-testid="distill-steps" /></Field>
          </div>
        </div>
        <div className="row" style={{ marginTop: 8 }}>
          <button className="btn" disabled={!!busy} onClick={previewNow} data-testid="distill-preview-btn">Preview distributions</button>
          <button className="btn primary" disabled={!!busy} onClick={doStep} data-testid="distill-step-btn">Step one update</button>
          <button className="btn" disabled={!!busy || paused} onClick={doTrain} data-testid="distill-train-btn">Run training steps</button>
          <button className="btn" disabled={!!busy} onClick={() => doControl("pause")} data-testid="distill-pause-btn">Pause</button>
          <button className="btn" disabled={!!busy} onClick={() => doControl("resume")} data-testid="distill-resume-btn">Resume</button>
          <Check label="pause after each step" checked={pauseAfter} onChange={setPauseAfter} />
        </div>
        {controlResult && (
          <div className="small faint" style={{ marginTop: 4 }} data-testid="distill-control-result">{controlResult.acknowledgement}</div>
        )}

        {previewResult && (
          <div style={{ marginTop: 12, paddingTop: 8, borderTop: "1px solid var(--border)" }} data-testid="distill-preview">
            <div className="row small">
              <span className="label">Preview · {previewResult.mode} mode · bound to student v{previewBindings.model_version}, revision {previewBindings.model_revision}, distill rev {previewBindings.distill_revision}, teacher rev {previewBindings.teacher_revision}</span>
              <span className="spacer" />
              {previewStale && <span className="pill danger" data-testid="distill-stale">preview stale — model/teacher/distill binding changed; preview again</span>}
              {previewResult.mode === "direct" && previewResult.zero_kl && <span className="pill ok" data-testid="distill-zero-kl-pill">identical logits → zero KL</span>}
              {previewResult.mode === "sequence" && <span className="pill warn">sequence distillation (generated text + provenance)</span>}
            </div>
            <div className="row small" style={{ marginTop: 4 }}>
              <span className="pill">total <b className="num" data-testid="distill-preview-loss">{numText(previewResult.loss?.total, 6)}</b></span>
              {previewResult.mode === "direct" && <>
                <span className="pill">soft KL <b className="num" data-testid="distill-preview-kl">{numText(previewResult.loss?.soft_kl_mean, 6)}</b> ({previewResult.objective?.kl_direction})</span>
                <span className="pill">hard CE <b className="num" data-testid="distill-preview-ce">{numText(previewResult.loss?.hard_ce_mean, 6)}</b></span>
                <span className="pill">T={numText(previewResult.objective?.temperature, 3)} · factor {numText(previewResult.objective?.temperature_factor, 4)} · α={numText(previewResult.objective?.hard_mixture, 3)}</span>
                <span className={`pill ${previewResult.loss?.feature_loss !== null && previewResult.loss?.feature_loss !== undefined ? "accent" : ""}`}>feature {previewResult.loss?.feature_loss === null || previewResult.loss?.feature_loss === undefined ? "off" : numText(previewResult.loss?.feature_loss, 6)}</span>
              </>}
              <span className="pill">scored tokens {previewResult.loss?.valid_tokens} · masked {previewResult.loss?.masked_tokens}</span>
              <span className="pill">teacher cache {previewResult.teacher_cache?.cache_hit ? "hit" : "computed"} · chunks {previewResult.teacher_chunks?.chunks_executed}/{previewResult.teacher_chunks?.chunks_requested} (size {previewResult.teacher_chunks?.chunk_size})</span>
              <span className={`pill ${previewResult.state_safety?.teacher_unchanged && previewResult.state_safety?.rng_unchanged ? "ok" : "danger"}`}>
                teacher/snapshot unchanged {String(previewResult.state_safety?.teacher_unchanged)} · live unchanged {String(previewResult.state_safety?.live_weights_unchanged)} · RNG unchanged {String(previewResult.state_safety?.rng_unchanged)}
              </span>
            </div>
            <div className="small faint" style={{ marginTop: 3 }}>
              Objective: {previewResult.objective?.formula || previewResult.objective_summary?.formula || "—"}. Masking: {previewResult.masking?.scored_tokens} scored / {previewResult.masking?.masked_tokens} masked ({previewResult.masking?.mask_mode}, prefix {previewResult.masking?.mask_prefix_tokens}).
            </div>
            {previewResult.mode === "sequence" && <SequenceSamples samples={previewResult.samples || []} />}
            {previewResult.mode === "direct" && (
              <div className="grid2" style={{ marginTop: 8 }}>
                <div className="card" style={{ padding: 8 }}>
                  <div className="label">Error by token (click a row to inspect distributions)</div>
                  <TokenErrorTable tokens={tokenRows} selected={selectedToken} onSelect={setSelectedToken} />
                </div>
                <div className="card" style={{ padding: 8 }}>
                  <DistributionView token={activeToken} />
                </div>
              </div>
            )}
          </div>
        )}
      </Card>
      <div style={{ height: 14 }} />

      <div className="grid2">
        <Card title="Inspect single update" hint="loss components · gradients · frozen checks · projection">
          {inspectPoint ? (
            <div data-testid="distill-update-inspect">
              <div className="row small">
                <span className={`pill ${inspectPoint.mode === "sequence" ? "warn" : "accent"}`}>{inspectPoint.mode || mode}</span>
                <span className="pill">step {inspectPoint.step}</span>
                <span className="pill">loss <b className="num" data-testid="distill-update-loss">{numText(inspectPoint.loss, 6)}</b></span>
                {inspectPoint.soft_kl_mean !== null && inspectPoint.soft_kl_mean !== undefined && <span className="pill">soft KL <b className="num">{numText(inspectPoint.soft_kl_mean, 6)}</b></span>}
                <span className="pill">hard CE <b className="num">{numText(inspectPoint.hard_ce_mean, 6)}</b></span>
                {inspectPoint.feature_loss !== null && inspectPoint.feature_loss !== undefined && <span className="pill">feature <b className="num">{numText(inspectPoint.feature_loss, 6)}</b></span>}
                <span className="pill">grad L2 <b className="num">{numText(inspectPoint.grad_norm, 5)}</b></span>
                <span className="pill">update L2 <b className="num">{numText(inspectPoint.update_norm, 6)}</b></span>
              </div>
              <div className="row small" style={{ marginTop: 4 }}>
                <span className={`pill ${inspectPoint.teacher?.unchanged ? "ok" : "danger"}`} data-testid="distill-teacher-unchanged">frozen teacher unchanged {String(inspectPoint.teacher?.unchanged)}</span>
                <span className={`pill ${inspectPoint.frozen?.base_snapshot_unchanged ? "ok" : "danger"}`}>base snapshot unchanged {String(inspectPoint.frozen?.base_snapshot_unchanged)}</span>
                <span className={`pill ${inspectPoint.frozen?.unchanged ? "ok" : "danger"}`}>non-target frozen bytes unchanged {String(inspectPoint.frozen?.unchanged)}</span>
                <span className="pill">{inspectPoint.mode || "direct"} · {inspectPoint.mode === "lora" ? `adapter ${inspectPoint.adapter_id}` : "selective"} · model v{inspectPoint.model_version_after}</span>
                {inspectPoint.projection_update?.applied && (
                  <span className="pill accent" data-testid="distill-projection-update">projection L2 {numText(inspectPoint.projection_update.weight_l2_after, 5)} · update L2 {numText(inspectPoint.projection_update.update_l2, 6)} · steps {inspectPoint.projection_update.trained_steps}</span>
                )}
              </div>
              {inspectPoint.mode !== "sequence" && (
                <div className="small faint" style={{ marginTop: 3 }}>
                  T={numText(inspectPoint.temperature, 3)} · T² factor {numText(inspectPoint.temperature_factor, 4)} · {inspectPoint.kl_direction} KL · α={numText(inspectPoint.hard_mixture, 3)} · scored {inspectPoint.valid_tokens} / masked {inspectPoint.masked_tokens}; binding {shortHash(inspectPoint.bindings?.live_fingerprint, 14)}.
                </div>
              )}
              {inspectPoint.sequence_samples && <SequenceSamples samples={inspectPoint.sequence_samples} />}
              {inspectTokens.length > 0 && (
                <div className="grid2" style={{ marginTop: 6 }}>
                  <div className="card" style={{ padding: 8 }}>
                    <div className="label">Token errors in this update</div>
                    <TokenErrorTable tokens={inspectTokens} selected={selectedToken} onSelect={setSelectedToken} />
                  </div>
                  <div className="card" style={{ padding: 8 }}>
                    <DistributionView token={inspectToken} />
                  </div>
                </div>
              )}
            </div>
          ) : <p className="faint small">Step or run training to inspect one real update. Preview shows distributions without changing weights.</p>}
        </Card>

        <Card title="Size and student export" hint="parameter sizes · standalone student without teacher">
          <div data-testid="distill-sizes">
            <div className="small">
              <span className="pill">teacher <b className="num">{sizes.teacher?.params ?? "—"}</b> params · {bytes(Number(sizes.teacher?.float32_bytes || 0))}</span>{" "}
              <span className="pill">student <b className="num">{sizes.student?.params ?? "—"}</b> params · {bytes(Number(sizes.student?.float32_bytes || 0))}</span>{" "}
              <span className="pill">student/teacher ratio {sizes.ratio !== null && sizes.ratio !== undefined ? numText(sizes.ratio, 4) : "—"}</span>
            </div>
            <div style={{ marginTop: 6 }}>
              <BarRow label="teacher params" value={Number(sizes.teacher?.params || 0)} max={Number(sizes.teacher?.params || 0)} tone="var(--accent)" />
              <BarRow label="student params" value={Number(sizes.student?.params || 0)} max={Number(sizes.teacher?.params || 0)} tone="#16a34a" />
            </div>
            <div className="small faint" style={{ marginTop: 3 }}>
              Teacher {teacher.layers ?? "—"} layers · d={teacher.hidden_size ?? "—"} · vocab {teacher.vocab_size ?? "—"}; student {student.layers ?? "—"} layers · d={student.hidden_size ?? "—"} · vocab {student.vocab_size ?? "—"}. Sizes are derived canonical parameter counts.
            </div>
            {env?.projection && (
              <div className="small" style={{ marginTop: 4 }}>
                <span className="pill accent">feature projection {JSON.stringify(env.projection.shape)} · layers S{env.projection.student_layer}→T{env.projection.teacher_layer} · steps {env.projection.trained_steps} · ‖W‖₂ {numText(env.projection.weight_l2, 5)}</span>
              </div>
            )}
          </div>
          <div className="row" style={{ marginTop: 8 }}>
            <button className="btn primary" disabled={!!busy} onClick={doExport} data-testid="distill-export-btn">Export standalone student</button>
          </div>
          {exportResult && (
            <div className="small" style={{ marginTop: 6 }} data-testid="distill-export-result">
              <span className="pill ok">export {exportResult.export?.export_id}</span>{" "}
              <span className="pill">files {exportResult.export?.files?.map((f: AnyRec) => f.name).join(", ")}</span>{" "}
              <span className={`pill ${exportResult.parity?.exact_equal ? "ok" : "warn"}`} data-testid="distill-export-parity">reload exact {String(exportResult.parity?.exact_equal)} · max_abs {numText(exportResult.parity?.max_abs_diff, 6)} · teacher_loaded {String(exportResult.parity?.teacher_loaded)}</span>{" "}
              <button className="btn" onClick={() => downloadZip(exportResult.export?.download_url, `${exportResult.export?.export_id}-student.zip`)} data-testid="distill-export-download">Download student zip</button>
              {exportResult.export?.load_via && <span className="pill">load without teacher: /api/model/swap model_id={exportResult.export.load_via.model_id}</span>}
              <div className="faint" style={{ marginTop: 3 }}>{exportResult.parity?.note}</div>
            </div>
          )}
          {persistedExports.length > 0 && (
            <div className="small" style={{ marginTop: 6 }} data-testid="distill-export-list">
              <div className="label">Exported standalone students</div>
              {persistedExports.slice(0, 4).map((e: AnyRec) => (
                <div key={e.export_id} className="row" style={{ marginTop: 3 }}>
                  <span className="pill">{e.export_id}</span>
                  <span className="faint">{e.name} · v{e.model_version} · {bytes(Number(e.weights_bytes || 0))} · teacher_required={String(e.teacher_required)}</span>
                  <button className="btn" onClick={() => downloadZip(e.download_url, `${e.export_id}-student.zip`)}>Download zip</button>
                </div>
              ))}
            </div>
          )}
        </Card>
      </div>
      <div style={{ height: 14 }} />

      <div className="grid2">
        <Card title="Learning curves" hint="loss components · held-out NLL · held-out drift">
          <div data-testid="distill-curves">
            {timelineSteps.length > 0 ? (
              <>
                <LineChart height={170} markers yLabel="distillation loss curves"
                  series={[
                    { name: "total loss", values: curve.total },
                    { name: "soft KL", values: curve.soft },
                    { name: "hard CE", values: curve.hard },
                  ]} xLabels={timelineLabels} />
                <LineChart height={140} markers yLabel="held-out NLL and drift"
                  series={[
                    { name: "held-out student NLL", values: heldoutPoints.map((t: AnyRec) => t.heldout_nll ?? null) },
                    { name: "held-out drift vs baseline", values: heldoutPoints.map((t: AnyRec) => t.heldout_drift ?? null) },
                    { name: "student - teacher NLL", values: heldoutPoints.map((t: AnyRec) => t.heldout_gap_vs_teacher ?? null) },
                  ]} xLabels={heldoutPoints.map((_: AnyRec, i: number) => String(i + 1))} />
              </>
            ) : <p className="small faint">Learning curves appear after updates. Total loss, soft KL and hard CE are plotted per update; held-out NLL and drift after evaluation.</p>}
            {timeline.length > 0 && (
              <div style={{ overflowX: "auto", marginTop: 6 }}>
                <table className="table small">
                  <thead><tr><th>kind</th><th>step</th><th>loss</th><th>soft KL</th><th>hard CE</th><th>held-out NLL</th><th>drift</th><th>teacher unchanged</th><th>model/distill rev</th></tr></thead>
                  <tbody>
                    {timeline.slice(-10).reverse().map((t: AnyRec, i: number) => (
                      <tr key={i}>
                        <td>{t.kind}</td>
                        <td className="num">{t.step ?? "—"}</td>
                        <td className="num">{numText(t.loss, 5)}</td>
                        <td className="num">{t.soft_kl_mean === null || t.soft_kl_mean === undefined ? "—" : numText(t.soft_kl_mean, 5)}</td>
                        <td className="num">{t.hard_ce_mean === null || t.hard_ce_mean === undefined ? "—" : numText(t.hard_ce_mean, 5)}</td>
                        <td className="num">{t.heldout_nll === null || t.heldout_nll === undefined ? "—" : numText(t.heldout_nll, 5)}</td>
                        <td className="num">{t.heldout_drift === null || t.heldout_drift === undefined ? "—" : numText(t.heldout_drift, 5)}</td>
                        <td>{t.teacher_unchanged === undefined ? "—" : String(t.teacher_unchanged)}</td>
                        <td className="num">v{t.model_version ?? "—"} / d{t.distill_revision ?? "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </Card>

        <Card title="Held-out drift" hint="ticket 48 validation/test rows · metrics + final-test ledger">
          <div className="small faint">
            Validation evaluates tuning held-out NLL/perplexity/top-k/calibration from student logits and aligned teacher logits; drift = student − teacher NLL and student − first recorded held-out baseline. Confirmed final test appends numeric-only provenance to the shared ticket 48 ledger.
          </div>
          <div className="grid3" style={{ marginTop: 8 }}>
            <Field label="Held-out split">
              <select className="input" value={evalSplit} onChange={(e) => setEvalSplit(e.target.value as any)} data-testid="distill-eval-split">
                <option value="validation">validation (tuning)</option>
                <option value="test">test (explicit final test)</option>
              </select>
            </Field>
            <Field label="Max windows (1–16)"><input className="input" value={evalMaxWindows} onChange={(e) => setEvalMaxWindows(e.target.value)} /></Field>
            <div style={{ paddingTop: 20 }}>
              <Check label="Confirm explicit final test (records to ticket 48 ledger)" checked={confirmFinal} onChange={setConfirmFinal} />
            </div>
          </div>
          <div className="row" style={{ marginTop: 8 }}>
            <button className="btn primary" disabled={!!busy} onClick={doEvaluate} data-testid="distill-eval-btn">Evaluate held-out drift</button>
          </div>
          {evalResult && (
            <div style={{ marginTop: 8 }} data-testid="distill-eval-result">
              <div className="row small">
                <span className="label">Held-out {evalResult.split?.name}</span>
                <span className="spacer" />
                <span className={`pill ${evalResult.split?.explicit_final_test ? "warn" : "ok"}`}>{evalResult.split?.explicit_final_test ? "explicit final test" : "validation tuning"}</span>
                {evalResult.final_test_record && <span className="pill ok" data-testid="distill-ledger-recorded">recorded in shared final-test ledger {evalResult.final_test_record.run_id}</span>}
              </div>
              {evalResult.available ? (
                <>
                  <div className="row small" style={{ marginTop: 4 }}>
                    <span className="pill">student NLL <b className="num" data-testid="distill-eval-student-nll">{numText(evalResult.student?.nll_mean, 5)}</b> · perplexity {numText(evalResult.student?.perplexity, 3)}</span>
                    <span className="pill">top-1 {pct(evalResult.student?.top1_accuracy)} · top-3 {pct(evalResult.student?.top3_accuracy)} · ECE {numText(evalResult.student?.calibration_ece, 4)}</span>
                    {evalResult.teacher_metrics ? (
                      <span className="pill">teacher NLL <b className="num">{numText(evalResult.teacher_metrics.nll_mean, 5)}</b> · teacher top-1 {pct(evalResult.teacher_metrics.top1_accuracy)}</span>
                    ) : <span className="pill warn">teacher comparison unavailable ({evalResult.drift?.teacher_comparison_reason})</span>}
                    <span className="pill">student − teacher <b className="num" data-testid="distill-eval-gap">{numText(evalResult.drift?.student_minus_teacher_nll, 5)}</b></span>
                    <span className="pill">drift vs baseline <b className="num" data-testid="distill-eval-drift">{numText(evalResult.drift?.student_drift_vs_baseline_nll, 5)}</b></span>
                  </div>
                  <div className="small faint" style={{ marginTop: 3 }}>
                    {evalResult.drift?.definition} Rows {shortHash(evalResult.rows_fingerprint, 16)} · windows {evalResult.windows_count} · model v{evalResult.bindings?.model_version} · live safety: weights={String(evalResult.live_state_safety?.live_weights_unchanged)}, RNG={String(evalResult.live_state_safety?.rng_unchanged)}.
                  </div>
                </>
              ) : <div className="small faint">Unavailable: {evalResult.reason}</div>}
            </div>
          )}
        </Card>
      </div>
    </>
  );
}
