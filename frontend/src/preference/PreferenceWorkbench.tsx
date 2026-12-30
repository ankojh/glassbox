import { useCallback, useEffect, useMemo, useState } from "react";
import { splitReady, splitTrouble, useTrainingLists } from "../data/changed";
import { api, workspaceFetch } from "../api";
import { openSection, sectionById } from "../shell/sections";
import { Card, Check, ErrorBox, Field, Loading } from "../components/ui";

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
  if (v === null || v === undefined) return "—";
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  return `${(n * 100).toFixed(digits)}%`;
}

function TokenTable({ tokens, branch }: { tokens: AnyRec[]; branch: string }) {
  return (
    <div style={{ maxHeight: 190, overflow: "auto" }} data-testid={`pref-tokens-${branch}`}>
      <table className="table small">
        <thead>
          <tr><th>#</th><th>token</th><th>mask</th><th>logπ</th><th>logπ_ref</th><th>Δ</th><th>∂loss/∂logp sign</th></tr>
        </thead>
        <tbody>
          {tokens.map((t, i) => (
            <tr key={i} data-testid={t.scored ? `pref-token-scored-${branch}-${i}` : `pref-token-masked-${branch}-${i}`}
              className={t.scored ? "" : "faint"}>
              <td className="num">{t.position}</td>
              <td className="mono">{JSON.stringify(String(t.text ?? ""))}</td>
              <td className="num">{t.mask}</td>
              <td className="num">{t.scored ? numText(t.policy_logprob, 4) : "masked"}</td>
              <td className="num">{t.scored ? numText(t.reference_logprob, 4) : "masked"}</td>
              <td className="num">{t.scored ? numText(t.logprob_diff, 4) : "—"}</td>
              <td>{t.scored ? <span className={`pill ${t.loss_grad_sign === "negative" ? "ok" : t.loss_grad_sign === "positive" ? "danger" : ""}`}>{t.loss_grad_sign}</span> : <span className="faint">no term</span>}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function PreferenceWorkbench() {
  const [env, setEnv] = useState<AnyRec | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const [datasetId, setDatasetId] = useState("");
  const [beta, setBeta] = useState("0.1");
  const [maxPairs, setMaxPairs] = useState("3");
  const [swap, setSwap] = useState(false);
  const [mode, setMode] = useState<"selective" | "lora">("selective");
  const [groups, setGroups] = useState("layer:0.mlp");
  const [adapterId, setAdapterId] = useState("");
  const [lr, setLr] = useState("0.001");
  const [optimizer, setOptimizer] = useState("adamw");
  const [steps, setSteps] = useState("1");

  const [previewResult, setPreviewResult] = useState<AnyRec | null>(null);
  const [selectedPair, setSelectedPair] = useState(0);
  const [trainResult, setTrainResult] = useState<AnyRec | null>(null);
  const [freezeResult, setFreezeResult] = useState<AnyRec | null>(null);

  const [headTrainSteps, setHeadTrainSteps] = useState("2");
  const [headLr, setHeadLr] = useState("0.05");
  const [headTrainResult, setHeadTrainResult] = useState<AnyRec | null>(null);
  const [headEvalResult, setHeadEvalResult] = useState<AnyRec | null>(null);

  const [evalSplit, setEvalSplit] = useState<"validation" | "test">("validation");
  const [confirmFinal, setConfirmFinal] = useState(false);
  const [evalMaxPairs, setEvalMaxPairs] = useState("8");
  const [evalResult, setEvalResult] = useState<AnyRec | null>(null);

  const [prompt, setPrompt] = useState("Name a rainy-day indoor activity.");
  const [rewardFn, setRewardFn] = useState("target_length");
  const [targetTokens, setTargetTokens] = useState("6");
  const [groupSize, setGroupSize] = useState("4");
  const [maxNew, setMaxNew] = useState("6");
  const [temperature, setTemperature] = useState("0.9");
  const [seed, setSeed] = useState("42");
  const [klCoef, setKlCoef] = useState("0.1");
  const [opSteps, setOpSteps] = useState("1");
  const [onPolicyResult, setOnPolicyResult] = useState<AnyRec | null>(null);

  const refreshEnv = useCallback(async () => {
    try {
      const s = await api.get<AnyRec>("/preference/state");
      setEnv(s);
      const ds: AnyRec[] = s.datasets || [];
      setDatasetId((cur) => {
        if (cur && ds.some((d) => d.id === cur)) return cur;
        return (ds.find((d) => d.preference_only && d.split_ready && !d.split_stale)
          || ds.find((d) => d.preference_only)
          || ds.find((d) => d.split_ready && !d.split_stale) || ds[0])?.id || "";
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
  const [reading, setReading] = useState(false);
  const refreshList = async () => {
    setReading(true); setError(null);
    await refreshEnv();
    setReading(false);
  };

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
  const adapters: AnyRec[] = env?.adapters || [];
  const selectedDataset = datasets.find((d) => d.id === datasetId) || null;
  const bindings = env?.bindings || {};
  const ref = env?.reference || {};
  const previewBindings = previewResult?.bindings || {};
  const previewStale = !!previewResult && (
    Number(previewBindings.model_version ?? -1) !== Number(bindings.model_version ?? -2)
    || Number(previewBindings.preference_revision ?? -1) !== Number(bindings.preference_revision ?? -2)
    || String(previewBindings.live_fingerprint || "") !== String(bindings.live_fingerprint || "")
  );
  const trainFresh = !!trainResult && (
    Number(trainResult.bindings?.model_version ?? -1) === Number(bindings.model_version ?? -2)
    && Number(trainResult.bindings?.preference_revision ?? -1) === Number(bindings.preference_revision ?? -2)
  );
  const pairs: AnyRec[] = previewResult?.pairs || [];
  const pair = pairs[Math.min(selectedPair, Math.max(0, pairs.length - 1))] || null;
  const rewardOptions = useMemo(() => env?.reward_functions || {}, [env]);

  const commonBody = () => {
    if (!datasetId) throw new Error("Choose a preference corpus dataset first.");
    const b: AnyRec = {
      dataset_id: datasetId,
      expected_revision: selectedDataset?.revision,
      beta: parseNum(beta, "beta", { min: 1e-6, max: 10 }),
      mode,
      optimizer,
      lr: parseNum(lr, "learning rate", { min: 1e-8, max: 10 }),
    };
    if (mode === "lora") {
      if (!adapterId) throw new Error("Create or choose a LoRA adapter in the Adapt workbench above first.");
      b.adapter_id = adapterId;
    } else {
      const gs = groups.split(/[\n,]+/).map((x) => x.trim()).filter(Boolean);
      if (!gs.length) throw new Error("Enter at least one selective tensor group.");
      b.trainable_groups = gs;
    }
    return b;
  };

  const previewNow = useCallback(async () => {
    if (!datasetId) throw new Error("Choose a preference corpus dataset first.");
    const r = await api.post<AnyRec>("/preference/preview", {
      dataset_id: datasetId,
      expected_revision: selectedDataset?.revision,
      beta: parseNum(beta, "beta", { min: 1e-6, max: 10 }),
      max_pairs: parseNum(maxPairs, "max pairs", { integer: true, min: 1, max: 8 }),
      swap,
      split: "train",
      include_tokens: true,
    });
    setPreviewResult(r);
    setSelectedPair(0);
    return r;
  }, [datasetId, selectedDataset, beta, maxPairs, swap]);

  const doPreview = () => run("preview", previewNow, (r) => {
    if (!r) return "";
    const first = (r.pairs || [])[0];
    return `Previewed ${r.pairs?.length || 0} local pair(s): mean DPO loss ${numText(r.mean_loss, 6)}${r.equal_policy_reference_log2 ? " (ln 2)" : ""}; selected pair mask ${first?.masking ? `${first.masking.prefix_tokens_masked} prefix masked / ${first.masking.chosen_response_tokens + first.masking.rejected_response_tokens} response tokens` : "—"}.`;
  });

  const doSwapPreview = () => run("swap", async () => {
    const next = !swap;
    setSwap(next);
    if (!datasetId) throw new Error("Choose a preference corpus dataset first.");
    const r = await api.post<AnyRec>("/preference/preview", {
      dataset_id: datasetId,
      expected_revision: selectedDataset?.revision,
      beta: parseNum(beta, "beta", { min: 1e-6, max: 10 }),
      max_pairs: parseNum(maxPairs, "max pairs", { integer: true, min: 1, max: 8 }),
      swap: next,
      split: "train",
      include_tokens: true,
    });
    setPreviewResult(r);
    setSelectedPair(0);
    return r;
  }, (r) => r ? `Swapped chosen/rejected for preview: mean policy margin now ${numText(r.pairs?.[0]?.margins?.policy_margin, 5)}; mean loss ${numText(r.mean_loss, 6)}.` : "");

  const doTrain = () => run("train", async () => {
    const b = commonBody();
    const r = await api.post<AnyRec>("/preference/train", {
      ...b,
      max_pairs: parseNum(maxPairs, "max pairs", { integer: true, min: 1, max: 8 }),
      steps: parseNum(steps, "steps", { integer: true, min: 1, max: 8 }),
    });
    setTrainResult(r);
    return r;
  }, (r) => {
    if (!r) return "";
    const p = r.points?.[r.points.length - 1] || {};
    return `Applied ${r.steps_completed} DPO update(s) (${p.mode}): loss ${numText(p.loss, 5)} → grad L2 ${numText(p.grad_norm, 4)}, update L2 ${numText(p.update_norm, 5)}; reference unchanged=${String(p.reference?.unchanged)}; base snapshot unchanged=${String(p.frozen?.base_snapshot_unchanged)}.`;
  });

  const doFreeze = () => run("freeze", async () => {
    const r = await api.post<AnyRec>("/preference/reference", { action: "freeze_current" });
    setFreezeResult(r);
    return r;
  }, (r) => r ? `Froze current live policy as reference: ${shortHash(r.frozen?.fingerprint, 20)} at model revision ${r.frozen?.frozen_at_model_revision}, model version ${r.frozen?.frozen_at_model_version}.` : "");

  const doHeadReset = () => run("head-reset", async () => {
    if (!datasetId) throw new Error("Choose a preference corpus dataset first.");
    const r = await api.post<AnyRec>("/preference/reward/reset", {});
    setHeadTrainResult(null);
    setHeadEvalResult(null);
    return r;
  }, (r) => r ? `Reset optional pairwise reward head to zero weights (r(x)=0 → pairwise margin 0, loss ln 2).` : "");

  const doHeadTrain = () => run("head-train", async () => {
    if (!datasetId) throw new Error("Choose a preference corpus dataset first.");
    const r = await api.post<AnyRec>("/preference/reward/train", {
      dataset_id: datasetId,
      expected_revision: selectedDataset?.revision,
      max_pairs: parseNum(maxPairs, "max pairs", { integer: true, min: 1, max: 8 }),
      steps: parseNum(headTrainSteps, "head steps", { integer: true, min: 1, max: 8 }),
      lr: parseNum(headLr, "head lr", { min: 1e-8, max: 10 }),
      optimizer,
      swap,
    });
    setHeadTrainResult(r);
    return r;
  }, (r) => {
    if (!r) return "";
    const p = r.points?.[r.points.length - 1] || {};
    return `Trained pairwise reward head for ${r.steps_completed} step(s): loss ${numText(p.loss, 5)}, pairwise accuracy ${pct(p.pairwise_accuracy)}, update L2 ${numText(p.update_l2, 5)}; policy untouched=${String(r.policy_untouched?.live_weights_unchanged)}.`;
  });

  const doHeadEval = () => run("head-eval", async () => {
    if (!datasetId) throw new Error("Choose a preference corpus dataset first.");
    if (evalSplit === "test" && !confirmFinal) throw new Error("Explicit final test requires ticking the confirmation checkbox.");
    const r = await api.post<AnyRec>("/preference/reward/evaluate", {
      dataset_id: datasetId,
      expected_revision: selectedDataset?.revision,
      split: evalSplit,
      confirm_final_test: confirmFinal,
      max_pairs: parseNum(evalMaxPairs, "eval max pairs", { integer: true, min: 1, max: 32 }),
    });
    setHeadEvalResult(r);
    return r;
  }, (r) => r ? (r.available ? `Reward-head ${r.split?.name} pairwise accuracy ${pct(r.result?.pairwise_accuracy)} over ${r.result?.pairs_evaluated} pair(s); loss ${numText(r.result?.mean_pairwise_logistic_loss, 5)}${r.final_test_ledger?.recorded ? `; recorded in shared final-test ledger ${r.final_test_record?.run_id}` : ""}.` : `No held-out preference rows available (${r.reason}).`) : "");

  const doEvaluate = () => run("evaluate", async () => {
    if (!datasetId) throw new Error("Choose a preference corpus dataset first.");
    if (evalSplit === "test" && !confirmFinal) throw new Error("Explicit final test requires ticking the confirmation checkbox.");
    const r = await api.post<AnyRec>("/preference/evaluate", {
      dataset_id: datasetId,
      expected_revision: selectedDataset?.revision,
      split: evalSplit,
      confirm_final_test: confirmFinal,
      max_pairs: parseNum(evalMaxPairs, "eval max pairs", { integer: true, min: 1, max: 32 }),
      beta: parseNum(beta, "beta", { min: 1e-6, max: 10 }),
    });
    setEvalResult(r);
    return r;
  }, (r) => r ? (r.available ? `Held-out ${r.split?.name} preference accuracy ${pct(r.policy?.preference_accuracy)} over ${r.pairs_evaluated} pair(s); mean margin ${numText(r.policy?.mean_policy_margin, 5)}; reference accuracy ${pct(r.policy?.reference_preference_accuracy)}${r.final_test_ledger?.recorded ? `; recorded in shared final-test ledger ${r.final_test_record?.run_id}` : ""}.` : `No held-out preference rows available (${r.reason}).`) : "");

  const doOnPolicy = () => run("onpolicy", async () => {
    const b = commonBody();
    const body: AnyRec = {
      ...b,
      reward_fn: rewardFn,
      target_tokens: parseNum(targetTokens, "target tokens", { integer: true, min: 1, max: 64 }),
      group_size: parseNum(groupSize, "group size", { integer: true, min: 1, max: 8 }),
      max_new_tokens: parseNum(maxNew, "max new tokens", { integer: true, min: 1, max: 32 }),
      temperature: parseNum(temperature, "temperature", { min: 0.01, max: 5 }),
      seed: parseNum(seed, "seed", { integer: true, min: 0 }),
      kl_coef: parseNum(klCoef, "KL coefficient", { min: 0, max: 10 }),
      steps: parseNum(opSteps, "on-policy steps", { integer: true, min: 1, max: 4 }),
    };
    if (prompt.trim()) body.prompt = prompt;
    const r = await api.post<AnyRec>("/preference/onpolicy", body);
    setOnPolicyResult(r);
    return r;
  }, (r) => {
    if (!r) return "";
    const p = r.points?.[r.points.length - 1] || {};
    return `On-policy demo (${r.reward_function}) step ${p.step}: reward mean ${numText(p.reward_mean, 4)}, baseline ${numText(p.baseline, 4)}, policy loss ${numText(p.policy_loss, 4)}, KL ${numText(p.kl_estimate_mean_nats_per_token, 4)}, entropy ${numText(p.entropy_nats, 4)}, zero advantage=${String(p.zero_advantage)}, grad L2 ${numText(p.grad_norm, 4)}, update L2 ${numText(p.update_norm, 5)}; reference unchanged=${String(p.reference?.unchanged)}.`;
  });

  const downloadDefinitions = async () => {
    try {
      const r = await workspaceFetch("/api/preference/definitions?download=1");
      if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
      const blob = await r.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url; a.download = "glassbox-v2-preference-definitions.json";
      document.body.appendChild(a); a.click(); a.remove();
      URL.revokeObjectURL(url);
      setNotice("Exported preference definitions (DPO math, masks, reward head, on-policy estimator assumptions, held-out/final-test rules).");
    } catch (e: any) { setError(String(e?.message || e)); }
  };

  const latestTrainPoint = trainResult?.points?.[trainResult.points.length - 1] || null;
  const lastOp = onPolicyResult?.points?.[onPolicyResult.points.length - 1] || null;
  const tracking = env?.tracking || onPolicyResult?.tracking || {};
  const timeline: AnyRec[] = tracking.timeline || [];
  const lastHeldout = tracking.last_heldout || env?.tracking?.last_heldout;
  const head = env?.reward_head;

  return (
    <>
      <Card title="Preference learning · DPO and pairwise rewards" info="loss"
        hint="local chosen/rejected pairs · frozen reference · response-only masks">
        <div className="small" data-testid="pref-status">
          <span className={`pill ${ref.unchanged ? "ok" : "danger"}`}>
            reference {ref.frozen ? (ref.unchanged ? "frozen · unchanged" : "CHANGED") : "unavailable"} {shortHash(ref.fingerprint, 14)}
          </span>{" "}
          <span className={`pill ${ref.base_snapshot_unchanged ? "ok" : "danger"}`}>
            base snapshot {ref.base_snapshot_unchanged ? "unchanged" : "changed"} {shortHash(bindings.base_key, 14)}
          </span>{" "}
          <span className="pill">live {shortHash(bindings.live_fingerprint, 14)}</span>{" "}
          <span className="pill">model v{bindings.model_version} · rev {bindings.model_revision} · pref rev {bindings.preference_revision}</span>{" "}
          {previewStale && <span className="pill danger" data-testid="pref-stale">preview stale — model/reference binding changed; preview again</span>}
        </div>
        <div className="small faint" style={{ marginTop: 4 }}>
          Reference frozen at {ref.frozen_at ? new Date(Number(ref.frozen_at) * 1000).toLocaleString() : "—"} from model revision {ref.frozen_at_model_revision ?? "—"} / version {ref.frozen_at_model_version ?? "—"}.
          {" "}Authoritative math: Python/PyTorch; token log-probs, masks, reference checks and held-out metrics are bound to model revision {bindings.model_revision} / version {bindings.model_version} / base {shortHash(bindings.base_key, 12)}.
        </div>
        {!env?.available && (
          <div className="small faint" style={{ marginTop: 6 }}>
            {env?.reason === "model_unloaded" ? "Load a compatible model to use preference learning." : `Preference learning unavailable: ${env?.reason || "unknown"}`}
          </div>
        )}
        {env && !datasets.some(splitReady) && (
          <div className="need" data-testid="pref-needs-data">
            <p><b>{splitTrouble(datasets) ?? (datasets.length ? "The text is not split yet." : "There are no example answers to learn from yet.")}</b> To get some that work:</p>
            <ol>
              <li>Open “{sectionById("corpus").label}” and press <b>Create corpus</b> to make an empty dataset.</li>
              <li>Import the bundled <b>tiny-preferences</b> text. It holds pairs of a better and a worse answer.</li>
              <li>Press <b>Generate grouped split</b>. The dataset then appears in the list below.</li>
            </ol>
            <button type="button" className="btn sm" onClick={() => openSection("corpus")}>{sectionById("corpus").label} →</button>
          </div>
        )}
        <div className="grid3" style={{ marginTop: 10 }}>
          <Field label="Local preference dataset (ticket 40 corpus)">
            <select className="input" aria-label="Preference dataset" value={datasetId} onChange={(e) => setDatasetId(e.target.value)}>
              {datasets.length === 0 && <option value="">No local datasets yet — import the bundled tiny-preferences corpus above</option>}
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} · {d.id} (rev {d.revision}{d.preference_only ? ", preference" : d.kind ? `, ${d.kind}` : ""}; split {d.split_ready && !d.split_stale ? JSON.stringify(d.split_counts) : "not ready"})
                </option>
              ))}
            </select>
            <button type="button" className="btn sm" data-testid="pref-refresh" aria-disabled={reading || undefined} onClick={() => { if (!reading) void refreshList(); }}>{reading ? "Reading…" : "Refresh the list"}</button>
          </Field>
          <Field label="DPO β (editable)">
            <input className="input" aria-label="DPO beta" value={beta} onChange={(e) => setBeta(e.target.value)} />
          </Field>
          <Field label="Pairs per step (1–8)">
            <input className="input" aria-label="Pairs per step" value={maxPairs} onChange={(e) => setMaxPairs(e.target.value)} />
          </Field>
        </div>
        <div className="grid3" style={{ marginTop: 8 }}>
          <Field label="Policy update binding (ticket 49)">
            <select className="input" aria-label="Preference update mode" value={mode} onChange={(e) => setMode(e.target.value as any)}>
              <option value="selective">Selective trainable tensors</option>
              <option value="lora">LoRA adapter factors</option>
            </select>
          </Field>
          {mode === "selective" ? (
            <Field label="Trainable groups (comma/newline separated)">
              <input className="input mono" aria-label="Preference trainable groups" value={groups} onChange={(e) => setGroups(e.target.value)} />
            </Field>
          ) : (
            <Field label="LoRA adapter (create in Adapt workbench above)">
              <select className="input" aria-label="Preference LoRA adapter" value={adapterId} onChange={(e) => setAdapterId(e.target.value)}>
                {adapters.length === 0 && <option value="">No adapters yet</option>}
                {adapters.map((a) => (
                  <option key={a.adapter_id} value={a.adapter_id}>{a.name || a.adapter_id} · {a.adapter_id} (r{a.rank}, {a.step_count} steps{a.enabled ? ", enabled" : ""})</option>
                ))}
              </select>
            </Field>
          )}
          <div className="row">
            <Field label="Optimizer">
              <select className="input" aria-label="Preference optimizer" value={optimizer} onChange={(e) => setOptimizer(e.target.value)}>
                <option value="adamw">AdamW</option>
                <option value="sgd">SGD</option>
              </select>
            </Field>
            <Field label="Learning rate">
              <input className="input" aria-label="Preference learning rate" value={lr} onChange={(e) => setLr(e.target.value)} />
            </Field>
            <Field label="Steps (1–8)">
              <input className="input" aria-label="Preference update steps" value={steps} onChange={(e) => setSteps(e.target.value)} />
            </Field>
          </div>
        </div>
        <div className="row" style={{ marginTop: 8 }}>
          <Check label="Swap chosen/rejected (preview comparison)" checked={swap} onChange={setSwap} />
          <button className="btn" disabled={!!busy} onClick={doPreview} data-testid="pref-preview-btn">Compare pair (DPO preview)</button>
          <button className="btn" disabled={!!busy} onClick={doSwapPreview} data-testid="pref-swap-btn">Preview swapped</button>
          <button className="btn primary" disabled={!!busy} onClick={doTrain} data-testid="pref-train-btn">Apply DPO update</button>
          <button className="btn" disabled={!!busy} onClick={doFreeze} data-testid="pref-freeze-btn">Freeze current policy as reference</button>
          <button className="btn" onClick={downloadDefinitions}>Definitions JSON</button>
          <Loading on={!!busy} label={busy ? `preference ${busy}…` : undefined} />
        </div>
        <ErrorBox error={error} />
        {notice && <div className="small" style={{ marginTop: 6 }} data-testid="pref-notice">{notice}</div>}

        {previewResult && (
          <div style={{ marginTop: 12, paddingTop: 8, borderTop: "1px solid var(--border)" }} data-testid="pref-preview">
            <div className="row small">
              <span className="label">Pair comparison · derived values bound to model v{previewBindings.model_version}, revision {previewBindings.model_revision}, rows {shortHash(previewResult.rows_fingerprint, 16)}</span>
              <span className="spacer" />
              <span className={`pill ${previewResult.equal_policy_reference_log2 ? "ok" : ""}`} data-testid="pref-log2-pill">
                {previewResult.equal_policy_reference_log2 ? "equal policy/reference → loss = ln 2 (0.693147)" : `mean loss ${numText(previewResult.mean_loss, 6)}`}
              </span>
              {previewResult.swapped && <span className="pill warn">chosen/rejected swapped</span>}
            </div>
            {pairs.length > 1 && (
              <div className="row" style={{ marginTop: 6 }}>
                {pairs.map((p, i) => (
                  <button key={i} className={`btn${i === selectedPair ? " primary" : ""}`} onClick={() => setSelectedPair(i)} data-testid={`pref-pair-${i}`}>
                    pair {i + 1} · {p.row_id}
                  </button>
                ))}
              </div>
            )}
            {pair && (
              <div style={{ marginTop: 8 }} data-testid="pref-pair-detail">
                <div className="row small">
                  <span className={`pill ${pair.identical_completions ? "warn" : ""}`} data-testid="pref-identical-pill">
                    {pair.identical_completions ? "identical completions → margin 0, loss ln 2" : "chosen ≠ rejected"}
                  </span>
                  <span className={`pill ${pair.masking?.response_mask_verified ? "ok" : "danger"}`} data-testid="pref-mask-pill">
                    response-only mask verified ({pair.masking?.prefix_tokens_masked} prefix masked · chosen {pair.masking?.chosen_response_tokens} / rejected {pair.masking?.rejected_response_tokens} scored tokens)
                  </span>
                  {pair.masking?.prefix_truncated && <span className="pill warn">prefix truncated from left to fit token limit</span>}
                </div>
                <div className="grid2" style={{ marginTop: 6 }}>
                  <div className="card" style={{ padding: 8 }}>
                    <span className="label">Chosen completion (local workspace text)</span>
                    <div className="small" style={{ whiteSpace: "pre-wrap", margin: "4px 0 6px" }}>{pair.chosen_text}</div>
                    <div className="small mono faint">prompt: {pair.prompt_text || "(empty)"}</div>
                    <div className="small" style={{ marginTop: 4 }}>
                      sequence log-prob: policy <b className="num" data-testid="pref-chosen-policy">{numText(pair.chosen?.sequence_logprob_policy, 6)}</b> · ref <b className="num">{numText(pair.chosen?.sequence_logprob_reference, 6)}</b>
                    </div>
                    {pair.chosen?.tokens && <TokenTable tokens={pair.chosen.tokens} branch="chosen" />}
                  </div>
                  <div className="card" style={{ padding: 8 }}>
                    <span className="label">Rejected completion (local workspace text)</span>
                    <div className="small" style={{ whiteSpace: "pre-wrap", margin: "4px 0 6px" }}>{pair.rejected_text}</div>
                    <div className="small" style={{ marginTop: 4 }}>
                      sequence log-prob: policy <b className="num" data-testid="pref-rejected-policy">{numText(pair.rejected?.sequence_logprob_policy, 6)}</b> · ref <b className="num">{numText(pair.rejected?.sequence_logprob_reference, 6)}</b>
                    </div>
                    {pair.rejected?.tokens && <TokenTable tokens={pair.rejected.tokens} branch="rejected" />}
                  </div>
                </div>
                <div className="scroll-x"><table className="table small" style={{ marginTop: 6 }}>
                  <tbody>
                    <tr><td>policy margin = logπ(chosen) − logπ(rejected)</td><td className="num" data-testid="pref-policy-margin">{numText(pair.margins?.policy_margin, 6)}</td><td className="faint">derived from authoritative sequence sums</td></tr>
                    <tr><td>reference margin = logπ_ref(chosen) − logπ_ref(rejected)</td><td className="num" data-testid="pref-ref-margin">{numText(pair.margins?.reference_margin, 6)}</td><td className="faint">frozen reference shadow</td></tr>
                    <tr><td>policy − reference margin</td><td className="num">{numText(pair.margins?.margin_diff, 6)}</td><td className="faint">β = {numText(pair.dpo?.beta, 4)}, z = {numText(pair.dpo?.z, 6)}</td></tr>
                    <tr><td>DPO logistic loss log(1 + exp(−z))</td><td className="num" data-testid="pref-dpo-loss">{numText(pair.dpo?.loss, 6)}</td><td className="faint">{pair.dpo?.loss_formula}</td></tr>
                    <tr>
                      <td>per-branch gradient sign ∂loss/∂logp</td>
                      <td>
                        <span className={`pill ${pair.gradient_signs?.chosen_sign === "negative" ? "ok" : ""}`} data-testid="pref-chosen-sign">chosen {pair.gradient_signs?.chosen_sign} ({numText(pair.gradient_signs?.d_loss_d_logp_chosen, 5)})</span>{" "}
                        <span className={`pill ${pair.gradient_signs?.rejected_sign === "positive" ? "danger" : ""}`} data-testid="pref-rejected-sign">rejected {pair.gradient_signs?.rejected_sign} ({numText(pair.gradient_signs?.d_loss_d_logp_rejected, 5)})</span>
                      </td>
                      <td className="faint">descent raises chosen log-probability and lowers rejected log-probability; identical completions cancel</td>
                    </tr>
                  </tbody>
                </table></div>
              </div>
            )}
          </div>
        )}

        {trainResult && (
          <div style={{ marginTop: 12, paddingTop: 8, borderTop: "1px solid var(--border)" }} data-testid="pref-train-result">
            <div className="row small">
              <span className="label">DPO update result · {trainResult.steps_completed} step(s) · bound to model v{trainResult.bindings?.model_version}, pref rev {trainResult.bindings?.preference_revision}</span>
              <span className="spacer" />
              <span className={`pill ${trainFresh ? "ok" : "warn"}`}>{trainFresh ? "current binding" : "older binding (model changed since)"}</span>
            </div>
            {latestTrainPoint && (
              <>
                <div className="row small" style={{ marginTop: 4 }}>
                  <span className={`pill ${latestTrainPoint.mode === "lora" ? "accent" : ""}`}>{latestTrainPoint.mode}{latestTrainPoint.adapter_id ? ` ${latestTrainPoint.adapter_id}` : ""}</span>
                  <span className="pill">loss <b className="num">{numText(latestTrainPoint.loss, 6)}</b></span>
                  <span className="pill">grad L2 <b className="num">{numText(latestTrainPoint.grad_norm, 5)}</b></span>
                  <span className="pill">update L2 <b className="num">{numText(latestTrainPoint.update_norm, 6)}</b></span>
                  <span className={`pill ${latestTrainPoint.zero_gradient ? "warn" : "ok"}`}>zero gradient: {String(latestTrainPoint.zero_gradient)}</span>
                  <span className={`pill ${latestTrainPoint.reference?.unchanged ? "ok" : "danger"}`} data-testid="pref-ref-unchanged">frozen reference unchanged: {String(latestTrainPoint.reference?.unchanged)}</span>
                  <span className={`pill ${latestTrainPoint.frozen?.base_snapshot_unchanged ? "ok" : "danger"}`}>base snapshot unchanged: {String(latestTrainPoint.frozen?.base_snapshot_unchanged)}</span>
                  <span className={`pill ${latestTrainPoint.frozen?.unchanged ? "ok" : "danger"}`}>frozen tensors unchanged: {String(latestTrainPoint.frozen?.unchanged)}</span>
                  <span className={`pill ${latestTrainPoint.reward_head_untouched ? "ok" : "warn"}`}>reward head untouched: {String(latestTrainPoint.reward_head_untouched)}</span>
                </div>
                <div className="small" style={{ marginTop: 4 }}>
                  branch parameter gradients: chosen L2 <b className="num">{numText(latestTrainPoint.branch_gradients?.chosen?.l2, 5)}</b> (cos with total {numText(latestTrainPoint.branch_gradients?.chosen?.cosine_with_total_grad, 4)}, sign agreement {pct(latestTrainPoint.branch_gradients?.chosen?.sign_agreement_with_total_grad)}) ·
                  rejected L2 <b className="num">{numText(latestTrainPoint.branch_gradients?.rejected?.l2, 5)}</b> (cos with total {numText(latestTrainPoint.branch_gradients?.rejected?.cosine_with_total_grad, 4)}, sign agreement {pct(latestTrainPoint.branch_gradients?.rejected?.sign_agreement_with_total_grad)})
                </div>
                <div style={{ overflowX: "auto", marginTop: 4 }}>
                  <table className="table small">
                    <thead><tr><th>pair</th><th>policy margin</th><th>ref margin</th><th>z</th><th>loss</th><th>∂/∂logp chosen</th><th>∂/∂logp rejected</th><th>mask tokens (prefix/chosen/rejected)</th></tr></thead>
                    <tbody>
                      {(latestTrainPoint.pairs || []).map((p: AnyRec, i: number) => (
                        <tr key={i}>
                          <td>{p.row_id}{p.identical_completions ? " (identical)" : ""}</td>
                          <td className="num">{numText(p.policy_margin, 5)}</td>
                          <td className="num">{numText(p.reference_margin, 5)}</td>
                          <td className="num">{numText(p.z, 5)}</td>
                          <td className="num">{numText(p.loss, 5)}</td>
                          <td className="num">{numText(p.d_loss_d_logp_chosen, 5)} <span className="faint">({p.chosen_grad_sign})</span></td>
                          <td className="num">{numText(p.d_loss_d_logp_rejected, 5)} <span className="faint">({p.rejected_grad_sign})</span></td>
                          <td className="num">{p.prefix_tokens}/{p.chosen_response_tokens}/{p.rejected_response_tokens}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div className="small faint" style={{ marginTop: 4 }}>
                  optimizer: {latestTrainPoint.optimizer_config?.optimizer} lr {numText(latestTrainPoint.optimizer_config?.lr, 5)} · schedule {latestTrainPoint.schedule?.type} · clip {String(latestTrainPoint.clip_applied)} · update tensors {(latestTrainPoint.per_param || latestTrainPoint.per_factor || []).length} · base {shortHash(latestTrainPoint.frozen?.base_snapshot_fingerprint_before, 14)} → {shortHash(latestTrainPoint.frozen?.base_snapshot_fingerprint_after, 14)} · reference digest {shortHash(latestTrainPoint.reference?.tensor_digest, 16)}
                </div>
              </>
            )}
          </div>
        )}
      </Card>
      <div style={{ height: 14 }} />

      <Card title="Tiny bounded on-policy demonstration" info="policy_gradient"
        hint="seeded samples · built-in deterministic reward · group baseline · k3 reference-KL estimate">
        <div className="small faint">
          Samples are drawn from the current policy with temperature scaling using a local seeded generator; rewards are deterministic built-in functions of generated token ids; baseline is the group-mean reward (including the sample), advantage = reward − baseline; objective = −mean(advantage · sequence log-prob) + KL coefficient × mean k3 token KL estimate exp(r)−r−1 with r = logπ_ref − logπ_policy. This is a bounded demonstration with finite-group/single-sample estimator assumptions, not a production RLHF loop.
        </div>
        <div className="grid3" style={{ marginTop: 8 }}>
          <Field label="Prompt (leave blank to take from selected preference train row)">
            <textarea className="input" rows={2} aria-label="On-policy prompt" value={prompt} onChange={(e) => setPrompt(e.target.value)} />
          </Field>
          <Field label="Built-in reward function" hint={<>{rewardOptions[rewardFn]?.definition || "deterministic built-in reward"} Formula: <span className="mono">{rewardOptions[rewardFn]?.formula || "—"}</span></>}>
            <select className="input" aria-label="On-policy reward function" value={rewardFn} onChange={(e) => setRewardFn(e.target.value)}>
              {Object.entries(rewardOptions).map(([k, v]: any) => <option key={k} value={k}>{v.label} ({k})</option>)}
            </select>
          </Field>
          <div className="grid2">
            <Field label="Target tokens">
              <input className="input" aria-label="Reward target tokens" value={targetTokens} onChange={(e) => setTargetTokens(e.target.value)} />
            </Field>
            <Field label="Group size (1–8)">
              <input className="input" aria-label="On-policy group size" value={groupSize} onChange={(e) => setGroupSize(e.target.value)} />
            </Field>
            <Field label="Max new tokens (1–32)">
              <input className="input" aria-label="On-policy max new tokens" value={maxNew} onChange={(e) => setMaxNew(e.target.value)} />
            </Field>
            <Field label="Temperature">
              <input className="input" aria-label="On-policy temperature" value={temperature} onChange={(e) => setTemperature(e.target.value)} />
            </Field>
          </div>
        </div>
        <div className="row" style={{ marginTop: 8 }}>
          <Field label="Seed">
            <input className="input" style={{ width: 90 }} aria-label="On-policy seed" value={seed} onChange={(e) => setSeed(e.target.value)} />
          </Field>
          <Field label="KL coefficient">
            <input className="input" style={{ width: 90 }} aria-label="On-policy KL coefficient" value={klCoef} onChange={(e) => setKlCoef(e.target.value)} />
          </Field>
          <Field label="On-policy steps (1–4)">
            <input className="input" style={{ width: 90 }} aria-label="On-policy steps" value={opSteps} onChange={(e) => setOpSteps(e.target.value)} />
          </Field>
          <button className="btn primary" disabled={!!busy} onClick={doOnPolicy} data-testid="pref-onpolicy-btn">Run on-policy demo + update</button>
          <span className="small faint">Uses the same dataset / β-free policy target (mode, trainable groups or LoRA adapter, optimizer, learning rate) as the DPO card above.</span>
        </div>
        {onPolicyResult && lastOp && (
          <div style={{ marginTop: 10 }} data-testid="pref-onpolicy-result">
            <div className="row small">
              <span className="label">On-policy step {lastOp.step} · sampled values labelled · bound to model v{onPolicyResult.bindings?.model_version}, pref rev {onPolicyResult.bindings?.preference_revision}</span>
              <span className="spacer" />
              <span className={`pill ${lastOp.zero_advantage ? "warn" : "ok"}`} data-testid="pref-zero-adv">zero advantage: {String(lastOp.zero_advantage)}</span>
              <span className={`pill ${lastOp.reference?.unchanged ? "ok" : "danger"}`}>frozen reference unchanged: {String(lastOp.reference?.unchanged)}</span>
              <span className={`pill ${lastOp.frozen?.base_snapshot_unchanged ? "ok" : "danger"}`}>base unchanged: {String(lastOp.frozen?.base_snapshot_unchanged)}</span>
            </div>
            <div className="row small" style={{ marginTop: 4 }}>
              <span className="pill">reward mean <b className="num">{numText(lastOp.reward_mean, 5)}</b></span>
              <span className="pill">reward std <b className="num">{numText(lastOp.reward_std, 5)}</b></span>
              <span className="pill">baseline <b className="num">{numText(lastOp.baseline, 5)}</b></span>
              <span className="pill">entropy <b className="num" data-testid="pref-entropy">{numText(lastOp.entropy_nats, 5)} nats</b></span>
              <span className="pill">KL estimate <b className="num">{numText(lastOp.kl_estimate_mean_nats_per_token, 5)} nats/token</b></span>
              <span className="pill">policy loss <b className="num">{numText(lastOp.policy_loss, 5)}</b></span>
              <span className="pill">KL loss <b className="num">{numText(lastOp.kl_loss, 5)}</b></span>
              <span className="pill">grad L2 <b className="num">{numText(lastOp.grad_norm, 5)}</b></span>
              <span className="pill">update L2 <b className="num">{numText(lastOp.update_norm, 6)}</b></span>
            </div>
            {(lastOp.warnings || []).length > 0 && (
              <div className="row small" style={{ marginTop: 4 }} data-testid="pref-collapse-warnings">
                {lastOp.warnings.map((w: AnyRec, i: number) => (
                  <span key={i} className={`pill ${w.severity === "warning" ? "warn" : ""}`} title={w.message}>{w.code}</span>
                ))}
                <span className="faint">{lastOp.warnings.map((w: AnyRec) => w.message).join(" · ")}</span>
              </div>
            )}
            <div style={{ overflowX: "auto", marginTop: 6 }}>
              <table className="table small">
                <thead><tr><th>sample</th><th>decoded text (sampled)</th><th>tokens</th><th>reward</th><th>advantage</th><th>policy sequence logπ</th><th>KL estimate/token</th><th>mean entropy</th></tr></thead>
                <tbody>
                  {(lastOp.samples || []).map((s: AnyRec, i: number) => (
                    <tr key={i} data-testid={`pref-sample-${i}`}>
                      <td className="num">{i}</td>
                      <td className="mono small">{JSON.stringify(s.decoded_text)}{s.stopped_on_eos ? <span className="faint"> (EOS)</span> : null}</td>
                      <td className="num">{s.generated_token_ids?.length ?? 0}</td>
                      <td className="num">{numText(s.reward, 5)}</td>
                      <td className="num">{numText(s.advantage, 5)}</td>
                      <td className="num">{numText(s.sequence_logprob_policy, 5)}</td>
                      <td className="num">{numText(s.kl_estimate_mean, 5)}</td>
                      <td className="num">{numText(s.mean_token_entropy, 5)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="small faint" style={{ marginTop: 4 }}>
              estimator: {lastOp.kl_estimator}. baseline: {lastOp.baseline_estimator}. sampling: seed {lastOp.seed_used}, temperature {numText(lastOp.temperature, 3)}, group {lastOp.group_size}, max new {lastOp.max_new_tokens}.
            </div>
          </div>
        )}
        {timeline.length > 0 && (
          <div style={{ marginTop: 10, paddingTop: 8, borderTop: "1px solid var(--border)" }} data-testid="pref-tracking">
            <div className="row small">
              <span className="label">Tracking timeline (entropy · reward · held-out preference accuracy · collapse warnings)</span>
              <span className="spacer" />
              <span className="pill">latest held-out {lastHeldout ? `${pct(lastHeldout.preference_accuracy)} (${lastHeldout.split}, ${lastHeldout.pairs_evaluated} pairs)` : "not evaluated yet"}</span>
            </div>
            <div style={{ overflowX: "auto", marginTop: 4 }}>
              <table className="table small">
                <thead><tr><th>kind</th><th>model v</th><th>pref rev</th><th>entropy (nats)</th><th>reward mean</th><th>KL</th><th>loss</th><th>held-out acc</th><th>warnings</th></tr></thead>
                <tbody>
                  {timeline.slice(-8).reverse().map((t: AnyRec, i: number) => (
                    <tr key={i}>
                      <td>{t.kind}</td>
                      <td className="num">{t.model_version}</td>
                      <td className="num">{t.preference_revision}</td>
                      <td className="num">{numText(t.entropy_nats, 4)}</td>
                      <td className="num">{numText(t.reward_mean, 4)}</td>
                      <td className="num">{numText(t.kl_estimate_mean_nats_per_token, 4)}</td>
                      <td className="num">{numText(t.loss ?? t.mean_dpo_loss, 4)}</td>
                      <td className="num">{t.kind === "heldout_eval" ? pct(t.preference_accuracy) : (t.heldout_accuracy !== null && t.heldout_accuracy !== undefined ? pct(t.heldout_accuracy) : "—")}</td>
                      <td>{(t.warnings || []).map((w: AnyRec) => w.code).join(", ") || "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </Card>
      <div style={{ height: 14 }} />

      <div className="grid2">
        <Card title="Optional pairwise scalar reward head" info="reward_model"
          hint="separate linear head · r = mean_pool(final hidden response tokens) · w + b">
          <div className="small" data-testid="pref-head-status">
            {head ? (
              <>
                <span className="pill ok">enabled</span>{" "}
                <span className="pill">steps {head.steps}</span>{" "}
                <span className="pill">revision {head.revision}</span>{" "}
                <span className="pill">‖w‖₂ {numText(head.weight_l2, 5)}</span>{" "}
                <span className="pill">bias {numText(head.bias, 5)}</span>{" "}
                <span className="pill">last loss {numText(head.last_loss, 5)}</span>
                <div className="small faint" style={{ marginTop: 4 }}>
                  feature: {head.feature}; digest {shortHash(head.weight_digest, 18)}; trained separately from DPO on frozen policy hidden states.
                </div>
              </>
            ) : (
              <span className="faint">No reward head yet — reset/train below to create the optional zero-initialized pairwise head.</span>
            )}
          </div>
          <div className="row" style={{ marginTop: 8 }}>
            <button className="btn" disabled={!!busy} onClick={doHeadReset} data-testid="pref-head-reset-btn">Reset head (zero)</button>
            <Field label="Head steps">
              <input className="input" style={{ width: 70 }} aria-label="Reward head steps" value={headTrainSteps} onChange={(e) => setHeadTrainSteps(e.target.value)} />
            </Field>
            <Field label="Head lr">
              <input className="input" style={{ width: 85 }} aria-label="Reward head learning rate" value={headLr} onChange={(e) => setHeadLr(e.target.value)} />
            </Field>
            <button className="btn primary" disabled={!!busy} onClick={doHeadTrain} data-testid="pref-head-train-btn">Train pairwise head</button>
          </div>
          <div className="small faint" style={{ marginTop: 4 }}>
            Loss: pairwise Bradley-Terry −log σ(r(chosen) − r(rejected)); policy weights are kept frozen during head training.
          </div>
          {headTrainResult && (
            <div style={{ marginTop: 8 }} data-testid="pref-head-train-result">
              <div className="label">Head training (separate from policy DPO)</div>
              <div className="scroll-x"><table className="table small">
                <thead><tr><th>step</th><th>loss</th><th>pairwise acc</th><th>mean margin</th><th>grad L2</th><th>update L2</th><th>head rev</th></tr></thead>
                <tbody>
                  {(headTrainResult.points || []).map((p: AnyRec, i: number) => (
                    <tr key={i}>
                      <td className="num">{p.step}</td>
                      <td className="num">{numText(p.loss, 5)}</td>
                      <td className="num">{pct(p.pairwise_accuracy)}</td>
                      <td className="num">{numText(p.mean_margin, 5)}</td>
                      <td className="num">{numText(p.grad_norm, 5)}</td>
                      <td className="num">{numText(p.update_l2, 5)}</td>
                      <td className="num">{p.reward_head_revision}</td>
                    </tr>
                  ))}
                </tbody>
              </table></div>
              <div className="small faint" style={{ marginTop: 3 }}>
                policy untouched: weights={String(headTrainResult.policy_untouched?.live_weights_unchanged)}, model version={String(headTrainResult.policy_untouched?.model_version_unchanged)}, state revision={String(headTrainResult.policy_untouched?.state_revision_unchanged)}; rows {shortHash(headTrainResult.rows_fingerprint, 14)}.
              </div>
            </div>
          )}
          {headEvalResult && (
            <div style={{ marginTop: 8 }} data-testid="pref-head-eval-result">
              <div className="label">Separate reward-head evaluation ({headEvalResult.split?.name})</div>
              {headEvalResult.available ? (
                <div className="small" style={{ marginTop: 3 }}>
                  pairwise accuracy <b className="num">{pct(headEvalResult.result?.pairwise_accuracy)}</b> over {headEvalResult.result?.pairs_evaluated} pair(s) · mean reward margin <b className="num">{numText(headEvalResult.result?.mean_reward_margin, 5)}</b> · logistic loss <b className="num">{numText(headEvalResult.result?.mean_pairwise_logistic_loss, 5)}</b> · wins/ties/losses {headEvalResult.result?.wins}/{headEvalResult.result?.ties}/{headEvalResult.result?.losses}
                  <div className="faint">{headEvalResult.split?.label}</div>
                  {headEvalResult.final_test_record && <div><span className="pill ok">recorded in shared final-test ledger {headEvalResult.final_test_record.run_id}</span></div>}
                </div>
              ) : <div className="small faint">Unavailable: {headEvalResult.reason}</div>}
            </div>
          )}
        </Card>

        <Card title="Held-out preference evaluation" info="evaluation"
          hint="validation tuning vs confirmed final test · ticket 48 rows + ledger">
          <div className="small faint">
            Uses only validation/test preference rows from the ticket 40 corpus (validation/test rows from CorpusStore.evaluation_rows via ticket 48 binding); policy accuracy counts pairs with policy margin &gt; 0. Confirmed split=test runs append numeric-only provenance to the ticket 48 owner-private final-test ledger.
          </div>
          <div className="grid3" style={{ marginTop: 8 }}>
            <Field label="Held-out split">
              <select className="input" aria-label="Evaluation split" value={evalSplit} onChange={(e) => setEvalSplit(e.target.value as any)}>
                <option value="validation">validation (tuning)</option>
                <option value="test">test (explicit final test)</option>
              </select>
            </Field>
            <Field label="Max held-out pairs (1–32)">
              <input className="input" aria-label="Evaluation max pairs" value={evalMaxPairs} onChange={(e) => setEvalMaxPairs(e.target.value)} />
            </Field>
            <div style={{ paddingTop: 20 }}>
              <Check label="Confirm explicit final test (records to ticket 48 ledger)" checked={confirmFinal} onChange={setConfirmFinal} />
            </div>
          </div>
          <div className="row" style={{ marginTop: 8 }}>
            <button className="btn primary" disabled={!!busy} onClick={doEvaluate} data-testid="pref-eval-btn">Evaluate DPO policy held-out</button>
            <button className="btn" disabled={!!busy} onClick={doHeadEval} data-testid="pref-head-eval-btn">Evaluate reward head held-out</button>
          </div>
          {evalResult && (
            <div style={{ marginTop: 8 }} data-testid="pref-eval-result">
              <div className="row small">
                <span className="label">Policy evaluation · {evalResult.split?.name}</span>
                <span className="spacer" />
                <span className={`pill ${evalResult.split?.explicit_final_test ? "warn" : "ok"}`}>{evalResult.split?.explicit_final_test ? "explicit final test" : "validation tuning"}</span>
                {evalResult.final_test_record && <span className="pill ok" data-testid="pref-ledger-recorded">recorded in shared final-test ledger {evalResult.final_test_record.run_id}</span>}
              </div>
              {evalResult.available ? (
                <>
                  <div className="scroll-x"><table className="table small" style={{ marginTop: 4 }}>
                    <tbody>
                      <tr><td>preference accuracy (policy margin &gt; 0)</td><td className="num" data-testid="pref-eval-accuracy"><b>{pct(evalResult.policy?.preference_accuracy)}</b></td><td className="faint">wins/ties/losses {evalResult.policy?.wins}/{evalResult.policy?.ties}/{evalResult.policy?.losses} over {evalResult.pairs_evaluated} pair(s)</td></tr>
                      <tr><td>reference policy accuracy</td><td className="num">{pct(evalResult.policy?.reference_preference_accuracy)}</td><td className="faint">frozen reference margin &gt; 0</td></tr>
                      <tr><td>mean policy / reference margin</td><td className="num">{numText(evalResult.policy?.mean_policy_margin, 5)} / {numText(evalResult.policy?.mean_reference_margin, 5)}</td><td className="faint">derived from response-only sequence log-probabilities</td></tr>
                      <tr><td>mean held-out DPO loss</td><td className="num">{numText(evalResult.policy?.mean_dpo_loss, 6)}</td><td className="faint">β = {numText(evalResult.beta, 4)}</td></tr>
                      {evalResult.reward_head_result && <tr><td>separate reward-head pairwise accuracy</td><td className="num">{pct(evalResult.reward_head_result?.pairwise_accuracy)}</td><td className="faint">reported separately from DPO policy accuracy</td></tr>}
                    </tbody>
                  </table></div>
                  <div className="small faint" style={{ marginTop: 3 }}>
                    rows {shortHash(evalResult.rows_fingerprint, 16)} · model v{evalResult.bindings?.model_version} rev {evalResult.bindings?.model_revision} · reference unchanged {String(evalResult.bindings?.reference_unchanged)} · live state safety: weights={String(evalResult.live_state_safety?.live_weights_unchanged)}, RNG={String(evalResult.live_state_safety?.rng_unchanged)}
                  </div>
                </>
              ) : <div className="small faint">No held-out preference rows available: {evalResult.reason}</div>}
            </div>
          )}
        </Card>
      </div>
    </>
  );
}
