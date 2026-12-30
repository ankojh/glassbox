import { useCallback, useEffect, useMemo, useState } from "react";
import { trainingDataChanged, useTrainingLists } from "../data/changed";
import { api, setKnownModelRevision, workspaceFetch } from "../api";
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

function shortHash(v: any, n = 16): string {
  const s = String(v || "");
  if (!s) return "—";
  return s.length > n ? `${s.slice(0, n)}…` : s;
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

export function AdaptWorkbench() {
  const [env, setEnv] = useState<AnyRec | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [maskData, setMaskData] = useState<AnyRec | null>(null);
  const [maskEdits, setMaskEdits] = useState<Record<string, boolean>>({});
  const [selectedExample, setSelectedExample] = useState(0);
  const [result, setResult] = useState<AnyRec | null>(null);
  const [mergeResult, setMergeResult] = useState<AnyRec | null>(null);
  const [evalResult, setEvalResult] = useState<AnyRec | null>(null);

  const [selectedPlanId, setSelectedPlanId] = useState("");
  const [maskMode, setMaskMode] = useState("assistant");
  const [trainMode, setTrainMode] = useState<"selective" | "lora">("selective");
  const [adapterId, setAdapterId] = useState("");
  const [groupsText, setGroupsText] = useState("layer:0.mlp");
  const [layerRatesText, setLayerRatesText] = useState('{"default": 1.0, "0": 0.5}');
  const [lr, setLr] = useState("0.01");
  const [steps, setSteps] = useState("1");
  const [optimizer, setOptimizer] = useState("adamw");

  const [newName, setNewName] = useState("my-lora");
  const [newTargets, setNewTargets] = useState("q_proj, k_proj, v_proj, o_proj");
  const [newRank, setNewRank] = useState("4");
  const [newScale, setNewScale] = useState("1.0");
  const [newDropout, setNewDropout] = useState("0.0");
  const [newInit, setNewInit] = useState("zero");
  const [probeText, setProbeText] = useState("The capital of France is Paris.");
  const [mergeName, setMergeName] = useState("merged-copy");

  const [evalDatasetId, setEvalDatasetId] = useState("");
  const [evalSplit, setEvalSplit] = useState<"validation" | "test" | "train">("validation");
  const [confirmFinal, setConfirmFinal] = useState(false);
  const [evalSeq, setEvalSeq] = useState("32");
  const [evalMaxEx, setEvalMaxEx] = useState("4");
  const [evalProbe, setEvalProbe] = useState("The capital of France is Paris.");

  const refreshEnv = useCallback(async () => {
    try {
      const s = await api.get<AnyRec>("/adapt/state");
      setEnv(s);
      const plans: AnyRec[] = s.plans || [];
      setSelectedPlanId((cur) => {
        if (cur && plans.some((p) => p.plan_id === cur)) return cur;
        return plans[0]?.plan_id || "";
      });
      const adapters: AnyRec[] = s.adapters || [];
      setAdapterId((cur) => {
        if (cur && adapters.some((a) => a.adapter_id === cur)) return cur;
        return adapters.find((a) => a.compatible && a.enabled)?.adapter_id
          || adapters.find((a) => a.compatible)?.adapter_id || "";
      });
      const datasets: AnyRec[] = s.datasets || [];
      setEvalDatasetId((cur) => {
        if (cur && datasets.some((d) => d.id === cur)) return cur;
        return (datasets.find((d) => d.split_ready && !d.split_stale) || datasets[0])?.id || "";
      });
      return s;
    } catch (e: any) {
      setError(errText(e));
      return null;
    }
  }, []);

  const editsList = useCallback((map: Record<string, boolean>) => {
    return Object.entries(map).map(([key, included]) => {
      const [example, position] = key.split(":").map(Number);
      return { example, position, included };
    });
  }, []);

  const refreshMask = useCallback(async (planId: string, mode: string, edits: Record<string, boolean>) => {
    if (!planId) {
      setMaskData(null);
      return null;
    }
    try {
      const r = await api.post<AnyRec>("/adapt/mask/preview", {
        plan_id: planId,
        mask_mode: mode,
        mask_edits: editsList(edits),
      });
      setMaskData(r);
      setSelectedExample((cur) => {
        const exs: AnyRec[] = r.batch?.examples || [];
        return exs.some((x) => x.index === cur) ? cur : (exs[0]?.index ?? 0);
      });
      return r;
    } catch (e: any) {
      setError(errText(e));
      return null;
    }
  }, [editsList]);

  useTrainingLists(refreshEnv);

  useEffect(() => {
    setMaskEdits({});
    setSelectedExample(0);
    if (selectedPlanId) void refreshMask(selectedPlanId, maskMode, {});
    else setMaskData(null);
  }, [selectedPlanId, maskMode, refreshMask]);

  const run = useCallback(async (label: string, fn: () => Promise<AnyRec | void>, okMsg?: (r?: AnyRec) => string) => {
    if (busy) return;
    setBusy(label);
    setError(null);
    setNotice(null);
    try {
      const r: any = await fn();
      if (okMsg) setNotice(okMsg(r));
      await refreshEnv();
      if (label !== "evaluate") trainingDataChanged();
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  }, [busy, refreshEnv]);

  const plans: AnyRec[] = env?.plans || [];
  const datasets: AnyRec[] = env?.datasets || [];
  const adapters: AnyRec[] = env?.adapters || [];
  const selectedPlan = plans.find((p) => p.plan_id === selectedPlanId) || null;
  const chosenDataset = datasets.find((d) => d.id === evalDatasetId) || null;
  const exampleList: AnyRec[] = maskData?.batch?.examples || [];
  const currentExample = exampleList.find((x) => x.index === selectedExample) || exampleList[0] || null;
  const vocab: AnyRec = maskData?.vocab_used || {};
  const enabledAdapters = adapters.filter((a) => a.enabled);
  const compat = env?.compatibility || {};
  const bindings = env?.bindings || {};
  const counts = env?.counts || {};
  const memory = env?.memory || {};
  const selectedAdapter = adapters.find((a) => a.adapter_id === adapterId) || null;

  const toggleMask = (e: number, p: number, checked: boolean) => {
    const next = { ...maskEdits, [`${e}:${p}`]: checked };
    setMaskEdits(next);
    if (selectedPlanId) void refreshMask(selectedPlanId, maskMode, next);
  };

  const createLora = () => run("create", async () => {
    const rank = parseNum(newRank, "rank", { integer: true, min: 1, max: 64 }) as number;
    const scale = parseNum(newScale, "scale", { min: 1e-9, max: 1e6 }) as number;
    const dropout = parseNum(newDropout, "dropout", { min: 0, max: 0.999 }) as number;
    const targets = newTargets.split(/[,\s]+/).map((x) => x.trim()).filter(Boolean);
    if (!targets.length) throw new Error("targets must list at least one projection");
    const r = await api.post<AnyRec>("/adapt/adapter/create", {
      name: newName, rank, scale, dropout, init: newInit, targets, probe_text: probeText || undefined,
    });
    setResult(r);
    setAdapterId(r.adapter.adapter_id);
    return r;
  }, (r) => {
    if (!r) return "";
    const p = r.parity || {};
    return `Created ${r.adapter.name} (${r.adapter.adapter_id}): rank ${r.adapter.rank}, scale ${r.adapter.scale}, dropout ${r.adapter.dropout}, init ${r.adapter.init}; zero-delta parity ${p.exact_equal ? "exact" : "not exact"} (delta L2 ${numText(p.delta_l2_max)}).`;
  });

  const trainNow = () => run("train", async () => {
    if (!selectedPlanId) throw new Error("Choose a batch plan first (create one in the Batch workbench above).");
    if (!maskData) throw new Error("Preview masks for the selected plan first.");
    const lrNum = parseNum(lr, "learning rate", { min: 1e-8, max: 10 }) as number;
    const stepsNum = parseNum(steps, "steps", { integer: true, min: 1, max: 64 }) as number;
    const body: AnyRec = {
      mode: trainMode,
      plan_id: selectedPlanId,
      expected_plan_revision: Number(maskData.plan_revision),
      steps: stepsNum,
      optimizer_config: { optimizer, lr: lrNum },
      mask_mode: maskMode,
      mask_edits: editsList(maskEdits),
      probe_text: probeText || undefined,
    };
    if (trainMode === "lora") {
      if (!adapterId) throw new Error("Create or select a LoRA adapter first.");
      body.adapter_id = adapterId;
    } else {
      const groups = groupsText.split(/[\n,]+/).map((x) => x.trim()).filter(Boolean);
      if (!groups.length) throw new Error("Enter at least one trainable group/tensor selector.");
      body.trainable_groups = groups;
      if (layerRatesText.trim()) {
        try { body.layer_rates = JSON.parse(layerRatesText); }
        catch { throw new Error("layer_rates must be valid JSON (for example {\"default\":1.0,\"0\":0.5})"); }
      }
    }
    const r = await api.post<AnyRec>("/adapt/train", body);
    setResult(r);
    if (r.state) setEnv(r.state);
    const losses = (r.points || []).map((p: AnyRec) => Number(p.loss));
    setMaskEdits({});
    await refreshMask(selectedPlanId, maskMode, {});
    return r;
  }, (r) => {
    if (!r) return "";
    const p = r.points || [];
    const last = p[p.length - 1] || {};
    const frozen = p.every((x: AnyRec) => x.frozen?.unchanged);
    return `Trained ${r.mode} for ${r.steps_completed} step(s): loss ${p.map((x: AnyRec) => numText(x.loss, 4)).join(" → ")}; frozen bytes unchanged ${frozen ? "yes" : "NO"}; supervised targets ${last.mask?.effective_supervised_count ?? "—"}; base snapshot unchanged ${last.frozen?.base_snapshot_unchanged ? "yes" : "NO"}.`;
  });

  const toggleAdapter = (id: string, enable: boolean) => run(enable ? "enable" : "disable", async () => {
    const r = await api.post<AnyRec>(enable ? "/adapt/adapter/enable" : "/adapt/adapter/disable", {
      adapter_id: id, probe_text: probeText || undefined,
    });
    setResult(r);
    if (r.state) setEnv(r.state);
    return r;
  }, (r) => {
    if (!r) return "";
    const p = r.parity || {};
    return `${r.action === "enable" ? "Enabled" : "Disabled"} ${r.adapter_id}; live output vs base ${p.exact_equal ? "identical" : `differs (max abs ${numText(p.live_vs_base?.max_abs_diff)})`}; recomposed ${r.recompose?.changed_tensors?.length ?? 0} tensor(s).`;
  });

  const reloadAdapter = (id: string) => run("reload", async () => {
    const r = await api.post<AnyRec>(`/adapt/adapters/${encodeURIComponent(id)}/reload`, {});
    setResult(r);
    if (r.state) setEnv(r.state);
    return r;
  }, (r) => r ? `Reloaded adapter ${r.adapter_id} from owner-private safetensors and revalidated compatibility with base ${shortHash(r.state?.bindings?.base_key)}.` : "");

  const deleteAdapter = (id: string) => run("delete", async () => {
    const r = await api.post<AnyRec>("/adapt/adapter/delete", { adapter_id: id });
    if (r.state) setEnv(r.state);
    return r;
  }, (r) => r ? `Deleted adapter ${r.adapter_id}.` : "");

  const downloadAdapter = async (id: string) => {
    try {
      const r = await workspaceFetch(`/api/adapt/adapters/${encodeURIComponent(id)}/export`);
      if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
      const blob = await r.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url; a.download = `${id}.zip`; document.body.appendChild(a); a.click(); a.remove();
      URL.revokeObjectURL(url);
      setNotice(`Exported adapter ${id} as checksum-verified zip (adapter.json + adapter.safetensors only; no text).`);
    } catch (e: any) {
      setError(errText(e));
    }
  };

  const downloadDefinitions = async () => {
    try {
      const r = await workspaceFetch("/api/adapt/definitions?download=1");
      if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
      const blob = await r.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url; a.download = "glassbox-v2-adaptation-definitions.json"; document.body.appendChild(a); a.click(); a.remove();
      URL.revokeObjectURL(url);
      setNotice("Exported adaptation + ticket-48 evaluation metric definitions JSON.");
    } catch (e: any) { setError(errText(e)); }
  };

  const mergeNow = () => run("merge", async () => {
    const r = await api.post<AnyRec>("/adapt/merge", { name: mergeName || "merged-copy", probe_text: probeText || undefined });
    setMergeResult(r);
    if (r.state) setEnv(r.state);
    return r;
  }, (r) => r ? `Merged current effective model into new copy ${r.copy.copy_id}; reloaded copy vs enabled live outputs exact=${r.parity.exact_equal}, max abs diff ${numText(r.parity.max_abs_diff)}. Active base and adapters unchanged.` : "");

  const restoreBase = () => run("restore", async () => {
    const r = await api.post<AnyRec>("/adapt/restore-base", {});
    if (r.state) setEnv(r.state);
    await refreshMask(selectedPlanId, maskMode, {});
    return r;
  }, (r) => r ? `Restored immutable base exactly (${r.restored ? "byte-identical" : "mismatch"}); disabled ${r.disabled_adapter_ids?.length ?? 0} adapter(s) and cleared selective deltas.` : "");

  const loadCopy = (copyId: string) => run("swap", async () => {
    const r = await api.post<AnyRec>("/model/swap", { model_id: copyId });
    if (r.model_revision !== undefined) setKnownModelRevision(r.model_revision);
    return r;
  }, (r) => r ? `Loaded merged copy ${copyId} as new active model at model_revision ${r.model_revision}; old-base adapters are now incompatible until reloaded on a matching base.` : "");

  const importAdapterFile = async (file: File | null) => {
    if (!file || busy) return;
    setBusy("import");
    setError(null);
    setNotice(null);
    try {
      const b64 = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => {
          const s = String(reader.result || "");
          resolve(s.includes(",") ? s.slice(s.indexOf(",") + 1) : s);
        };
        reader.onerror = () => reject(new Error("could not read adapter file"));
        reader.readAsDataURL(file);
      });
      const r = await api.post<AnyRec>("/adapt/adapters/import", { archive_b64: b64, name: newName || undefined });
      if (r.state) setEnv(r.state);
      setAdapterId(r.adapter.adapter_id);
      setNotice(`Imported adapter ${r.adapter.name} (${r.adapter.adapter_id}) after base-binding/checksum/factor shape validation; it is saved disabled.`);
      await refreshEnv();
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  };

  const runEvaluation = () => run("eval", async () => {
    if (!chosenDataset) throw new Error("Choose a corpus dataset with a split first.");
    if (evalSplit === "test" && !confirmFinal) throw new Error("Explicit final test requires ticking the confirmation checkbox.");
    const seq = parseNum(evalSeq, "sequence_length", { integer: true, min: 2, max: 512 }) as number;
    const maxEx = parseNum(evalMaxEx, "max_examples", { integer: true, min: 1, max: 32 }) as number;
    const r = await api.post<AnyRec>("/adapt/evaluate", {
      dataset_id: chosenDataset.id,
      expected_revision: chosenDataset.revision,
      split: evalSplit,
      confirm_final_test: evalSplit === "test" ? confirmFinal : false,
      max_examples: maxEx,
      config: { sequence_length: seq, add_eos: true, chat_loss: "all" },
      bootstrap_resamples: 100,
      uncertainty_seed: 42,
      probe_text: evalProbe || probeText || undefined,
    });
    setEvalResult(r);
    return r;
  }, (r) => {
    if (!r) return "";
    if (!r.available) return `Held-out evaluation unavailable: ${r.reason}. No metrics fabricated.`;
    const b = r.base_quality || {}, a = r.adapted_quality || {}, c = r.comparison || {}, p = r.paired || {};
    const ledger = r.final_test_record ? ` Confirmed final test recorded once in the shared ticket-48 final-test ledger (${r.final_test_record.run_id}).` : "";
    return `Held-out ${r.split?.name} (${r.dataset?.windows_evaluated ?? b.windows_evaluated ?? 0} windows): base NLL ${numText(b.nll_mean, 4)} → adapted ${numText(a.nll_mean, 4)} (Δ ${numText(c.delta_nll_adapted_minus_base, 4)}); paired tokens ${p.token_pairs ?? 0}; live weights unchanged=${r.live_state_safety?.live_weights_unchanged}.${ledger}`;
  });

  const history: AnyRec[] = env?.history || [];
  const copies: AnyRec[] = env?.copies || [];
  const bq = evalResult?.base_quality;
  const aq = evalResult?.adapted_quality;
  const cmp = evalResult?.comparison;
  const paired = evalResult?.paired;
  const drift = evalResult?.base_drift;

  return (
    <Card
      title="Selective fine-tuning, layer rates & LoRA adapters"
      hint="trainable groups · tied aliases · layer rates · low-rank factors · assistant masks · held-out quality & base drift"
      actions={<button type="button" className="btn sm" data-testid="adapt-export-definitions" onClick={() => void downloadDefinitions()}>Export definitions</button>}
    >
      <div data-testid="adapt-workbench">
        <ErrorBox error={error} />
        {notice && <div className="pill ok" role="status" data-testid="adapt-notice" style={{ display: "block", whiteSpace: "normal", marginTop: 6 }}>{notice}</div>}
        {env && !env.available && (
          <div className="pill warn" data-testid="adapt-unavailable" style={{ display: "block", whiteSpace: "normal", marginTop: 8 }}>
            Adaptation unavailable: {env.reason || "incompatible model"}{compat?.reasons?.length ? ` — ${compat.reasons[0]?.message}` : ""}. Load a compatible causal floating-point model.
          </div>
        )}
        {env && env.available && (
          <>
            <div className="row small" style={{ flexWrap: "wrap", gap: 6, marginTop: 6 }} data-testid="adapt-binding">
              <span className="pill accent">base {shortHash(bindings.base_key, 20)}</span>
              <span className="pill mono" title={bindings.base_fingerprint}>base fp {shortHash(bindings.base_fingerprint)}</span>
              <span className="pill mono" title={bindings.live_fingerprint}>live fp {shortHash(bindings.live_fingerprint)}</span>
              <span className={`pill ${bindings.live_matches_base ? "ok" : "warn"}`}>{bindings.live_matches_base ? "live == base" : "live adapted"}</span>
              <span className={`pill ${bindings.base_snapshot_unchanged ? "ok" : "danger"}`}>base snapshot {bindings.base_snapshot_unchanged ? "unchanged" : "MISMATCH"}</span>
              <span className="pill">trainable {intText(counts.trainable_params)} / total {intText(counts.total_params)} ({pct(counts.trainable_fraction)})</span>
              <span className="pill">est. memory {numText(memory.estimated_working_mb, 3)} MB</span>
              <span className="pill">model rev {bindings.model_revision} · v{bindings.model_version} · adapt rev {env.state_revision_adapt}</span>
            </div>
            <p className="small faint" style={{ margin: "6px 0 8px" }}>
              Authoritative Python/PyTorch: explicit groups expand tied/shared-storage aliases to one canonical tensor updated once; effective LR = base_lr × schedule × group_multiplier × layer_rate. LoRA targets named linear projections with explicit rank/scale/dropout/init; effective delta = scale · B @ A and zero-init B gives exact base parity. Base snapshots are immutable owner-private safetensors; frozen bytes are hashed before/after each update.
            </p>

            {/* ---------------- mask & batch plan ---------------- */}
            <div className="grid3" style={{ alignItems: "start" }}>
              <Field label="Batch plan (from Batch workbench; validation/test never sampled)">
                <select className="input" data-testid="adapt-plan-select" value={selectedPlanId} onChange={(e) => setSelectedPlanId(e.target.value)}>
                  {plans.length === 0 && <option value="">— no batch plans yet —</option>}
                  {plans.map((p) => (
                    <option key={p.plan_id} value={p.plan_id}>
                      {p.plan_id} · rev {p.revision} · {p.config_summary?.chat_loss} loss · seq {p.config_summary?.sequence_length} · cursor {p.cursor?.batches_stepped ?? 0}
                    </option>
                  ))}
                </select>
              </Field>
              <Field label="Label mask mode">
                <select className="input" data-testid="adapt-mask-mode" value={maskMode} onChange={(e) => setMaskMode(e.target.value)}>
                  <option value="plan">plan labels (as bound in batch)</option>
                  <option value="assistant">assistant-only editable mask</option>
                  <option value="all">all same-document targets</option>
                </select>
              </Field>
              <Field label="Selected example">
                <select className="input" data-testid="adapt-example-select" value={currentExample?.index ?? 0} onChange={(e) => setSelectedExample(Number(e.target.value))}>
                  {exampleList.map((ex) => (
                    <option key={ex.index} value={ex.index}>
                      example {ex.index} · rows {ex.row_ids?.join(",")} · effective supervised {ex.supervised_count} (base {ex.base_supervised_count})
                    </option>
                  ))}
                </select>
              </Field>
            </div>
            {!selectedPlan && <div className="pill warn" style={{ display: "block", whiteSpace: "normal", marginTop: 6 }}>No batch plan yet. Create one above in the Batch workbench (for chat SFT choose conversation rows and chat_loss=assistant).</div>}
            {maskData && (
              <div style={{ marginTop: 8 }} data-testid="adapt-mask-panel">
                <div className="row small" style={{ flexWrap: "wrap", gap: 6 }}>
                  <span className="pill">plan {maskData.plan_id} rev {maskData.plan_revision}</span>
                  <span className="pill">mode {maskData.mask?.mask_mode}</span>
                  <span className="pill">base supervised {maskData.mask?.base_supervised_count}</span>
                  <span className="pill accent" data-testid="adapt-mask-effective-count">effective supervised {maskData.mask?.effective_supervised_count}</span>
                  <span className="pill">target roles {Object.entries(maskData.mask?.supervised_by_role || {}).map(([k, v]) => `${k}:${v}`).join(" · ") || "—"}</span>
                  <span className="pill">edits applied {maskData.mask?.edits?.length ?? 0}</span>
                  <span className="pill">batch {maskData.batch?.shape?.join("×")} · partial {String(!!maskData.batch?.partial)}</span>
                </div>
                {currentExample && (
                  <div style={{ marginTop: 6 }}>
                    <span className="label">Editable target mask for example {currentExample.index} (toggle any same-document target; template/user targets become supervised only if explicitly enabled)</span>
                    <div style={{ maxHeight: 190, overflow: "auto", border: "1px solid var(--border)", borderRadius: 6, padding: 6, marginTop: 4, display: "flex", flexWrap: "wrap", gap: 4 }}>
                      {(currentExample.input_ids || []).map((tid: number, p: number) => {
                        const targetId = currentExample.shifted_target_ids?.[p];
                        const eligible = targetId !== null && targetId !== undefined && Number(targetId) >= 0;
                        const eff = currentExample.effective_loss_mask?.[p] === 1;
                        const key = `${currentExample.index}:${p}`;
                        const checked = key in maskEdits ? maskEdits[key] : eff;
                        const role = currentExample.roles?.[p] ?? "?";
                        const targetRole = currentExample.target_roles?.[p] ?? (eligible ? "?" : "—");
                        const targetTxt = eligible ? (vocab[String(targetId)]?.text || vocab[String(targetId)]?.piece || `#${targetId}`) : "";
                        return (
                          <label key={p} title={`pos ${p}: input role ${role}; target role ${targetRole}`} style={{
                            display: "inline-flex", alignItems: "center", gap: 3, padding: "2px 5px", borderRadius: 5,
                            border: `1px solid ${eff ? "var(--accent)" : "var(--border)"}`,
                            background: eff ? "rgba(99,102,241,0.12)" : "transparent",
                            fontSize: 11, opacity: eligible ? 1 : 0.45,
                          }}>
                            <input
                              type="checkbox" data-testid={`adapt-mask-${currentExample.index}-${p}`}
                              checked={checked} disabled={!eligible}
                              onChange={(e) => toggleMask(currentExample.index, p, e.target.checked)}
                            />
                            <span className="mono">{p}:{role}→{targetRole}{eligible ? ` ${targetTxt}` : ""}</span>
                          </label>
                        );
                      })}
                    </div>
                    <div className="small faint" style={{ marginTop: 3 }}>
                      checkbox = target token at position+1 is supervised by this batch loss; unchecking ignores (-100); checking an eligible non-assistant target overrides assistant-only masking explicitly. Total positions {currentExample.input_ids?.length ?? 0}.
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* ---------------- create LoRA ---------------- */}
            <div style={{ marginTop: 12, paddingTop: 10, borderTop: "1px solid var(--border)" }}>
              <span className="label">Create a named LoRA adapter</span>
              <div className="grid4" style={{ marginTop: 5 }}>
                <Field label="name"><input className="input" data-testid="adapt-lora-name" value={newName} onChange={(e) => setNewName(e.target.value)} /></Field>
                <Field label="named linear targets (comma)"><input className="input mono" data-testid="adapt-lora-targets" value={newTargets} onChange={(e) => setNewTargets(e.target.value)} /></Field>
                <Field label="rank (1–64, ≤ min in/out)"><input className="input num" data-testid="adapt-lora-rank" value={newRank} onChange={(e) => setNewRank(e.target.value)} /></Field>
                <Field label="scale (effective delta multiplier)"><input className="input num" data-testid="adapt-lora-scale" value={newScale} onChange={(e) => setNewScale(e.target.value)} /></Field>
              </div>
              <div className="grid4" style={{ marginTop: 6 }}>
                <Field label="dropout (0–<1, local seeded mask on A)"><input className="input num" data-testid="adapt-lora-dropout" value={newDropout} onChange={(e) => setNewDropout(e.target.value)} /></Field>
                <Field label="initialization">
                  <select className="input" data-testid="adapt-lora-init" value={newInit} onChange={(e) => setNewInit(e.target.value)}>
                    <option value="zero">zero (B=0 → delta exactly 0)</option>
                    <option value="normal">normal (small seeded A,B)</option>
                    <option value="kaiming">kaiming (seeded)</option>
                  </select>
                </Field>
                <Field label="probe text for parity vs base"><input className="input" data-testid="adapt-probe" value={probeText} onChange={(e) => setProbeText(e.target.value)} /></Field>
                <div className="row" style={{ alignItems: "flex-end", gap: 6 }}>
                  <button type="button" className="btn primary" data-testid="adapt-create-lora" disabled={!!busy || !env.available} onClick={() => void createLora()}>Create LoRA</button>
                  <Loading on={busy === "create"} label="creating…" />
                </div>
              </div>
            </div>

            {/* ---------------- train selective / LoRA ---------------- */}
            <div style={{ marginTop: 12, paddingTop: 10, borderTop: "1px solid var(--border)" }}>
              <span className="label">Train a real update on the selected batch plan (uses selected mask edits)</span>
              <div className="grid4" style={{ marginTop: 5 }}>
                <Field label="mode">
                  <select className="input" data-testid="adapt-train-mode" value={trainMode} onChange={(e) => setTrainMode(e.target.value as any)}>
                    <option value="selective">selective full fine-tune</option>
                    <option value="lora">LoRA adapter factors</option>
                  </select>
                </Field>
                {trainMode === "lora" ? (
                  <Field label="LoRA adapter">
                    <select className="input" data-testid="adapt-train-adapter" value={adapterId} onChange={(e) => setAdapterId(e.target.value)}>
                      {adapters.length === 0 && <option value="">— create an adapter first —</option>}
                      {adapters.map((a) => (
                        <option key={a.adapter_id} value={a.adapter_id}>
                          {a.name} · {a.adapter_id} · rank {a.rank} · {a.enabled ? "enabled" : "disabled"}{a.compatible ? "" : " · incompatible"}
                        </option>
                      ))}
                    </select>
                  </Field>
                ) : (
                  <Field label="trainable groups/selectors (comma)"><input className="input mono" data-testid="adapt-groups" value={groupsText} onChange={(e) => setGroupsText(e.target.value)} /></Field>
                )}
                <Field label="learning rate"><input className="input num" data-testid="adapt-lr" value={lr} onChange={(e) => setLr(e.target.value)} /></Field>
                <Field label="steps (1–64)"><input className="input num" data-testid="adapt-steps" value={steps} onChange={(e) => setSteps(e.target.value)} /></Field>
              </div>
              <div className="grid4" style={{ marginTop: 6 }}>
                <Field label="optimizer">
                  <select className="input" data-testid="adapt-optimizer" value={optimizer} onChange={(e) => setOptimizer(e.target.value)}>
                    <option value="adamw">AdamW (decoupled decay)</option>
                    <option value="sgd">SGD with momentum</option>
                  </select>
                </Field>
                {trainMode === "selective" ? (
                  <Field label="layer_rates JSON (default + per-layer multipliers)">
                    <input className="input mono" data-testid="adapt-layer-rates" value={layerRatesText} onChange={(e) => setLayerRatesText(e.target.value)} />
                  </Field>
                ) : (
                  <div className="small faint" style={{ alignSelf: "end", paddingBottom: 6 }}>
                    selected adapter: {selectedAdapter ? `${selectedAdapter.rank} rank · scale ${selectedAdapter.scale} · dropout ${selectedAdapter.dropout} · init ${selectedAdapter.init}` : "none"}
                  </div>
                )}
                <div className="row" style={{ alignItems: "flex-end", gap: 6, gridColumn: "span 2" }}>
                  <button type="button" className="btn primary" data-testid="adapt-train-button" disabled={!!busy || !env.available || !selectedPlanId || !maskData} onClick={() => void trainNow()}>Train selected</button>
                  <Loading on={busy === "train"} label="training…" />
                  <span className="small faint">one batch per step; plan cursor advances only after update math and frozen-byte checks pass</span>
                </div>
              </div>
            </div>

            {/* ---------------- adapters ---------------- */}
            <div style={{ marginTop: 12, paddingTop: 10, borderTop: "1px solid var(--border)" }}>
              <div className="row" style={{ flexWrap: "wrap", gap: 8 }}>
                <span className="label">Named adapters ({adapters.length}) · enabled {enabledAdapters.length ? enabledAdapters.map((a) => a.name).join(", ") : "none"}</span>
                <span className="spacer" />
                <label className="btn sm" style={{ cursor: "pointer" }}>
                  Import adapter zip
                  <input type="file" accept=".zip,application/zip" data-testid="adapt-import-file" style={{ display: "none" }} onChange={(e) => { void importAdapterFile(e.target.files?.[0] || null); if (e.target) e.target.value = ""; }} />
                </label>
                <button type="button" className="btn sm" data-testid="adapt-restore-base" disabled={!!busy} onClick={() => void restoreBase()}>Restore base</button>
              </div>
              {adapters.length === 0 ? <p className="small faint">No adapters saved for this workspace yet. Create one above; base weights remain untouched until you train or enable it.</p> : (
                <div style={{ overflowX: "auto", marginTop: 5 }}>
                  <table className="table small" data-testid="adapt-adapter-table">
                    <thead>
                      <tr><th>name / id</th><th>compat</th><th>rank · scale · dropout · init</th><th>targets</th><th>params (factor / total)</th><th>effective delta</th><th>steps</th><th>actions</th></tr>
                    </thead>
                    <tbody>
                      {adapters.map((a) => (
                        <tr key={a.adapter_id} data-testid={`adapt-adapter-row-${a.adapter_id}`}>
                          <td><b>{a.name}</b><br /><span className="mono faint">{a.adapter_id}</span>{a.enabled && <span className="pill ok" style={{ marginLeft: 4 }}>enabled</span>}</td>
                          <td>{a.compatible ? <span className="pill ok">compatible</span> : <span className="pill danger" title={a.compatible_reason}>{a.compatible_reason || "incompatible"}</span>}</td>
                          <td>{a.rank} · {numText(a.scale, 4)} · {a.dropout} · {a.init}</td>
                          <td className="mono">{a.targets?.length ?? 0} projections<br /><span className="faint">{a.targets?.slice(0, 2).map((t: AnyRec) => t.tensor?.split(".").slice(-3, -1).join(".")).join(", ")}{(a.targets?.length ?? 0) > 2 ? " …" : ""}</span></td>
                          <td>{intText(a.factor_params)} / {intText(a.total_params)}<br /><span className="faint">{pct(a.trainable_fraction, 3)}</span></td>
                          <td>L2 {numText(a.effective_deltas?.[0]?.l2, 4)}<br /><span className="faint">{a.effective_deltas?.every((d: AnyRec) => d.all_zero) ? "zero delta" : `max ${numText(Math.max(...(a.effective_deltas || []).map((d: AnyRec) => Number(d.max_abs || 0))), 4)}`}</span></td>
                          <td>{a.step_count}<br /><span className="faint">rev {a.revision}</span></td>
                          <td>
                            <div className="row" style={{ flexWrap: "wrap", gap: 4 }}>
                              {a.compatible && (
                                <button type="button" className="btn sm" data-testid={`adapt-${a.enabled ? "disable" : "enable"}-${a.adapter_id}`} disabled={!!busy} onClick={() => void toggleAdapter(a.adapter_id, !a.enabled)}>{a.enabled ? "Disable" : "Enable"}</button>
                              )}
                              <button type="button" className="btn sm" data-testid={`adapt-reload-${a.adapter_id}`} disabled={!!busy} onClick={() => void reloadAdapter(a.adapter_id)}>Reload</button>
                              <button type="button" className="btn sm" data-testid={`adapt-export-${a.adapter_id}`} onClick={() => void downloadAdapter(a.adapter_id)}>Export</button>
                              <button type="button" className="btn sm danger" disabled={!!busy} onClick={() => void deleteAdapter(a.adapter_id)}>Delete</button>
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
              {selectedAdapter && (
                <div className="small" style={{ marginTop: 5 }} data-testid="adapt-delta-preview">
                  <span className="label">effective delta matrix preview · {selectedAdapter.name}</span>
                  <div className="row" style={{ flexWrap: "wrap", gap: 8, marginTop: 3 }}>
                    {(selectedAdapter.effective_deltas || []).slice(0, 4).map((d: AnyRec) => (
                      <div key={d.tensor} className="card" style={{ padding: 6, minWidth: "min(220px, 100%)" }}>
                        <div className="mono small">{d.tensor}</div>
                        <div className="small faint">{d.shape?.join("×")} · rank {d.rank}→{d.rank_effective} · L2 {numText(d.l2, 4)} · {d.all_zero ? "all zero" : `${d.nonzero} nonzero`}</div>
                        <div className="scroll-x"><table className="table" style={{ fontSize: 10 }}>
                          <tbody>
                            {(d.preview || []).slice(0, 4).map((row: number[], ri: number) => (
                              <tr key={ri}>{row.slice(0, 4).map((v: number, ci: number) => <td key={ci} className="num">{numText(v, 3)}</td>)}</tr>
                            ))}
                          </tbody>
                        </table></div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {/* ---------------- merge copies ---------------- */}
            <div style={{ marginTop: 12, paddingTop: 10, borderTop: "1px solid var(--border)" }}>
              <div className="row" style={{ flexWrap: "wrap", gap: 8, alignItems: "flex-end" }}>
                <Field label="merge current effective model into a new standalone copy (name)">
                  <input className="input" data-testid="adapt-merge-name" value={mergeName} onChange={(e) => setMergeName(e.target.value)} />
                </Field>
                <button type="button" className="btn primary" data-testid="adapt-merge-button" disabled={!!busy || !env.available} onClick={() => void mergeNow()}>Merge to new copy</button>
                <Loading on={busy === "merge"} label="merging…" />
                {mergeResult?.copy && (
                  <span className="small" data-testid="adapt-merge-result">
                    copy <span className="mono">{mergeResult.copy.copy_id}</span> · reload parity exact={String(mergeResult.parity?.exact_equal)} · max abs {numText(mergeResult.parity?.max_abs_diff)}
                  </span>
                )}
              </div>
              {copies.length > 0 && (
                <div style={{ marginTop: 6, overflowX: "auto" }}>
                  <table className="table small" data-testid="adapt-copies-table">
                    <thead><tr><th>merged copy</th><th>enabled adapters</th><th>selected tensors</th><th>weights digest</th><th>bytes</th><th>actions</th></tr></thead>
                    <tbody>
                      {copies.map((cp) => (
                        <tr key={cp.copy_id}>
                          <td><b>{cp.name}</b><br /><span className="mono faint">{cp.copy_id}</span></td>
                          <td>{cp.enabled_adapters?.length ?? 0}</td>
                          <td>{cp.selected_tensors?.length ?? 0}</td>
                          <td className="mono">{shortHash(cp.weights_digest, 18)}</td>
                          <td>{intText(cp.bytes)}</td>
                          <td>
                            <div className="row" style={{ gap: 4 }}>
                              <button type="button" className="btn sm" data-testid={`adapt-load-copy-${cp.copy_id}`} disabled={!!busy} onClick={() => void loadCopy(cp.copy_id)}>Load copy</button>
                              <a className="btn sm" href={`/api/adapt/copies/${encodeURIComponent(cp.copy_id)}/export`} onClick={(e) => { e.preventDefault(); void (async () => { const r = await workspaceFetch(`/api/adapt/copies/${encodeURIComponent(cp.copy_id)}/export`); if (!r.ok) return; const b = await r.blob(); const u = URL.createObjectURL(b); const a = document.createElement("a"); a.href = u; a.download = `${cp.copy_id}.zip`; document.body.appendChild(a); a.click(); a.remove(); URL.revokeObjectURL(u); })(); }}>Download zip</a>
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>

            {/* ---------------- held-out quality & base drift ---------------- */}
            <div style={{ marginTop: 12, paddingTop: 10, borderTop: "1px solid var(--border)" }}>
              <span className="label">Held-out quality & base drift (ticket 48 metrics on private shadow models; never mutates live weights/RNG)</span>
              <div className="grid4" style={{ marginTop: 5 }}>
                <Field label="dataset (validation/test from evaluation_rows)">
                  <select className="input" data-testid="adapt-eval-dataset" value={evalDatasetId} onChange={(e) => setEvalDatasetId(e.target.value)}>
                    {datasets.length === 0 && <option value="">— no datasets —</option>}
                    {datasets.map((d) => (
                      <option key={d.id} value={d.id}>{d.name} · rev {d.revision}{d.split_ready ? "" : " · no split"}{d.split_stale ? " · stale" : ""}</option>
                    ))}
                  </select>
                </Field>
                <Field label="split">
                  <select className="input" data-testid="adapt-eval-split" value={evalSplit} onChange={(e) => { setEvalSplit(e.target.value as any); setConfirmFinal(false); }}>
                    <option value="validation">validation (held-out tuning)</option>
                    <option value="test">test — EXPLICIT FINAL TEST</option>
                    <option value="train">train — fit diagnostic only</option>
                  </select>
                </Field>
                <Field label="sequence_length (2–512)"><input className="input num" data-testid="adapt-eval-seq" value={evalSeq} onChange={(e) => setEvalSeq(e.target.value)} /></Field>
                <Field label="max_examples (1–32)"><input className="input num" data-testid="adapt-eval-max" value={evalMaxEx} onChange={(e) => setEvalMaxEx(e.target.value)} /></Field>
              </div>
              <div className="row" style={{ flexWrap: "wrap", gap: 10, marginTop: 6, alignItems: "center" }}>
                {evalSplit === "test" && <Check label="I confirm this explicit final test on held-out test rows" checked={confirmFinal} onChange={setConfirmFinal} />}
                <Field label="probe text for logits/weight drift"><input className="input" data-testid="adapt-eval-probe" style={{ minWidth: "min(260px, 100%)" }} value={evalProbe} onChange={(e) => setEvalProbe(e.target.value)} /></Field>
                <button type="button" className={`btn ${evalSplit === "test" ? "danger" : "primary"}`} data-testid="adapt-eval-button" disabled={!!busy || !chosenDataset || (evalSplit === "test" && !confirmFinal)} onClick={() => void runEvaluation()}>Evaluate held-out & drift</button>
                <Loading on={busy === "eval"} label="evaluating…" />
              </div>
              {evalResult && !evalResult.available && (
                <div className="pill warn" data-testid="adapt-eval-unavailable" style={{ display: "block", whiteSpace: "normal", marginTop: 6 }}>
                  Evaluation unavailable: {evalResult.reason}. No metrics were fabricated.
                </div>
              )}
              {evalResult?.available && (
                <div style={{ marginTop: 8 }} data-testid="adapt-eval-result">
                  <div className="row small" style={{ flexWrap: "wrap", gap: 6 }}>
                    <span className="pill accent">split {evalResult.split?.name}</span>
                    <span className="pill">dataset rev {evalResult.dataset?.dataset_revision}</span>
                    <span className="pill mono" title={evalResult.dataset?.evaluation_rows_fingerprint}>rows fp {shortHash(evalResult.dataset?.evaluation_rows_fingerprint)}</span>
                    <span className="pill">windows {evalResult.dataset?.windows_evaluated ?? bq?.windows_evaluated ?? 0}</span>
                    <span className={`pill ${evalResult.live_state_safety?.live_weights_unchanged && evalResult.live_state_safety?.rng_unchanged ? "ok" : "danger"}`}>
                      live weights unchanged={String(evalResult.live_state_safety?.live_weights_unchanged)} · RNG unchanged={String(evalResult.live_state_safety?.rng_unchanged)}
                    </span>
                    {evalResult.final_test_record && (
                      <span className="pill ok" data-testid="adapt-final-ledger-recorded">
                        recorded in shared final-test ledger {evalResult.final_test_record.run_id}
                      </span>
                    )}
                  </div>
                  <div className="grid2" style={{ marginTop: 8 }}>
                    <div className="card" style={{ padding: 8 }}>
                      <span className="label">Held-out quality (base vs adapted, same examples/config)</span>
                      <div className="scroll-x"><table className="table small" style={{ marginTop: 4 }}>
                        <thead><tr><th>metric</th><th>base</th><th>adapted</th><th>Δ adapted − base</th></tr></thead>
                        <tbody>
                          <tr><td>NLL (nats/token)</td><td className="num">{numText(bq?.nll_mean, 5)}</td><td className="num">{numText(aq?.nll_mean, 5)}</td><td className="num">{numText(cmp?.delta_nll_adapted_minus_base, 5)}</td></tr>
                          <tr><td>perplexity</td><td className="num">{numText(bq?.perplexity, 5)}</td><td className="num">{numText(aq?.perplexity, 5)}</td><td className="num">{numText(cmp?.delta_perplexity, 5)}</td></tr>
                          <tr><td>top-1 accuracy</td><td className="num">{pct(bq?.top_k_accuracy?.["1"])}</td><td className="num">{pct(aq?.top_k_accuracy?.["1"])}</td><td className="num">{numText(cmp?.delta_top1_accuracy, 5)}</td></tr>
                          <tr><td>bits per byte</td><td className="num">{numText(bq?.bits_per_byte, 5)}</td><td className="num">{numText(aq?.bits_per_byte, 5)}</td><td className="num">{numText(cmp?.delta_bits_per_byte, 5)}</td></tr>
                          <tr><td>scored tokens / windows</td><td className="num">{intText(bq?.token_count)} / {bq?.windows_evaluated}</td><td className="num">{intText(aq?.token_count)} / {aq?.windows_evaluated}</td><td className="num">—</td></tr>
                        </tbody>
                      </table></div>
                      <div className="small faint" style={{ marginTop: 4 }}>
                        paired: {paired?.available ? `${paired.token_pairs} aligned tokens over ${paired.example_count} examples; mean ΔNLL ${numText(paired.paired?.mean_delta, 5)}, bootstrap 95% CI [${numText(paired.paired?.ci95_lower, 5)}, ${numText(paired.paired?.ci95_upper, 5)}]; improved/regressed/tied tokens ${paired.improved_tokens}/${paired.regressed_tokens}/${paired.tied_tokens}` : `unavailable (${paired?.reason || "no pairs"})`}
                      </div>
                    </div>
                    <div className="card" style={{ padding: 8 }}>
                      <span className="label">Base drift vs immutable base snapshot</span>
                      <div className="small" style={{ marginTop: 4 }}>
                        changed tensors <b>{drift?.weights?.changed_tensors}</b> / {drift?.weights?.total_tensors} · changed params {intText(drift?.weights?.changed_params)} · Δ weight L2 <b>{numText(drift?.weights?.delta_l2, 5)}</b> (rel {numText(drift?.weights?.relative_l2, 5)}, max abs {numText(drift?.weights?.delta_max_abs, 5)})
                      </div>
                      <div className="small" style={{ marginTop: 4 }}>
                        logits on probe: max abs <b>{numText(drift?.logits?.comparison?.max_abs_diff, 5)}</b>, mean abs {numText(drift?.logits?.comparison?.mean_abs_diff, 5)}, relative L2 {numText(drift?.logits?.comparison?.relative_l2, 5)}, top-1 agreement {pct(drift?.logits?.top1_agreement)} ({drift?.logits?.top1_changed_positions}/{drift?.logits?.token_positions} positions changed)
                      </div>
                      <div className="small faint" style={{ marginTop: 4 }}>
                        binding: base {shortHash(evalResult.bindings?.base_key, 18)} · live fp {shortHash(evalResult.bindings?.live_fingerprint, 18)} · config {shortHash(evalResult.bindings?.config_digest, 14)} · tokenizer {shortHash(evalResult.bindings?.tokenizer_fingerprint, 14)} · definitions {evalResult.evaluation_definitions_url}
                      </div>
                      {(drift?.weights?.per_tensor || []).length > 0 && (
                        <div className="small mono" style={{ marginTop: 4, maxHeight: 68, overflow: "auto" }}>
                          {drift.weights.per_tensor.slice(0, 5).map((t: AnyRec) => `${t.tensor}: L2 ${numText(t.delta_l2, 4)} (${t.changed_values}/${t.numel})`).join(" · ")}
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* ---------------- recent history ---------------- */}
            {history.length > 0 && (
              <div style={{ marginTop: 12, paddingTop: 8, borderTop: "1px solid var(--border)" }} data-testid="adapt-history">
                <span className="label">Recent adaptation updates (authoritative numeric points bound to plan/base/adapter revisions)</span>
                <div style={{ overflowX: "auto", marginTop: 4 }}>
                  <table className="table small">
                    <thead><tr><th>kind</th><th>loss</th><th>grad L2</th><th>update L2</th><th>plan rev</th><th>model v</th><th>frozen bytes</th><th>mask supervised</th><th>base snap</th></tr></thead>
                    <tbody>
                      {history.slice(-6).reverse().map((p, i) => (
                        <tr key={i}>
                          <td>{p.kind}{p.adapter_id ? <span className="mono faint"> {p.adapter_id}</span> : null}</td>
                          <td className="num">{numText(p.loss, 5)}</td>
                          <td className="num">{numText(p.grad_norm, 4)}</td>
                          <td className="num">{numText(p.update_norm, 4)}</td>
                          <td>{p.plan_revision_before} → {p.plan_revision_after}</td>
                          <td>{p.model_version_before} → {p.model_version_after}</td>
                          <td>{p.frozen?.unchanged ? <span className="pill ok">unchanged</span> : <span className="pill danger">changed</span>}</td>
                          <td className="num">{p.mask?.effective_supervised_count ?? "—"}</td>
                          <td>{p.frozen?.base_snapshot_unchanged ? "unchanged" : "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </Card>
  );
}
