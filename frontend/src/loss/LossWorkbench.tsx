import { useCallback, useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { Card, Check, ErrorBox, Field, Loading } from "../components/ui";

type AnyRec = Record<string, any>;

function errText(e: any): string {
  const err = e?.data?.error;
  const reason = err?.details?.reason ? ` (${err.details.reason})` : "";
  return `${err?.code || "error"}${reason}: ${err?.message || e?.data?.detail || e?.message || e || "request failed"}`;
}

function shortHash(v: any, n = 22): string {
  const s = String(v ?? "");
  return s.length > n ? `${s.slice(0, n)}…` : (s || "—");
}

function numText(v: any, digits = 6): string {
  if (v === null || v === undefined) return "—";
  const n = Number(v);
  if (!Number.isFinite(n)) return String(v);
  if (n === 0) return "0";
  const a = Math.abs(n);
  if (a >= 1e7 || a < 1e-4) return n.toExponential(Math.max(2, digits - 4));
  return Number(n.toPrecision(digits)).toString();
}

function intf(v: any): string {
  const n = Number(v);
  return Number.isFinite(n) ? Math.round(n).toLocaleString() : "—";
}

function visText(s: any): string {
  return String(s ?? "").replace(/\n/g, "↵").replace(/\t/g, "⇥");
}

function heatCellSizeFor(L: number): number {
  if (L <= 24) return 26;
  if (L <= 48) return 18;
  if (L <= 96) return 11;
  if (L <= 192) return 7;
  return 4;
}

function rolePill(role: string): string {
  if (role === "assistant") return "pill accent";
  if (role === "user") return "pill ok";
  if (role === "system") return "pill ghost";
  if (role === "template" || role === "special" || role === "padding") return "pill warn";
  return "pill";
}

function safeNum(raw: string): number | null {
  const t = raw.trim();
  if (t === "") return null;
  const n = Number(t);
  return Number.isFinite(n) ? n : NaN;
}

function Heatmap({
  result,
  selected,
  onSelect,
}: {
  result: AnyRec;
  selected: { example: number; position: number } | null;
  onSelect: (example: number, position: number) => void;
}) {
  const heat: (number | null)[][] = result?.heatmap || [];
  const L = heat[0]?.length || 0;
  const cell = heatCellSizeFor(L);
  const maxAbs = useMemo(() => {
    let m = 0;
    for (const row of heat) for (const v of row) {
      if (typeof v === "number" && Number.isFinite(v)) m = Math.max(m, Math.abs(v));
    }
    return m || 1;
  }, [heat]);
  if (!heat.length) return null;
  return (
    <div data-testid="loss-heatmap" style={{ marginTop: 8 }}>
      <div className="row" style={{ justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
        <span className="label" style={{ margin: 0 }}>Batch × time token loss heatmap (nats, smoothed NLL; ignored cells are explicit gaps)</span>
        <span className="faint small">authoritative Python values · click a cell to trace that target token</span>
      </div>
      <div className="scroll-x" style={{ marginTop: 6 }}>
        <div style={{ display: "grid", gridTemplateColumns: `repeat(${L}, ${cell}px)`, gap: 1, width: "max-content" }}>
          {heat.map((row, e) =>
            row.map((v, p) => {
              const isSel = selected?.example === e && selected?.position === p;
              const ignored = typeof v !== "number";
              const title = ignored
                ? `example ${e} pos ${p}: ignored (not included in loss)`
                : `example ${e} pos ${p}: smoothed NLL ${numText(v, 4)} nats`;
              const alpha = ignored ? 0 : Math.min(0.95, 0.12 + 0.78 * Math.abs(v) / maxAbs);
              return (
                <button
                  key={`${e}-${p}`}
                  type="button"
                  title={title}
                  data-testid={`loss-heatmap-cell-${e}-${p}`}
                  aria-label={title}
                  onClick={() => !ignored && onSelect(e, p)}
                  disabled={ignored}
                  style={{
                    width: cell,
                    height: cell,
                    padding: 0,
                    border: isSel ? "2px solid var(--accent)" : "1px solid transparent",
                    borderRadius: 2,
                    background: ignored ? "var(--surface-2)" : "rgba(124, 92, 255, " + alpha.toFixed(3) + ")",
                    color: "var(--accent-text)",
                    fontSize: cell >= 16 ? 8 : 0,
                    lineHeight: 1,
                    cursor: ignored ? "default" : "pointer",
                    opacity: ignored ? 0.5 : 1,
                  }}
                >
                  {ignored ? "·" : ""}
                </button>
              );
            }),
          )}
        </div>
      </div>
      <div className="row small faint" style={{ gap: 12, marginTop: 4, flexWrap: "wrap" }}>
        <span>rows = examples ({heat.length}), columns = sequence positions (0…{L - 1})</span>
        <span>max |smoothed NLL| displayed = {numText(maxAbs, 4)} nats</span>
        <span>shade = |loss| / max; ignored cells never receive loss</span>
      </div>
    </div>
  );
}

export function LossWorkbench() {
  const [lstate, setLstate] = useState<AnyRec | null>(null);
  const [corpusState, setCorpusState] = useState<AnyRec | null>(null);
  const [plans, setPlans] = useState<AnyRec[]>([]);
  const [planChoice, setPlanChoice] = useState("");
  const [planDetail, setPlanDetail] = useState<AnyRec | null>(null);
  const [datasetChoice, setDatasetChoice] = useState("");
  const [mode, setMode] = useState<"eval" | "train">("eval");
  const [smoothing, setSmoothing] = useState("0");
  const [dropoutProb, setDropoutProb] = useState("0.1");
  const [dropoutSeed, setDropoutSeed] = useState("7");
  const [includeGrad, setIncludeGrad] = useState(false);
  const [compareEval, setCompareEval] = useState(false);
  const [selected, setSelected] = useState<{ example: number; position: number } | null>(null);
  const [result, setResult] = useState<AnyRec | null>(null);
  const [baseResult, setBaseResult] = useState<AnyRec | null>(null);
  const [edited, setEdited] = useState(false);
  const [editLabel, setEditLabel] = useState("");
  const [editWeight, setEditWeight] = useState("");
  const [evalSplit, setEvalSplit] = useState("all");
  const [evalResult, setEvalResult] = useState<AnyRec | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const loadPlanDetail = useCallback(async (planId: string) => {
    if (!planId) { setPlanDetail(null); return; }
    try {
      const detail = await api.get<AnyRec>(`/batch/plans/${encodeURIComponent(planId)}`);
      setPlanDetail(detail);
      setSelected(null);
      setResult(null);
      setBaseResult(null);
      setEdited(false);
    } catch (e: any) {
      setError(errText(e));
    }
  }, []);

  const refresh = useCallback(async (preferPlan?: string) => {
    try {
      const [ls, cs] = await Promise.all([api.get<AnyRec>("/loss/state"), api.get<AnyRec>("/corpus/state")]);
      setLstate(ls);
      setCorpusState(cs);
      const nextPlans: AnyRec[] = ls?.plans || [];
      setPlans(nextPlans);
      const datasets: AnyRec[] = cs?.datasets || [];
      setDatasetChoice((cur) => {
        if (cur && datasets.some((d) => d.id === cur)) return cur;
        return datasets.find((d) => d.split_ready)?.id || datasets[0]?.id || "";
      });
      setPlanChoice((cur) => {
        const target = preferPlan || cur;
        if (target && nextPlans.some((p) => p.plan_id === target)) return target;
        return nextPlans[0]?.plan_id || "";
      });
    } catch (e: any) {
      setError(errText(e));
    }
  }, []);

  useEffect(() => {
    void (async () => {
      await refresh();
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (planChoice) void loadPlanDetail(planChoice);
    else setPlanDetail(null);
  }, [planChoice, loadPlanDetail]);

  const plansFromState: AnyRec[] = plans || [];
  const datasets: AnyRec[] = corpusState?.datasets || [];
  const chosenDataset = datasets.find((d) => d.id === datasetChoice) || null;
  const dropoutSupported = Boolean(lstate?.dropout?.supported);
  const selectedModel = lstate?.model || null;

  const parseCommon = (): AnyRec => {
    if (!planDetail) throw new Error("Select a fresh batch plan first (create one in the Training batches workbench above).");
    if (planDetail.stale || !planDetail.preview) throw new Error("Selected batch plan is stale/freshness failed; create a fresh plan.");
    const s = safeNum(smoothing);
    if (s === null || Number.isNaN(s) || s < 0 || s >= 1) throw new Error("smoothing must be a number in [0, 1).");
    const dp = safeNum(dropoutProb);
    const seed = Number(dropoutSeed);
    if (!Number.isInteger(seed) || seed < 0) throw new Error("dropout seed must be a non-negative integer.");
    if (mode === "train" && (dp === null || Number.isNaN(dp) || dp < 0 || dp >= 1)) throw new Error("dropout probability must be in [0, 1).");
    return {
      plan_id: planDetail.plan_id,
      expected_plan_revision: planDetail.revision,
      expected_binding_fingerprint: planDetail.binding_fingerprint,
      expected_model_revision: lstate?.binding?.model_revision ?? lstate?.model_revision,
      objective: "auto",
      mode,
      smoothing: s,
      dropout_prob: mode === "train" ? dp : undefined,
      dropout_seed: seed,
      include_gradients: includeGrad,
      compare_eval: mode === "train" ? compareEval : false,
    };
  };

  const runTrace = async (
    label: string,
    sel: { example: number; position: number } | null = selected,
    fx?: (body: AnyRec) => void,
  ) => {
    setBusy(label);
    setError(null);
    setNotice(null);
    try {
      const body: AnyRec = parseCommon();
      if (sel) body.selected = sel;
      if (fx) fx(body);
      const res = await api.post<AnyRec>("/loss/recompute", body);
      setResult(res);
      if (!(fx && (body.label_edits || body.weight_edits))) {
        setBaseResult(res);
        setEdited(false);
      }
      setSelected(res.selected?.example != null && res.selected?.position != null
        ? { example: Number(res.selected.example), position: Number(res.selected.position) }
        : sel);
      setEditLabel(res.selected?.label_raw != null ? String(res.selected.label_raw) : "");
      setEditWeight(res.selected?.weight != null ? String(res.selected.weight) : "");
      setNotice(`Trace bound to plan ${planDetail?.plan_id} rev ${planDetail?.revision}, binding ${shortHash(planDetail?.binding_fingerprint, 20)}, model rev ${res.model_revision ?? lstate?.binding?.model_revision}.`);
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  };

  const pickCell = (example: number, position: number) => {
    setSelected({ example, position });
    setEdited(false);
    void runTrace("trace", { example, position });
  };

  const recomputeCopy = async () => {
    const sel = result?.selected;
    if (!sel || sel.example == null || sel.position == null) {
      setError("Select an included target token first.");
      return;
    }
    const labelEdits: AnyRec[] = [];
    const weightEdits: AnyRec[] = [];
    const rawLabel = safeNum(editLabel);
    const baseLabelRaw = result?.selected?.label_raw;
    if (rawLabel !== null) {
      if (Number.isNaN(rawLabel) || !Number.isInteger(rawLabel)) {
        setError("label edit must be an integer token id or -100 to ignore.");
        return;
      }
      if (baseLabelRaw === null || baseLabelRaw === undefined || rawLabel !== Number(baseLabelRaw)) {
        labelEdits.push({ example: sel.example, position: sel.position, label: rawLabel });
      }
    }
    const rawWeight = safeNum(editWeight);
    if (rawWeight !== null) {
      if (Number.isNaN(rawWeight) || rawWeight < 0) {
        setError("weight edit must be a finite non-negative number.");
        return;
      }
      if (result?.selected?.weight == null || rawWeight !== Number(result.selected.weight)) {
        weightEdits.push({ example: sel.example, position: sel.position, weight: rawWeight });
      }
    }
    if (!labelEdits.length && !weightEdits.length) {
      setError("Change the label id or weight first (edits apply to an in-memory copy only).");
      return;
    }
    await runTrace("recompute", { example: sel.example, position: sel.position }, (body) => {
      body.label_edits = labelEdits;
      body.weight_edits = weightEdits;
    });
    setBaseResult((prev) => prev ?? result);
    setEdited(true);
  };

  const resetCopy = () => {
    if (!baseResult) return;
    setResult(baseResult);
    setEdited(false);
    const sel = baseResult.selected;
    setEditLabel(sel?.label_raw != null ? String(sel.label_raw) : "");
    setEditWeight(sel?.weight != null ? String(sel.weight) : "");
    setNotice("Restored the unedited trace copy of labels and weights.");
  };

  const runEvaluate = async () => {
    if (!datasetChoice) { setError("Choose a dataset with held-out evaluation rows."); return; }
    setBusy("evaluate");
    setError(null);
    setNotice(null);
    try {
      const s = safeNum(smoothing);
      if (s === null || Number.isNaN(s) || s < 0 || s >= 1) throw new Error("smoothing must be a number in [0, 1).");
      const body: AnyRec = {
        dataset_id: datasetChoice,
        expected_revision: chosenDataset?.revision,
        split: evalSplit,
        objective: "auto",
        mode: "eval",
        smoothing: s,
      };
      if (planDetail && !planDetail.stale) {
        body.plan_id = planDetail.plan_id;
        body.expected_plan_revision = planDetail.revision;
        body.expected_binding_fingerprint = planDetail.binding_fingerprint;
      }
      const res = await api.post<AnyRec>("/loss/evaluate", body);
      setEvalResult(res);
      setNotice(`Held-out evaluation used CorpusStore.evaluation_rows only (dataset rev ${res.evaluation?.dataset_revision}, fp ${shortHash(res.evaluation?.evaluation_rows_fingerprint, 20)}); no training RNG or batch cursor was advanced.`);
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  };

  const red = result?.reduction || null;
  const sel = result?.selected || null;
  const selExample = selected?.example ?? sel?.example ?? 0;
  const selectedExRow = result?.examples?.find((e: AnyRec) => Number(e.index) === Number(selExample)) || result?.examples?.[selExample] || null;
  const heat = result?.heatmap || [];
  const selPos = selected?.position;

  return (
    <div data-testid="loss-workbench">
      <Card
        title="Training loss: scalar reduction down to one target token"
        hint="stable logsumexp · selected target · NLL · smoothing · weights · auxiliary losses · edit labels/weights on a copy"
      >
        <p className="faint small" style={{ marginTop: 0 }}>
          Authoritative Python/PyTorch loss tracing over ticket 42&apos;s non-consuming batch preview. The scalar is reduced from per-token weighted cross-entropy, objective-specific masks, label smoothing and MoE auxiliary losses. Every example segment is forwarded in isolation (no cross-document attention or position leakage). Held-out evaluation reads <span className="mono">CorpusStore.evaluation_rows</span> only and never changes batch plan cursor/generators or training RNG.
        </p>
        {error && <ErrorBox error={error} />}
        {notice && <div className="pill ok" role="status" data-testid="loss-notice" style={{ display: "block", whiteSpace: "normal", marginTop: 6 }}>{notice}</div>}

        <div className="grid2" style={{ alignItems: "start", marginTop: 8 }}>
          <div className="col">
            <div className="grid2">
              <Field label="Batch plan (ticket 42, consumed read-only via preview)">
                <select className="input" aria-label="Loss batch plan" data-testid="loss-plan-select"
                  value={planChoice} onChange={(e) => setPlanChoice(e.target.value)}>
                  <option value="">— select a batch plan —</option>
                  {plansFromState.map((p) => (
                    <option key={p.plan_id} value={p.plan_id}>
                      {p.plan_id} · rev {p.revision} · {p.config_summary?.sequence_length}×{p.config_summary?.microbatch_size} · {p.tokenizer_source} · {shortHash(p.tokenizer_fingerprint, 12)}
                    </option>
                  ))}
                </select>
              </Field>
              <div className="col small" data-testid="loss-model-compat" style={{ gap: 4 }}>
                {lstate?.available ? (
                  <>
                    <span className="pill accent">{selectedModel?.architecture} · {selectedModel?.arch_mode}</span>
                    <span className="pill">objective: {selectedModel?.objective}</span>
                    <span className={`pill ${dropoutSupported ? "ok" : "warn"}`}>dropout {dropoutSupported ? "supported" : "eval only"}</span>
                    <span className="pill mono">model rev {lstate?.binding?.model_revision} · tok {shortHash(lstate?.binding?.tokenizer_fingerprint, 14)}</span>
                  </>
                ) : (
                  <span className="pill warn">no active model/tokenizer — load a model to trace loss</span>
                )}
              </div>
            </div>
            {planDetail && (
              <div className="small" data-testid="loss-binding" style={{ marginTop: 4, lineHeight: 1.6 }}>
                <span className="pill mono">plan {planDetail.plan_id}</span>{" "}
                <span className="pill">plan rev {planDetail.revision}</span>{" "}
                <span className={`pill ${planDetail.stale ? "warn" : "ok"}`}>{planDetail.stale ? "STALE" : "fresh"}</span>{" "}
                <span className="pill mono">binding {shortHash(planDetail.binding_fingerprint, 24)}</span>{" "}
                <span className="pill">rev {planDetail.preview?.plan_revision}</span> ·{" "}
                <span className="faint">dataset rev {planDetail.binding?.dataset?.dataset_revision} · rows {shortHash(planDetail.binding?.dataset?.train_rows_fingerprint, 16)} · tokenizer {planDetail.binding?.tokenizer?.source} {shortHash(planDetail.binding?.tokenizer?.fingerprint, 16)}</span>
              </div>
            )}
            {planDetail?.stale && (
              <div className="error" data-testid="loss-stale-banner" style={{ marginTop: 6 }}>
                Batch plan is stale ({JSON.stringify(planDetail.stale_reasons || [])}); create a fresh batch plan in the workbench above. Loss trace is blocked rather than showing stale attribution.
              </div>
            )}

            <div className="grid3" style={{ marginTop: 8 }}>
              <Field label="Run mode (dropout train vs eval)">
                <select className="input" aria-label="Loss mode" data-testid="loss-mode-select" value={mode}
                  onChange={(e) => setMode(e.target.value as "eval" | "train")}>
                  <option value="eval">eval — dropout disabled, no RNG</option>
                  <option value="train">train — seeded dropout</option>
                </select>
              </Field>
              <Field label="Label smoothing ε (0 = off)">
                <input className="input num" type="number" min={0} max={0.99} step={0.05} value={smoothing}
                  onChange={(e) => setSmoothing(e.target.value)} aria-label="Label smoothing" data-testid="loss-smoothing-input" />
              </Field>
              <div className="col" style={{ gap: 2 }}>
                <Check label="compute gradients (torch.autograd)" checked={includeGrad} onChange={setIncludeGrad} />
                {mode === "train" && <Check label="compare eval reference" checked={compareEval} onChange={setCompareEval} />}
              </div>
            </div>
            {mode === "train" && (
              <div className="grid2" style={{ marginTop: 4 }}>
                <Field label="Dropout probability">
                  <input className="input num" type="number" min={0} max={0.95} step={0.05} value={dropoutProb}
                    onChange={(e) => setDropoutProb(e.target.value)} aria-label="Dropout probability" data-testid="loss-dropout-prob-input" />
                </Field>
                <Field label="Dropout seed">
                  <input className="input num" type="number" min={0} value={dropoutSeed}
                    onChange={(e) => setDropoutSeed(e.target.value)} aria-label="Dropout seed" data-testid="loss-dropout-seed-input" />
                </Field>
              </div>
            )}
            <div className="row" style={{ flexWrap: "wrap", marginTop: 8 }}>
              <button type="button" className="btn primary" data-testid="loss-trace-button"
                disabled={!!busy || !planDetail || !!planDetail.stale}
                onClick={() => void runTrace("trace", selected)}>
                Trace loss
              </button>
              <Loading on={busy === "trace"} label="tracing loss…" />
              <button type="button" className="btn sm ghost" data-testid="loss-refresh-button" disabled={!!busy}
                onClick={() => void (async () => { await refresh(planChoice); if (planChoice) await loadPlanDetail(planChoice); })()}>
                Refresh plans & model
              </button>
              {result && <span className="faint small">trace ran in {result.timing?.seconds ?? "—"} s</span>}
            </div>
          </div>

          <div className="col">
            {result ? (
              <div data-testid="loss-reduction-panel">
                <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
                  <span className="pill accent" data-testid="loss-total">total {red?.total_loss_display ?? "—"} nats</span>
                  <span className="pill" data-testid="loss-main">main {red?.main_loss_display ?? "—"}</span>
                  <span className="pill" data-testid="loss-perplexity">perplexity {red?.perplexity_display ?? "—"}</span>
                  <span className="pill" data-testid="loss-effective-count">effective count {numText(red?.effective_count, 6)} ({intf(red?.active_count)} tokens)</span>
                  <span className="pill" data-testid="loss-denominator">denominator {numText(red?.denominator, 6)}</span>
                  {result.edits?.applied?.length > 0 && <span className="pill warn" data-testid="loss-copy-pill">edited copy · {result.edits.applied.length} edit(s)</span>}
                  {edited && baseResult && <span className="pill warn" data-testid="loss-edited-delta-pill">Δ total {numText((Number(red?.total_loss ?? 0) || 0) - (Number(baseResult.reduction?.total_loss ?? 0) || 0), 5)} nats · Δ effective {numText((Number(red?.effective_count ?? 0) || 0) - (Number(baseResult.reduction?.effective_count ?? 0) || 0), 5)}</span>}
                </div>
                <div className="small" style={{ marginTop: 6 }}>
                  <b>Formula:</b> <span className="mono">{red?.formula}</span>
                </div>
                <div className="scroll-x"><table className="t small" style={{ marginTop: 6 }} data-testid="loss-reduction-stages">
                  <thead><tr><th>stage</th><th>formula</th><th>value</th><th>display</th></tr></thead>
                  <tbody>
                    {(red?.stages || []).map((st: AnyRec, i: number) => (
                      <tr key={i} data-testid={`loss-stage-${st.stage}`}>
                        <td>{st.label}</td>
                        <td className="mono">{st.formula}</td>
                        <td className="num">{numText(st.value, 7)}</td>
                        <td className="num">{st.display}</td>
                      </tr>
                    ))}
                  </tbody>
                </table></div>
                <div className="row small" style={{ flexWrap: "wrap", gap: 6, marginTop: 6 }}>
                  <span className={`pill ${result.empty_batch?.is_empty ? "warn" : "ok"}`} data-testid="loss-empty-policy">
                    {result.empty_batch?.is_empty ? "EMPTY BATCH POLICY: null loss, no update" : "empty-batch policy: at least one token contributes"}
                  </span>
                  <span className={`pill ${red?.finite?.total_loss_finite ? "ok" : "warn"}`} data-testid="loss-finite-pill">
                    finite: {red?.finite?.total_loss_finite ? "yes" : "no"}
                  </span>
                  <span className="pill">auxiliary weighted {numText(red?.aux_loss_weighted, 6)}</span>
                  <span className="pill">u {numText(red?.aux_loss_unweighted, 6)}</span>
                </div>
                <div className="small" style={{ marginTop: 4 }} data-testid="loss-binding-echo">
                  bound: plan <span className="mono">{result.binding?.plan_id}</span> rev {result.binding?.plan_revision} · binding fp <span className="mono">{shortHash(result.binding?.binding_fingerprint, 22)}</span> · model rev {result.binding?.model_revision} · objective <b>{result.objective?.mode}</b> · source {result.binding?.kind} · batch #{result.batch?.batch_index ?? "eval"} · supervised count {intf(result.batch?.batch_supervised_count)} · batch effective budget {intf(result.batch?.batch_effective_token_budget)}
                </div>
                {(result.finite_warnings || []).length > 0 && (
                  <div data-testid="loss-warnings" style={{ marginTop: 6 }}>
                    {result.finite_warnings.map((w: AnyRec, i: number) => (
                      <div key={i} className={`pill ${w.severity === "error" ? "warn" : "warn"}`} style={{ display: "block", whiteSpace: "normal", marginBottom: 3 }}>
                        <b>{w.code}</b>: {w.message}
                      </div>
                    ))}
                  </div>
                )}
                {result.eval_comparison && (
                  <div className="small" data-testid="loss-eval-comparison" style={{ marginTop: 6, border: "1px solid var(--border)", borderRadius: 6, padding: 6 }}>
                    <b>Train vs eval comparison:</b> train dropout {result.eval_comparison.dropout_applied_in_train ? "on" : "off"} · eval dropout {String(result.eval_comparison.dropout_applied_in_eval)} · eval total {numText(result.eval_comparison.total_loss, 6)} · Δ(train−eval) {numText(result.eval_comparison.total_delta_train_minus_eval, 6)} · max token |Δ| {numText(result.eval_comparison.max_token_loss_abs_delta, 6)}
                  </div>
                )}
              </div>
            ) : (
              <p className="faint small">Select a fresh batch plan and press “Trace loss” to see the scalar reduction, binding and heatmap.</p>
            )}
          </div>
        </div>

        {result && (
          <>
            <Heatmap result={result} selected={selected} onSelect={pickCell} />

            <div className="grid2" style={{ marginTop: 12, alignItems: "start" }}>
              <div className="col">
                <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap" }}>
                  <span className="label" style={{ margin: 0 }}>Step through one target token reduction</span>
                  <span className="faint small" data-testid="loss-selected-loc">
                    {sel?.available ? `example ${sel.example} · position ${sel.position}${sel.auto_selected ? " (auto-selected)" : ""}` : "no selected token"}
                  </span>
                </div>
                {sel?.available ? (
                  <div data-testid="loss-selected-trace" className="small" style={{ marginTop: 6 }}>
                    <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
                      <span className="pill">input #{sel.input_id} “{visText(sel.input?.text)}”</span>
                      <span className="pill accent">target #{sel.label} “{visText(sel.target?.text)}”</span>
                      <span className="pill">role {sel.role} · seg {sel.segment_id} · pos id {sel.position_id}</span>
                      {sel.masked_input && <span className="pill warn">masked input token</span>}
                      {!sel.included && <span className="pill warn">not included ({sel.ignored_reason})</span>}
                    </div>
                    <div className="row" style={{ flexWrap: "wrap", gap: 6, marginTop: 6 }}>
                      <span className="pill">target logit {numText(sel.target_logit, 7)}</span>
                      <span className="pill">logsumexp {numText(sel.stable_logsumexp?.logsumexp, 7)}</span>
                      <span className="pill">max {numText(sel.stable_logsumexp?.max, 7)}</span>
                      <span className="pill">Σexp(z−m) {numText(sel.stable_logsumexp?.shifted_exp_sum, 7)}</span>
                      <span className="pill accent">NLL {numText(sel.nll, 7)}</span>
                      <span className="pill accent">smoothed NLL {numText(sel.smoothed_nll, 7)}</span>
                      <span className="pill">prob {numText(sel.target_probability, 6)} · entropy {numText(sel.entropy, 5)}</span>
                      <span className="pill">weight {numText(sel.weight, 6)}</span>
                      <span className="pill">contribution {numText(sel.weighted_contribution, 7)}</span>
                      <span className="pill">to mean {numText(sel.contribution_to_mean, 7)}</span>
                    </div>
                    <div className="mono small" style={{ marginTop: 4 }}>
                      {sel.stable_logsumexp?.formula} · {sel.smoothing?.formula} · ∂L/∂z: {sel.logit_gradient?.formula}
                    </div>
                    <div className="scroll-x"><table className="t small" style={{ marginTop: 6 }} data-testid="loss-selected-steps">
                      <thead><tr><th>#</th><th>step</th><th>formula</th><th>value</th><th>display</th></tr></thead>
                      <tbody>
                        {(sel.steps || []).map((st: AnyRec, i: number) => (
                          <tr key={i} data-testid={`loss-selected-step-${st.step}`}>
                            <td className="num">{i + 1}</td>
                            <td>{st.label}</td>
                            <td className="mono">{st.formula}</td>
                            <td className="num">{numText(st.value, 8)}</td>
                            <td className="mono">{st.display}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table></div>
                    <div className="grid2" style={{ marginTop: 6 }}>
                      <div>
                        <div className="label">Top logits / probabilities (derived display)</div>
                        <div className="scroll-x"><table className="t small" data-testid="loss-selected-top-logits">
                          <thead><tr><th>id</th><th>piece</th><th>text</th><th>logit</th><th>prob</th></tr></thead>
                          <tbody>
                            {(sel.top_logits || []).map((r: AnyRec) => (
                              <tr key={r.id}><td className="num">{r.id}</td><td className="mono">{visText(r.piece)}</td><td>{visText(r.text)}</td><td className="num">{numText(r.logit, 6)}</td><td className="num">{numText(r.prob, 5)}</td></tr>
                            ))}
                          </tbody>
                        </table></div>
                      </div>
                      <div>
                        <div className="label">Largest logit gradients ∂L/∂z_j</div>
                        <div className="scroll-x"><table className="t small" data-testid="loss-selected-logit-gradient">
                          <thead><tr><th>id</th><th>text</th><th>dL/dz</th><th>prob</th></tr></thead>
                          <tbody>
                            {(sel.logit_gradient?.top || []).map((r: AnyRec) => (
                              <tr key={r.id}><td className="num">{r.id}{r.is_target ? " ★" : ""}</td><td>{visText(r.text)}</td><td className="num">{numText(r.dlogit, 6)}</td><td className="num">{numText(r.prob, 5)}</td></tr>
                            ))}
                          </tbody>
                        </table></div>
                      </div>
                    </div>
                  </div>
                ) : (
                  <p className="faint small" data-testid="loss-selected-trace">{sel?.note || "Empty batch: no included target token to trace."}</p>
                )}
              </div>

              <div className="col">
                <div className="label">Edit labels and weights on a copy and recompute</div>
                <p className="faint small" style={{ marginTop: 2 }}>
                  Edits change only this in-memory copy; stored plan labels/weights and model weights are untouched. A valid edited label enables that real position (masked objective masks its input); weight 0 excludes a token from numerator and denominator and changes the effective count.
                </p>
                <div className="grid2">
                  <Field label="Label at selected position (-100 = ignore)">
                    <input className="input num" type="number" value={editLabel} data-testid="loss-label-input"
                      aria-label="Edited label" onChange={(e) => setEditLabel(e.target.value)} />
                  </Field>
                  <Field label="Token weight (≥ 0; 0 excludes)">
                    <input className="input num" type="number" min={0} step={0.25} value={editWeight} data-testid="loss-weight-input"
                      aria-label="Edited weight" onChange={(e) => setEditWeight(e.target.value)} />
                  </Field>
                </div>
                <div className="row" style={{ flexWrap: "wrap", marginTop: 4 }}>
                  <button type="button" className="btn primary" data-testid="loss-recompute-button" disabled={!!busy} onClick={() => void recomputeCopy()}>
                    Recompute edited copy
                  </button>
                  <Loading on={busy === "recompute"} label="recomputing…" />
                  <button type="button" className="btn sm ghost" data-testid="loss-reset-edits-button" disabled={!!busy || !edited} onClick={resetCopy}>
                    Restore unedited copy
                  </button>
                </div>
                {edited && baseResult && result && (
                  <div className="small" data-testid="loss-edit-delta" style={{ marginTop: 6 }}>
                    <b>Copy effect:</b> total {numText(baseResult.reduction?.total_loss, 6)} → {numText(result.reduction?.total_loss, 6)} nats;
                    effective count {numText(baseResult.reduction?.effective_count, 6)} → {numText(result.reduction?.effective_count, 6)} (Δ {numText((Number(result.reduction?.effective_count ?? 0) || 0) - (Number(baseResult.reduction?.effective_count ?? 0) || 0), 6)});
                    active tokens {intf(baseResult.reduction?.active_count)} → {intf(result.reduction?.active_count)}.
                  </div>
                )}
                {(result?.edits?.applied || []).length > 0 && (
                  <div className="scroll-x"><table className="t small" style={{ marginTop: 6 }} data-testid="loss-edits-applied">
                    <thead><tr><th>kind</th><th>example</th><th>pos</th><th>old</th><th>new</th></tr></thead>
                    <tbody>
                      {result.edits.applied.map((ed: AnyRec, i: number) => (
                        <tr key={i}>
                          <td>{ed.kind}</td><td className="num">{ed.example}</td><td className="num">{ed.position}</td>
                          <td className="mono">{ed.kind === "label" ? `${ed.old_label ?? "—"} (${ed.old_base_label})` : numText(ed.old_weight, 5)}</td>
                          <td className="mono">{ed.kind === "label" ? `${ed.new_label}` : numText(ed.new_weight, 5)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table></div>
                )}
                <div className="label" style={{ marginTop: 10 }}>Worst examples (weighted mean token loss, highest first)</div>
                <div className="scroll-x"><table className="t small" data-testid="loss-worst-examples">
                  <thead><tr><th>ex</th><th>rows</th><th>mean loss</th><th>effective</th><th>worst pos</th><th>worst token</th></tr></thead>
                  <tbody>
                    {(result?.worst_examples || []).map((w: AnyRec) => (
                      <tr key={w.index}>
                        <td className="num">{w.index}</td>
                        <td className="mono">{(w.row_ids || []).join(", ")}</td>
                        <td className="num">{numText(w.mean_loss, 6)}</td>
                        <td className="num">{numText(w.effective_count, 5)}</td>
                        <td className="num">{w.worst_position ?? "—"}</td>
                        <td className="num">{numText(w.worst_token_loss, 6)}</td>
                      </tr>
                    ))}
                    {(result?.worst_examples || []).length === 0 && <tr><td colSpan={6} className="faint">No included target tokens (empty-batch policy).</td></tr>}
                  </tbody>
                </table></div>
              </div>
            </div>

            <div style={{ marginTop: 10 }}>
              <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 6 }}>
                <span className="label" style={{ margin: 0 }}>Tokens for example {selExample} — label / mask / weight / loss</span>
                <span className="faint small">click a surveyed row to trace that position</span>
              </div>
              <div className="scroll-x" style={{ maxHeight: 260, overflowY: "auto", border: "1px solid var(--border)", borderRadius: 6, marginTop: 4 }}>
                <table className="t small" data-testid="loss-token-table">
                  <thead>
                    <tr><th>pos</th><th>input id / text</th><th>target label / text</th><th>role</th><th>seg</th><th>pos id</th><th>included</th><th>weight</th><th>NLL</th><th>smoothed</th><th>weighted</th><th>top prediction</th><th>ignored reason</th></tr>
                  </thead>
                  <tbody>
                    {(selectedExRow?.tokens || []).map((r: AnyRec) => (
                      <tr key={r.position}
                        data-testid={`loss-token-row-${r.position}`}
                        onClick={() => r.included && pickCell(Number(r.example), Number(r.position))}
                        style={{ cursor: r.included ? "pointer" : "default", background: sel?.example === r.example && sel?.position === r.position ? "var(--surface-2)" : undefined }}>
                        <td className="num">{r.position}</td>
                        <td className="mono">{r.input_id}{r.masked_input ? " (mask)" : ""} · {visText(r.input_text || r.input_piece)}</td>
                        <td className="mono">{r.label == null ? "— (-100)" : `${r.label} · ${visText(r.label_text || r.label_piece)}`}</td>
                        <td><span className={rolePill(r.role)}>{r.role}</span></td>
                        <td className="num">{r.segment_id}</td>
                        <td className="num">{r.position_id}</td>
                        <td>{r.included ? <b className="pill ok">included</b> : <span className="pill ghost">excluded</span>}</td>
                        <td className="num">{numText(r.weight, 5)}</td>
                        <td className="num">{numText(r.nll, 6)}</td>
                        <td className="num">{numText(r.smoothed_nll, 6)}</td>
                        <td className="num">{numText(r.weighted_contribution, 6)}</td>
                        <td className="mono">{r.top_prediction ? `${r.top_prediction.id} · ${visText(r.top_prediction.text)} (${numText(r.top_prediction.prob, 4)})` : "—"}</td>
                        <td className="mono">{r.included ? "—" : r.ignored_reason}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="grid2" style={{ marginTop: 12, alignItems: "start" }}>
              <div className="col" data-testid="loss-dropout-panel">
                <div className="label">Train vs eval · dropout seed and masks</div>
                <div className="row small" style={{ flexWrap: "wrap", gap: 6, marginTop: 4 }}>
                  <span className={`pill ${result.dropout?.applied ? "warn" : "ok"}`} data-testid="loss-dropout-status">
                    {result.dropout?.applied ? "train: dropout applied" : `${result.dropout?.mode || "eval"}: dropout disabled`}
                  </span>
                  <span className="pill" data-testid="loss-dropout-prob">prob {numText(result.dropout?.prob, 4)}</span>
                  <span className="pill" data-testid="loss-dropout-seed">seed {result.dropout?.seed}</span>
                  <span className="pill">sites {(result.dropout?.sites || []).length}</span>
                </div>
                <p className="faint small" style={{ marginTop: 4 }}>{result.dropout?.mask_note}</p>
                {(result.dropout?.sites || []).length > 0 && (
                  <>
                    <div className="scroll-x"><table className="t small" data-testid="loss-dropout-sites">
                      <thead><tr><th>site</th><th>layer/stream</th><th>forward seed/stream</th><th>shape</th><th>kept / total</th><th>scale</th></tr></thead>
                      <tbody>
                        {result.dropout.sites.slice(0, 16).map((s: AnyRec, i: number) => (
                          <tr key={i}>
                            <td className="mono">{s.site}</td>
                            <td className="num">{s.layer} / {s.sequence_forward ?? "—"}</td>
                            <td className="mono">{s.seed} / {s.stream}</td>
                            <td className="mono">{(s.shape || []).join("×")}</td>
                            <td className="num">{intf(s.kept)} / {intf(s.total)}</td>
                            <td className="num">{numText(s.scale, 4)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table></div>
                    {(() => {
                      const s0 = result.dropout.sites.find((s: AnyRec) => Array.isArray(s.first_token_mask_preview)) || result.dropout.sites[0];
                      const preview: boolean[] = s0?.first_token_mask_preview || [];
                      if (!preview.length) return null;
                      return (
                        <div style={{ marginTop: 6 }} data-testid="loss-dropout-mask-preview">
                          <div className="small faint">Mask preview for {s0.site} (first token, first {preview.length} of {s0.first_token_mask_dims} hidden dims): kept=1, dropped=0</div>
                          <div className="scroll-x" style={{ marginTop: 3 }}>
                            <div style={{ display: "grid", gridTemplateColumns: `repeat(${preview.length}, 6px)`, gap: 1, width: "max-content" }}>
                              {preview.map((b, i) => (
                                <div key={i} title={`dim ${i}: ${b ? "kept" : "dropped"}`}
                                  style={{ width: 6, height: 6, borderRadius: 1, background: b ? "var(--accent)" : "var(--surface-2)", opacity: b ? 0.9 : 0.6 }} />
                              ))}
                            </div>
                          </div>
                        </div>
                      );
                    })()}
                  </>
                )}
              </div>

              <div className="col">
                <div className="label">Auxiliary losses, gradients and finite warnings</div>
                <div className="small" style={{ marginTop: 4 }} data-testid="loss-aux-panel">
                  <span className="pill">MoE available: {String(Boolean(result.auxiliary?.available))}</span>{" "}
                  <span className="pill">layers detected: {intf(result.auxiliary?.layers_detected)}</span>{" "}
                  <span className="pill">raw unweighted sum {numText(result.auxiliary?.raw_unweighted_sum, 6)}</span>{" "}
                  <span className="pill">weighted sum {numText(result.auxiliary?.weighted_sum, 6)}</span>
                  <div className="faint" style={{ marginTop: 3 }}>{result.auxiliary?.note}</div>
                </div>
                {result.gradients && (
                  <div className="small" style={{ marginTop: 6 }} data-testid="loss-gradients-panel">
                    {result.gradients.computed ? (
                      <>
                        <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
                          <span className={`pill ${result.gradients.all_finite ? "ok" : "warn"}`}>gradients all finite: {String(result.gradients.all_finite)}</span>
                          <span className="pill">total norm {numText(result.gradients.total_norm, 6)}</span>
                          <span className="pill">{intf(result.gradients.tensor_count)} tensors · {intf(result.gradients.total_numel)} params</span>
                        </div>
                        <div className="scroll-x"><table className="t small" style={{ marginTop: 4 }}>
                          <thead><tr><th>tensor</th><th>shape</th><th>used</th><th>finite</th><th>norm</th><th>max |g|</th></tr></thead>
                          <tbody>
                            {(result.gradients.tensors || []).slice(0, 12).map((t: AnyRec) => (
                              <tr key={t.name}><td className="mono">{t.name}</td><td className="mono">{(t.shape || []).join("×")}</td><td>{String(t.used)}</td><td>{String(t.finite)}</td><td className="num">{numText(t.norm, 6)}</td><td className="num">{numText(t.max_abs, 6)}</td></tr>
                            ))}
                          </tbody>
                        </table></div>
                        <div className="faint" style={{ marginTop: 2 }}>{result.gradients.note}</div>
                      </>
                    ) : (
                      <div className="pill warn">gradients not computed: {result.gradients.reason || result.gradients.error || "unavailable"}</div>
                    )}
                  </div>
                )}
                {result.finite_warnings?.length > 0 && (
                  <div className="small" style={{ marginTop: 6 }}>
                    {result.finite_warnings.map((w: AnyRec, i: number) => (
                      <div key={i} className="pill warn" style={{ display: "block", whiteSpace: "normal", marginBottom: 3 }}>{w.code}: {w.message}</div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </>
        )}

        <hr style={{ border: 0, borderTop: "1px solid var(--border)", margin: "14px 0 10px" }} />
        <div data-testid="loss-heldout-panel">
          <div className="label">Held-out evaluation: validation/test rows only (never train rows; consumes no training RNG)</div>
          <p className="faint small" style={{ marginTop: 2 }}>
            Reads <span className="mono">CorpusStore.evaluation_rows</span> deterministically (validation/test split, leakage-checked). It does not call batch <span className="mono">step</span>, does not mutate sampler/generator state and advances no training RNG. Uses the selected plan&apos;s config/tokenizer binding when available.
          </p>
          <div className="row" style={{ flexWrap: "wrap", gap: 8, marginTop: 4 }}>
            <Field label="Held-out corpus dataset">
              <select className="input" aria-label="Held-out dataset" data-testid="loss-eval-dataset-select"
                value={datasetChoice} onChange={(e) => setDatasetChoice(e.target.value)}>
                {datasets.length === 0 && <option value="">— no datasets —</option>}
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>{d.name} · rev {d.revision}{d.split_ready ? " · split ready" : " · split missing/stale"}</option>
                ))}
              </select>
            </Field>
            <Field label="Split">
              <select className="input" aria-label="Held-out split" data-testid="loss-eval-split-select"
                value={evalSplit} onChange={(e) => setEvalSplit(e.target.value)}>
                <option value="all">all held-out (validation + test)</option>
                <option value="validation">validation</option>
                <option value="test">test</option>
              </select>
            </Field>
            <div className="row" style={{ alignItems: "flex-end", gap: 6 }}>
              <button type="button" className="btn" data-testid="loss-eval-button" disabled={!!busy || !datasetChoice} onClick={() => void runEvaluate()}>
                Evaluate held-out
              </button>
              <Loading on={busy === "evaluate"} label="evaluating held-out…" />
            </div>
          </div>
          {evalResult && (
            <div className="small" data-testid="loss-eval-result" style={{ marginTop: 8 }}>
              <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
                <span className="pill accent">held-out total {evalResult.reduction?.total_loss_display ?? "—"} nats</span>
                <span className="pill">main {evalResult.reduction?.main_loss_display ?? "—"}</span>
                <span className="pill">perplexity {evalResult.reduction?.perplexity_display ?? "—"}</span>
                <span className="pill">effective count {numText(evalResult.reduction?.effective_count, 6)}</span>
                <span className="pill">examples {intf(evalResult.evaluation?.examples)} · rows read {intf(evalResult.evaluation?.rows_read)}</span>
                <span className="pill ok">training RNG untouched: {String(evalResult.evaluation?.training_rng_untouched)}</span>
              </div>
              <div className="mono" style={{ marginTop: 4 }}>
                dataset {evalResult.evaluation?.dataset_id} rev {evalResult.evaluation?.dataset_revision} · split {evalResult.evaluation?.split} · evaluation_rows_fingerprint {shortHash(evalResult.evaluation?.evaluation_rows_fingerprint, 30)} · objective {evalResult.objective?.mode} · model rev {evalResult.binding?.model_revision} · tokenizer {shortHash(evalResult.binding?.tokenizer_fingerprint, 18)}
              </div>
              <div className="faint" style={{ marginTop: 2 }}>{evalResult.evaluation?.uses} · {evalResult.evaluation?.note}</div>
            </div>
          )}
        </div>
        <p className="faint small" style={{ marginTop: 10 }}>
          Labels: authoritative — logits, stable logsumexp, NLL, smoothing, weights, objective masks, auxiliary terms, reductions and gradients are computed in Python/PyTorch. Derived displays — token text/pieces, top logits, top gradient entries, worst-example ranking and formatted numbers. Sampled — train-mode dropout masks use a local seeded generator and are captured per site; eval mode applies no dropout and consumes no RNG.
        </p>
      </Card>
    </div>
  );
}
