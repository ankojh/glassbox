import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import { trainingDataChanged, useTrainingLists } from "../data/changed";
import { api } from "../api";
import { Card, ErrorBox, Field, Loading } from "../components/ui";
import { useLab, type ViewportScope } from "../store";
import { BackwardGradientVolume3D, type GradientVolumeCell } from "../three/BackwardGradientVolume3D";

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

function intText(v: any): string {
  const n = Number(v);
  return Number.isFinite(n) ? Math.round(n).toLocaleString() : "—";
}

function safeNum(raw: string): number | null {
  const t = raw.trim();
  if (t === "") return null;
  const n = Number(t);
  return Number.isFinite(n) ? n : NaN;
}

function SignedValues({ summary, testid }: { summary: AnyRec | null | undefined; testid?: string }) {
  const vals: (number | null)[] = summary?.values || [];
  const idx: number[] = summary?.value_indices || [];
  if (!vals.length) return <span className="faint small">no values preview</span>;
  const maxAbs = Math.max(1e-12, ...vals.map((v) => (typeof v === "number" ? Math.abs(v) : 0)));
  return (
    <div data-testid={testid} style={{ display: "flex", flexWrap: "wrap", gap: 3, marginTop: 4 }}>
      {vals.slice(0, 24).map((v, i) => {
        const a = typeof v === "number" ? Math.abs(v) / maxAbs : 0;
        const bg = v === null || v === undefined
          ? "var(--surface-2)"
          : v > 0
            ? `rgba(52, 168, 83, ${(0.14 + 0.72 * a).toFixed(3)})`
            : v < 0
              ? `rgba(214, 69, 69, ${(0.14 + 0.72 * a).toFixed(3)})`
              : "var(--surface-2)";
        return (
          <span
            key={i}
            title={`flat index ${idx[i]}: ${v === null || v === undefined ? "non-finite" : numText(v, 7)}`}
            style={{
              fontFamily: "monospace", fontSize: 10, padding: "2px 4px", borderRadius: 3,
              background: bg, border: "1px solid var(--border)", minWidth: 42, textAlign: "right",
            }}
          >
            {v === null || v === undefined ? "—" : numText(v, 5)}
          </span>
        );
      })}
      <span className="faint small" style={{ marginLeft: 4 }}>
        {summary?.preview_complete ? "all elements" : `sampled ${vals.length}/${summary?.numel ?? "?"}`}
      </span>
    </div>
  );
}

function StatRow({ summary }: { summary: AnyRec | null | undefined }) {
  if (!summary) return <span className="faint small">—</span>;
  return (
    <span className="small mono">
      L2 {numText(summary.l2, 5)} · signed {numText(summary.signed_sum, 5)} · L1 {numText(summary.l1, 5)} · max |·| {numText(summary.max_abs, 5)} · +{intText(summary.positive_count)}/−{intText(summary.negative_count)}
      {summary.finite === false && <span className="pill warn" style={{ marginLeft: 6 }}>non-finite</span>}
    </span>
  );
}

function StepBlock({ title, children, testid }: { title: string; children: ReactNode; testid?: string }) {
  return (
    <div data-testid={testid} style={{ border: "1px solid var(--border)", borderRadius: 6, padding: 8, marginTop: 8, background: "var(--surface-2)" }}>
      <div className="label" style={{ marginTop: 0 }}>{title}</div>
      {children}
    </div>
  );
}

export function BackwardWorkbench() {
  const [env, setEnv] = useState<AnyRec | null>(null);
  const [planChoice, setPlanChoice] = useState("");
  const [planDetail, setPlanDetail] = useState<AnyRec | null>(null);
  const [mode, setMode] = useState<"eval" | "train">("eval");
  const [smoothing, setSmoothing] = useState("0");
  const [dropoutProb, setDropoutProb] = useState("0.1");
  const [dropoutSeed, setDropoutSeed] = useState("7");
  const [paramScope, setParamScope] = useState("all");
  const [paramLayer, setParamLayer] = useState("0");
  const [frozenInput, setFrozenInput] = useState("");
  const [session, setSession] = useState<AnyRec | null>(null);
  const [graph, setGraph] = useState<AnyRec[]>([]);
  const [results, setResults] = useState<AnyRec[]>([]);
  const [selectedStep, setSelectedStep] = useState<number | null>(null);
  const [selectedLayer, setSelectedLayer] = useState<number | null>(null);
  const [filterTag, setFilterTag] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [editScope, setEditScope] = useState<"pre_accumulation" | "post_accumulation">("pre_accumulation");
  const [editOp, setEditOp] = useState("scale");
  const [editValue, setEditValue] = useState("0.5");
  const [editParam, setEditParam] = useState("");
  const [editIndex, setEditIndex] = useState("");
  const [preview, setPreview] = useState<AnyRec | null>(null);
  const [lastEdit, setLastEdit] = useState<AnyRec | null>(null);
  const [volumeSelected, setVolumeSelected] = useState<GradientVolumeCell | null>(null);
  const theme = useLab((s) => s.theme);

  const refresh = useCallback(async () => {
    try {
      const st = await api.get<AnyRec>("/backward/state");
      setEnv(st);
      const plans: AnyRec[] = st?.plans || [];
      setPlanChoice((cur) => {
        if (cur && plans.some((p) => p.plan_id === cur)) return cur;
        return plans.find((p) => !p.stale && p.preview)?.plan_id || plans[0]?.plan_id || "";
      });
    } catch (e: any) {
      setError(errText(e));
    }
  }, []);

  useTrainingLists(refresh);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      if (!planChoice) { setPlanDetail(null); return; }
      try {
        const detail = await api.get<AnyRec>(`/batch/plans/${encodeURIComponent(planChoice)}`);
        if (!cancelled) setPlanDetail(detail);
      } catch (e: any) {
        if (!cancelled) { setPlanDetail(null); setError(errText(e)); }
      }
    })();
    return () => { cancelled = true; };
  }, [planChoice]);

  const plans: AnyRec[] = env?.plans || [];
  const chosenPlan = planDetail && planDetail.plan_id === planChoice ? planDetail : null;
  const supported = Boolean(env?.supported) && Boolean(env?.available);
  const scopeInfo = (env?.gradient_scopes || []).find((s: AnyRec) => s.scope === paramScope);
  const layerInfo = paramScope.startsWith("layer") ? (env?.gradient_scopes || []).find((s: AnyRec) => s.scope === "layer")?.layers?.find((l: AnyRec) => Number(l.layer) === Number(paramLayer)) : null;
  const memoryEstimate = layerInfo || scopeInfo;

  const applySessionFromResponse = useCallback((res: AnyRec) => {
    const next = res?.session || res;
    if (next) {
      setSession(next);
      setLastEdit(null);
      if (next.params_summary) {
        const tracked = (next.params_summary || []).find((g: AnyRec) => g.tracked && !g.frozen);
        setEditParam((cur) => {
          if (cur && (next.params_summary || []).some((g: AnyRec) => g.param === cur && g.tracked && !g.frozen)) return cur;
          return tracked?.param || "";
        });
      }
    }
  }, []);

  const start = async () => {
    if (!chosenPlan) { setError("Select a fresh batch plan first (create one in the Training batches workbench above)."); return; }
    if (chosenPlan.stale || !chosenPlan.preview) { setError("Selected batch plan is stale; create a fresh plan."); return; }
    const s = safeNum(smoothing);
    if (s === null || Number.isNaN(s) || s < 0 || s >= 1) { setError("smoothing must be a finite number in [0, 1)."); return; }
    const dp = safeNum(dropoutProb);
    const seed = Number(dropoutSeed);
    if (!Number.isInteger(seed) || seed < 0) { setError("dropout seed must be a non-negative integer."); return; }
    if (mode === "train" && (dp === null || Number.isNaN(dp) || dp < 0 || dp >= 1)) { setError("dropout probability must be in [0, 1)."); return; }
    const ly = Number(paramLayer);
    if (paramScope.startsWith("layer") && (!Number.isInteger(ly) || ly < 0)) { setError("param layer must be a non-negative integer."); return; }
    setBusy("start"); setError(null); setNotice(null); setPreview(null); setLastEdit(null);
    try {
      const body: AnyRec = {
        plan_id: chosenPlan.plan_id,
        expected_plan_revision: chosenPlan.revision,
        expected_binding_fingerprint: chosenPlan.binding_fingerprint,
        expected_model_revision: env?.binding?.model_revision ?? env?.model_revision,
        objective: "causal",
        mode,
        smoothing: s,
        dropout_seed: seed,
        param_scope: paramScope,
      };
      if (mode === "train") body.dropout_prob = dp;
      if (paramScope.startsWith("layer")) body.param_layer = ly;
      const frozen = frozenInput.split(",").map((x) => x.trim()).filter(Boolean);
      if (frozen.length) body.frozen_params = frozen;
      const res = await api.post<AnyRec>("/backward/start", body);
      setSession(res);
      setGraph(res.graph || []);
      setResults([]);
      setSelectedStep(null);
      setSelectedLayer(null);
      setFilterTag(null);
      setVolumeSelected(null);
      const tracked = (res.params_summary || []).find((g: AnyRec) => g.tracked && !g.frozen);
      setEditParam(tracked?.param || "");
      setNotice(`Started paused real reverse trace ${res.trace_id}. ${res.progress?.total_steps ?? "?"} reverse boundaries; no optimizer update is ever applied and live weights are unchanged.`);
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  };

  const doStep = async (count: number) => {
    if (!session?.trace_id) return;
    if (session.status !== "paused") return;
    const n = Math.max(1, Math.min(Number(count) || 1, Number(session.progress?.total_steps || 1)));
    setBusy(count > 1 ? "run" : "step"); setError(null); setNotice(null);
    try {
      const res = await api.post<AnyRec>("/backward/step", { trace_id: session.trace_id, count: n });
      trainingDataChanged(); // The optimizer continues from a finished trace.
      const newResults: AnyRec[] = res.results || [];
      if (newResults.length) {
        setResults((prev) => {
          const merged = [...prev, ...newResults];
          // a rollback may rewind steps; keep by step_id map in order
          const byStep = new Map<number, AnyRec>();
          for (const r of merged) byStep.set(Number(r.step_id), r);
          return Array.from(byStep.values()).sort((a, b) => Number(a.step_id) - Number(b.step_id));
        });
        const last = newResults[newResults.length - 1];
        setSelectedStep(Number(last.step_id));
        if (Number(last.node?.source_layer) >= 0) setSelectedLayer(Number(last.node.source_layer));
      }
      applySessionFromResponse(res);
      setNotice(newResults.length
        ? `Executed ${newResults.length} local VJP boundary step(s); status ${res.status}. ${res.status === "completed" ? "Gradients are accumulated; no optimizer was invoked." : "Paused at the next boundary."}`
        : `Trace status ${res.status}; no further boundary executed.`);
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  };

  const cancelTrace = async () => {
    if (!session?.trace_id) return;
    setBusy("cancel"); setError(null); setNotice(null);
    try {
      const res = await api.post<AnyRec>("/backward/cancel", { trace_id: session.trace_id, reason: "user_cancel" });
      applySessionFromResponse(res);
      setResults([]);
      setSelectedStep(null);
      setPreview(null);
      setLastEdit(null);
      setVolumeSelected(null);
      setNotice("Trace cancelled: graph, adjoints, gradient buffers and edit snapshots were released. Live weights and RNG were never modified.");
      void refresh();
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  };

  const editRequestBody = (): AnyRec | null => {
    if (!session?.trace_id) return null;
    const val = editOp === "zero" ? 0 : safeNum(editValue);
    if (editOp !== "zero" && (val === null || Number.isNaN(val))) {
      setError("edit value must be a finite number.");
      return null;
    }
    const body: AnyRec = {
      trace_id: session.trace_id,
      scope: editScope,
      operation: editOp,
      value: editOp === "zero" ? 0 : val,
    };
    if (editScope === "pre_accumulation") {
      if (!session.next_boundary) { setError("No pending reverse boundary to edit; the trace is not paused before a step."); return null; }
      body.boundary_id = session.next_boundary.id;
    } else {
      if (!editParam) { setError("Select a tracked, non-frozen parameter for a post-accumulation edit."); return null; }
      body.param = editParam;
    }
    if (editIndex.trim() !== "") {
      const idx = Number(editIndex);
      if (!Number.isInteger(idx) || idx < 0) { setError("flat index must be a non-negative integer."); return null; }
      body.region = { kind: "index", flat: idx };
    }
    return body;
  };

  const previewEdit = async () => {
    const body = editRequestBody();
    if (!body) return;
    setBusy("preview"); setError(null); setNotice(null);
    try {
      const res = await api.post<AnyRec>("/backward/edit/preview", body);
      setPreview(res);
      setNotice("Edit preview computed on a panel-mode copy; session buffers and live weights were not modified.");
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  };

  const applyEdit = async () => {
    const body = editRequestBody();
    if (!body) return;
    setBusy("apply"); setError(null); setNotice(null);
    try {
      const res = await api.post<AnyRec>("/backward/edit/apply", body);
      applySessionFromResponse(res);
      setLastEdit(res.edit || null);
      setPreview(null);
      setNotice(res.note || "Edit applied to session buffers only; weights unchanged.");
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  };

  const rollbackEdit = async () => {
    if (!session?.trace_id) return;
    const latest = (session.edits || []).slice(-1)[0];
    if (!latest) { setError("No active gradient edit to roll back."); return; }
    setBusy("rollback"); setError(null); setNotice(null);
    try {
      const res = await api.post<AnyRec>("/backward/edit/rollback", { trace_id: session.trace_id, edit_id: latest.edit_id });
      applySessionFromResponse(res);
      const nextLen = Number(res.session?.step_count ?? 0);
      setResults((prev) => prev.slice(0, nextLen));
      setPreview(null);
      setNotice(`Rolled back edit ${latest.edit_id}; rewound ${res.rewound_steps ?? 0} reverse step(s). Current status ${res.status}. Live weights unchanged.`);
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  };

  const cancelEdit = async () => {
    if (!session?.trace_id) return;
    setBusy("cancel-edit"); setError(null); setNotice(null);
    try {
      const res = await api.post<AnyRec>("/backward/edit/cancel", { trace_id: session.trace_id });
      applySessionFromResponse(res);
      setPreview(null);
      setNotice("Latest pending pre-accumulation edit discarded (dynamic state restored).");
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  };

  const selectedResult = useMemo(() => {
    if (!results.length) return session?.latest_step || null;
    if (selectedStep === null) return results[results.length - 1];
    return results.find((r) => Number(r.step_id) === Number(selectedStep)) || results[results.length - 1];
  }, [results, selectedStep, session]);

  const resultByNode = useMemo(() => {
    const m = new Map<number, AnyRec>();
    for (const r of results) m.set(Number(r.node?.id), r);
    return m;
  }, [results]);

  const filteredGraph = useMemo(() => {
    if (!filterTag) return graph;
    return graph.filter((n) => (n.tags || []).includes(filterTag) || n.category === filterTag);
  }, [graph, filterTag]);

  const layers: AnyRec[] = session?.layers || [];
  const maxLayerNorm = useMemo(() => {
    let m = 0;
    for (const l of layers) if (typeof l.grad_norm === "number") m = Math.max(m, l.grad_norm);
    return m || 1;
  }, [layers]);

  const warnings: AnyRec[] = session?.warnings || [];
  const selectedLayerObj = selectedLayer === null ? null : layers.find((l) => Number(l.layer) === Number(selectedLayer)) || null;
  const trackedParams = (session?.params_summary || []).filter((g: AnyRec) => g.tracked && !g.frozen);
  const frozenParams = (session?.params_summary || []).filter((g: AnyRec) => g.frozen);
  const sharedParams = (session?.inspection_index?.shared_weights || []);
  const editStack: AnyRec[] = session?.edits || [];

  const selectResult = (r: AnyRec) => {
    setSelectedStep(Number(r.step_id));
    const l = Number(r.node?.source_layer);
    if (Number.isFinite(l) && l >= 0) setSelectedLayer(l);
    setVolumeSelected((cur) => (cur && cur.step_id === Number(r.step_id) ? cur : null));
  };

  const selectGraphNode = (n: AnyRec) => {
    const r = resultByNode.get(Number(n.id));
    if (r) { selectResult(r); return; }
    setSelectedLayer(Number(n.source_layer) >= 0 ? Number(n.source_layer) : null);
  };

  const selectVolumeCell = (cell: GradientVolumeCell | null) => {
    if (!cell) {
      setVolumeSelected(null);
      return;
    }
    setVolumeSelected(cell);
    setSelectedStep(Number(cell.step_id));
    if (Number.isFinite(cell.source_layer)) setSelectedLayer(Number(cell.source_layer));
  };

  const gradientVolume = session?.gradient_volume || null;
  const volumeRowsComputed = Number(gradientVolume?.totals?.rows_computed ?? 0);
  const volumeRowsPlanned = Number(gradientVolume?.totals?.rows_planned ?? gradientVolume?.axes?.reverse_boundary?.planned_rows ?? 0);
  const vAxes = gradientVolume?.axes || {};
  const vTokenAxis = vAxes.token || {};
  const vChannelAxis = vAxes.channel || {};
  const vRowAxis = vAxes.reverse_boundary || {};
  const vTotals = gradientVolume?.totals || {};
  const vLabels = gradientVolume?.labels || {};
  const volumeScope = useMemo<ViewportScope>(() => ({
    run_id: String(gradientVolume?.bound_to?.trace_id ?? session?.trace_id ?? "backward"),
    branch: 0,
    revision: Number(session?.revision ?? 0),
    model_version: Number(session?.binding?.model_revision ?? gradientVolume?.bound_to?.model_revision ?? 0),
    sequence: String(gradientVolume?.bound_to?.binding_fingerprint ?? session?.binding?.binding_fingerprint ?? "backward"),
  }), [
    gradientVolume?.bound_to?.trace_id, gradientVolume?.bound_to?.model_revision,
    gradientVolume?.bound_to?.binding_fingerprint, session?.trace_id, session?.revision,
    session?.binding?.model_revision, session?.binding?.binding_fingerprint,
  ]);

  return (
    <Card
      title="Backward pass · real reverse computation"
      info="gradient"
      hint="pausable local VJPs · no optimizer · live weights never mutated"
    >
      <div data-testid="backward-workbench">
        <p className="small" style={{ marginTop: 0 }}>
          Follow the chain rule from the scalar loss back to weights before anything updates. Every reverse step executes one real local VJP from saved forward values and the accumulated upstream adjoint (not a recorded animation). The loss is reused from ticket 43&apos;s <span className="mono">compute_loss_bundle</span>; the live model, its <span className="mono">requires_grad</span> flags, <span className="mono">.grad</span> buffers and RNG are never modified, and no optimizer update is ever applied.
        </p>

        {!supported && (
          <div className="pill warn" data-testid="backward-unsupported">
            {env?.available === false
              ? `Backward trace unavailable: ${env?.reason || env?.error?.message || "load a model and batch plan"}`
              : `Bounded backward boundaries are available for the dense decoder glassbox Model only${env?.supported_reason ? ` (${env.supported_reason})` : ""}.`}
          </div>
        )}

        <div className="grid2" style={{ gap: 12 }}>
          <div>
            <div className="label">Trace setup (bound to active plan/model revision)</div>
            <div className="row" style={{ flexWrap: "wrap", gap: 8, marginTop: 4 }}>
              <Field label="Batch plan">
                <select
                  className="input"
                  aria-label="Backward batch plan"
                  data-testid="backward-plan-select"
                  value={planChoice}
                  onChange={(e) => setPlanChoice(e.target.value)}
                >
                  {plans.length === 0 && <option value="">— no batch plans (create one above) —</option>}
                  {plans.map((p) => (
                    <option key={p.plan_id} value={p.plan_id}>
                      {p.plan_id} · rev {p.revision}{p.stale ? " · STALE" : ""}{p.tokenizer_matches_active === false ? " · tokenizer mismatch" : ""}
                    </option>
                  ))}
                </select>
              </Field>
              <Field label="Mode">
                <select className="input" aria-label="Backward mode" data-testid="backward-mode-select" value={mode} onChange={(e) => setMode(e.target.value as "eval" | "train")}>
                  <option value="eval">eval (dropout off, no RNG)</option>
                  <option value="train">train (seeded local dropout)</option>
                </select>
              </Field>
              <Field label="Smoothing ε">
                <input className="input mono" aria-label="Backward smoothing" data-testid="backward-smoothing-input" style={{ width: 72 }} value={smoothing} onChange={(e) => setSmoothing(e.target.value)} />
              </Field>
              {mode === "train" && (
                <>
                  <Field label="Dropout p">
                    <input className="input mono" aria-label="Backward dropout probability" style={{ width: 64 }} value={dropoutProb} onChange={(e) => setDropoutProb(e.target.value)} />
                  </Field>
                  <Field label="Dropout seed">
                    <input className="input mono" aria-label="Backward dropout seed" style={{ width: 72 }} value={dropoutSeed} onChange={(e) => setDropoutSeed(e.target.value)} />
                  </Field>
                </>
              )}
            </div>
            <div className="row" style={{ flexWrap: "wrap", gap: 8, marginTop: 6 }}>
              <Field label="Gradient scope (bounded buffer)">
                <select className="input" aria-label="Backward gradient scope" data-testid="backward-scope-select" value={paramScope} onChange={(e) => setParamScope(e.target.value)}>
                  <option value="all">all parameters</option>
                  <option value="embedding">embedding table(s)</option>
                  <option value="attention">all attention</option>
                  <option value="mlp">all MLPs</option>
                  <option value="norms">norm gains/biases</option>
                  <option value="layer">one whole layer</option>
                  <option value="layer_mlp">one layer&apos;s MLP</option>
                  <option value="layer_attention">one layer&apos;s attention</option>
                  <option value="layer_norms">one layer&apos;s norms</option>
                </select>
              </Field>
              {paramScope.startsWith("layer") && (
                <Field label="Layer">
                  <input className="input mono" aria-label="Backward param layer" data-testid="backward-layer-input" style={{ width: 60 }} value={paramLayer} onChange={(e) => setParamLayer(e.target.value)} />
                </Field>
              )}
              <Field label="Frozen parameter names (comma-separated, still inspected, never accumulated)">
                <input className="input mono" aria-label="Frozen parameters" data-testid="backward-frozen-input" style={{ width: 300 }} placeholder="e.g. model.layers.0.mlp.up_proj.weight" value={frozenInput} onChange={(e) => setFrozenInput(e.target.value)} />
              </Field>
            </div>
            <div className="row small" style={{ flexWrap: "wrap", gap: 6, marginTop: 6 }}>
              {memoryEstimate && (
                <span className={`pill ${memoryEstimate.fits_limit ? "ok" : "warn"}`} data-testid="backward-memory-estimate">
                  buffer estimate {intText(memoryEstimate.bytes)} bytes · limit {intText(env?.limits?.max_grad_bytes)} · {memoryEstimate.fits_limit ? "fits" : "choose narrower scope"}
                </span>
              )}
              {chosenPlan && (
                <span className="pill mono" data-testid="backward-plan-binding">
                  plan {chosenPlan.plan_id} rev {chosenPlan.revision} · binding {shortHash(chosenPlan.binding_fingerprint, 20)} · model rev {env?.binding?.model_revision ?? env?.model_revision} · tokenizer {shortHash(env?.tokenizer?.fingerprint, 16)}
                </span>
              )}
            </div>
            <div className="row" style={{ marginTop: 8, flexWrap: "wrap", gap: 8 }}>
              <button type="button" className="btn primary" data-testid="backward-start-button" disabled={!!busy || !supported || !chosenPlan || chosenPlan.stale || !chosenPlan.preview} onClick={() => void start()}>
                Start paused reverse trace
              </button>
              <Loading on={busy === "start"} label="capturing forward boundaries…" />
              <span className="faint small">limits: {intText(env?.limits?.max_nodes)} nodes · preview ≤ {env?.limits?.max_preview_values ?? 24} values · edits ≤ {env?.limits?.max_active_edits ?? 16}</span>
            </div>
            <p className="faint small" style={{ marginBottom: 0 }}>
              The forward pass runs on a cloned shadow weight dictionary; authoritative loss, denominator, per-token rows and objective specs come from <span className="mono">compute_loss_bundle</span>. Full Jacobians are never materialised.
            </p>
          </div>

          <div>
            <div className="label">Session control &amp; binding</div>
            {!session ? (
              <p className="faint small">No reverse trace started yet. Start one above; it begins paused before the first reverse boundary.</p>
            ) : (
              <div data-testid="backward-session">
                <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
                  <span className={`pill ${session.status === "completed" ? "ok" : session.status === "paused" ? "accent" : "warn"}`} data-testid="backward-status">
                    {session.status}{session.status === "paused" ? " · before optimizer" : ""}
                  </span>
                  <span className="pill mono">{session.trace_id}</span>
                  <span className="pill">{intText(session.progress?.cursor)} / {intText(session.progress?.total_steps)} boundaries</span>
                  <span className="pill ok">optimizer_applied: false</span>
                  <span className="pill ok">live weights unchanged</span>
                  {session.graph_released && <span className="pill">graph released: {session.graph_released_reason || "complete"}</span>}
                  {session.released && <span className="pill warn">released</span>}
                </div>
                <div className="mono small" style={{ marginTop: 4 }}>
                  bound plan {session.binding?.plan_id} rev {session.binding?.plan_revision} · binding {shortHash(session.binding?.binding_fingerprint, 24)} · model rev {session.binding?.model_revision} · tokenizer {shortHash(session.binding?.tokenizer_fingerprint, 22)} · objective {session.binding?.objective || session.objective?.mode}
                </div>
                <div className="row" style={{ flexWrap: "wrap", gap: 6, marginTop: 6 }}>
                  <button type="button" className="btn primary" data-testid="backward-step-button" disabled={!!busy || session.status !== "paused"} onClick={() => void doStep(1)}>
                    Step backward
                  </button>
                  <button type="button" className="btn" data-testid="backward-run-button" disabled={!!busy || session.status !== "paused"} onClick={() => void doStep(Math.max(1, Number(session.progress?.remaining || 1)))}>
                    Run remaining
                  </button>
                  <button type="button" className="btn danger" data-testid="backward-cancel-button" disabled={!!busy || session.released || session.status === "cancelled" || session.status === "expired"} onClick={() => void cancelTrace()}>
                    Cancel &amp; release graph
                  </button>
                  <Loading on={!!busy && busy !== "start"} label={busy || "working…"} />
                </div>
                <div className="small" style={{ marginTop: 4 }}>
                  {session.next_boundary ? (
                    <>next boundary: <b className="mono" data-testid="backward-next-boundary">{session.next_boundary.operation}</b> · layer {session.next_boundary.source_layer} · slot {session.next_boundary.slot} · { (session.next_boundary.shape || []).join("×") }</>
                  ) : session.status === "completed" ? (
                    <>reverse pass complete; gradients accumulated in session buffers only — paused before any optimizer.</>
                  ) : <span className="faint">no next boundary ({session.status})</span>}
                  {session.reference_check && (
                    <span className={`pill ${session.reference_check.matched ? "ok" : session.reference_check.edits_present ? "warn" : "warn"}`} style={{ marginLeft: 6 }} data-testid="backward-reference-check">
                      torch reference check: {session.reference_check.matched ? "matches" : session.reference_check.edits_present ? "edited (differs by design)" : "mismatch"} · max diff {numText(session.reference_check.max_abs_diff, 4)}
                    </span>
                  )}
                </div>
                {session.dropout && (
                  <div className="small faint" style={{ marginTop: 2 }}>{session.dropout.note}</div>
                )}
              </div>
            )}
            <ErrorBox error={error} />
            {notice && <div className="pill ok" data-testid="backward-notice" style={{ display: "block", whiteSpace: "normal", marginTop: 6 }}>{notice}</div>}
          </div>
        </div>

        {session && (
          <>
            <hr style={{ border: 0, borderTop: "1px solid var(--border)", margin: "12px 0" }} />
            <div className="row" style={{ flexWrap: "wrap", gap: 6 }} data-testid="backward-inspection-jumps">
              <span className="label" style={{ margin: 0 }}>Inspect</span>
              {Object.entries(session.inspection_index?.categories || {}).map(([tag, info]: [string, any]) => (
                <button
                  key={tag}
                  type="button"
                  className={`btn small ${filterTag === tag ? "primary" : ""}`}
                  data-testid={`backward-filter-${tag}`}
                  onClick={() => {
                    const next = filterTag === tag ? null : tag;
                    setFilterTag(next);
                    if (next) {
                      const r = results.find((x) => (x.node?.tags || []).includes(tag) || x.node?.category === tag);
                      if (r) selectResult(r);
                    }
                  }}
                >
                  {tag} · {info?.count ?? 0}
                </button>
              ))}
              <button type="button" className={`btn small ${filterTag === "shared_weight" ? "primary" : ""}`} data-testid="backward-filter-shared_weight" onClick={() => setFilterTag(filterTag === "shared_weight" ? null : "shared_weight")}>
                shared weights · {sharedParams.length}
              </button>
              <button type="button" className={`btn small ${filterTag === "frozen_parameter" ? "primary" : ""}`} data-testid="backward-filter-frozen_parameter" onClick={() => setFilterTag(filterTag === "frozen_parameter" ? null : "frozen_parameter")}>
                frozen parameters · {frozenParams.length}
              </button>
              {filterTag && <button type="button" className="btn small" onClick={() => setFilterTag(null)}>show all boundaries</button>}
            </div>

            <div className="grid2" style={{ gap: 12, marginTop: 10 }}>
              <div>
                <div className="label">Reverse graph (executed newest first; pending boundaries from captured forward)</div>
                <div className="scroll-x" style={{ maxHeight: 300, overflowY: "auto", border: "1px solid var(--border)", borderRadius: 6, padding: 4 }} data-testid="backward-graph-list">
                  <table className="small" style={{ width: "100%", borderCollapse: "collapse" }}>
                    <thead>
                      <tr>
                        <th style={{ textAlign: "left" }}>step</th>
                        <th style={{ textAlign: "left" }}>boundary op</th>
                        <th style={{ textAlign: "left" }}>layer / slot</th>
                        <th style={{ textAlign: "right" }}>adjoint L2</th>
                        <th style={{ textAlign: "right" }}>signed</th>
                        <th style={{ textAlign: "left" }}>status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {[...filteredGraph].sort((a, b) => {
                        const ra = resultByNode.get(Number(a.id));
                        const rb = resultByNode.get(Number(b.id));
                        if (ra && rb) return Number(rb.step_id) - Number(ra.step_id);
                        if (ra) return -1;
                        if (rb) return 1;
                        return Number(b.id) - Number(a.id);
                      }).map((n: AnyRec) => {
                        const r = resultByNode.get(Number(n.id));
                        const isNext = session.next_boundary && Number(session.next_boundary.id) === Number(n.id);
                        const isSel = r && selectedResult && Number(r.step_id) === Number(selectedResult.step_id);
                        const warnCodes = (r?.warnings || []).map((w: AnyRec) => w.code);
                        return (
                          <tr
                            key={n.id}
                            data-testid={`backward-graph-${n.operation}-${n.slot}-${n.id}`}
                            onClick={() => selectGraphNode(n)}
                            style={{ cursor: "pointer", background: isSel ? "var(--accent-soft)" : undefined }}
                          >
                            <td className="mono">{r ? `#${r.step_id}` : isNext ? "next" : "—"}</td>
                            <td className="mono">{n.operation}{warnCodes.length > 0 ? ` · ⚠ ${warnCodes.join(",")}` : ""}</td>
                            <td className="mono">{n.source_layer} / {n.slot} occ {n.occurrence}</td>
                            <td className="mono" style={{ textAlign: "right" }}>{r ? numText(r.upstream_adjoint?.l2, 5) : "—"}</td>
                            <td className="mono" style={{ textAlign: "right" }}>{r ? numText(r.upstream_adjoint?.signed_sum, 4) : "—"}</td>
                            <td>{r ? "executed local VJP" : isNext ? "paused next" : "pending"}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                <StepBlock title="Signed gradient volume · L2 / sign bars summary (derived display)" testid="backward-signed-volume">
                  {results.length === 0 ? <span className="faint small">no executed reverse boundaries yet</span> : (
                    <div style={{ display: "flex", alignItems: "flex-end", gap: 2, height: 74, overflowX: "auto", paddingTop: 4 }}>
                      {results.map((r) => {
                        const l2 = Number(r.upstream_adjoint?.l2 ?? 0);
                        const max = Math.max(1e-12, ...results.map((x) => Number(x.upstream_adjoint?.l2 ?? 0)));
                        const h = Math.max(1, Math.round(58 * l2 / max));
                        const bal = Number(r.upstream_adjoint?.signed_balance ?? 0);
                        const isSel = selectedResult && Number(r.step_id) === Number(selectedResult.step_id);
                        return (
                          <button
                            key={r.step_id}
                            type="button"
                            title={`step ${r.step_id} ${r.node.operation}: L2 ${numText(l2, 5)}, signed sum ${numText(r.upstream_adjoint?.signed_sum, 5)}, balance ${numText(bal, 4)}`}
                            data-testid={`backward-volume-${r.step_id}`}
                            onClick={() => selectResult(r)}
                            style={{
                              width: 9, height: h, padding: 0, border: isSel ? "1px solid var(--accent)" : "0",
                              background: bal >= 0 ? "rgba(52, 168, 83, 0.78)" : "rgba(214, 69, 69, 0.78)",
                              borderRadius: 2, cursor: "pointer",
                            }}
                          />
                        );
                      })}
                    </div>
                  )}
                  <div className="faint small" style={{ marginTop: 3 }}>bar height = upstream adjoint L2; green/red = signed balance (positive/negative mass); click a bar to link the reverse graph and layer inspection. Interactive signed 3D gradient volume (shared Viewport 23) is below the reverse graph.</div>
                </StepBlock>

                <StepBlock title="Per-layer accumulated gradient norms (derived from session buffers)" testid="backward-layer-norms">
                  {layers.length === 0 ? <span className="faint small">no layers</span> : (
                    <div>
                      {layers.map((l: AnyRec) => {
                        const v = typeof l.grad_norm === "number" ? l.grad_norm : 0;
                        const pct = Math.max(0, Math.min(100, 100 * v / maxLayerNorm));
                        const isSel = selectedLayer !== null && Number(selectedLayer) === Number(l.layer);
                        return (
                          <div
                            key={l.layer}
                            data-testid={`backward-layer-row-${l.layer}`}
                            onClick={() => setSelectedLayer(Number(l.layer))}
                            style={{ display: "grid", gridTemplateColumns: "96px 1fr 86px", gap: 6, alignItems: "center", cursor: "pointer", padding: "1px 0", background: isSel ? "var(--accent-soft)" : undefined }}
                          >
                            <span className="mono small">{l.label}</span>
                            <div style={{ background: "var(--surface-2)", height: 10, borderRadius: 2, overflow: "hidden" }}>
                              <div style={{ width: `${pct}%`, height: 10, background: "rgba(124, 92, 255, 0.8)" }} />
                            </div>
                            <span className="mono small" style={{ textAlign: "right" }}>{numText(l.grad_norm, 5)}</span>
                          </div>
                        );
                      })}
                    </div>
                  )}
                  {selectedLayerObj && (
                    <div className="small" style={{ marginTop: 4 }} data-testid={`backward-layer-detail-${selectedLayerObj.layer}`}>
                      <b>{selectedLayerObj.label}</b> · grad_norm {numText(selectedLayerObj.grad_norm, 6)} · signed {numText(selectedLayerObj.signed_sum, 6)} · params {(selectedLayerObj.params || []).length}
                      {(selectedLayerObj.warnings || []).map((w: AnyRec, i: number) => (
                        <span key={i} className="pill warn" style={{ marginLeft: 4 }}>{w.code}</span>
                      ))}
                    </div>
                  )}
                  <div className="faint small" style={{ marginTop: 3 }}>click a layer to link its parameter buffers; selecting a reverse boundary highlights its source layer.</div>
                </StepBlock>
              </div>

              <div>
                <div className="label">Linked reverse graph · gradient volume · saturation · warnings</div>
                {warnings.length > 0 ? (
                  <div style={{ maxHeight: 92, overflowY: "auto", marginBottom: 6 }} data-testid="backward-warnings">
                    {warnings.slice(-24).reverse().map((w: AnyRec, i: number) => (
                      <button
                        key={`${w.step_id}-${w.code}-${i}`}
                        type="button"
                        className="btn small"
                        data-testid={`backward-warning-${w.code}-${w.step_id}`}
                        style={{ display: "block", textAlign: "left", marginBottom: 2, width: "100%" }}
                        onClick={() => {
                          const r = results.find((x) => Number(x.step_id) === Number(w.step_id));
                          if (r) selectResult(r);
                        }}
                      >
                        <span className="pill warn">{w.code}</span> step {w.step_id ?? "—"} · {w.operation || ""} · layer {w.layer} · {w.message}
                      </button>
                    ))}
                  </div>
                ) : (
                  <div className="faint small" data-testid="backward-warnings">no vanishing / exploding / saturation warnings yet</div>
                )}
                {session.saturation && session.saturation.length > 0 && (
                  <StepBlock title="Saturation readouts (derived from saved activations / softmax patterns)" testid="backward-saturation">
                    <div className="scroll-x" style={{ maxHeight: 86, overflowY: "auto" }}>
                      <table className="small" style={{ width: "100%" }}>
                        <thead><tr><th>step</th><th>op</th><th>layer</th><th>fraction</th><th>note</th></tr></thead>
                        <tbody>
                          {session.saturation.slice(-12).reverse().map((s: AnyRec) => (
                            <tr key={`${s.step_id}-${s.node_id}`} style={{ cursor: "pointer" }} onClick={() => { const r = results.find((x) => Number(x.step_id) === Number(s.step_id)); if (r) selectResult(r); }}>
                              <td className="mono">{s.step_id}</td><td className="mono">{s.operation}</td><td>{s.layer}</td><td className="mono">{numText(s.fraction ?? s.saturation_fraction, 4)}</td><td>{s.activation || s.note || ""}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </StepBlock>
                )}

                {selectedResult ? (
                  <div data-testid="backward-inspector" style={{ marginTop: 8 }}>
                    <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
                      <span className="pill accent">step #{selectedResult.step_id}</span>
                      <span className="pill mono">{selectedResult.node?.operation}</span>
                      <span className="pill">layer {selectedResult.node?.source_layer} · slot {selectedResult.node?.slot} · occ {selectedResult.node?.occurrence}</span>
                      <span className="pill">{selectedResult.node?.label}</span>
                      {selectedResult.node?.frozen && <span className="pill warn">frozen parameter</span>}
                      {(selectedResult.node?.tags || []).includes("shared_weight") && <span className="pill ok">shared / tied weight</span>}
                    </div>
                    <div className="small" style={{ marginTop: 3 }}>
                      <b>Execution:</b> {selectedResult.execution?.method} · <span className="mono">{selectedResult.execution?.formula}</span>
                    </div>
                    {selectedResult.gradient_volume?.included && (
                      <div className="small" style={{ marginTop: 3 }}>
                        <span className="pill accent" data-testid="backward-step-volume-row">signed gradient volume row #{selectedResult.gradient_volume.row_index}</span>{" "}
                        <span className="faint">this residual boundary's executed upstream adjoint cells are in the 3D volume and its linked table fallback (axes: reverse layer/slot boundary × token × channel).</span>
                      </div>
                    )}
                    {volumeSelected && Number(volumeSelected.step_id) === Number(selectedResult.step_id) && (
                      <div className="small mono" data-testid="backward-inspector-volume-cell" style={{ marginTop: 3 }}>
                        volume selection: row #{volumeSelected.row_index} · token #{volumeSelected.token_position} {volumeSelected.token_text} · channel {volumeSelected.channel} · exact upstream adjoint {volumeSelected.exact}
                      </div>
                    )}
                    <div className="faint small">Labels: upstream adjoint = true reverse execution; saved inputs = captured executed forward values; local contraction = explicit local VJP; stats/previews/warnings = derived summaries.</div>

                    <StepBlock title="Upstream adjoint (true reverse accumulation)" testid="backward-upstream-adjoint">
                      <StatRow summary={selectedResult.upstream_adjoint} />
                      <SignedValues summary={selectedResult.upstream_adjoint} />
                      {selectedResult.upstream_adjoint?.edited_pre_accumulation && (
                        <div className="pill warn" style={{ display: "block", whiteSpace: "normal", marginTop: 4 }}>
                          pre-accumulation edit applied before this local VJP{selectedResult.upstream_adjoint?.original_before_edits ? ` · original L2 ${numText(selectedResult.upstream_adjoint.original_before_edits.l2, 5)}` : ""}
                        </div>
                      )}
                      {selectedResult.branch_sum_check && (
                        <div className="small mono" style={{ marginTop: 3 }}>
                          branch sum check: {selectedResult.branch_sum_check.branch_count} incoming branch(es) · max |Σ branches − adjoint| = {numText(selectedResult.branch_sum_check.max_abs_diff_sum_vs_adjoint, 4)} · {selectedResult.branch_sum_check.matches ? "exact" : "check"}
                        </div>
                      )}
                      {selectedResult.upstream_branch_sums?.length > 0 && (
                        <div className="small" style={{ marginTop: 3 }}>
                          {selectedResult.upstream_branch_sums.map((b: AnyRec, i: number) => (
                            <div key={i} className="mono">
                              from step #{b.from_step_id} {b.from_operation} (layer {b.from_layer}) → branch L2 {numText(b.contribution?.l2, 4)}, signed {numText(b.contribution?.signed_sum, 4)}
                            </div>
                          ))}
                        </div>
                      )}
                    </StepBlock>

                    <StepBlock title="Saved inputs (captured executed forward values)" testid="backward-saved-inputs">
                      {(selectedResult.saved_inputs || []).map((inp: AnyRec, i: number) => (
                        <div key={i} style={{ marginBottom: 5 }}>
                          <div className="small mono">
                            {inp.kind}{inp.operation ? ` · ${inp.operation}` : ""}{inp.param ? ` · ${inp.param}` : ""}{inp.role ? ` (${inp.role})` : ""} · {inp.source}
                            {inp.frozen ? " · frozen" : ""}
                          </div>
                          {inp.kind === "embedding_indices" && (
                            <div className="small mono">{inp.value?.tokens?.map((t: AnyRec) => `${t.id}:${t.text ?? t.piece}`).join(" ")}</div>
                          )}
                          {inp.kind === "rotary_tables" && (
                            <div className="small mono">cos L2 {numText(inp.value?.cos?.l2, 4)} · sin L2 {numText(inp.value?.sin?.l2, 4)} · tables { (inp.value?.cos?.shape || []).join("×") }</div>
                          )}
                          {inp.kind === "dropout_sampled_mask" && inp.value && (
                            <div className="small mono">keep {inp.value.kept}/{inp.value.total} ({numText(inp.value.keep_fraction, 4)}) · shape {(inp.value.shape || []).join("×")}</div>
                          )}
                          {inp.kind === "loss_objective_spec" && (
                            <div className="small mono">labels {JSON.stringify(inp.value?.labels)} · weights {JSON.stringify(inp.value?.weights)} · ε {inp.value?.smoothing}</div>
                          )}
                          {inp.value && typeof inp.value === "object" && "l2" in inp.value && (
                            <>
                              <StatRow summary={inp.value} />
                              <SignedValues summary={inp.value} />
                            </>
                          )}
                        </div>
                      ))}
                    </StepBlock>

                    <StepBlock title="Local VJP contraction (explicit local derivative; no full Jacobian)" testid="backward-local-contraction">
                      <div className="small mono">{selectedResult.local_contraction?.method}</div>
                      {(selectedResult.local_contraction?.parent_contributions || []).map((pc: AnyRec, i: number) => (
                        <div key={i} style={{ marginTop: 6 }}>
                          <div className="small mono">→ {pc.parent_operation} (node {pc.parent_id}, layer {pc.parent_layer}, slot {pc.parent_slot}) · {pc.formula}</div>
                          <StatRow summary={pc.contribution} />
                          <SignedValues summary={pc.contribution} />
                        </div>
                      ))}
                      {selectedResult.local_contraction?.derived?.rows_gradient && (
                        <div style={{ marginTop: 6 }}>
                          <div className="small"><b>Softmax cross-entropy derivative</b> {selectedResult.local_contraction?.derived?.softmax_cross_entropy?.formula}</div>
                          <div className="small mono">formula check (independent local autograd) max |diff| {numText(selectedResult.local_contraction.derived.formula_match_max_abs, 4)} · ε {selectedResult.local_contraction.derived.softmax_cross_entropy?.smoothing}</div>
                          <StatRow summary={selectedResult.local_contraction.derived.rows_gradient} />
                        </div>
                      )}
                      {selectedResult.local_contraction?.derived?.embedding_rows && (
                        <div className="small mono" style={{ marginTop: 4 }}>
                          embedding rows: {(selectedResult.local_contraction.derived.embedding_rows || []).map((r: AnyRec) => `id ${r.token_id} positions [${r.positions.join(",")}] grouped row norm ${numText(r.grouped_row_grad_norm, 4)}`).join(" ; ")}
                        </div>
                      )}
                      {selectedResult.local_contraction?.derived?.saturation && (
                        <div className="small" style={{ marginTop: 4 }}>
                          saturation: {selectedResult.local_contraction.derived.saturation.activation} · {selectedResult.local_contraction.derived.saturation.saturated_elements}/{selectedResult.local_contraction.derived.saturation.total_elements} ({numText(selectedResult.local_contraction.derived.saturation.fraction, 4)}) · {selectedResult.local_contraction.derived.saturation.region}
                        </div>
                      )}
                      {selectedResult.local_contraction?.derived?.softmax && (
                        <div className="small" style={{ marginTop: 4 }}>
                          softmax saturation: {selectedResult.local_contraction.derived.softmax.saturated_rows}/{selectedResult.local_contraction.derived.softmax.row_count} rows ≥ {selectedResult.local_contraction.derived.softmax.threshold} · mean max prob {numText(selectedResult.local_contraction.derived.softmax.mean_max_prob, 4)} · mean entropy {numText(selectedResult.local_contraction.derived.softmax.mean_entropy, 4)}
                        </div>
                      )}
                      {selectedResult.local_contraction?.derived?.mask_summary && (
                        <div className="small mono" style={{ marginTop: 4 }}>mask: {selectedResult.local_contraction.derived.mask_summary.masked}/{selectedResult.local_contraction.derived.mask_summary.total_entries} entries masked</div>
                      )}
                      {selectedResult.local_contraction?.derived?.dropout && (
                        <div className="small mono" style={{ marginTop: 4 }}>dropout {selectedResult.local_contraction.derived.dropout.site} · p {selectedResult.local_contraction.derived.dropout.prob} · seed {selectedResult.local_contraction.derived.dropout.seed} · keep scale {numText(selectedResult.local_contraction.derived.dropout.keep_scale, 4)}</div>
                      )}
                      {selectedResult.local_contraction?.derived?.shared_weight_note && (
                        <div className="small" style={{ marginTop: 4 }}><span className="pill ok">shared weight</span> {selectedResult.local_contraction.derived.shared_weight_note}</div>
                      )}
                    </StepBlock>

                    <StepBlock title="Parameter contribution & accumulated gradient" testid="backward-param-contributions">
                      {(selectedResult.parameter_contributions || []).length === 0 ? <span className="faint small">no direct parameter in this boundary</span> : (
                        (selectedResult.parameter_contributions || []).map((p: AnyRec, i: number) => (
                          <div key={i} style={{ marginBottom: 7 }}>
                            <div className="small mono">
                              {p.role} · {p.param}{p.aliases?.length > 1 ? ` (aliases ${p.aliases.join(", ")})` : ""} · {p.frozen ? "FROZEN (not accumulated)" : p.accumulated ? "accumulated" : `not accumulated (${p.reason || "outside scope"})`}
                            </div>
                            {p.contribution ? <><StatRow summary={p.contribution} /><SignedValues summary={p.contribution} /></> : <span className="faint small">local contribution not computed for untracked parameter</span>}
                            {p.accumulated_after && (
                              <div className="small mono">accumulated after: L2 {numText(p.accumulated_after.l2, 5)} · signed {numText(p.accumulated_after.signed_sum, 5)} · max |·| {numText(p.accumulated_after.max_abs, 5)}</div>
                            )}
                          </div>
                        ))
                      )}
                      {(selectedResult.warnings || []).map((w: AnyRec, i: number) => (
                        <div key={i} className="pill warn" style={{ display: "block", whiteSpace: "normal", marginTop: 3 }}>{w.code}: {w.message}</div>
                      ))}
                    </StepBlock>
                  </div>
                ) : (
                  <div className="faint small" style={{ marginTop: 8 }}>Step a reverse boundary to inspect its upstream adjoint, saved inputs, local VJP, branch sums and accumulated gradients.</div>
                )}
              </div>
            </div>

            {!session.released && gradientVolume && (
              <div data-testid="backward-gradient-volume-section" style={{ marginTop: 12 }}>
                <div className="label">Signed 3D gradient volume · residual adjoints from already-computed steps only (shared Viewport)</div>
                <p className="small" style={{ margin: "4px 0" }}>
                  Interactive signed volume of the captured residual-stream upstream adjoints (<span className="mono">embed</span>, <span className="mono">attn_add</span>, <span className="mono">mlp_add</span>) with named axes <b>reverse layer/slot boundary</b> (Y rows, reverse execution order) × <b>token position</b> (X) × <b>hidden channel</b> (Z). Signed bars rise above or dip below each boundary row plane and use diverging color; exact raw values are in the picked bar and the linked table fallback below the canvas. Only rows whose reverse step has actually executed are present — no future boundary is computed or replayed on demand, and the volume stores only bounded numbers/metadata (no tensors or retained autograd graphs).
                </p>
                <div className="row small" style={{ flexWrap: "wrap", gap: 6 }}>
                  <span className="pill accent" data-testid="backward-volume-rows-chip">rows {intText(volumeRowsComputed)} / {intText(volumeRowsPlanned)} computed</span>
                  <span className="pill">cells {intText(vTotals.cells_computed)}</span>
                  <span className="pill">signed sum {numText(vTotals.signed_sum, 5)}</span>
                  <span className="pill">max |adjoint| {numText(vTotals.max_abs, 5)}</span>
                  <span className="pill">+ cells {intText(vTotals.positive_cells)} · − cells {intText(vTotals.negative_cells)} · 0 {intText(vTotals.zero_cells)}</span>
                  {Number(vTotals.nonfinite_cells || 0) > 0 && <span className="pill warn">nonfinite cells {intText(vTotals.nonfinite_cells)}</span>}
                  {Boolean(vLabels.sampling) && <span className="pill mono">bounded sampling/aggregation</span>}
                </div>
                <div className="small" data-testid="backward-volume-sampling" style={{ marginTop: 4 }}>
                  <b>Sampling / bounds:</b> rows — {vRowAxis.policy || vLabels.sampling || "—"} · tokens — {intText((vTokenAxis.values || []).length)} / {intText(vTokenAxis.max_positions)} ({vTokenAxis.policy || "—"}) · channels — {intText((vChannelAxis.values || []).length)} / {intText(vChannelAxis.hidden_size)} ({vChannelAxis.policy || "—"}). Cells contain actual signed values from executed steps; no aggregation or interpolation is fabricated.
                </div>
                {gradientVolume.available && volumeRowsComputed > 0 ? (
                  <div data-testid="backward-gradient-volume-viewport" style={{ marginTop: 8 }}>
                    <BackwardGradientVolume3D
                      volume={gradientVolume}
                      theme={theme === "dark" ? "dark" : "light"}
                      selectedCellId={volumeSelected?.id ?? null}
                      onSelectCell={selectVolumeCell}
                      onClearSelection={() => setVolumeSelected(null)}
                      scope={volumeScope}
                      currentRevision={Number(session.revision ?? 0)}
                      height={360}
                    />
                  </div>
                ) : (
                  <div className="pill warn" data-testid="backward-volume-empty" style={{ display: "block", whiteSpace: "normal", marginTop: 6 }}>
                    No signed residual-adjoint cells yet ({gradientVolume.reason || "waiting for a computed residual boundary"}). Planned {intText(volumeRowsPlanned)} residual boundaries (embed / attn_add / mlp_add); a row appears only after its reverse step executes. Use Step backward or Run remaining — nothing is executed by the volume itself.
                  </div>
                )}
                {volumeSelected && (
                  <div
                    data-testid="backward-volume-picked"
                    data-picked-id={volumeSelected.id}
                    data-picked-step={volumeSelected.step_id}
                    data-picked-row={volumeSelected.row_index}
                    data-picked-token={volumeSelected.token_position}
                    data-picked-channel={volumeSelected.channel}
                    data-picked-exact={volumeSelected.exact}
                    className="small"
                    style={{ marginTop: 8, border: "1px solid var(--border)", borderRadius: 6, padding: 7, background: "var(--surface-2)" }}
                  >
                    <span className="pill accent">picked 3D volume cell</span>{" "}
                    row #{volumeSelected.row_index} · <b>{volumeSelected.row_label}</b> · token #{volumeSelected.token_position} <b>{volumeSelected.token_text}</b>{volumeSelected.token_id !== null ? ` (id ${volumeSelected.token_id})` : ""} · channel <b>{volumeSelected.channel}</b> · exact signed upstream adjoint = <b className="mono" data-testid="backward-volume-picked-exact">{volumeSelected.exact}</b>{" "}
                    ({volumeSelected.value === null ? "nonfinite" : volumeSelected.value > 0 ? "positive ↑" : volumeSelected.value < 0 ? "negative ↓" : "zero"})
                    {volumeSelected.pre_edited ? <span className="pill warn" style={{ marginLeft: 6 }}>pre-accumulation adjoint edit applied</span> : null}
                    <div className="faint">Linked to existing step #{volumeSelected.step_id} inspector (operation {volumeSelected.operation}, layer {volumeSelected.source_layer}, slot {volumeSelected.slot}, occurrence {volumeSelected.occurrence}); selecting a 3D cell or table row updates that step/layer inspector. Table fallback: {`vp-table-backward-gradient`} inside the shared viewport.</div>
                  </div>
                )}
                <div className="faint small" style={{ marginTop: 5 }}>
                  {vLabels.authoritative} · {vLabels.true_execution} · {vLabels.no_graph_retention} · {vLabels.pre_edit}
                </div>
              </div>
            )}

            <hr style={{ border: 0, borderTop: "1px solid var(--border)", margin: "12px 0" }} />
            <div className="grid2" style={{ gap: 12 }}>
              <div>
                <div className="label">Inspect shared / frozen parameter groups</div>
                <div className="small" data-testid="backward-shared-summary" style={{ marginTop: 4 }}>
                  <b>Shared weights / tied embeddings:</b>{" "}
                  {sharedParams.length === 0 ? <span className="faint">none detected</span> : sharedParams.map((g: AnyRec) => (
                    <span key={g.param} className="pill ok" style={{ marginRight: 4 }}>
                      {g.param}{g.aliases?.length > 1 ? ` ↔ ${g.aliases.filter((a: string) => a !== g.param).join(",")}` : ""} · uses {g.uses} · L2 {numText(g.gradient?.l2, 4)}
                    </span>
                  ))}
                  <div className="faint">Tied row contributions from embedding lookup and output head accumulate into the same buffer; branch history is shown per step.</div>
                </div>
                <div className="small" data-testid="backward-frozen-summary" style={{ marginTop: 6 }}>
                  <b>Frozen parameters:</b>{" "}
                  {frozenParams.length === 0 ? <span className="faint">none selected (use the frozen names field at start; frozen parameters still show local contributions but never accumulate)</span> : frozenParams.map((g: AnyRec) => (
                    <span key={g.param} className="pill warn" style={{ marginRight: 4 }}>{g.param} · accumulated 0 · shape {(g.shape || []).join("×")}</span>
                  ))}
                </div>
              </div>
              <div>
                <div className="label">Gradient edit · explicit pre/post accumulation scope · rollback</div>
                <p className="faint small" style={{ margin: "3px 0" }}>
                  <b>pre_accumulation</b> edits the next pending boundary&apos;s upstream adjoint before its local VJP and contribution accumulation. <b>post_accumulation</b> edits the session&apos;s accumulated parameter-gradient buffer after accumulated contributions. Edits touch session buffers only; rollback restores the state snapshotted before the edit (rewinding later steps if any).
                </p>
                <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
                  <Field label="Scope">
                    <select className="input" aria-label="Gradient edit scope" data-testid="backward-edit-scope" value={editScope} onChange={(e) => { setEditScope(e.target.value as any); setPreview(null); }}>
                      <option value="pre_accumulation">pre_accumulation (adjoint before local VJP)</option>
                      <option value="post_accumulation">post_accumulation (accumulated gradient buffer)</option>
                    </select>
                  </Field>
                  <Field label="Operation">
                    <select className="input" aria-label="Gradient edit operation" data-testid="backward-edit-operation" value={editOp} onChange={(e) => { setEditOp(e.target.value); setPreview(null); }}>
                      <option value="scale">scale (× value)</option>
                      <option value="add">add (+ value)</option>
                      <option value="set">set (= value)</option>
                      <option value="zero">zero</option>
                    </select>
                  </Field>
                  <Field label="Value">
                    <input className="input mono" aria-label="Gradient edit value" data-testid="backward-edit-value" style={{ width: 80 }} value={editValue} onChange={(e) => setEditValue(e.target.value)} disabled={editOp === "zero"} />
                  </Field>
                  <Field label="Flat index (optional)">
                    <input className="input mono" aria-label="Gradient edit flat index" data-testid="backward-edit-index" style={{ width: 72 }} value={editIndex} onChange={(e) => setEditIndex(e.target.value)} placeholder="all" />
                  </Field>
                </div>
                {editScope === "pre_accumulation" ? (
                  <div className="small mono" style={{ marginTop: 4 }}>
                    target: {session.next_boundary ? `next boundary #${session.next_boundary.id} ${session.next_boundary.operation} (layer ${session.next_boundary.source_layer}, slot ${session.next_boundary.slot})` : "no pending boundary"}
                  </div>
                ) : (
                  <div className="row" style={{ marginTop: 4 }}>
                    <Field label="Accumulated parameter buffer">
                      <select className="input" aria-label="Gradient edit parameter" data-testid="backward-edit-param" value={editParam} onChange={(e) => { setEditParam(e.target.value); setPreview(null); }}>
                        {trackedParams.length === 0 && <option value="">— no tracked non-frozen parameters —</option>}
                        {trackedParams.map((g: AnyRec) => (
                          <option key={g.param} value={g.param}>{g.param} · L2 {numText(g.gradient?.l2, 4)}</option>
                        ))}
                      </select>
                    </Field>
                  </div>
                )}
                <div className="row" style={{ flexWrap: "wrap", gap: 6, marginTop: 6 }}>
                  <button type="button" className="btn" data-testid="backward-edit-preview-button" disabled={!!busy || session.released || session.status === "cancelled" || session.status === "expired"} onClick={() => void previewEdit()}>
                    Preview edit
                  </button>
                  <button type="button" className="btn primary" data-testid="backward-edit-apply-button" disabled={!!busy || session.released || session.status === "cancelled" || session.status === "expired"} onClick={() => void applyEdit()}>
                    Apply edit
                  </button>
                  <button type="button" className="btn" data-testid="backward-edit-rollback-button" disabled={!!busy || editStack.length === 0} onClick={() => void rollbackEdit()}>
                    Rollback latest edit
                  </button>
                  <button type="button" className="btn" data-testid="backward-edit-cancel-button" disabled={!!busy || editStack.length === 0} onClick={() => void cancelEdit()}>
                    Discard pending pre edit
                  </button>
                </div>
                {preview && (
                  <div className="small" data-testid="backward-edit-preview" style={{ marginTop: 6 }}>
                    <span className="pill accent">preview ({preview.scope})</span>{" "}
                    before L2 {numText(preview.before?.l2, 5)} → after L2 {numText(preview.after?.l2, 5)} · signed {numText(preview.before?.signed_sum, 4)} → {numText(preview.after?.signed_sum, 4)}
                    {preview.projected_step?.parameter_contributions && (
                      <div className="mono" style={{ marginTop: 3 }}>
                        projected parameter contributions: {preview.projected_step.parameter_contributions.map((p: AnyRec) => `${p.param} ΔL2 ${numText(p.contribution_summary?.l2, 4)}${p.will_accumulate ? " (will accumulate)" : p.frozen ? " (frozen)" : " (not tracked)"}`).join(" ; ")}
                      </div>
                    )}
                    <div className="faint">{preview.note}</div>
                  </div>
                )}
                {lastEdit && (
                  <div className="small" data-testid="backward-last-edit" style={{ marginTop: 5 }}>
                    <span className="pill ok">applied {lastEdit.edit_id}</span> {lastEdit.scope} · {lastEdit.node_id ?? lastEdit.boundary_operation ?? ""} {lastEdit.param || ""} · {lastEdit.operation} {lastEdit.value} · before L2 {numText(lastEdit.before?.l2, 5)} → after L2 {numText(lastEdit.after?.l2, 5)}
                    <div className="faint">{lastEdit.note}</div>
                  </div>
                )}
                {editStack.length > 0 && (
                  <div className="small" style={{ marginTop: 5 }} data-testid="backward-active-edits">
                    <div className="label" style={{ marginTop: 0 }}>Active edits (LIFO rollback)</div>
                    {editStack.map((e: AnyRec) => (
                      <div key={e.edit_id} className="mono">
                        {e.edit_id} · {e.scope} · {e.status} · {e.node_id ? `boundary #${e.node_id} ${e.boundary_operation}` : e.param} · {e.operation} {e.value}{e.region ? ` @ ${JSON.stringify(e.region)}` : ""} · L2 {numText(e.before?.l2, 4)} → {numText(e.after?.l2, 4)}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </>
        )}
      </div>
    </Card>
  );
}
