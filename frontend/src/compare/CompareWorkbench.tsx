import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { useLab } from "../store";
import { Card, Check, Empty, Explain, Field, Loading, Seg, Stat } from "../components/ui";
import { big, bytes, fmt } from "../lib/color";

type Msg = { role: string; content: string };

function errText(e: any): string {
  const err = e?.data?.error;
  const reason = err?.details?.reason ? ` (${err.details.reason})` : "";
  const details = err?.details?.reasons;
  const extra = Array.isArray(details) && details.length
    ? ` · ${details.slice(0, 3).map((r: any) => r.code || r.message).join(", ")}`
    : "";
  return `${err?.code || "error"}${reason}: ${err?.message || e?.data?.detail || e?.message || e || "request failed"}${extra}`;
}

function nf(v: any, digits = 4): string {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
  return fmt(Number(v), digits);
}

function intf(v: any): string {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
  return Math.round(Number(v)).toLocaleString();
}

function esc(s: any): string {
  return String(s ?? "")
    .replace(/\\/g, "\\\\")
    .replace(/\n/g, "\\n")
    .replace(/\r/g, "\\r")
    .replace(/\t/g, "\\t");
}

function shortHash(v: any, n = 16): string {
  const s = String(v ?? "");
  return s.length > n ? `${s.slice(0, n)}…` : (s || "—");
}

function timeText(ts: any): string {
  const n = Number(ts);
  if (!Number.isFinite(n) || n <= 0) return "—";
  try { return new Date(n * 1000).toLocaleString(); } catch { return String(n); }
}

function Pill({ tone, children, testId, title }: { tone?: "ok" | "warn" | "danger" | "ghost" | "accent"; children: React.ReactNode; testId?: string; title?: string }) {
  return <span className={`pill${tone ? ` ${tone}` : ""}`} data-testid={testId} title={title}>{children}</span>;
}

function ModelSummary({ side, run }: { side: string; run: any }) {
  const id = run?.identity || {};
  const tok = id.tokenizer || {};
  if (!id || !id.id) return null;
  return (
    <div className="col" style={{ gap: 4 }} data-testid={`compare-model-summary-${side}`}>
      <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
        <Pill tone="accent">{side.toUpperCase()} · {id.name || id.id}</Pill>
        <Pill>{id.family || "?"} · {id.arch_mode || "decoder"}</Pill>
        <Pill>{big(Number(id.params || 0))} params</Pill>
        <Pill>{id.layers ?? "—"} layers · {id.width ?? "—"} wide</Pill>
        <Pill>{id.heads ?? "—"}Q/{id.kv_heads ?? "—"}KV</Pill>
        <Pill>{tok.tokenizer_kind || "tokenizer"} · vocab {tok.vocab_size ?? "—"} · merges {tok.merges ?? "—"}</Pill>
        <Pill>template {tok.template_kind || "—"}</Pill>
        {id.untrained ? <Pill tone="warn" testId={`compare-untrained-${side}`}>untrained random weights</Pill> : <Pill tone="ghost">local checkpoint</Pill>}
        {run.memory?.within_budget === false ? <Pill tone="danger">over budget</Pill> : <Pill tone="ok">within budget</Pill>}
      </div>
      <div className="mono small faint">
        model {id.id} · weight fingerprint {shortHash(id.weight_fingerprint)} · tokenizer {shortHash(id.tokenizer_fingerprint)} · vocab signature {shortHash(id.vocab_signature)}
      </div>
      <div className="small faint">
        estimated allocation {bytes(Number(run.memory?.estimated_allocation_bytes || 0))} (derived registry estimate) · sequential load order {run.load_order} · source {id.source}
      </div>
    </div>
  );
}

/** Why there is little to compare, or null when two trained models are installed. */
export function fewModelsNote(models: { id: string; name?: string; compatible?: boolean; built?: boolean; untrained?: boolean }[]): { title: string; text: string } | null {
  const usable = models.filter((m) => m.compatible !== false);
  const trained = usable.filter((m) => !m.untrained);
  if (!usable.length) {
    return {
      title: "There are no models to choose from",
      text: "The app found no model files it can list, so both lists are empty and a comparison can’t run. The model that is already loaded still works on every other page. A tiny model you make in Model builder will show up here.",
    };
  }
  if (usable.length === 1) {
    return {
      title: "Only one model is installed",
      text: `${usable[0].name || usable[0].id} is the only one here, so A and B are both set to it. That still works as a check: every difference should be zero. To see real differences, make a tiny model in Model builder. It starts untrained, so compare how it is built, not how well it writes.`,
    };
  }
  if (trained.length < 2) {
    return {
      title: trained.length ? "Only one trained model is installed" : "None of these models is trained",
      text: "Untrained models have random numbers and write nonsense. Compare how they are built and how they cut text, not how well they write.",
    };
  }
  return null;
}

export function CompareWorkbench() {
  const info = useLab((s) => s.info);
  const modelRev = Number(info?.model_revision ?? info?.model?.model_revision ?? useLab.getState().modelRevision ?? 0);
  const activeId = String(info?.model?.model_id || (info as any)?.model_id || useLab.getState().activeModelId || "");
  const [st, setSt] = useState<any | null>(null);
  const [runs, setRuns] = useState<any[]>([]);
  const [modelA, setModelA] = useState("");
  const [modelB, setModelB] = useState("");
  const [inputMode, setInputMode] = useState<"raw" | "chat">("raw");
  const [rawText, setRawText] = useState("hi 😀  \t there");
  const [messages, setMessages] = useState<Msg[]>([{ role: "user", content: "hi 😀  \t there" }]);
  const [targetText, setTargetText] = useState("");
  const [excludeTemplate, setExcludeTemplate] = useState(false);
  const [maxNew, setMaxNew] = useState("8");
  const [budgetMb, setBudgetMb] = useState("");
  const [syncBy, setSyncBy] = useState<"semantic_boundary" | "normalized_depth">("semantic_boundary");
  const [hiddenMethod, setHiddenMethod] = useState("linear_cka");
  const [stopStrings, setStopStrings] = useState("");
  const [name, setName] = useState("Model comparison");
  const [result, setResult] = useState<any | null>(null);
  const [reopenedInfo, setReopenedInfo] = useState<any | null>(null);
  const [resultView, setResultView] = useState<"raw" | "template">("template");
  const [alignView, setAlignView] = useState<"semantic_boundary" | "normalized_depth">("semantic_boundary");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const seqRef = useRef(0);

  const fetchState = useCallback(async (resetSelection = false) => {
    try {
      const r = await api.get<any>("/compare/state");
      setSt(r);
      setRuns(Array.isArray(r?.saved_runs) ? r.saved_runs : []);
      const models: any[] = Array.isArray(r?.models) ? r.models : [];
      const ids = models.map((m) => String(m.id));
      const fallback = (r?.active_model_id && ids.includes(String(r.active_model_id)))
        ? String(r.active_model_id)
        : (models.find((m) => m.compatible)?.id || ids[0] || "");
      setModelA((prev) => (resetSelection || !prev || !ids.includes(prev)) ? fallback : prev);
      setModelB((prev) => (resetSelection || !prev || !ids.includes(prev)) ? fallback : prev);
      return r;
    } catch (e: any) {
      setSt({ available: false, error: errText(e) });
      return null;
    }
  }, []);

  useEffect(() => {
    void fetchState(true);
  }, [modelRev, activeId, fetchState]);

  const refreshRuns = useCallback(async () => {
    try {
      const r = await api.get<any>("/compare/runs");
      setRuns(Array.isArray(r?.runs) ? r.runs : []);
    } catch {
      // saved list refresh is best-effort; current results remain visible
    }
  }, []);

  const models: any[] = useMemo(() => Array.isArray(st?.models) ? st.models : [], [st]);
  const modelById = useCallback((id: string) => models.find((m) => String(m.id) === id), [models]);
  const fewModels = useMemo(() => fewModelsNote(models), [models]);
  const pickedA = modelById(modelA);
  const pickedB = modelById(modelB);

  const stopList = useMemo(
    () => stopStrings.split(/[\n,]+/).map((s) => s.trim()).filter(Boolean),
    [stopStrings],
  );

  const buildBody = useCallback((extra: Record<string, any> = {}) => {
    const body: any = {
      model_a: modelA,
      model_b: modelB,
      mode: inputMode,
      name: name.trim() || "Model comparison",
      exclude_template_bytes: excludeTemplate,
      max_new_tokens: Math.max(0, Math.min(32, Number(maxNew) || 0)),
      synchronize_by: syncBy,
      hidden_method: hiddenMethod,
      stop_strings: stopList,
      expected_model_revision: modelRev,
      ...extra,
    };
    if (inputMode === "raw") body.text = rawText;
    else body.messages = messages.map((m) => ({ role: m.role, content: m.content }));
    if (targetText !== "") body.target_text = targetText;
    if (String(budgetMb).trim() !== "") {
      const mb = Number(budgetMb);
      if (Number.isFinite(mb) && mb > 0) body.memory_budget_bytes = Math.round(mb * 1024 * 1024);
    }
    return body;
  }, [modelA, modelB, inputMode, name, excludeTemplate, maxNew, syncBy, hiddenMethod, stopList, modelRev, rawText, messages, targetText, budgetMb]);

  const run = useCallback(async (label: string, bodyOverride?: any) => {
    if (busy) return;
    setBusy(label);
    setError(null);
    try {
      const seq = ++seqRef.current;
      const body = bodyOverride || buildBody();
      const r = await api.post<any>("/compare/run", body);
      if (seq !== seqRef.current) return;
      setResult(r);
      setReopenedInfo(null);
      setAlignView(r?.alignment?.primary || body.synchronize_by || "semantic_boundary");
      setResultView(r?.options?.mode === "raw" ? "raw" : "template");
      setNotice(
        `Comparison ${r.run_id || ""} saved (both runs reopenable) at model rev ${r.model_revision ?? "—"} · ` +
        `sequential within budget ${String(r.execution?.within_budget)} · ${r.differences?.zero_differences?.all_reported_differences_zero ? "all reported differences zero" : "see reported differences"}.`,
      );
      await refreshRuns();
      try { await useLab.getState().refresh(); } catch {}
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  }, [busy, buildBody, refreshRuns]);

  const tryTokenIdDiff = useCallback(() => {
    void run("id-diff", buildBody({ token_id_diff: true }));
  }, [run, buildBody]);

  const reopenRun = useCallback(async (runId: string) => {
    if (busy) return;
    setBusy(`reopen-${runId}`);
    setError(null);
    try {
      const r = await api.post<any>("/compare/runs/reopen", { run_id: runId, include_prompt: true });
      const comp = r?.comparison;
      if (!comp) throw new Error("reopen returned no comparison payload");
      setResult(comp);
      setReopenedInfo(r?.reopened || null);
      const opts = comp.options || {};
      if (opts.models?.a) setModelA(String(opts.models.a));
      if (opts.models?.b) setModelB(String(opts.models.b));
      if (opts.mode === "chat" || opts.mode === "raw") setInputMode(opts.mode);
      if (typeof opts.raw_text === "string") setRawText(opts.raw_text);
      if (Array.isArray(opts.messages) && opts.messages.length) setMessages(opts.messages.map((m: any) => ({ role: String(m.role), content: String(m.content) })));
      setTargetText(typeof opts.target_text === "string" ? opts.target_text : "");
      if (typeof opts.exclude_template_bytes === "boolean") setExcludeTemplate(opts.exclude_template_bytes);
      if (opts.max_new_tokens != null) setMaxNew(String(opts.max_new_tokens));
      if (opts.synchronize_by) setSyncBy(opts.synchronize_by);
      if (opts.hidden_method) setHiddenMethod(opts.hidden_method);
      if (Array.isArray(opts.stop_strings)) setStopStrings(opts.stop_strings.join("\n"));
      if (typeof opts.depth_tolerance === "number") { /* depth tolerance is sent in options below when rerunning */ }
      setAlignView(comp.alignment?.primary || opts.synchronize_by || "semantic_boundary");
      setResultView(opts.mode === "raw" ? "raw" : "template");
      setNotice(`Reopened comparison ${runId} from owner-private storage: both runs (A and B) restored, digest verified.`);
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  }, [busy]);

  const deleteRun = useCallback(async (runId: string) => {
    if (busy) return;
    setBusy(`delete-${runId}`);
    setError(null);
    try {
      await api.post<any>("/compare/runs/delete", { run_id: runId, expected_model_revision: modelRev });
      await refreshRuns();
      setNotice(`Deleted saved comparison ${runId}.`);
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  }, [busy, modelRev, refreshRuns]);

  const stale = !!(result && Number(result.model_revision ?? NaN) !== Number(modelRev))
    || !!(result && result.binding?.active_model_id && activeId && String(result.binding.active_model_id) !== activeId);

  const addMessage = () => setMessages((m) => [...m, { role: "user", content: "" }]);
  const removeMessage = (i: number) => setMessages((m) => m.length > 1 ? m.filter((_, j) => j !== i) : m);
  const setMessage = (i: number, patch: Partial<Msg>) => setMessages((m) => m.map((x, j) => j === i ? { ...x, ...patch } : x));

  const ra = result?.runs?.a;
  const rb = result?.runs?.b;
  const sem = result?.semantic_comparability;
  const prefix = result?.generated_prefix;
  const hidden = result?.hidden_comparison;
  const stopCmp = result?.stop_rules_comparison;
  const diff = result?.differences;
  const align = result?.alignment;
  const exec = result?.execution;
  const semAlign = align?.semantic_boundary;
  const depthAlign = align?.normalized_depth;
  const viewRaw = result?.views?.raw;
  const viewTemplate = result?.views?.template_aware;
  const taA = ra?.teacher_forced;
  const taB = rb?.teacher_forced;
  const reconstructionMode = taA?.scoring_mode === "bidirectional_unmasked_reconstruction"
    || taB?.scoring_mode === "bidirectional_unmasked_reconstruction";
  const predictiveBoth = taA?.predictive_likelihood === true && taB?.predictive_likelihood === true;
  const selectedScoreUnavailable = !taA?.available || !taB?.available;
  const bpbRowLabel = reconstructionMode
    ? "unmasked bidirectional reconstruction score per scored byte (NOT predictive likelihood; comparable BPB withheld)"
    : (predictiveBoth && !selectedScoreUnavailable
      ? "bits per byte (selected actual scored UTF-8 coverage denominator)"
      : "score per scored byte (not comparable predictive BPB)");
  const bpbCell = (t: any) => t?.available ? nf(t.bits_per_byte, 6) : `— unavailable (${t?.reason || "no score"})`;
  const objectiveCell = (t: any) => (
    <span className="small">
      <span className="mono">{t?.objective_kind || "unavailable"}</span> / domain <span className="mono">{t?.scoring_domain || "—"}</span><br />
      predictive likelihood: <b>{String(t?.predictive_likelihood === true)}</b> · available: <b>{String(!!t?.available)}</b>
      {!t?.available && <span className="faint"> · reason {t?.reason || "unavailable"}</span>}
    </span>
  );

  return (
    <div data-testid="compare-workbench">
      <Card
        title="Compare models on the same input"
        hint={st?.schema ? `read-only sequential comparison · workspace rev ${st.model_revision ?? "—"} · ${st.count ?? runs.length} saved run(s)` : "two local models · sequential · read-only"}
        actions={
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
            <Pill tone="ghost">owner-private reopenable</Pill>
            <button type="button" className="btn sm" disabled={!!busy} data-testid="compare-refresh" onClick={() => void fetchState(false)}>Refresh models</button>
          </div>
        }
      >
        {error && <div className="error" role="alert" data-testid="compare-error">{error}</div>}
        {notice && <div className="pill ok" role="status" data-testid="compare-notice" style={{ display: "block", whiteSpace: "normal", marginBottom: 8 }}>{notice}</div>}
        {!st && <Loading on label="reading local model catalog and saved comparisons…" />}
        {st && !Array.isArray(st.models) && (
          <div className="empty" data-testid="compare-unavailable">
            <b>Comparison state could not be loaded.</b>
            <p className="small faint">{st.error || "refresh the page or model picker"}</p>
          </div>
        )}
        {st && Array.isArray(st.models) && (
          <>
            {fewModels && (
              <div className="dbg-alert dbg-alert-info" role="status" data-testid="compare-few-models">
                <strong>{fewModels.title}</strong>
                <span>{fewModels.text}</span>
                <button type="button" className="btn sm" onClick={() => useLab.getState().setTab("builder")}>Open Model builder</button>
              </div>
            )}
            <div className="grid2" style={{ alignItems: "end" }}>
              <Field label="Model A (run 1)">
                <select className="input" value={modelA} data-testid="compare-model-a" aria-label="Model A" onChange={(e) => setModelA(e.target.value)}>
                  {models.map((m) => (
                    <option key={`a-${m.id}`} value={m.id} disabled={!m.compatible && m.id !== modelA}>
                      {m.name || m.id} — {m.id}{m.built ? " · built | untrained" : ""}{m.compatible === false ? " · incompatible" : ""}
                    </option>
                  ))}
                </select>
              </Field>
              <Field label="Model B (run 2)">
                <select className="input" value={modelB} data-testid="compare-model-b" aria-label="Model B" onChange={(e) => setModelB(e.target.value)}>
                  {models.map((m) => (
                    <option key={`b-${m.id}`} value={m.id} disabled={!m.compatible && m.id !== modelB}>
                      {m.name || m.id} — {m.id}{m.built ? " · built | untrained" : ""}{m.compatible === false ? " · incompatible" : ""}
                    </option>
                  ))}
                </select>
              </Field>
            </div>
            <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginTop: 6, marginBottom: 8 }}>
              {pickedA && <Pill tone="accent">A: {pickedA.family || "?"} · {big(Number(pickedA.weights?.params || pickedA.estimate?.params || 0))} params · vocab {pickedA.tokenizer?.effective_vocab_size ?? "—"} · merges {pickedA.tokenizer?.merges ?? "—"}{pickedA.built ? " · built untrained" : ""}</Pill>}
              {pickedB && <Pill tone="accent">B: {pickedB.family || "?"} · {big(Number(pickedB.weights?.params || pickedB.estimate?.params || 0))} params · vocab {pickedB.tokenizer?.effective_vocab_size ?? "—"} · merges {pickedB.tokenizer?.merges ?? "—"}{pickedB.built ? " · built untrained" : ""}</Pill>}
              <button type="button" className="btn sm ghost" data-testid="compare-same-model" onClick={() => setModelB(modelA)}>Use same model for both (parity)</button>
            </div>

            <div className="row" style={{ gap: 8, alignItems: "center", marginBottom: 8, flexWrap: "wrap" }}>
              <span className="label">Input view</span>
              <Seg
                value={inputMode}
                onChange={(v) => setInputMode(v as "raw" | "chat")}
                label="Input view"
                options={[
                  { v: "raw", l: "Raw text (no template)" },
                  { v: "chat", l: "Template-aware chat (each model template)" },
                ]}
              />
            </div>
            {inputMode === "raw" ? (
              <Field label="Source text (raw view; no chat template is applied)">
                <textarea className="input mono" rows={2} value={rawText} data-testid="compare-text" aria-label="Source text" onChange={(e) => setRawText(e.target.value)} />
              </Field>
            ) : (
              <div data-testid="compare-messages">
                <span className="label">Chat messages (same source content; each model renders its own role/template boundaries)</span>
                {messages.map((m, i) => (
                  <div className="row" key={i} style={{ gap: 4, marginTop: 4, alignItems: "center" }}>
                    <select className="input" value={m.role} data-testid={`compare-message-role-${i}`} aria-label={`Message ${i + 1} role`} onChange={(e) => setMessage(i, { role: e.target.value })} style={{ width: 115 }}>
                      <option value="system">system</option>
                      <option value="user">user</option>
                      <option value="assistant">assistant</option>
                    </select>
                    <input className="input mono" value={m.content} data-testid={`compare-message-content-${i}`} aria-label={`Message ${i + 1} content`} onChange={(e) => setMessage(i, { content: e.target.value })} style={{ flex: 1, minWidth: "min(180px, 100%)" }} />
                    <button type="button" className="btn sm ghost" disabled={messages.length <= 1} onClick={() => removeMessage(i)}>Remove</button>
                  </div>
                ))}
                <button type="button" className="btn sm" style={{ marginTop: 6 }} data-testid="compare-add-message" onClick={addMessage}>Add message</button>
              </div>
            )}
            <div style={{ marginTop: 8 }}>
              <Field label="Target text for encoder-decoder shifted teacher-forced target scoring (optional; encoder-decoder without target is explicitly unavailable, never source reconstruction)">
                <input className="input mono" value={targetText} data-testid="compare-target-text" aria-label="Target text for encoder-decoder shifted scoring" placeholder="e.g. the dog — used for encoder-decoder decoder inputs=target[:-1], labels=target[1:]" onChange={(e) => setTargetText(e.target.value)} />
              </Field>
            </div>

            <div className="grid3" style={{ marginTop: 10, alignItems: "end" }}>
              <Field label="Synchronize by">
                <select className="input" value={syncBy} data-testid="compare-sync-mode" aria-label="Synchronize by" onChange={(e) => setSyncBy(e.target.value as any)}>
                  <option value="semantic_boundary">semantic boundary (source spans + role/template mapping)</option>
                  <option value="normalized_depth">normalized depth (layer mapping)</option>
                </select>
              </Field>
              <Field label="Hidden-representation comparison (declared method)">
                <select className="input" value={hiddenMethod} data-testid="compare-hidden-method" aria-label="Hidden representation comparison method" onChange={(e) => setHiddenMethod(e.target.value)}>
                  <option value="linear_cka">linear CKA (basis-invariant similarity, works across widths)</option>
                  <option value="cosine_pooled">pooled cosine similarity (requires equal width)</option>
                  <option value="raw_difference">raw vector difference (same checkpoint/width/stream only; rejected cross-model)</option>
                  <option value="none">none (disabled)</option>
                </select>
              </Field>
              <Field label="Max new tokens (greedy; 0 = skip generation)">
                <input className="input num" type="number" min={0} max={32} step={1} value={maxNew} data-testid="compare-max-new" aria-label="Max new tokens" onChange={(e) => setMaxNew(e.target.value)} style={{ width: 110 }} />
              </Field>
            </div>
            <div className="grid3" style={{ marginTop: 8, alignItems: "end" }}>
              <Field label={`Memory budget per sequentially loaded model (MiB; default ${(Number(st.default_memory_budget_bytes || 0) / (1024 * 1024)).toFixed(0)})`}>
                <input className="input num" type="number" min={1} step={1} value={budgetMb} placeholder={(Number(st.default_memory_budget_bytes || 0) / (1024 * 1024)).toFixed(0)} data-testid="compare-budget" aria-label="Memory budget MiB" onChange={(e) => setBudgetMb(e.target.value)} style={{ width: 130 }} />
              </Field>
              <Field label="Optional stop strings (comma/newline separated)">
                <input className="input mono" value={stopStrings} data-testid="compare-stop-strings" aria-label="Stop strings" placeholder="e.g. END" onChange={(e) => setStopStrings(e.target.value)} />
              </Field>
              <Field label="Saved run name">
                <input className="input" value={name} data-testid="compare-name" aria-label="Saved run name" onChange={(e) => setName(e.target.value)} />
              </Field>
            </div>
            <div className="row" style={{ gap: 8, marginTop: 10, flexWrap: "wrap", alignItems: "center" }}>
              <Check label="Exclude template-only bytes from denominator (content-only score/denominator; template-only target losses excluded)" checked={excludeTemplate} onChange={setExcludeTemplate} />
              <span className="faint small">raw view has 0 template bytes; template-aware chat exposes template bytes per model and the denominator breakdown.</span>
            </div>
            <div className="row" style={{ gap: 8, marginTop: 10, flexWrap: "wrap", alignItems: "center" }}>
              <button type="button" className="btn primary" disabled={!!busy || !modelA || !modelB} data-testid="compare-run" onClick={() => void run("run")}>
                {busy === "run" ? "Running models sequentially in Python…" : "Run sequential comparison"}
              </button>
              <button type="button" className="btn sm ghost" disabled={!!busy || !modelA || !modelB} data-testid="compare-try-id-diff" onClick={tryTokenIdDiff} title="Requests token-ID subtraction; cross-vocabulary subtraction is rejected explicitly">
                {busy === "id-diff" ? "Checking ID rejection…" : "Try token-ID subtraction (reject across vocabularies)"}
              </button>
              {busy && <span className="pill accent" data-testid="compare-busy">{busy}</span>}
            </div>
            <p className="faint small" style={{ marginTop: 8 }}>
              Comparison loads model A alone, computes authoritative Python scores/hidden pooling/greedy output, releases it, then loads model B
              alone and does the same under the memory budget. The live workspace model, session, cache and revision are never mutated.
              Each completed comparison is saved in this workspace's owner-private store with both runs reopenable.
            </p>
            <Explain title="What is comparable across tokenizers and architectures?">
              <p>
                Source spans map words, whitespace and emoji to each model's own token indices. Rendered role/template boundaries are mapped separately so
                injected defaults or generation prompts are visible as unmatched spans. Bits per byte reports an explicit UTF-8 denominator; enable
                <b> exclude template-only bytes</b> to use only non-template content bytes (and content-only target losses). Cross-vocabulary token-ID
                subtraction is rejected; hidden states are compared only with linear CKA, pooled cosine similarity, or identical-checkpoint raw difference.
              </p>
            </Explain>
          </>
        )}
      </Card>

      <div style={{ height: 12 }} />
      <Card
        title="Saved comparisons (both runs reopenable)"
        hint={`${runs.length} owner-private record(s)`}
        actions={<button type="button" className="btn sm" disabled={!!busy} data-testid="compare-runs-refresh" onClick={() => void refreshRuns()}>Refresh saved</button>}
      >
        {runs.length === 0 ? (
          <p className="muted small" data-testid="compare-runs-empty">No saved comparisons yet. Run a comparison to save both model runs here automatically.</p>
        ) : (
          <div className="scroll-x" style={{ overflowX: "auto" }}>
            <table className="t" data-testid="compare-runs-table">
              <thead><tr><th>run</th><th>models</th><th>created</th><th>model rev</th><th>reopen</th><th></th></tr></thead>
              <tbody>
                {runs.map((r: any) => (
                  <tr key={r.run_id || r.id} data-testid={`compare-saved-${r.run_id || r.id}`}>
                    <td><b>{r.name || "Model comparison"}</b><br /><span className="mono small faint">{r.run_id || r.id}</span></td>
                    <td className="small">
                      <div>A: <span className="mono">{r.models?.a?.model_id ?? "—"}</span></div>
                      <div>B: <span className="mono">{r.models?.b?.model_id ?? "—"}</span></div>
                    </td>
                    <td className="small">{timeText(r.created_at)}</td>
                    <td className="small">{r.model_revision ?? "—"}</td>
                    <td className="small"><Pill tone={r.reopen_supported ? "ok" : "danger"}>{r.reopen_supported ? "both runs" : "unavailable"}</Pill></td>
                    <td>
                      <div className="row" style={{ gap: 4 }}>
                        <button type="button" className="btn sm primary" disabled={!!busy} data-testid={`compare-reopen-${r.run_id || r.id}`} onClick={() => void reopenRun(r.run_id || r.id)}>{busy === `reopen-${r.run_id || r.id}` ? "Reopening…" : "Reopen"}</button>
                        <button type="button" className="btn sm ghost" disabled={!!busy} data-testid={`compare-delete-${r.run_id || r.id}`} onClick={() => void deleteRun(r.run_id || r.id)}>Delete</button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      {result && (
        <div data-testid="compare-result" style={{ marginTop: 12 }}>
          {stale && (
            <div className="dbg-alert dbg-alert-warn" role="status" data-testid="compare-stale-warning" style={{ marginBottom: 8 }}>
              <strong>Displayed comparison is stale relative to the current workspace revision</strong>
              <span>
                Bound to captured workspace model rev {result.model_revision ?? "—"} (active {result.binding?.active_model_id || "—"});
                current workspace is model rev {modelRev} (active {activeId || "—"}). Saved runs keep their own checkpoint/tokenizer fingerprints;
                run a fresh comparison to bind a new result to the current revision.
              </span>
            </div>
          )}
          {reopenedInfo && (
            <div className="pill ok" role="status" data-testid="compare-reopened-info" style={{ display: "block", whiteSpace: "normal", marginBottom: 8 }}>
              Reopened <span className="mono">{reopenedInfo.run_id}</span>: both runs restored ({JSON.stringify(reopenedInfo.runs_restored)}) ·
              digest verified={String(reopenedInfo.digest_verified)} · saved result bound to model rev {reopenedInfo.captured_model_revision ?? "—"} ·
              stale vs current workspace={String(reopenedInfo.stale_relative_to_current_workspace)} · read-only reopen (no live model swap or state mutation).
            </div>
          )}

          <Card
            title={`Comparison result ${result.run_id ? `· ${result.run_id}` : ""}`}
            hint={`captured workspace model rev ${result.model_revision ?? "—"} · active ${result.binding?.active_model_id || "—"} · read-only live state preserved=${String(result.binding?.live_state_preserved !== false)}`}
            actions={
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                <Pill tone={exec?.within_budget ? "ok" : "danger"}>sequential · budget {bytes(Number(exec?.memory_budget_bytes || 0))} · within={String(exec?.within_budget)}</Pill>
                <Pill tone={diff?.zero_differences?.all_reported_differences_zero ? "ok" : diff?.same_model_id ? "warn" : "ghost"} testId="compare-zero-badge">
                  {diff?.zero_differences?.all_reported_differences_zero ? "zero reported differences" : "differences reported"}
                </Pill>
                <Pill tone="ghost" testId="compare-revision-binding">model rev {result.model_revision ?? "—"}</Pill>
              </div>
            }
          >
            <div className="grid3">
              <Stat label="comparison wall time (measured)" value={`${nf(exec?.total_comparison_wall_ms, 1)} ms`} sub="sequential A then B · load includes read + validation" />
              <Stat label="peak estimated additional model memory" value={bytes(Number(exec?.peak_estimated_additional_model_bytes || 0))} sub={`max(A,B) instead of sum ${bytes(Number(exec?.sum_if_loaded_together_bytes || 0))} · derived estimates`} />
              <Stat label="saved / reopenable" value={result.run_id ? result.run_id : (result.saved?.run_id || "—")} sub={`both runs A and B stored owner-private · ${result.labels?.reopen || "reopen from saved comparisons above"}`} />
            </div>
            <div className="grid2" style={{ marginTop: 10, alignItems: "start" }}>
              <ModelSummary side="a" run={ra} />
              <ModelSummary side="b" run={rb} />
            </div>
            <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginTop: 8 }}>
              <Pill>input mode {result.options?.mode}</Pill>
              <Pill>exclude template bytes {String(result.options?.exclude_template_bytes)}</Pill>
              <Pill>sync requested {result.alignment?.primary}</Pill>
              <Pill>hidden method {result.options?.hidden_method}</Pill>
              <Pill>max new tokens {result.options?.max_new_tokens}</Pill>
              <Pill>scoring domain {taA?.scoring_domain || "—"} · objective {taA?.objective_kind || "—"}</Pill>
              {taA?.scoring_domain === "target_sequence" && <Pill tone="accent">target text {esc(result.options?.target_text || "")} (encoder-decoder shifted targets)</Pill>}
              <Pill>live state preserved {String(result.binding?.live_state_preserved !== false)}</Pill>
              <Pill>digest {shortHash(result.digest, 18)}</Pill>
              {result.saved?.created_at && <Pill>saved {timeText(result.saved.created_at)}</Pill>}
            </div>
          </Card>

          <div className="grid2" style={{ marginTop: 12, alignItems: "start" }}>
            <Card title="Scores, scored-coverage denominators & semantic comparability" hint={`teacher-forced Python/PyTorch · ${result.options?.exclude_template_bytes ? "content-only scored coverage selected" : "full rendered scored coverage selected"} · objective ${taA?.objective_kind || "—"}`}>
              <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginBottom: 8 }} data-testid="compare-comparability">
                <Pill tone={sem?.same_scoring_mode && sem?.same_scoring_objective ? "ok" : "warn"}>scoring objective match={String(Boolean(sem?.same_scoring_mode && sem?.same_scoring_objective))}</Pill>
                <Pill tone={sem?.selected_predictive_likelihood?.both_predictive ? "ok" : "warn"} testId="compare-predictive-likelihood">
                  predictive likelihood A={String(sem?.selected_predictive_likelihood?.a)} B={String(sem?.selected_predictive_likelihood?.b)}
                </Pill>
                <Pill tone={sem?.selected_available?.both ? "ok" : "warn"} testId="compare-score-available">score available A={String(sem?.selected_available?.a)} B={String(sem?.selected_available?.b)}</Pill>
                <Pill tone={sem?.cross_tokenizer ? "warn" : "ok"}>{sem?.cross_tokenizer ? "cross-tokenizer" : "same vocabulary"}</Pill>
                <Pill tone={sem?.same_rendered_text ? "ok" : "warn"}>same rendered source text={String(sem?.same_rendered_text)}</Pill>
                <Pill tone={sem?.selected_scored_spans_match ? "ok" : "warn"} testId="compare-scored-spans-match">scored spans/coverage match={String(sem?.selected_scored_spans_match)}</Pill>
                <Pill tone={sem?.bits_per_byte_comparable ? "ok" : "warn"} testId="compare-bpb-comparable">comparable BPB={String(sem?.bits_per_byte_comparable)}</Pill>
                <Pill tone={sem?.strict_same_condition ? "ok" : "ghost"}>strict same condition={String(sem?.strict_same_condition)}</Pill>
                <Pill tone={sem?.token_ids?.comparable ? "ok" : "warn"} testId="compare-token-id-note">
                  token IDs {sem?.token_ids?.subtracted ? "subtracted" : (sem?.token_ids?.comparable ? "comparable (reported, not subtracted)" : "never subtracted (cross-vocabulary rejected)")}
                </Pill>
              </div>
              {sem?.comparable_bpb_withheld_reason && (
                <div className="dbg-alert dbg-alert-warn" role="status" data-testid="compare-bpb-withheld" style={{ marginBottom: 8 }}>
                  <strong>Comparable BPB withheld</strong>
                  <span>{sem.comparable_bpb_withheld_reason}. {sem?.selected_scored_spans_match_reason}</span>
                </div>
              )}
              {(sem?.warnings || []).length > 0 && (
                <div className="dbg-alert dbg-alert-warn" role="status" data-testid="compare-semantic-warnings" style={{ marginBottom: 8 }}>
                  <strong>Semantic comparability notes</strong>
                  <ul className="small" style={{ margin: "4px 0 0 16px", padding: 0 }}>
                    {(sem.warnings || []).map((w: string, i: number) => <li key={i}>{w}</li>)}
                  </ul>
                </div>
              )}
              <div className="scroll-x" style={{ overflowX: "auto" }}>
                <table className="t" data-testid="compare-score-table">
                  <thead><tr><th>metric</th><th>Model A</th><th>Model B</th></tr></thead>
                  <tbody>
                    <tr><td>scoring mode / objective</td><td className="small"><span className="mono">{ra?.scoring_mode}</span></td><td className="small"><span className="mono">{rb?.scoring_mode}</span></td></tr>
                    <tr><td>objective, predictive likelihood &amp; availability</td><td>{objectiveCell(taA)}</td><td>{objectiveCell(taB)}</td></tr>
                    <tr><td>source prompt tokens / target tokens</td><td>{intf(ra?.rendered?.token_count)} source{ra?.target?.provided ? ` · ${intf(ra?.target?.token_count)} target` : ""}</td><td>{intf(rb?.rendered?.token_count)} source{rb?.target?.provided ? ` · ${intf(rb?.target?.token_count)} target` : ""}</td></tr>
                    <tr><td>scored target positions</td><td>{taA?.token_count === 0 && !taA?.available ? <>0 <span className="pill warn">(zero targets: BPB is unavailable/null, never 0)</span></> : intf(taA?.token_count)}</td><td>{taB?.token_count === 0 && !taB?.available ? <>0 <span className="pill warn">(zero targets: BPB is unavailable/null, never 0)</span></> : intf(taB?.token_count)}</td></tr>
                    <tr><td>sequence NLL (nats, selected) / full-rendered</td><td className="num">{nf(taA?.nats, 6)}</td><td className="num">{nf(taB?.nats, 6)}</td></tr>
                    <tr><td>mean NLL / target token (nats)</td><td className="num">{nf(taA?.mean_nats_per_token, 6)}</td><td className="num">{nf(taB?.mean_nats_per_token, 6)}</td></tr>
                    <tr><td>total bits (nats / ln 2)</td><td className="num">{nf(taA?.bits, 5)}</td><td className="num">{nf(taB?.bits, 5)}</td></tr>
                    <tr data-testid="compare-bpb-row"><td><b>{bpbRowLabel}</b></td><td className="num" data-testid="compare-bpb-a"><b>{bpbCell(taA)}</b></td><td className="num" data-testid="compare-bpb-b"><b>{bpbCell(taB)}</b></td></tr>
                    <tr>
                      <td>denominator mode / basis</td>
                      <td className="small">
                        <span className="mono">{taA?.denominator?.mode}</span><br />
                        {taA?.denominator?.basis}
                      </td>
                      <td className="small">
                        <span className="mono">{taB?.denominator?.mode}</span><br />
                        {taB?.denominator?.basis}
                      </td>
                    </tr>
                    <tr data-testid="compare-denominator">
                      <td>actual scored UTF-8 coverage (denominator)</td>
                      <td className="num" data-testid="compare-denominator-a">
                        <b>{taA?.available ? `${intf(taA?.denominator?.bytes)} bytes` : `— unavailable (${taA?.reason || "no score"})`}</b>
                        {" · "}excluded template {intf(taA?.denominator?.excluded_template_bytes)} B · unscored rendered {intf(taA?.denominator?.unscored_rendered_utf8_bytes)} B
                        <div className="faint small">rendered {intf(taA?.denominator?.rendered_utf8_bytes)} = template-only {intf(taA?.denominator?.template_only_utf8_bytes)} + content {intf(taA?.denominator?.content_utf8_bytes)}; scored target coverage = union of scored token spans (no double-counting byte-fallback/emoji pieces)</div>
                        {taA?.denominator?.unscored_content_utf8_bytes != null && <div className="faint small">unscored content {intf(taA?.denominator?.unscored_content_utf8_bytes)} B; template-only excluded {intf(taA?.denominator?.template_only_utf8_bytes)} B</div>}
                      </td>
                      <td className="num" data-testid="compare-denominator-b">
                        <b>{taB?.available ? `${intf(taB?.denominator?.bytes)} bytes` : `— unavailable (${taB?.reason || "no score"})`}</b>
                        {" · "}excluded template {intf(taB?.denominator?.excluded_template_bytes)} B · unscored rendered {intf(taB?.denominator?.unscored_rendered_utf8_bytes)} B
                        <div className="faint small">rendered {intf(taB?.denominator?.rendered_utf8_bytes)} = template-only {intf(taB?.denominator?.template_only_utf8_bytes)} + content {intf(taB?.denominator?.content_utf8_bytes)}; scored target coverage = union of scored token spans (no double-counting byte-fallback/emoji pieces)</div>
                        {taB?.denominator?.unscored_content_utf8_bytes != null && <div className="faint small">unscored content {intf(taB?.denominator?.unscored_content_utf8_bytes)} B; template-only excluded {intf(taB?.denominator?.template_only_utf8_bytes)} B</div>}
                      </td>
                    </tr>
                    <tr><td>full rendered score per scored byte</td><td className="num">{taA?.full_rendered?.available ? nf(taA.full_rendered.bits_per_byte, 6) : `— unavailable (${taA?.full_rendered?.reason || "no score"})`} <span className="faint small">({intf(taA?.full_rendered?.scored_utf8_bytes ?? taA?.full_rendered?.denominator_bytes)} scored B)</span></td><td className="num">{taB?.full_rendered?.available ? nf(taB.full_rendered.bits_per_byte, 6) : `— unavailable (${taB?.full_rendered?.reason || "no score"})`} <span className="faint small">({intf(taB?.full_rendered?.scored_utf8_bytes ?? taB?.full_rendered?.denominator_bytes)} scored B)</span></td></tr>
                    <tr><td>content-only score per scored byte</td><td className="num">{taA?.content_only?.available ? nf(taA.content_only.bits_per_byte, 6) : <>— unavailable <span className="faint small">({taA?.content_only?.reason || "no score"})</span></>} <span className="faint small">({intf(taA?.content_only?.scored_utf8_bytes ?? taA?.content_only?.denominator_bytes)} content B)</span></td><td className="num">{taB?.content_only?.available ? nf(taB.content_only.bits_per_byte, 6) : <>— unavailable <span className="faint small">({taB?.content_only?.reason || "no score"})</span></>} <span className="faint small">({intf(taB?.content_only?.scored_utf8_bytes ?? taB?.content_only?.denominator_bytes)} content B)</span></td></tr>
                    <tr><td>template-only score (info)</td><td className="num">{taA?.template_only?.available ? nf(taA.template_only.bits_per_byte, 6) : <>— unavailable <span className="faint small">({taA?.template_only?.reason || "no score"})</span></>} <span className="faint small">({intf(taA?.template_only?.scored_utf8_bytes ?? taA?.template_only?.denominator_bytes)} template B)</span></td><td className="num">{taB?.template_only?.available ? nf(taB.template_only.bits_per_byte, 6) : <>— unavailable <span className="faint small">({taB?.template_only?.reason || "no score"})</span></>} <span className="faint small">({intf(taB?.template_only?.scored_utf8_bytes ?? taB?.template_only?.denominator_bytes)} template B)</span></td></tr>
                    <tr><td>Δ scored-bits/byte (B − A, only matched objectives, scored spans &amp; predictive likelihood)</td><td colSpan={2} className="num">{sem?.bits_per_byte_comparable ? nf(diff?.bits_per_byte_b_minus_a, 6) : <>withheld: {sem?.comparable_bpb_withheld_reason || "not comparable"}</>}</td></tr>
                    <tr><td>Δ full scored NLL nats (B − A, matched scoring text + objective)</td><td colSpan={2} className="num">{diff?.full_rendered_nats_comparable ? nf(diff?.full_rendered_nats_b_minus_a, 6) : "unsupported: scoring text, objective or predictive semantics differ"}</td></tr>
                    <tr><td>per-token loss max abs Δ</td><td colSpan={2}>{diff?.teacher_forced_loss_max_abs_diff != null ? nf(diff.teacher_forced_loss_max_abs_diff, 9) : <span className="faint small">unsupported: {diff?.teacher_forced_loss_diff_reason || "different tokenization"}</span>}</td></tr>
                    <tr data-testid="compare-scored-spans-row">
                      <td>matched scored spans / coverage basis</td>
                      <td colSpan={2} className="small">
                        <Pill tone={sem?.selected_scored_spans_match ? "ok" : "warn"}>{String(sem?.selected_scored_spans_match)}</Pill>{" "}
                        {sem?.selected_scored_spans_match_reason} · text digest match={String(sem?.selected_scoring_text_digest_match)} · bytes A {JSON.stringify(sem?.selected_scored_utf8_bytes?.a)} / B {JSON.stringify(sem?.selected_scored_utf8_bytes?.b)}
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
              <details style={{ marginTop: 8 }} open data-testid="compare-unscored-spans">
                <summary className="small"><b>Unscored spans excluded from the selected denominator (reported per side)</b></summary>
                <div className="grid2" style={{ alignItems: "start", marginTop: 4 }}>
                  {(["a", "b"] as const).map((side) => {
                    const t = side === "a" ? taA : taB;
                    const spans: any[] = Array.isArray(t?.unscored_spans) ? t!.unscored_spans : [];
                    const shown = spans.slice(0, 24);
                    return (
                      <div key={side} data-testid={`compare-unscored-${side}`}>
                        <div className="small" style={{ marginBottom: 3 }}>
                          <Pill tone={side === "a" ? "accent" : "ghost"}>Model {side.toUpperCase()}</Pill>{" "}
                          {spans.length} span(s) · {intf(spans.reduce((acc: number, s: any) => acc + Number(s?.utf8_bytes || 0), 0))} B unscored
                        </div>
                        {spans.length === 0 ? <p className="faint small">No unscored spans reported for this objective.</p> : (
                          <div className="scroll-x" style={{ overflowX: "auto", maxHeight: 170, overflowY: "auto" }}>
                            <table className="t">
                              <thead><tr><th>rendered span</th><th>text</th><th style={{ textAlign: "right" }}>bytes</th><th>reason</th></tr></thead>
                              <tbody>
                                {shown.map((s: any, i: number) => (
                                  <tr key={i}>
                                    <td className="mono small">{JSON.stringify(s.rendered_span)}</td>
                                    <td className="mono small">{esc(s.text)}{s.text_truncated ? "…" : ""}</td>
                                    <td className="num" style={{ textAlign: "right" }}>{intf(s.utf8_bytes)}</td>
                                    <td className="small faint">{s.reason}</td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                            {spans.length > shown.length && <div className="faint small">+{spans.length - shown.length} more span(s)</div>}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </details>
              <p className="faint small" style={{ marginTop: 6 }}>
                {taA?.formula}<br />
                Denominators use only actual scored target token UTF-8 coverage (union of token spans; unscored spans such as causal token 0 are excluded and reported;
                overlapping byte-fallback/emoji pieces are counted once). Zero scored targets yield BPB null, never zero. Content/template splits are marked unavailable
                on ambiguous mixed template/content boundaries. Bidirectional unmasked same-position reconstruction is labelled separately and never produces comparable BPB;
                encoder-decoder scoring is unavailable without supplied target text and otherwise uses shifted decoder targets. Scores are authoritative Python/PyTorch;
                bits, means and deltas are derived arithmetic. No absolute ranking is produced.
              </p>
            </Card>

            <Card title="Hidden representations (declared method only)" hint={hidden?.available ? `${hidden?.requested_method} · ${hidden?.declared_basis}` : `unavailable · ${hidden?.reason || "—"}`}>
              <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginBottom: 8 }} data-testid="compare-hidden">
                <Pill tone="accent">method {hidden?.requested_method}</Pill>
                <Pill>streams A {hidden?.streams?.a || "—"} ↔ B {hidden?.streams?.b || "—"}</Pill>
                <Pill>widths A {hidden?.dimensions?.a ?? "—"} · B {hidden?.dimensions?.b ?? "—"}</Pill>
                <Pill>aligned units {hidden?.aligned_units ?? "—"}</Pill>
                <Pill tone={hidden?.available ? "ok" : "warn"}>{hidden?.available ? "available" : `unavailable: ${hidden?.reason || "—"}`}</Pill>
                {hidden?.same_checkpoint_weights && <Pill tone="ok">same checkpoint weights (raw basis valid)</Pill>}
              </div>
              <p className="small" style={{ marginTop: 0 }} data-testid="compare-hidden-basis"><b>Declared basis / similarity:</b> {hidden?.declared_basis || "—"}</p>
              {(hidden?.requested_method === "raw_difference" && !hidden?.same_checkpoint_weights) && (
                <div className="dbg-alert dbg-alert-warn"><strong>Raw hidden subtraction rejected for distinct checkpoints</strong><span>Use linear CKA or pooled cosine similarity; raw vectors live in model-specific learned bases.</span></div>
              )}
              {hidden?.available && hidden?.metrics && (
                <div className="grid3" style={{ marginBottom: 8 }}>
                  {hidden.metrics.linear_cka != null && <Stat label="linear CKA" value={nf(hidden.metrics.linear_cka, 6)} sub={`centered Gram similarity · n=${hidden.metrics.aligned_units} units`} />}
                  {hidden.metrics.mean_cosine != null && <Stat label="mean pooled cosine" value={nf(hidden.metrics.mean_cosine, 6)} sub={`min ${nf(hidden.metrics.min_cosine, 4)} · max ${nf(hidden.metrics.max_cosine, 4)}`} />}
                  {hidden.metrics.pooled_max_abs_diff != null && <Stat label="pooled max abs diff" value={nf(hidden.metrics.pooled_max_abs_diff, 9)} sub={`max L2 diff ${nf(hidden.metrics.pooled_max_l2_diff, 9)} · identical basis`} />}
                </div>
              )}
              {Array.isArray(hidden?.per_unit) && hidden.per_unit.length > 0 && (
                <div className="scroll-x" style={{ overflowX: "auto", maxHeight: 230, overflowY: "auto" }}>
                  <table className="t" data-testid="compare-hidden-units">
                    <thead><tr><th>unit</th><th>kind</th><th>A norm</th><th>B norm</th><th>cosine / diff</th></tr></thead>
                    <tbody>
                      {hidden.per_unit.map((u: any, i: number) => (
                        <tr key={i}>
                          <td className="mono small">{esc(u.text)} <span className="faint">{JSON.stringify(u.source_span)}</span></td>
                          <td className="small">{u.kind}</td>
                          <td className="num">{nf(u.a_norm, 4)}</td>
                          <td className="num">{nf(u.b_norm, 4)}</td>
                          <td className="num">{u.cosine != null ? `cos ${nf(u.cosine, 6)}` : (u.max_abs_diff != null ? `maxΔ ${nf(u.max_abs_diff, 9)} · L2 ${nf(u.l2_diff, 9)}` : "—")}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
              <p className="faint small" style={{ marginTop: 6 }}>
                {hidden?.labels?.similarity_only} {hidden?.labels?.basis}
              </p>
            </Card>
          </div>

          <Card title="Generated byte-prefix alignment & different stop rules" hint={`greedy deterministic · A tokens/s ${nf(ra?.timing?.tokens_per_second, 2)} · B tokens/s ${nf(rb?.timing?.tokens_per_second, 2)}`} style={{ marginTop: 12 }}>
            <div className="grid2" style={{ alignItems: "start" }}>
              {(["a", "b"] as const).map((side) => {
                const runSide = side === "a" ? ra : rb;
                const gen = runSide?.generation || {};
                return (
                  <div key={side} data-testid={`compare-generation-${side}`}>
                    <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginBottom: 4 }}>
                      <Pill tone="accent">Model {side.toUpperCase()}</Pill>
                      {gen.available ? (
                        <>
                          <Pill tone={gen.stop_reason === "eos" ? "ok" : "ghost"}>stop reason {gen.stop_reason}</Pill>
                          <Pill>{gen.generated_token_count} tokens · {gen.generated_utf8_bytes} UTF-8 bytes</Pill>
                          <Pill>{gen.driver}</Pill>
                        </>
                      ) : (
                        <Pill tone="warn">generation unavailable: {gen.reason}</Pill>
                      )}
                    </div>
                    {gen.available ? (
                      <>
                        <div className="mono small" style={{ whiteSpace: "pre-wrap", background: "var(--surface-2)", border: "1px solid var(--border)", borderRadius: 6, padding: 8, minHeight: 48 }} data-testid={`compare-generated-text-${side}`}>
                          {esc(gen.text) || <span className="faint">∅ (empty decoded generated text)</span>}
                        </div>
                        <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginTop: 6 }}>
                          <Pill>tokens/s {nf(runSide?.timing?.tokens_per_second, 2)} (separate unit)</Pill>
                          <Pill>bytes/s {nf(runSide?.timing?.bytes_per_second, 2)} (separate unit)</Pill>
                          <Pill>effective max {gen.effective_max_new_tokens} / requested {gen.requested_max_new_tokens}{gen.cap_applied ? " · cap applied" : ""}</Pill>
                          {gen.architecture_generation_limit != null && <Pill>architecture gen limit {gen.architecture_generation_limit}</Pill>}
                        </div>
                        <p className="faint small" style={{ marginTop: 4 }}>{gen.method} {gen.labels?.stop} {gen.labels?.architecture_limit || ""} {gen.unsupported_features?.length ? `Unsupported: ${gen.unsupported_features.join(", ")}.` : ""}</p>
                      </>
                    ) : (
                      <p className="small faint">{gen.detail || gen.reason} {gen.labels?.architecture || ""}</p>
                    )}
                  </div>
                );
              })}
            </div>
            <div style={{ marginTop: 10 }} data-testid="compare-prefix">
              <span className="label">Generated UTF-8 byte prefix alignment</span>
              {prefix?.available ? (
                <>
                  <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginTop: 4 }}>
                    <Pill tone={prefix.identical ? "ok" : "warn"} testId="compare-prefix-status">{prefix.identical ? "identical generated byte prefix" : "generated outputs diverge"}</Pill>
                    <Pill>common prefix {prefix.common_prefix_bytes} bytes</Pill>
                    <Pill>first divergence byte {prefix.first_divergence_byte == null ? "none" : prefix.first_divergence_byte}</Pill>
                    <Pill>A {prefix.a_total_bytes} B · B {prefix.b_total_bytes} B</Pill>
                  </div>
                  <div className="mono small" style={{ whiteSpace: "pre-wrap", marginTop: 4 }}>common: {esc(prefix.common_text) || "∅"}</div>
                  {!prefix.identical && (
                    <div className="small" style={{ marginTop: 4 }}>
                      <div>A next: <span className="mono">{esc(prefix.a_next_text) || "∅"}</span> <span className="faint mono">hex {prefix.a_next_hex}</span></div>
                      <div>B next: <span className="mono">{esc(prefix.b_next_text) || "∅"}</span> <span className="faint mono">hex {prefix.b_next_hex}</span></div>
                    </div>
                  )}
                  <p className="faint small" style={{ marginTop: 4 }}>{prefix.alignment}</p>
                </>
              ) : (
                <p className="small faint">Byte-prefix alignment unavailable: {prefix?.reason} (A available={String(prefix?.a_available)} {prefix?.a_reason || ""}; B available={String(prefix?.b_available)} {prefix?.b_reason || ""}).</p>
              )}
            </div>
            <div style={{ marginTop: 12 }} data-testid="compare-stop-rules">
              <span className="label">Stop rules comparison</span>
              <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginTop: 4, marginBottom: 6 }}>
                <Pill tone={stopCmp?.same_stop_rules ? "ok" : "warn"}>same stop rules={String(stopCmp?.same_stop_rules)}</Pill>
                <Pill tone={stopCmp?.eos_id_comparison?.same_vocabulary ? "ok" : "warn"}>
                  EOS ID comparison {stopCmp?.eos_id_comparison?.same_vocabulary ? "same vocabulary" : "cross-vocabulary IDs not subtracted"}
                </Pill>
                {(stopCmp?.differences || []).map((d: any) => (
                  <Pill key={d.field} tone="ghost">{d.field}: A {JSON.stringify(d.a)} ↔ B {JSON.stringify(d.b)}</Pill>
                ))}
              </div>
              <div className="scroll-x" style={{ overflowX: "auto" }}>
                <table className="t" data-testid="compare-stop-table">
                  <thead><tr><th>stop rule</th><th>Model A (vocabulary-local)</th><th>Model B (vocabulary-local)</th></tr></thead>
                  <tbody>
                    <tr><td>EOS ids (local to tokenizer)</td><td className="mono small">{(stopCmp?.a?.eos_ids || []).join(", ") || "—"}</td><td className="mono small">{(stopCmp?.b?.eos_ids || []).join(", ") || "—"}</td></tr>
                    <tr><td>EOS token texts/pieces</td><td className="small">{(stopCmp?.a?.eos_texts || []).map((x: any) => `${esc(x.text)} (${esc(x.piece)})`).join(" · ") || "—"}</td><td className="small">{(stopCmp?.b?.eos_texts || []).map((x: any) => `${esc(x.text)} (${esc(x.piece)})`).join(" · ") || "—"}</td></tr>
                    <tr><td>template kind / generation prompt</td><td className="small">{stopCmp?.a?.template_kind} · {String(stopCmp?.a?.generation_prompt)}</td><td className="small">{stopCmp?.b?.template_kind} · {String(stopCmp?.b?.generation_prompt)}</td></tr>
                    <tr><td>stop strings (supports list)</td><td className="small">{JSON.stringify(stopCmp?.a?.stop_strings || [])} · supported={String(stopCmp?.a?.stop_strings_supported)}</td><td className="small">{JSON.stringify(stopCmp?.b?.stop_strings || [])} · supported={String(stopCmp?.b?.stop_strings_supported)}</td></tr>
                    <tr><td>effective max new tokens</td><td>{stopCmp?.a?.effective_max_new_tokens ?? "—"} / requested {stopCmp?.a?.requested_max_new_tokens ?? "—"} · cap={String(stopCmp?.a?.cap_applied)}</td><td>{stopCmp?.b?.effective_max_new_tokens ?? "—"} / requested {stopCmp?.b?.requested_max_new_tokens ?? "—"} · cap={String(stopCmp?.b?.cap_applied)}</td></tr>
                    <tr><td>architecture generation limit</td><td>{stopCmp?.a?.architecture_generation_limit ?? "—"}</td><td>{stopCmp?.b?.architecture_generation_limit ?? "—"}</td></tr>
                    <tr><td>context limit</td><td>{stopCmp?.a?.context_limit ?? "—"}</td><td>{stopCmp?.b?.context_limit ?? "—"}</td></tr>
                    <tr><td>observed stop reason</td><td>{stopCmp?.a?.stop_reason ?? "—"}</td><td>{stopCmp?.b?.stop_reason ?? "—"}</td></tr>
                    <tr><td>unsupported stop features</td><td className="small">{JSON.stringify(stopCmp?.a?.unsupported_features || [])}</td><td className="small">{JSON.stringify(stopCmp?.b?.unsupported_features || [])}</td></tr>
                  </tbody>
                </table>
              </div>
              <p className="faint small" style={{ marginTop: 4 }}>{stopCmp?.labels?.stop_rules} {stopCmp?.eos_id_comparison?.note}</p>
            </div>
          </Card>

          <Card title="Rendered views: raw source vs template-aware renderings" hint={`view toggle · raw mode ${viewRaw?.mode || "—"} · templates match=${String(viewTemplate?.same_rendered_text)}`} style={{ marginTop: 12 }}>
            <div className="row" style={{ gap: 8, alignItems: "center", marginBottom: 8, flexWrap: "wrap" }}>
              <Seg
                value={resultView}
                onChange={(v) => setResultView(v as "raw" | "template")}
                label="Result view"
                options={[
                  { v: "raw", l: "Raw source view" },
                  { v: "template", l: "Template-aware rendered view" },
                ]}
              />
              <Pill tone="ghost">source content {viewRaw?.content_utf8_bytes ?? "—"} UTF-8 bytes</Pill>
            </div>
            {resultView === "raw" ? (
              <div data-testid="compare-view-raw">
                {viewRaw?.mode === "chat" ? (
                  <div className="scroll-x"><table className="t">
                    <thead><tr><th>message</th><th>role</th><th>source content (escaped)</th><th style={{ textAlign: "right" }}>UTF-8 bytes</th></tr></thead>
                    <tbody>
                      {(viewRaw.messages || []).map((m: any, i: number) => (
                        <tr key={i}>
                          <td className="mono small">message:{i}</td><td>{m.role}</td>
                          <td className="mono small" style={{ whiteSpace: "pre-wrap" }}>{esc(m.content)}</td>
                          <td className="num" style={{ textAlign: "right" }}>{Number(viewRaw.source_segments?.[i]?.utf8_bytes ?? 0)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table></div>
                ) : (
                  <div className="mono small" style={{ whiteSpace: "pre-wrap", background: "var(--surface-2)", border: "1px solid var(--border)", borderRadius: 6, padding: 8 }} data-testid="compare-raw-text-view">{esc(viewRaw?.raw_text) || <span className="faint">∅</span>}</div>
                )}
                <p className="faint small" style={{ marginTop: 6 }}>{viewRaw?.labels?.raw_view}</p>
              </div>
            ) : (
              <div data-testid="compare-view-template">
                <div className="grid2" style={{ alignItems: "start" }}>
                  {(["a", "b"] as const).map((side) => {
                    const tv = viewTemplate?.[side];
                    const runSide = side === "a" ? ra : rb;
                    return (
                      <div key={side} data-testid={`compare-template-${side}`}>
                        <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginBottom: 4 }}>
                          <Pill tone="accent">Model {side.toUpperCase()} rendered</Pill>
                          <Pill>template {tv?.template_kind || "—"}</Pill>
                          <Pill>{tv?.rendered_utf8_bytes ?? "—"} UTF-8 bytes</Pill>
                          <Pill>template-only {tv?.template_only_utf8_bytes ?? "—"} B</Pill>
                          <Pill>default system {String(tv?.default_system_applied)}</Pill>
                        </div>
                        <div className="mono small" style={{ whiteSpace: "pre-wrap", background: "var(--surface-2)", border: "1px solid var(--border)", borderRadius: 6, padding: 8, maxHeight: 180, overflowY: "auto" }} data-testid={`compare-rendered-text-${side}`}>{esc(tv?.rendered_text) || <span className="faint">∅</span>}</div>
                        {runSide?.rendered?.template_mismatch && <div className="pill danger" style={{ marginTop: 4 }}>template segment mismatch flagged</div>}
                        <div className="small faint" style={{ marginTop: 4 }}>template spans: {(tv?.template_spans || []).length} · segments: {(tv?.segments || []).length} · tokenizer encoder {runSide?.rendered?.encoder}</div>
                      </div>
                    );
                  })}
                </div>
                <div style={{ marginTop: 10 }}>
                  <span className="label">Rendered role / template boundary map</span>
                  <div className="scroll-x" style={{ overflowX: "auto", maxHeight: 240, overflowY: "auto", marginTop: 4 }}>
                    <table className="t" data-testid="compare-role-boundaries">
                      <thead><tr><th>side</th><th>kind</th><th>role/source</th><th>span</th><th>text (escaped)</th><th style={{ textAlign: "right" }}>bytes</th><th>matched</th></tr></thead>
                      <tbody>
                        {["a", "b"].map((side) => {
                          const segs = side === "a" ? (align?.semantic_boundary?.role_boundaries?.a || []) : (align?.semantic_boundary?.role_boundaries?.b || []);
                          const unmatched = new Set((side === "a" ? align?.semantic_boundary?.role_boundaries?.unmatched_segments_a : align?.semantic_boundary?.role_boundaries?.unmatched_segments_b) || []);
                          return segs.map((s: any, i: number) => {
                            const um = [...unmatched].some((u: any) => u.start === s.start && u.end === s.end && u.text === s.text && u.kind === s.kind);
                            return (
                              <tr key={`${side}-${i}`}>
                                <td><Pill tone={side === "a" ? "accent" : "ghost"}>{side.toUpperCase()}</Pill></td>
                                <td className="small">{s.kind}{s.template ? " · template" : ""}</td>
                                <td className="small">{s.role || "—"}<br /><span className="faint mono">{s.source || "—"}{s.message_index != null ? ` #${s.message_index}` : ""}</span></td>
                                <td className="mono small">[{s.start}, {s.end})</td>
                                <td className="mono small" style={{ whiteSpace: "pre-wrap" }}>{esc(s.text)}</td>
                                <td className="num" style={{ textAlign: "right" }}>{s.utf8_bytes}</td>
                                <td><Pill tone={um ? "warn" : "ok"}>{um ? "unmatched" : "matched"}</Pill></td>
                              </tr>
                            );
                          });
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            )}
          </Card>

          <Card
            title="Synchronization & visible mapping"
            hint={`requested primary ${align?.primary} · viewing ${alignView}`}
            style={{ marginTop: 12 }}
            actions={
              <Seg
                value={alignView}
                onChange={(v) => setAlignView(v as any)}
                label="Alignment view"
                options={[
                  { v: "semantic_boundary", l: "Semantic boundary" },
                  { v: "normalized_depth", l: "Normalized depth" },
                ]}
              />
            }
          >
            {alignView === "semantic_boundary" ? (
              <div data-testid="compare-align-semantic">
                <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginBottom: 8 }}>
                  <Pill tone="accent">{semAlign?.mode || "semantic_boundary"}</Pill>
                  <Pill>{semAlign?.matched_units ?? 0}/{semAlign?.unit_count ?? 0} source units matched</Pill>
                  <Pill tone={semAlign?.content_byte_alignment?.same_content_bytes ? "ok" : "warn"}>content byte alignment {JSON.stringify(semAlign?.content_byte_alignment)}</Pill>
                  <Pill tone={(semAlign?.unmatched_spans || []).length ? "warn" : "ok"}>unmatched spans {(semAlign?.unmatched_spans || []).length}</Pill>
                </div>
                <div className="scroll-x" style={{ overflowX: "auto", maxHeight: 300, overflowY: "auto" }}>
                  <table className="t" data-testid="compare-source-units">
                    <thead><tr><th>source unit</th><th>kind</th><th>span</th><th>Model A tokens (ids vocabulary-local)</th><th>Model B tokens (ids vocabulary-local)</th><th>match</th></tr></thead>
                    <tbody>
                      {(semAlign?.source_units || []).map((u: any) => (
                        <tr key={u.index} data-testid={`compare-unit-${u.index}`}>
                          <td className="mono small">{esc(u.text)} <span className="faint">{u.utf8_bytes} B UTF-8</span></td>
                          <td className="small">{u.kind}</td>
                          <td className="mono small">{u.source} {JSON.stringify(u.source_span)}</td>
                          <td className="small">
                            <span className="pill ghost" style={{ marginRight: 4 }}>{u.a?.token_count ?? 0} tok</span>
                            {(u.a?.tokens || []).map((t: any, i: number) => (
                              <span key={i} className="chip-tok" title={`id ${t.id} · offsets ${JSON.stringify(t.offsets)} · source span ${JSON.stringify(t.source_span)}`}>
                                {esc(t.piece)} <span className="faint">#{t.id}</span>
                              </span>
                            ))}
                          </td>
                          <td className="small">
                            <span className="pill ghost" style={{ marginRight: 4 }}>{u.b?.token_count ?? 0} tok</span>
                            {(u.b?.tokens || []).map((t: any, i: number) => (
                              <span key={i} className="chip-tok" title={`id ${t.id} · offsets ${JSON.stringify(t.offsets)} · source span ${JSON.stringify(t.source_span)}`}>
                                {esc(t.piece)} <span className="faint">#{t.id}</span>
                              </span>
                            ))}
                          </td>
                          <td><Pill tone={u.matched ? "ok" : "warn"}>{u.matched ? "matched" : "unmatched"}</Pill></td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                {(semAlign?.unmatched_spans || []).length > 0 && (
                  <div style={{ marginTop: 10 }} data-testid="compare-unmatched-spans">
                    <span className="label">Unmatched spans (templates, roles, source mappings)</span>
                    <div className="scroll-x" style={{ overflowX: "auto", maxHeight: 180, overflowY: "auto", marginTop: 4 }}>
                      <table className="t">
                        <thead><tr><th>side</th><th>kind</th><th>role/source</th><th>span</th><th>text (escaped)</th><th>reason</th></tr></thead>
                        <tbody>
                          {(semAlign.unmatched_spans || []).map((u: any, i: number) => (
                            <tr key={i}>
                              <td><Pill>{String(u.side).toUpperCase()}</Pill></td>
                              <td className="small">{u.kind}</td>
                              <td className="small">{u.role || u.source || "—"}</td>
                              <td className="mono small">{JSON.stringify(u.span)}</td>
                              <td className="mono small">{esc(u.text)}</td>
                              <td className="small faint">{u.reason}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
                <div style={{ marginTop: 10 }} data-testid="compare-role-message-map">
                  <span className="label">Source message / content boundary mapping</span>
                  <div className="scroll-x" style={{ overflowX: "auto", marginTop: 4 }}>
                    <table className="t">
                      <thead><tr><th>message</th><th>role</th><th>A content span / bytes</th><th>B content span / bytes</th><th>same content</th></tr></thead>
                      <tbody>
                        {(semAlign?.role_boundaries?.messages || []).map((m: any) => (
                          <tr key={m.message_index}>
                            <td className="mono small">message:{m.message_index}</td>
                            <td>{m.role || "—"}</td>
                            <td className="small">[{m.a?.content_start}, {m.a?.content_end}) · {m.a?.content_utf8_bytes} B<div className="faint">injected template spans {JSON.stringify(m.a?.injected_template_spans || [])}</div></td>
                            <td className="small">[{m.b?.content_start}, {m.b?.content_end}) · {m.b?.content_utf8_bytes} B<div className="faint">injected template spans {JSON.stringify(m.b?.injected_template_spans || [])}</div></td>
                            <td><Pill tone={m.same_content_text && m.same_content_bytes ? "ok" : "warn"}>text={String(m.same_content_text)} · bytes={String(m.same_content_bytes)}</Pill></td>
                          </tr>
                        ))}
                        {(!semAlign?.role_boundaries?.messages || semAlign.role_boundaries.messages.length === 0) && (
                          <tr><td colSpan={5} className="muted small">Only injected/template boundaries exist for this input view; raw source has a single content span.</td></tr>
                        )}
                      </tbody>
                    </table>
                  </div>
                  <p className="faint small" style={{ marginTop: 4 }}>
                    Injected default system segments: A {(semAlign?.role_boundaries?.injected_system?.a || []).length} · B {(semAlign?.role_boundaries?.injected_system?.b || []).length}.
                    {semAlign?.mapping_statement}
                  </p>
                </div>
              </div>
            ) : (
              <div data-testid="compare-align-depth">
                <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginBottom: 8 }}>
                  <Pill tone="accent">{depthAlign?.mode || "normalized_depth"}</Pill>
                  <Pill>A {depthAlign?.a?.layer_count ?? "—"} layers · B {depthAlign?.b?.layer_count ?? "—"} layers</Pill>
                  <Pill>depth tolerance {depthAlign?.tolerance} · matched pairs {depthAlign?.matched_pairs ?? "—"}</Pill>
                  <Pill tone={(depthAlign?.unmatched_layers_a || []).length ? "warn" : "ok"}>unmatched A layers {JSON.stringify(depthAlign?.unmatched_layers_a || [])}</Pill>
                  <Pill tone={(depthAlign?.unmatched_layers_b || []).length ? "warn" : "ok"}>unmatched B layers {JSON.stringify(depthAlign?.unmatched_layers_b || [])}</Pill>
                </div>
                <div className="scroll-x" style={{ overflowX: "auto", maxHeight: 280, overflowY: "auto" }}>
                  <table className="t" data-testid="compare-depth-map">
                    <thead><tr><th>Model A layer</th><th>A normalized depth</th><th>Model B layer</th><th>B normalized depth</th><th>Δ depth</th><th>matched ≤ tol</th><th>A only ops</th><th>B only ops</th></tr></thead>
                    <tbody>
                      {(depthAlign?.mapping || []).map((row: any, i: number) => (
                        <tr key={i}>
                          <td className="small"><b className="mono">{row.a_layer_id}</b> · {row.a_kind}<br /><span className="faint">{row.a_stream}</span></td>
                          <td className="num">{nf(row.a_depth, 3)}</td>
                          <td className="small">{row.b_layer_id ? <><b className="mono">{row.b_layer_id}</b> · {row.b_kind}<br /><span className="faint">{row.b_stream}</span></> : "—"}</td>
                          <td className="num">{nf(row.b_depth, 3)}</td>
                          <td className="num">{nf(row.depth_delta, 3)}</td>
                          <td><Pill tone={row.matched_within_tolerance ? "ok" : "warn"}>{String(row.matched_within_tolerance)}</Pill></td>
                          <td className="small">{(row.a_only_operations || []).join(", ") || "—"}</td>
                          <td className="small">{(row.b_only_operations || []).join(", ") || "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div style={{ marginTop: 10 }} data-testid="compare-architecture-only">
                  <span className="label">Architecture-only operations (present in one model only)</span>
                  <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginTop: 4, marginBottom: 4 }}>
                    <Pill tone="ghost">shared operations {depthAlign?.shared_operation_count ?? "—"}</Pill>
                    <Pill tone={(depthAlign?.architecture_only_operations || []).length ? "warn" : "ok"}>architecture-only {(depthAlign?.architecture_only_operations || []).length}</Pill>
                  </div>
                  {(depthAlign?.architecture_only_operations || []).length === 0 ? (
                    <p className="small faint">No operation inventory differences: both architectures expose the same operation set (numeric geometry/field differences are listed below).</p>
                  ) : (
                    <div className="scroll-x" style={{ overflowX: "auto", maxHeight: 200, overflowY: "auto" }}>
                      <table className="t">
                        <thead><tr><th>operation</th><th>only in</th><th>description</th></tr></thead>
                        <tbody>
                          {depthAlign.architecture_only_operations.map((op: any) => (
                            <tr key={op.operation}>
                              <td className="mono small">{op.operation}</td>
                              <td><Pill tone={op.a_only ? "accent" : "warn"}>{op.a_only ? "Model A only" : "Model B only"}</Pill></td>
                              <td className="small">{op.description}{op.detail_a ? ` · A: ${op.detail_a}` : ""}{op.detail_b ? ` · B: ${op.detail_b}` : ""}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                  <div className="scroll-x" style={{ overflowX: "auto", marginTop: 8 }}>
                    <table className="t">
                      <thead><tr><th>architecture field</th><th>Model A</th><th>Model B</th><th>same</th></tr></thead>
                      <tbody>
                        {(depthAlign?.architecture_fields || []).map((f: any) => (
                          <tr key={f.field}>
                            <td className="small">{f.field}</td>
                            <td className="mono small" style={{ wordBreak: "break-word" }}>{typeof f.a === "object" ? JSON.stringify(f.a) : String(f.a ?? "—")}</td>
                            <td className="mono small" style={{ wordBreak: "break-word" }}>{typeof f.b === "object" ? JSON.stringify(f.b) : String(f.b ?? "—")}</td>
                            <td><Pill tone={f.same ? "ok" : "warn"}>{String(f.same)}</Pill></td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
                <p className="faint small" style={{ marginTop: 6 }}>{depthAlign?.mapping_statement}</p>
              </div>
            )}
          </Card>

          <Card title="Sequential memory budget, timing & throughput" hint={`one resident model at a time · budget ${bytes(Number(exec?.memory_budget_bytes || 0))}`} style={{ marginTop: 12 }}>
            <div className="scroll-x" style={{ overflowX: "auto" }}>
              <table className="t" data-testid="compare-memory-timing">
                <thead><tr><th>measure</th><th>Model A</th><th>Model B</th><th>unit / basis</th></tr></thead>
                <tbody>
                  <tr><td>estimated allocation (derived registry metadata)</td><td className="num">{bytes(Number(ra?.memory?.estimated_allocation_bytes || 0))} <span className="faint small">({intf(ra?.memory?.estimated_allocation_bytes)} B)</span></td><td className="num">{bytes(Number(rb?.memory?.estimated_allocation_bytes || 0))} <span className="faint small">({intf(rb?.memory?.estimated_allocation_bytes)} B)</span></td><td className="small">per-model estimate checked before load; sequential peak = max(A,B) = {bytes(Number(exec?.peak_estimated_additional_model_bytes || 0))}</td></tr>
                  <tr><td>within memory budget</td><td>{String(ra?.memory?.within_budget)}</td><td>{String(rb?.memory?.within_budget)}</td><td className="small">budget {bytes(Number(exec?.memory_budget_bytes || 0))}; sum if together would be {bytes(Number(exec?.sum_if_loaded_together_bytes || 0))}</td></tr>
                  <tr><td>load time</td><td className="num">{nf(ra?.timing?.load_ms, 2)} ms</td><td className="num">{nf(rb?.timing?.load_ms, 2)} ms</td><td className="small">measured wall time; sequential load order A then B, released between</td></tr>
                  <tr><td>forward time</td><td className="num">{nf(ra?.timing?.forward_ms, 2)} ms</td><td className="num">{nf(rb?.timing?.forward_ms, 2)} ms</td><td className="small">measured Python/PyTorch forward pass ({ra?.forward_backend} / {rb?.forward_backend})</td></tr>
                  <tr><td>preprocess / scoring / hidden pooling</td><td className="small">prep {nf(ra?.timing?.preprocess_ms, 2)} · score {nf(ra?.timing?.scoring_ms, 2)} · pool {nf(ra?.timing?.hidden_pooling_ms, 2)} ms</td><td className="small">prep {nf(rb?.timing?.preprocess_ms, 2)} · score {nf(rb?.timing?.scoring_ms, 2)} · pool {nf(rb?.timing?.hidden_pooling_ms, 2)} ms</td><td className="small">measured stages</td></tr>
                  <tr><td>generation time</td><td className="num">{nf(ra?.timing?.generation_ms, 2)} ms</td><td className="num">{nf(rb?.timing?.generation_ms, 2)} ms</td><td className="small">greedy generation wall time</td></tr>
                  <tr data-testid="compare-throughput">
                    <td><b>tokens per second</b> (separate from bytes/s)</td>
                    <td className="num"><b>{nf(ra?.timing?.tokens_per_second, 3)}</b> tok/s <span className="faint small">({ra?.timing?.generated_tokens ?? 0} generated tokens)</span></td>
                    <td className="num"><b>{nf(rb?.timing?.tokens_per_second, 3)}</b> tok/s <span className="faint small">({rb?.timing?.generated_tokens ?? 0} generated tokens)</span></td>
                    <td className="small">generated token count / generation seconds — token unit</td>
                  </tr>
                  <tr>
                    <td><b>bytes per second</b> (separate from tokens/s)</td>
                    <td className="num"><b>{nf(ra?.timing?.bytes_per_second, 3)}</b> B/s <span className="faint small">({ra?.timing?.generated_utf8_bytes ?? 0} UTF-8 bytes)</span></td>
                    <td className="num"><b>{nf(rb?.timing?.bytes_per_second, 3)}</b> B/s <span className="faint small">({rb?.timing?.generated_utf8_bytes ?? 0} UTF-8 bytes)</span></td>
                    <td className="small">decoded generated UTF-8 bytes / generation seconds — byte unit</td>
                  </tr>
                  <tr><td>total run wall time</td><td className="num">{nf(ra?.timing?.total_ms, 2)} ms</td><td className="num">{nf(rb?.timing?.total_ms, 2)} ms</td><td className="small">load + preprocessing + forward + scoring + pooling + generation</td></tr>
                </tbody>
              </table>
            </div>
            <p className="faint small" style={{ marginTop: 6 }}>{exec?.labels?.memory} {exec?.labels?.timing}</p>
            <details style={{ marginTop: 8 }}>
              <summary className="small"><b>View-model operations &amp; engine capabilities</b></summary>
              <div className="grid2" style={{ marginTop: 6, alignItems: "start" }}>
                {(["a", "b"] as const).map((side) => {
                  const run = side === "a" ? ra : rb;
                  const arch = run?.architecture;
                  return (
                    <div key={side} className="small">
                      <b>Model {side.toUpperCase()}</b> · {(arch?.operations || []).length} operations · engine {arch?.engine_capabilities?.model_kind} / {arch?.engine_capabilities?.arch_mode}
                      <div className="row" style={{ gap: 4, flexWrap: "wrap", marginTop: 4 }}>
                        {(arch?.operations || []).map((op: any) => <Pill key={op.operation}>{op.operation}</Pill>)}
                      </div>
                      <p className="faint" style={{ marginTop: 4 }}>
                        scoring driver: {arch?.engine_capabilities?.scoring_driver} · generation driver: {arch?.engine_capabilities?.generation_driver}
                        {arch?.engine_capabilities?.reused_capabilities ? ` · reused: ${arch.engine_capabilities.reused_capabilities.join(", ")}` : ""}
                      </p>
                      {arch?.engine_capabilities?.cross && (
                        <pre className="mono small" style={{ whiteSpace: "pre-wrap", margin: 0 }}>{JSON.stringify(arch.engine_capabilities.cross, null, 1)}</pre>
                      )}
                      {arch?.engine_capabilities?.state && (
                        <pre className="mono small" style={{ whiteSpace: "pre-wrap", margin: 0 }}>{JSON.stringify(arch.engine_capabilities.state, null, 1)}</pre>
                      )}
                    </div>
                  );
                })}
              </div>
            </details>
          </Card>
        </div>
      )}
    </div>
  );
}
