import React, { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { useLab } from "../store";
import { Card, Check, Empty, Explain, Field, Loading, Stat } from "../components/ui";
import { LineChart } from "../components/charts";
import { big, fmt } from "../lib/color";

const CrossGraph3D = lazy(() => import("../three/CrossGraph3D"));

type Draft = {
  sourceText: string;
  targetText: string;
  sourceStart: string;
  sourceEnd: string;
  crossScale: string;
  disabledHeads: string;
  maskPositions: string;
  lossSelection: string;
  lossPositions: string;
  lossSpanStart: string;
  lossSpanEnd: string;
  padTokens: string;
  targetQuery: string;
  attnLayer: string;
  attnHead: string;
  selfLayer: string;
  crossLayer: string;
  maxNew: string;
};

const DEFAULT_DRAFT: Draft = {
  sourceText: "the cat sat",
  targetText: "the dog",
  sourceStart: "",
  sourceEnd: "",
  crossScale: "1",
  disabledHeads: "",
  maskPositions: "",
  lossSelection: "auto",
  lossPositions: "",
  lossSpanStart: "",
  lossSpanEnd: "",
  padTokens: "0",
  targetQuery: "0",
  attnLayer: "0",
  attnHead: "0",
  selfLayer: "0",
  crossLayer: "0",
  maxNew: "1",
};

function errText(e: any): string {
  const errors = e?.data?.error?.details?.errors;
  if (Array.isArray(errors) && errors.length) {
    return `${e.message}: ${errors.map((x: any) => `${x.field || "field"}: ${x.message}`).join("; ")}`;
  }
  return String(e?.data?.error?.message || e?.message || e || "unknown error");
}

function parseList(s: string): number[] {
  return String(s || "")
    .split(/[,\s]+/)
    .map((x) => x.trim())
    .filter((x) => x !== "")
    .map((x) => Number(x))
    .filter((x) => Number.isInteger(x));
}

function parseIntOrNull(s: string): number | null {
  const t = String(s || "").trim();
  if (t === "") return null;
  const n = Number(t);
  return Number.isInteger(n) ? n : null;
}

function parseSpan(a: string, b: string): [number, number] | null {
  if (String(a).trim() === "" || String(b).trim() === "") return null;
  const x = Number(a), y = Number(b);
  if (!Number.isInteger(x) || !Number.isInteger(y) || x < 0 || y < x) return null;
  return [x, y];
}

function short(s: any, n = 9): string {
  const t = String(s ?? "").replace(/\n/g, "\\n");
  return t.length > n ? `${t.slice(0, n)}…` : t;
}

function HeatMap({
  matrix, rowLabels, colLabels, testId, selectedRow, selectedCol, onCellClick, note,
}: {
  matrix: number[][];
  rowLabels: (string | number)[];
  colLabels: (string | number)[];
  testId: string;
  selectedRow?: number | null;
  selectedCol?: number | null;
  onCellClick?: (r: number, c: number, v: number) => void;
  note?: string;
}) {
  const rows = Array.isArray(matrix) ? matrix : [];
  const max = useMemo(() => {
    let m = 0;
    for (const row of rows) for (const v of row || []) if (Number.isFinite(Number(v))) m = Math.max(m, Number(v));
    return m > 0 ? m : 1;
  }, [rows]);
  if (!rows.length) return <Empty>No attention matrix available.</Empty>;
  return (
    <div data-testid={testId}>
      <div className="scroll-x" style={{ overflowX: "auto", maxWidth: "100%" }}>
        <table style={{ borderCollapse: "separate", borderSpacing: 1 }}>
          <thead>
            <tr>
              <th className="faint small" style={{ minWidth: 68, textAlign: "left" }}>query ↓ / key →</th>
              {colLabels.map((l, i) => (
                <th key={i} className="mono small" title={String(l)} style={{ minWidth: 22, verticalAlign: "bottom", fontWeight: 500 }}>
                  {short(l, 5)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, r) => (
              <tr key={r}>
                <th className="mono small" title={String(rowLabels[r] ?? r)} style={{ textAlign: "right", paddingRight: 4, fontWeight: 500 }}>
                  {short(rowLabels[r] ?? r, 6)}
                </th>
                {(row || []).map((v, c) => {
                  const n = Number(v);
                  const alpha = Math.max(0, Math.min(1, Number.isFinite(n) ? n / max : 0));
                  const selected = selectedRow === r && selectedCol === c;
                  return (
                    <td key={c} style={{ padding: 0 }} title={`row ${rowLabels[r] ?? r} → col ${colLabels[c] ?? c}: ${fmt(n, 6)}`}>
                      <div
                        data-testid={`${testId}-cell-${r}-${c}`}
                        onClick={() => onCellClick?.(r, c, n)}
                        style={{
                          width: 20, height: 16, cursor: onCellClick ? "pointer" : "default",
                          background: selected ? "#facc15" : `rgba(59,130,246,${0.06 + alpha * 0.9})`,
                          outline: selected ? "2px solid #f59e0b" : "1px solid var(--border)",
                        }}
                      />
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {note && <p className="faint small" style={{ marginTop: 6 }}>{note}</p>}
    </div>
  );
}

function TokenStrip({ tokens, kind }: { tokens: any[]; kind: "source" | "target" }) {
  if (!tokens?.length) return <Empty>No tokens.</Empty>;
  return (
    <div className="row" style={{ gap: 4, flexWrap: "wrap" }}>
      {tokens.map((t) => {
        const flags = kind === "source"
          ? [t.pad ? "pad" : null, t.hidden_span ? "source-span hidden" : null, t.masked_input ? "masked input" : null]
          : [t.pad ? "pad" : null];
        return (
          <span key={t.index} className="pill" title={`#${t.index} id ${t.id} pos ${t.position}`} data-testid={`cross-${kind}-token-${t.index}`}>
            {t.index}: <b className="mono">{JSON.stringify(t.text)}</b>
            {kind === "target" && <span className="faint"> → {JSON.stringify(t.label_text)}</span>}
            {flags.filter(Boolean).map((f) => <span key={String(f)} className="pill warn" style={{ padding: "0 4px" }}>{f}</span>)}
          </span>
        );
      })}
    </div>
  );
}

function CacheCard({ name, cache }: { name: string; cache: any }) {
  if (!cache) return null;
  const invalid = !!cache.invalidated_this_call;
  return (
    <div data-testid={`cross-cache-${name}`}>
      <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
        <span className="pill accent">{name} cache</span>
        <span className={`pill ${cache.hit_this_call ? "ok" : invalid ? "danger" : "ghost"}`}>
          {cache.hit_this_call ? "hit" : invalid ? `invalidated (${cache.invalidation_reason_this_call || cache.last_invalidated_reason || "changed"})` : cache.present ? "present" : "empty"}
        </span>
        <span className="pill">{cache.present ? `${Number(cache.bytes || 0).toLocaleString()} B` : "not built"}</span>
        <span className="pill">hits {cache.hits ?? 0} · misses {cache.misses ?? 0} · inv {cache.invalidations ?? 0}</span>
        {cache.prefix_tokens != null && <span className="pill">prefix {cache.prefix_tokens} tokens</span>}
        {cache.reused_tokens_this_call > 0 && <span className="pill ok">reused {cache.reused_tokens_this_call} tokens</span>}
        {cache.computed_tokens_this_call > 0 && <span className="pill">computed {cache.computed_tokens_this_call}</span>}
      </div>
      <p className="faint small mono" style={{ marginTop: 4, wordBreak: "break-all" }}>
        kind {cache.kind || "—"} · key {String(cache.key || "—").slice(0, 42)}{cache.key ? "…" : ""}
        {cache.last_invalidated_reason ? ` · last invalidation ${cache.last_invalidated_reason}` : ""}
      </p>
      <p className="faint small">{cache.note}</p>
    </div>
  );
}

export function CrossWorkbench() {
  const info = useLab((s) => s.info);
  const state = useLab((s) => s.state);
  const theme = useLab((s) => s.theme);
  const modelRev = Number(info?.model_revision ?? info?.model?.model_revision ?? useLab.getState().modelRevision ?? 0);
  const activeId = String(info?.model?.model_id || (info as any)?.model_id || useLab.getState().activeModelId || "");
  const [st, setSt] = useState<any | null>(null);
  const [draft, setDraft] = useState<Draft>(DEFAULT_DRAFT);
  const [result, setResult] = useState<any | null>(null);
  const [compareRes, setCompareRes] = useState<any | null>(null);
  const [parityRes, setParityRes] = useState<any | null>(null);
  const [genRes, setGenRes] = useState<any | null>(null);
  const [stepRes, setStepRes] = useState<any | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [selectedInfo, setSelectedInfo] = useState<any | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const seqRef = useRef(0);

  const mode = st?.capabilities?.arch_mode || st?.mode || "";
  const isEncDec = mode === "encoder_decoder";
  const isEncoderOnly = mode === "encoder";
  const H = Number(st?.capabilities?.heads || 4);
  const stRev = Number(st?.state_revision ?? 0);

  const fetchState = useCallback(async (resetDraft = false) => {
    try {
      const r = await api.get<any>("/cross/state");
      setSt(r);
      if (resetDraft && r?.available) {
        const iv = r.interventions || {};
        setDraft((d) => ({
          ...d,
          sourceStart: iv.source_span ? String(iv.source_span[0]) : "",
          sourceEnd: iv.source_span ? String(iv.source_span[1]) : "",
          crossScale: String(iv.cross_scale ?? 1),
          disabledHeads: (iv.disabled_heads || []).join(","),
        }));
      }
      return r;
    } catch (e: any) {
      setSt({ available: false, reason: "state_failed", hint: errText(e) });
      return null;
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      setError(null); setNotice(null);
      setResult(null); setCompareRes(null); setParityRes(null); setGenRes(null); setStepRes(null); setSelectedId(null); setSelectedInfo(null);
      const r = await fetchState(true);
      if (cancelled) return;
      if (r?.available) {
        setDraft((d) => ({ ...d, targetText: d.targetText || "the dog", sourceText: d.sourceText || "the cat sat" }));
        setSt(r);
      }
    })();
    return () => { cancelled = true; };
  }, [modelRev, activeId, fetchState]);

  const spanNull = parseSpan(draft.sourceStart, draft.sourceEnd);
  const disabledHeads = parseList(draft.disabledHeads).filter((h) => h >= 0 && h < H);
  const headMask = disabledHeads.length ? Array.from({ length: H }, (_, i) => !disabledHeads.includes(i)) : null;

  const baseBody = useCallback((extra: Record<string, any> = {}) => {
    const maskPos = parseList(draft.maskPositions);
    const lossPos = parseList(draft.lossPositions);
    const lossSpan = parseSpan(draft.lossSpanStart, draft.lossSpanEnd);
    const span = parseSpan(draft.sourceStart, draft.sourceEnd);
    const dis = parseList(draft.disabledHeads).filter((h) => h >= 0 && h < H);
    const hm = dis.length ? Array.from({ length: H }, (_, i) => !dis.includes(i)) : null;
    const body: any = {
      source_text: draft.sourceText,
      source_pad_tokens: Math.max(0, Math.min(32, Number(draft.padTokens) || 0)),
      source_span: span,
      cross_scale: Number(draft.crossScale),
      cross_head_mask: hm,
      mask_positions: maskPos,
      loss_selection: draft.lossSelection,
      attn_layer: Number(draft.attnLayer) || 0,
      attn_head: Number(draft.attnHead) || 0,
      self_layer: Number(draft.selfLayer) || 0,
      cross_layer: Number(draft.crossLayer) || 0,
      expected_model_revision: modelRev,
      expected_state_revision: stRev,
      ...extra,
    };
    if (isEncDec) {
      body.target_text = draft.targetText;
      body.target_query = parseIntOrNull(draft.targetQuery) ?? 0;
    }
    if (lossPos.length) body.loss_positions = lossPos;
    if (lossSpan) body.loss_span = lossSpan;
    return body;
  }, [draft, modelRev, stRev, H, isEncDec]);

  const run = useCallback(async (label: string, fn: () => Promise<void>) => {
    if (busy) return;
    setBusy(label); setError(null);
    try {
      await fn();
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  }, [busy]);

  const inspect = () => run("inspect", async () => {
    const seq = ++seqRef.current;
    const r = await api.post<any>("/cross/inspect", baseBody());
    if (seq !== seqRef.current) return;
    setResult(r); setCompareRes(null); setParityRes(null); setSelectedId(null); setSelectedInfo(null);
    setNotice(`Inspected ${r.mode} at model rev ${r.model_revision} · state rev ${r.state_revision} (bound to this workspace revision).`);
  });

  const applyIntervention = () => run("apply", async () => {
    const span = spanNull;
    const body: any = {
      source_span: span,
      source_hidden_positions: [],
      cross_scale: Number(draft.crossScale),
      cross_head_mask: headMask,
      expected_model_revision: modelRev,
      expected_state_revision: stRev,
    };
    const r = await api.post<any>("/cross/apply", body);
    setNotice(`Applied intervention (${(r.applied_fields || []).join(", ") || "no change"}) at state rev ${r.state_revision}. Source/cross caches invalidate by key; traces stay bound to the new revision.`);
    await fetchState(false);
    try { await useLab.getState().refresh(); } catch {}
    setResult((cur: any) => cur ? { ...cur, state_revision: r.state_revision, compute_revision: r.compute_revision } : cur);
  });

  const resetIntervention = () => run("reset", async () => {
    const r = await api.post<any>("/cross/reset", { expected_model_revision: modelRev, expected_state_revision: stRev });
    setDraft((d) => ({ ...d, sourceStart: "", sourceEnd: "", crossScale: "1", disabledHeads: "" }));
    setNotice(`Reset applied intervention (${r.changed ? "changed" : "already identity"}) at state rev ${r.state_revision}.`);
    await fetchState(false);
    try { await useLab.getState().refresh(); } catch {}
  });

  const compare = () => run("compare", async () => {
    const r = await api.post<any>("/cross/compare", baseBody());
    setCompareRes(r);
    setResult(r.intervention);
    setParityRes(null);
    setNotice(`Compared baseline vs intervention forward passes at state rev ${r.state_revision}.`);
  });

  const parity = (testChange: boolean) => run("parity", async () => {
    const body = baseBody({ test_source_change: testChange });
    if (body.target_text === "" && isEncDec) delete body.target_text;
    const r = await api.post<any>("/cross/parity", body);
    setParityRes(r);
    setNotice(`${r.matched ? "Parity verified" : "Parity mismatch"} · max |logit diff| ${fmt(r.max_abs_diff, 6)} (tolerance ${r.tolerance}).${r.invalidation_test ? ` Source edit test: ${r.invalidation_test.matched ? "matched" : "mismatch"}, source invalidated=${String(r.invalidation_test.source_invalidated)}.` : ""}`);
    await fetchState(false);
  });

  const generate = () => run("generate", async () => {
    if (!isEncDec) return;
    const body = baseBody({ max_new_tokens: Math.max(1, Math.min(8, Number(draft.maxNew) || 1)) });
    delete body.target_ids;
    delete body.target_query;
    delete body.attn_layer; delete body.attn_head; delete body.self_layer; delete body.cross_layer;
    delete body.loss_selection; delete body.loss_positions; delete body.loss_span;
    const r = await api.post<any>("/cross/generate", body);
    setGenRes(r);
    if (r.output_text != null) setDraft((d) => ({ ...d, targetText: String(r.output_text) }));
    setNotice(`Generated ${r.generated_ids?.length ?? 0} greedy token(s) manually in Python at state rev ${r.state_revision}: ${JSON.stringify(r.generated_text)}.`);
    await fetchState(false);
  });

  const stepAction = (action: "start" | "next" | "finish" | "cancel") => run(`step-${action}`, async () => {
    const body: any = { action, expected_model_revision: modelRev, expected_state_revision: stRev };
    if (action === "start") Object.assign(body, baseBody());
    const r = await api.post<any>("/cross/step", body);
    setStepRes(r);
    if (r.done) setNotice(`Stepping complete after ${r.steps} real operation boundaries.`);
    else if (action === "start") setNotice("Prepared real Python cross stepping continuation. Press Step operation once to execute one operation boundary.");
    else setNotice(`Executed one operation boundary (${r.current?.operation}); ${r.steps} step(s) acknowledged.`);
  });

  const clearCaches = () => run("caches", async () => {
    const r = await api.post<any>("/cross/caches/clear", { expected_model_revision: modelRev, expected_state_revision: stRev });
    setNotice(`Cross caches cleared: ${r.cleared ? "source, cross-KV and target-self stores dropped" : "already empty"}.`);
    setParityRes(null);
    await fetchState(false);
  });

  const srcTokens = result?.source?.tokens || [];
  const tgt = result?.target;
  const tgtTokens = tgt?.tokens || [];
  const mainLoss = result?.loss;
  const lossPositions: boolean[] = (mainLoss?.per_position || []).map((p: any) => !!p.selected);
  const lossSeries = [
    { name: "all positions (nats)", values: (mainLoss?.per_position || []).map((p: any) => p.loss) },
    { name: "selected masked loss only", values: (mainLoss?.per_position || []).map((p: any, i: number) => (lossPositions[i] ? p.loss : null)) },
  ];
  const lossX = (mainLoss?.per_position || []).map((p: any, i: number) => `${i}:${short(p.target_text, 5)}`);
  const cacheSrc = result?.caches?.source;
  const cacheCross = result?.caches?.cross;
  const cacheTgt = result?.caches?.target;
  const stale = !!(result && (Number(result.model_revision) !== modelRev || Number(result.state_revision) !== stRev));
  const compareStale = !!(compareRes && Number(compareRes.state_revision) !== stRev);
  const q = Number(result?.target?.query_position ?? 0);
  const selectedCell = selectedId?.startsWith("cross:") ? selectedId.split(":").map(Number) : null;
  const invTest = parityRes?.invalidation_test;

  return (
    <div data-testid="cross-workbench">
      <Card
        title="Encoders, decoders & cross-attention workbench"
        hint={st?.available ? `active ${activeId || "—"} · ${mode} · model rev ${modelRev} · state rev ${stRev}` : "tiny encoder-only / encoder-decoder workbench"}
        actions={
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
            {result?.untrained && <span className="pill warn" data-testid="cross-untrained-label">untrained built model</span>}
            <button type="button" className="btn sm" disabled={!!busy} data-testid="cross-refresh-state" onClick={() => void fetchState(false)}>Refresh state</button>
          </div>
        }
      >
        {error && <div className="error" role="alert" data-testid="cross-error">{error}</div>}
        {notice && <div className="pill ok" role="status" data-testid="cross-notice" style={{ display: "block", whiteSpace: "normal", marginBottom: 8 }}>{notice}</div>}
        {!st && <Loading on label="reading cross-attention state…" />}
        {st && !st.available && (
          <div className="empty" data-testid="cross-unavailable">
            <b>{st.reason === "not_cross_model" ? "Active model is a causal decoder; cross-attention mode is inactive." : "No cross model is loaded."}</b>
            <p className="small faint">{st.hint || "In the Model builder above choose the llama_encoder_tiny or llama_encdec_tiny preset (or set arch_mode) and create the model. Decoder mode preserves existing behavior."}</p>
            <span className="pill">reason: {st.reason || "unavailable"}</span>
          </div>
        )}
        {st?.available && (
          <>
            <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginBottom: 8 }}>
              <span className="pill accent" data-testid="cross-mode">{mode === "encoder" ? "encoder-only · bidirectional" : "encoder-decoder · bidirectional source + causal target"}</span>
              <span className="pill">source space {st.capabilities?.source_vocab_size} · target space {st.capabilities?.target_vocab_size}</span>
              <span className="pill">enc {st.capabilities?.encoder_layers}L · dec {st.capabilities?.decoder_layers}L · {st.capabilities?.heads}Q/{st.capabilities?.kv_heads}KV</span>
              <span className={`pill ${st.untrained ? "warn" : "ghost"}`}>{st.untrained ? "untrained random weights" : "local checkpoint"}</span>
              {isEncoderOnly && <span className="pill warn">causal generation disabled</span>}
              {!st.interventions?.identity && <span className="pill warn">applied intervention active (state rev {stRev})</span>}
            </div>
            {st.untrained && (
              <div className="dbg-alert dbg-alert-warn" role="status" data-testid="cross-open-untrained" style={{ marginBottom: 10 }}>
                <strong>Untrained model</strong>
                <span>This active model was randomly initialized by the builder. Encoder memory, attention matrices, losses, cached parity and interventions below are real Python/PyTorch math, but the model has not learned useful language.</span>
              </div>
            )}
            <details open>
              <summary className="small"><b>Inputs, loss selector and interventions</b></summary>
              <div className="grid2" style={{ marginTop: 8, alignItems: "end" }}>
                <Field label="Source text (encoder / bidirectional source space)">
                  <textarea className="input mono" rows={2} value={draft.sourceText} data-testid="cross-source-text" aria-label="Source text" onChange={(e) => { setDraft((d) => ({ ...d, sourceText: e.target.value })); setResult(null); }} />
                </Field>
                <Field label={isEncoderOnly ? "Target text (disabled: encoder-only has no causal target decoder)" : "Target text (causal decoder; teacher forcing shifts inputs=target[:-1], labels=target[1:])"}>
                  <textarea className="input mono" rows={2} disabled={!isEncDec} value={isEncDec ? draft.targetText : ""} placeholder={isEncoderOnly ? "encoder-only: no target sequence" : "target sequence"} data-testid="cross-target-text" aria-label="Target text" onChange={(e) => { setDraft((d) => ({ ...d, targetText: e.target.value })); setResult(null); }} />
                </Field>
              </div>
              <div className="row" style={{ gap: 8, marginTop: 8, alignItems: "flex-end", flexWrap: "wrap" }}>
                <Field label="Source span mask [start,end)">
                  <div className="row" style={{ gap: 4 }}>
                    <input className="input num" type="number" min={0} step={1} value={draft.sourceStart} placeholder="start" data-testid="cross-source-span-start" aria-label="Source span start" onChange={(e) => { setDraft((d) => ({ ...d, sourceStart: e.target.value })); setResult(null); }} style={{ width: 74 }} />
                    <input className="input num" type="number" min={0} step={1} value={draft.sourceEnd} placeholder="end" data-testid="cross-source-span-end" aria-label="Source span end" onChange={(e) => { setDraft((d) => ({ ...d, sourceEnd: e.target.value })); setResult(null); }} style={{ width: 74 }} />
                  </div>
                </Field>
                <Field label="MLM mask positions (token ids replaced)">
                  <input className="input mono" value={draft.maskPositions} placeholder="e.g. 1,3" data-testid="cross-mask-positions" aria-label="Masked-token positions" onChange={(e) => { setDraft((d) => ({ ...d, maskPositions: e.target.value })); setResult(null); }} style={{ width: 150 }} />
                </Field>
                <Field label="Loss selector">
                  <select className="input" value={draft.lossSelection} data-testid="cross-loss-select" aria-label="Loss selector" onChange={(e) => { setDraft((d) => ({ ...d, lossSelection: e.target.value })); setResult(null); }}>
                    <option value="auto">auto (masked positions if any)</option>
                    <option value="all">all valid positions</option>
                    <option value="masked">masked positions only</option>
                    <option value="selected">selected positions list</option>
                    <option value="span">selected span [start,end)</option>
                  </select>
                </Field>
                <Field label="Loss positions list">
                  <input className="input mono" value={draft.lossPositions} placeholder="e.g. 0,2" data-testid="cross-loss-positions" aria-label="Loss positions" onChange={(e) => { setDraft((d) => ({ ...d, lossPositions: e.target.value })); setResult(null); }} style={{ width: 130 }} />
                </Field>
                <Field label="Loss span [start,end)">
                  <div className="row" style={{ gap: 4 }}>
                    <input className="input num" type="number" min={0} step={1} value={draft.lossSpanStart} placeholder="start" data-testid="cross-loss-span-start" aria-label="Loss span start" onChange={(e) => { setDraft((d) => ({ ...d, lossSpanStart: e.target.value })); setResult(null); }} style={{ width: 70 }} />
                    <input className="input num" type="number" min={0} step={1} value={draft.lossSpanEnd} placeholder="end" data-testid="cross-loss-span-end" aria-label="Loss span end" onChange={(e) => { setDraft((d) => ({ ...d, lossSpanEnd: e.target.value })); setResult(null); }} style={{ width: 70 }} />
                  </div>
                </Field>
                <Field label="Append source PAD tokens">
                  <input className="input num" type="number" min={0} max={32} step={1} value={draft.padTokens} data-testid="cross-pad-tokens" aria-label="Source pad tokens" onChange={(e) => { setDraft((d) => ({ ...d, padTokens: e.target.value })); setResult(null); }} style={{ width: 84 }} />
                </Field>
              </div>
              <div className="row" style={{ gap: 8, marginTop: 8, alignItems: "flex-end", flexWrap: "wrap" }}>
                <Field label="Cross-attention scale (intervention)">
                  <input className="input num" type="number" min={0} max={16} step={0.1} value={draft.crossScale} disabled={!isEncDec} data-testid="cross-scale" aria-label="Cross-attention scale" onChange={(e) => { setDraft((d) => ({ ...d, crossScale: e.target.value })); setResult(null); }} style={{ width: 88 }} />
                </Field>
                <Field label="Disable cross heads (comma list)">
                  <input className="input mono" value={draft.disabledHeads} disabled={!isEncDec} placeholder="e.g. 0,2" data-testid="cross-disabled-heads" aria-label="Disabled cross-attention heads" onChange={(e) => { setDraft((d) => ({ ...d, disabledHeads: e.target.value })); setResult(null); }} style={{ width: 140 }} />
                </Field>
                <Field label="Target query position">
                  <input className="input num" type="number" min={0} step={1} value={draft.targetQuery} disabled={!isEncDec} data-testid="cross-target-query" aria-label="Target query position" onChange={(e) => { setDraft((d) => ({ ...d, targetQuery: e.target.value })); setResult(null); }} style={{ width: 84 }} />
                </Field>
                <Field label="View layer (self/cross)">
                  <input className="input num" type="number" min={0} step={1} value={draft.attnLayer} data-testid="cross-view-layer" aria-label="Attention view layer" onChange={(e) => { setDraft((d) => ({ ...d, attnLayer: e.target.value, selfLayer: e.target.value, crossLayer: e.target.value })); setResult(null); }} style={{ width: 72 }} />
                </Field>
                <Field label="View head">
                  <input className="input num" type="number" min={0} max={H - 1} step={1} value={draft.attnHead} data-testid="cross-view-head" aria-label="Attention view head" onChange={(e) => { setDraft((d) => ({ ...d, attnHead: e.target.value })); setResult(null); }} style={{ width: 72 }} />
                </Field>
                <Field label="Max new tokens (manual)">
                  <input className="input num" type="number" min={1} max={8} step={1} value={draft.maxNew} disabled={!isEncDec} data-testid="cross-max-new" aria-label="Max new tokens" onChange={(e) => setDraft((d) => ({ ...d, maxNew: e.target.value }))} style={{ width: 72 }} />
                </Field>
              </div>
              <div className="row" style={{ gap: 8, marginTop: 10, flexWrap: "wrap" }}>
                <button type="button" className="btn primary" disabled={!!busy} data-testid="cross-button-inspect" onClick={() => void inspect()}>{busy === "inspect" ? "Running Python…" : "Inspect forward pass"}</button>
                <button type="button" className="btn" disabled={!!busy} data-testid="cross-button-compare" onClick={() => void compare()}>{busy === "compare" ? "Comparing…" : "Compare baseline ↔ intervention"}</button>
                <button type="button" className="btn" disabled={!!busy} data-testid="cross-button-apply" onClick={() => void applyIntervention()}>{busy === "apply" ? "Applying…" : "Apply intervention"}</button>
                <button type="button" className="btn ghost" disabled={!!busy} data-testid="cross-button-reset" onClick={() => void resetIntervention()}>Reset intervention</button>
                <button type="button" className="btn sm" disabled={!!busy} data-testid="cross-button-parity" onClick={() => void parity(false)}>{isEncoderOnly ? "Encoder cache parity" : "Cached target parity"}</button>
                <button type="button" className="btn sm" disabled={!!busy} data-testid="cross-button-invalidation" onClick={() => void parity(true)}>{isEncoderOnly ? "Parity + source edit" : "Parity + source invalidation"}</button>
                <button type="button" className="btn sm" disabled={!!busy} data-testid="cross-button-clear-caches" onClick={() => void clearCaches()}>Clear caches</button>
                <button type="button" className="btn sm primary" disabled={!!busy || !isEncDec} data-testid="cross-button-generate" onClick={() => void generate()}>{busy === "generate" ? "Decoding…" : isEncDec ? "Generate token(s) greedily" : "Generate disabled"}</button>
                {isEncoderOnly && <span className="pill warn" data-testid="cross-generate-disabled">encoder-only: no causal target decoder; generation / teacher forcing disabled</span>}
              </div>
              <div className="row" style={{ gap: 8, marginTop: 8, flexWrap: "wrap", alignItems: "center" }}>
                <span className="small faint">Real operation stepping (manual):</span>
                <button type="button" className="btn sm" disabled={!!busy} data-testid="cross-step-start" onClick={() => void stepAction("start")}>Start stepping</button>
                <button type="button" className="btn sm primary" disabled={!!busy} data-testid="cross-step-next" onClick={() => void stepAction("next")}>Step operation</button>
                <button type="button" className="btn sm" disabled={!!busy} data-testid="cross-step-finish" onClick={() => void stepAction("finish")}>Finish run</button>
                <button type="button" className="btn sm ghost" disabled={!!busy} data-testid="cross-step-cancel" onClick={() => void stepAction("cancel")}>Cancel</button>
                <span className="faint small">source, mask, cross-scale and head-ablation drafts are sent explicitly; Apply commits them at state revision + 1</span>
              </div>
            </details>
            <p className="faint small" style={{ marginTop: 8 }}>
              Source attention is always bidirectional; target attention is always causal and separate. Padding and the hidden source span mask keys, not queries. Loss selector limits the mean to selected positions only.
            </p>
          </>
        )}
      </Card>

      {st?.available && result && (
        <>
          {stale && (
            <div className="dbg-alert dbg-alert-warn" role="status" data-testid="cross-stale-warning" style={{ marginTop: 10 }}>
              <strong>Displayed cross result is stale</strong>
              <span>Result bound to model rev {result.model_revision} / state rev {result.state_revision}; live workspace is model rev {modelRev} / state rev {stRev}. Press Inspect to rebind.</span>
            </div>
          )}
          <div className="grid3" style={{ marginTop: 12 }} data-testid="cross-result-summary">
            <Stat label="Selected loss (nats)" value={<span data-testid="cross-loss-value">{mainLoss?.mean == null ? "—" : fmt(mainLoss.mean, 5)}</span>} sub={<span data-testid="cross-loss-count">{mainLoss?.kind} · {mainLoss?.selection?.selected_count ?? 0} selected of {mainLoss?.selection?.total_positions ?? 0} positions</span>} />
            <Stat label="Selected positions" value={<span data-testid="cross-selected-positions">{JSON.stringify(mainLoss?.selection?.selected_positions ?? [])}</span>} sub={`mode ${mainLoss?.selection?.mode} · only selected contribute`} />
            <Stat label="Revision binding" value={`model ${result.model_revision} · state ${result.state_revision}`} sub={`compute ${result.compute_revision} · model v${result.model_version} · ${result.untrained ? "untrained" : "local"}`} />
          </div>
          {result.mode === "encoder" && (
            <div className="dbg-alert" role="status" data-testid="cross-encoder-only-note" style={{ marginTop: 10 }}>
              <strong>Encoder-only mode</strong>
              <span>Bidirectional self-attention with masked-token encoding head over source token space. Decoder, cross-attention, teacher forcing and causal generation actions are unavailable and disabled.</span>
            </div>
          )}

          <div className="grid2" style={{ marginTop: 12, alignItems: "start" }}>
            <Card title="Masked loss selector & per-position chart" hint={`${mainLoss?.kind} · selected ${mainLoss?.selection?.selected_count ?? 0} positions`}>
              <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
                <span className="pill accent">mean <b data-testid="cross-loss-detail-mean">{mainLoss?.mean == null ? "—" : fmt(mainLoss.mean, 6)}</b></span>
                <span className="pill">sum {mainLoss?.sum == null ? "—" : fmt(mainLoss.sum, 5)} / count {mainLoss?.count ?? 0}</span>
                <span className="pill">all-position mean {mainLoss?.all_position_mean == null ? "—" : fmt(mainLoss.all_position_mean, 5)}</span>
                <span className="pill ok" data-testid="cross-masked-loss-only">uses only selected positions: {String(mainLoss?.selection?.uses_only_selected_positions)}</span>
              </div>
              <p className="small mono" style={{ marginTop: 6 }}>{mainLoss?.formula}</p>
              {(mainLoss?.per_position || []).length > 0 && (
                <div style={{ marginTop: 6 }}>
                  <LineChart height={170} series={lossSeries} xLabels={lossX} yLabel="per-position loss (nats)" yFormat={(v) => fmt(v, 2)} markers />
                </div>
              )}
              <div className="scroll-x" style={{ maxHeight: 230, overflowY: "auto", marginTop: 6 }}>
                <table className="t" data-testid="cross-loss-table">
                  <thead><tr><th>pos</th><th>selected</th><th>target label</th><th style={{ textAlign: "right" }}>loss nats</th><th>top prediction</th></tr></thead>
                  <tbody>
                    {(mainLoss?.per_position || []).map((p: any) => (
                      <tr key={p.position} data-testid={`cross-loss-row-${p.position}`} style={{ background: p.selected ? "var(--accent-soft)" : undefined }}>
                        <td className="num">{p.position}</td>
                        <td>{p.selected ? <span className="pill ok">selected</span> : <span className="pill ghost">excluded</span>}</td>
                        <td className="mono small">{JSON.stringify(p.target_text)} <span className="faint">id {p.target_id}</span></td>
                        <td className="num" style={{ textAlign: "right" }}>{p.loss == null ? "—" : fmt(p.loss, 6)}</td>
                        <td className="small mono">{p.predicted ? `${JSON.stringify(p.predicted.text)} p=${fmt(p.predicted.p, 4)}` : "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="faint small" style={{ marginTop: 6 }}>{mainLoss?.labels?.selected}. {mainLoss?.labels?.derived}.</p>
            </Card>
            <Card title="3D encoder memory, residual branches & cross-attention graph" hint="shared Viewport · selectable cells linked to table">
              {selectedInfo ? (
                <div className="pill" style={{ display: "block", whiteSpace: "normal", marginBottom: 8 }} data-testid="cross-graph-selected">
                  selected {selectedId} · kind {selectedInfo.kind}
                  {selectedInfo.kind === "cross" ? ` · L${selectedInfo.layer} H${selectedInfo.head} target q#${selectedInfo.q} → source k#${selectedInfo.k} weight ${fmt(selectedInfo.weight, 6)}${selectedInfo.masked ? " (masked source)" : ""}` : null}
                  {selectedInfo.kind === "source" ? ` · source #${selectedInfo.index} memory norm ${fmt(result.source.memory.norms?.[selectedInfo.index], 5)}` : null}
                  {selectedInfo.kind === "target" ? ` · target #${selectedInfo.index} (query) → set target query draft` : null}
                  {selectedInfo.kind === "cache" ? ` · ${selectedInfo.cache} cache stats in table` : null}
                </div>
              ) : (
                <p className="faint small" style={{ marginBottom: 6 }}>Click a source/target/memory node, residual node, cross beam or cache slab in the 3D viewport or table; selecting a cross cell sets the target query draft.</p>
              )}
              <Suspense fallback={<div style={{ padding: 20 }}><Loading on label="loading 3D graph…" /></div>}>
                <CrossGraph3D
                  result={result}
                  theme={theme === "dark" ? "dark" : "light"}
                  selectedId={selectedId}
                  draftQuery={q}
                  onSelect={(id, parsed) => {
                    setSelectedId(id);
                    setSelectedInfo(parsed || null);
                    if (parsed?.kind === "cross" || parsed?.kind === "target") {
                      const nq = parsed.kind === "cross" ? parsed.q : parsed.index;
                      if (Number.isInteger(nq)) setDraft((d) => ({ ...d, targetQuery: String(nq) }));
                    }
                  }}
                />
              </Suspense>
            </Card>
          </div>

          <div className="grid2" style={{ marginTop: 12, alignItems: "start" }}>
            <Card title="Encoder memory & bidirectional self-attention" hint={`${result.source.memory.layers}L × ${result.source.ids.length} source tokens · token space ${result.source.vocab_size}`}>
              <TokenStrip tokens={srcTokens} kind="source" />
              <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginTop: 8 }}>
                <span className="pill">memory shape [{result.source.memory.shape.join(" × ")}]</span>
                <span className="pill">mask token id {result.source.mask_token_id} · masked {JSON.stringify(result.source.masked_positions)}</span>
                <span className="pill">pad id {result.source.pad_token_id} · pad {JSON.stringify(result.source.pad_mask.map((v: boolean, i: number) => (v ? i : -1)).filter((i: number) => i >= 0))}</span>
                <span className="pill">output head {result.source.memory.head}</span>
              </div>
              <div style={{ marginTop: 8 }} data-testid="cross-memory-norms">
                {(result.source.memory.norms || []).map((n: number, i: number) => {
                  const mx = Math.max(0.01, ...(result.source.memory.norms || [1]));
                  return (
                    <div key={i} className="row small" style={{ gap: 6, alignItems: "center" }}>
                      <span className="mono" style={{ width: 72 }}>#{i} {short(srcTokens[i]?.text, 8)}</span>
                      <div style={{ flex: 1, height: 10, background: "var(--surface-2)", borderRadius: 3, overflow: "hidden" }}>
                        <div style={{ width: `${Math.min(100, (Number(n) / mx) * 100)}%`, height: "100%", background: result.source.visible?.[i] ? "var(--accent)" : "#94a3b8" }} />
                      </div>
                      <span className="num" style={{ width: 86, textAlign: "right" }}>{fmt(n, 5)}</span>
                    </div>
                  );
                })}
              </div>
              <div style={{ marginTop: 10 }}>
                <div className="row small" style={{ gap: 6, marginBottom: 4 }}>
                  <span className="pill accent">encoder self-attention</span>
                  <span className="pill">layer {result.source.self_attention.layer} · head {result.source.self_attention.head}</span>
                  <span className="pill">shape [{result.source.self_attention.shape.join(" × ")}]</span>
                  <span className="pill ok">future visible: {String(result.source.self_attention.future_visible)}</span>
                </div>
                <HeatMap
                  matrix={result.source.self_attention.matrix}
                  rowLabels={srcTokens.map((t: any) => `${t.index}:${t.text}`)}
                  colLabels={srcTokens.map((t: any) => `${t.index}:${t.text}`)}
                  testId="cross-encoder-self-attn"
                  note={result.source.self_attention.mask}
                />
              </div>
              <details className="explain" style={{ marginTop: 8 }}>
                <summary>Encoder masked-token top predictions & layer residual norms</summary>
                <div className="scroll-x">
                  <table className="t">
                    <thead><tr><th>pos</th><th>input</th><th>target label</th><th>top predictions</th></tr></thead>
                    <tbody>
                      {(result.source.memory.top || []).map((r: any) => (
                        <tr key={r.position}>
                          <td className="num">{r.position}</td>
                          <td className="mono small">{JSON.stringify(srcTokens[r.position]?.input_text ?? "")}{r.masked_input ? " (masked)" : ""}</td>
                          <td className="mono small">{JSON.stringify(r.target?.text ?? "")}</td>
                          <td className="small mono">{(r.top || []).map((x: any) => `${JSON.stringify(x.text)}:${fmt(x.p, 4)}`).join(" · ")}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </details>
            </Card>

            {isEncDec ? (
              <Card title="Decoder shifted targets, causal self-attention & rectangular cross-attention" hint={`target space ${result.target?.vocab_size ?? "—"} · ${tgtTokens.length} decoder input tokens`}>
                {tgt?.exists ? (
                  <>
                    <TokenStrip tokens={tgtTokens} kind="target" />
                    <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginTop: 8 }}>
                      <span className="pill accent">teacher forcing shifted</span>
                      <span className="pill mono">inputs {JSON.stringify(tgt.input_ids)}</span>
                      <span className="pill mono">labels {JSON.stringify(tgt.labels)}</span>
                      <span className="pill">shift: {tgt.shift_rule}</span>
                    </div>
                    <div style={{ marginTop: 10 }}>
                      <div className="row small" style={{ gap: 6, marginBottom: 4 }}>
                        <span className="pill accent">decoder self-attention</span>
                        <span className="pill">layer {tgt.self_attention.layer} · head {tgt.self_attention.head}</span>
                        <span className="pill">shape [{tgt.self_attention.shape.join(" × ")}]</span>
                        <span className="pill danger">future visible: {String(tgt.self_attention.future_visible)}</span>
                      </div>
                      <HeatMap
                        matrix={tgt.self_attention.matrix}
                        rowLabels={tgtTokens.map((t: any) => `${t.index}:${t.text}`)}
                        colLabels={tgtTokens.map((t: any) => `${t.index}:${t.text}`)}
                        testId="cross-decoder-self-attn"
                        note={tgt.self_attention.mask}
                      />
                    </div>
                    <div style={{ marginTop: 12 }}>
                      <div className="row small" style={{ gap: 6, marginBottom: 4 }}>
                        <span className="pill accent">rectangular cross-attention</span>
                        <span className="pill">layer {tgt.cross_attention.layer} · head {tgt.cross_attention.head}</span>
                        <span className="pill">shape [{tgt.cross_attention.shape.join(" × ")}] · queries Tt × source keys Ts</span>
                        <span className="pill">future source keys visible: {String(tgt.cross_attention.future_visible)}</span>
                      </div>
                      <HeatMap
                        matrix={tgt.cross_attention.matrix}
                        rowLabels={tgtTokens.map((t: any) => `q${t.index}:${t.text}`)}
                        colLabels={srcTokens.map((t: any) => `k${t.index}:${t.text}`)}
                        testId="cross-decoder-cross-attn"
                        selectedRow={q}
                        selectedCol={selectedCell && selectedCell.length >= 4 ? selectedCell[4] : null}
                        onCellClick={(r) => setDraft((d) => ({ ...d, targetQuery: String(r) }))}
                        note={`${tgt.cross_attention.mask}. Click a row to choose it as target query, then Inspect to inspect cross Q/K/V.`}
                      />
                    </div>
                    <details className="explain" style={{ marginTop: 8 }}>
                      <summary>Selected target query cross Q and source K/V norms (layer {tgt.cross_attention.layer})</summary>
                      <p className="small mono">
                        query #{tgt.query_position} · cross Q source: {tgt.cross_attention.q_source}; source K/V: {tgt.cross_attention.k_v_source}.
                      </p>
                      {(tgt.cross_attention.by_layer || []).map((bl: any) => (
                        <div key={bl.layer} style={{ marginTop: 6 }} data-testid={`cross-qkv-layer-${bl.layer}`}>
                          <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
                            <span className="pill accent">decoder L{bl.layer} · query #{bl.query}</span>
                            <span className="pill">Q norm {fmt(bl.q_norm, 5)} · heads [{bl.q_per_head?.map((v: number) => fmt(v, 4)).join(", ")}]</span>
                            <span className="pill">row sum [{bl.row_sum?.map((v: number) => fmt(v, 3)).join(", ")}]</span>
                            {bl.masked_keys?.length > 0 && <span className="pill danger">masked source keys {JSON.stringify(bl.masked_keys)}</span>}
                          </div>
                          <div className="scroll-x"><table className="t">
                            <thead><tr><th>source key</th><th>token</th><th>visible</th><th style={{ textAlign: "right" }}>K norm (all kv heads)</th><th style={{ textAlign: "right" }}>V norm</th><th>cross weights per head</th></tr></thead>
                            <tbody>
                              {(srcTokens || []).map((t: any, k: number) => (
                                <tr key={k}>
                                  <td className="num">k#{k}</td>
                                  <td className="mono small">{JSON.stringify(t.text)}</td>
                                  <td>{result.source.visible?.[k] ? "yes" : <span className="pill danger">masked</span>}</td>
                                  <td className="num" style={{ textAlign: "right" }}>{bl.k_per_key_head?.map((row: number[]) => fmt(row[k], 4)).join(" / ")}</td>
                                  <td className="num" style={{ textAlign: "right" }}>{bl.v_per_key_head?.map((row: number[]) => fmt(row[k], 4)).join(" / ")}</td>
                                  <td className="mono small">{bl.heads?.map((row: number[]) => fmt(row[k], 4)).join(" · ")}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table></div>
                        </div>
                      ))}
                    </details>
                    <details className="explain" style={{ marginTop: 8 }}>
                      <summary>Decoder per-position logits / top predictions and residual branch norms</summary>
                      <div className="scroll-x">
                        <table className="t">
                          <thead><tr><th>pos</th><th>input</th><th>label</th><th>top predictions</th></tr></thead>
                          <tbody>
                            {(tgt.logits_top || []).map((r: any) => (
                              <tr key={r.position}>
                                <td className="num">{r.position}</td>
                                <td className="mono small">{JSON.stringify(r.input?.text ?? "")}</td>
                                <td className="mono small">{JSON.stringify(r.label?.text ?? "")}</td>
                                <td className="small mono">{(r.top || []).map((x: any) => `${JSON.stringify(x.text)}:${fmt(x.p, 4)}`).join(" · ")}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                      <p className="small faint" style={{ marginTop: 6 }}>Separate residual branch norms after self-attention, after cross-attention and at layer post: {JSON.stringify(tgt.residual_norms)}</p>
                    </details>
                  </>
                ) : (
                  <Empty>No target sequence supplied. Enter target text above to run the causal decoder and cross-attention.</Empty>
                )}
              </Card>
            ) : (
              <Card title="Source output head / no target decoder" hint="encoder-only mode">
                <Empty>Encoder-only model: source memory feeds the masked-token output head over the source token space. There is no target token space, causal decoder, cross-attention or generation action.</Empty>
                <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginTop: 8 }}>
                  <span className="pill">source space {result.source.vocab_size}</span>
                  <span className="pill">output head {result.source.memory.head}</span>
                  <span className="pill warn">disabled: generate, teacher forcing, cross-attention</span>
                </div>
              </Card>
            )}
          </div>

          <Card title="Separate caches: source memory, cross-attention source K/V, causal target self-KV" hint="bound to this Python workspace and revision" style={{ marginTop: 12 }}>
            <div className="grid3" data-testid="cross-caches">
              <CacheCard name="source" cache={cacheSrc} />
              <CacheCard name="cross" cache={cacheCross} />
              <CacheCard name="target" cache={cacheTgt} />
            </div>
            <p className="faint small" style={{ marginTop: 6 }}>{result.labels?.caches}</p>
          </Card>
        </>
      )}

      {compareRes && (
        <Card title="Baseline ↔ intervention comparison" hint={`model rev ${compareRes.model_revision} · state rev ${compareRes.state_revision}`} style={{ marginTop: 12 }}>
          {compareStale && <div className="dbg-alert dbg-alert-warn" role="status" style={{ marginBottom: 8 }}>Comparison is stale relative to current state revision {stRev}; re-run Compare.</div>}
          <div data-testid="cross-compare-result">
            <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
              <span className="pill accent">baseline loss {compareRes.comparison?.loss?.baseline == null ? "—" : fmt(compareRes.comparison.loss.baseline, 6)}</span>
              <span className="pill warn">intervention loss {compareRes.comparison?.loss?.intervention == null ? "—" : fmt(compareRes.comparison.loss.intervention, 6)}</span>
              <span className="pill">Δ {compareRes.comparison?.loss?.delta == null ? "—" : fmt(compareRes.comparison.loss.delta, 6)}</span>
              <span className="pill">source memory max Δ {fmt(compareRes.comparison?.encoder_memory_max_abs_diff, 6)}</span>
              <span className="pill">source logits max Δ {fmt(compareRes.comparison?.source_logits_max_abs_diff, 6)}</span>
              {compareRes.comparison?.target && <span className="pill">target logits max Δ {fmt(compareRes.comparison.target.logits_max_abs_diff, 6)}</span>}
              {compareRes.comparison?.target?.cross_pattern?.available && <span className="pill">cross pattern max Δ {fmt(compareRes.comparison.target.cross_pattern.max_abs_diff, 6)}</span>}
              <span className="pill">{compareRes.comparison?.changed ? "intervention differs from baseline" : "intervention is identity"}</span>
            </div>
            <p className="small faint" style={{ marginTop: 6 }}>
              Baseline: {JSON.stringify(compareRes.comparison?.baseline_interventions)} · Intervention: {JSON.stringify(compareRes.comparison?.intervention)}. {compareRes.comparison?.why_encoder_memory_changed}.
            </p>
            {(compareRes.comparison?.token_changes || []).length > 0 && (
              <div className="scroll-x"><table className="t" data-testid="cross-compare-token-changes">
                <thead><tr><th>position</th><th>baseline argmax</th><th>intervention argmax</th></tr></thead>
                <tbody>
                  {compareRes.comparison.token_changes.map((c: any) => (
                    <tr key={c.position}><td className="num">{c.position}</td><td className="mono small">{c.baseline_text} (#{c.baseline_id})</td><td className="mono small">{c.intervention_text} (#{c.intervention_id})</td></tr>
                  ))}
                </tbody>
              </table></div>
            )}
            <p className="faint small" style={{ marginTop: 6 }}>{compareRes.labels?.compare} {compareRes.labels?.intervention}</p>
          </div>
        </Card>
      )}

      {parityRes && (
        <Card title={isEncDec ? "Cached target parity & source cache invalidation" : "Encoder source-cache parity"} hint={`model rev ${parityRes.model_revision} · state rev ${parityRes.state_revision}`} style={{ marginTop: 12 }}>
          <div data-testid="cross-parity-result">
            <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
              <span className={`pill ${parityRes.matched ? "ok" : "danger"}`} data-testid="cross-parity-status">{parityRes.matched ? "parity matched" : "parity mismatch"}</span>
              <span className="pill">max |diff| {fmt(parityRes.max_abs_diff, 8)} · tolerance {parityRes.tolerance}</span>
              {parityRes.encoder_memory_max_abs_diff != null && <span className="pill">encoder memory max Δ {fmt(parityRes.encoder_memory_max_abs_diff, 8)}</span>}
              {parityRes.per_position_max_abs_diff && <span className="pill">per position max Δ {JSON.stringify(parityRes.per_position_max_abs_diff.map((v: number) => Number(fmt(v, 7))))}</span>}
              {parityRes.kind && <span className="pill">kind {parityRes.kind}</span>}
            </div>
            {invTest && (
              <div style={{ marginTop: 8 }} data-testid="cross-invalidation-result">
                <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
                  <span className={`pill ${invTest.matched ? "ok" : "danger"}`}>source edit parity {invTest.matched ? "matched" : "mismatch"} · max Δ {fmt(invTest.max_abs_diff, 8)}</span>
                  <span className="pill">source cache hit {String(invTest.source_cache_hit)} · invalidated {String(invTest.source_invalidated)}{invTest.source_invalidation_reason ? ` (${invTest.source_invalidation_reason})` : ""}</span>
                  {invTest.cross_cache_hit != null && <span className="pill">cross cache hit {String(invTest.cross_cache_hit)} · invalidated {String(invTest.cross_cache_invalidated)}{invTest.cross_invalidation_reason ? ` (${invTest.cross_invalidation_reason})` : ""}</span>}
                  {invTest.target_self_cache_present != null && <span className="pill">target cache before edit {String(invTest.target_self_cache_before_source_edit)} · invalidated by source edit {String(invTest.target_cache_invalidated_by_source_edit)}</span>}
                </div>
                <p className="small mono" style={{ marginTop: 4 }}>changed ids {JSON.stringify(invTest.changed_source_ids)} · {invTest.note}</p>
              </div>
            )}
            <p className="faint small" style={{ marginTop: 6 }}>{parityRes.labels?.parity} {parityRes.target_shift_rule || ""}</p>
          </div>
        </Card>
      )}

      {genRes && (
        <Card title="Manual greedy encoder-decoder generation" hint={`model rev ${genRes.model_revision} · state rev ${genRes.state_revision}`} style={{ marginTop: 12 }}>
          <div data-testid="cross-generate-result">
            <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
              <span className="pill accent">greedy · no sampling</span>
              <span className="pill">stop {genRes.stop_reason}</span>
              <span className="pill">start id {genRes.decoder_start_token_id} · used start {String(genRes.used_decoder_start_token)}</span>
              <span className="pill">prompt ids {JSON.stringify(genRes.prompt_ids)}</span>
              <span className="pill">generated ids {JSON.stringify(genRes.generated_ids)}</span>
            </div>
            <p className="mono small" style={{ marginTop: 6 }} data-testid="cross-generated-text">generated: {JSON.stringify(genRes.generated_text)} · output: {JSON.stringify(genRes.output_text)}</p>
            <div className="scroll-x"><table className="t">
              <thead><tr><th>step</th><th>input length</th><th>chosen token</th><th>chosen id</th><th>top logits</th></tr></thead>
              <tbody>
                {(genRes.steps || []).map((s: any) => (
                  <tr key={s.step}><td className="num">{s.step}</td><td className="num">{s.input_length}</td><td className="mono">{JSON.stringify(s.chosen_text)}</td><td className="num">{s.chosen_id}</td><td className="mono small">{(s.top || []).map((x: any) => `${JSON.stringify(x.text)}:${fmt(x.p, 4)}`).join(" · ")}</td></tr>
                ))}
              </tbody>
            </table></div>
            <p className="faint small" style={{ marginTop: 6 }}>{genRes.labels?.generation} {genRes.labels?.untrained}</p>
          </div>
        </Card>
      )}

      {(stepRes || st?.stepping) && (
        <Card title="Python operation stepping" hint="real generator boundaries · manual only, no autoplay" style={{ marginTop: 12 }}>
          <div data-testid="cross-step-panel">
            <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
              <span className={`pill ${stepRes?.status === "complete" ? "ok" : stepRes?.current ? "accent" : "ghost"}`} data-testid="cross-step-status">status {stepRes?.status ?? st?.stepping?.status ?? "idle"}</span>
              <span className="pill">acknowledged steps {stepRes?.steps ?? st?.stepping?.steps ?? 0}</span>
              {stepRes?.result && <span className="pill ok">encoder logits {JSON.stringify(stepRes.result.encoder_logits_shape)}{stepRes.result.decoder_logits_shape ? ` · decoder logits ${JSON.stringify(stepRes.result.decoder_logits_shape)}` : ""}{stepRes.result.loss != null ? ` · loss ${fmt(stepRes.result.loss, 5)}` : ""}</span>}
            </div>
            {stepRes?.current && (
              <div className="dbg-alert" style={{ marginTop: 8 }} data-testid="cross-step-current">
                <strong>#{stepRes.current.index} · {stepRes.current.operation}</strong>
                <span>phase {stepRes.current.phase} · slot {stepRes.current.slot} · source_layer {stepRes.current.source_layer} · occurrence {stepRes.current.occurrence} · shape [{stepRes.current.shape?.join(" × ")}] · axes {JSON.stringify(stepRes.current.axes)} · dtype {stepRes.current.dtype}</span>
                <p className="mono small" style={{ marginTop: 4 }}>address {stepRes.current.address}</p>
              </div>
            )}
            {(stepRes?.trace || stepRes?.segments || []).length > 0 && (
              <div className="scroll-x" style={{ maxHeight: 220, overflowY: "auto", marginTop: 8 }}>
                <table className="t" data-testid="cross-step-trace">
                  <thead><tr><th>#</th><th>operation</th><th>phase</th><th>slot/layer</th><th>shape</th><th>axes</th><th>address</th></tr></thead>
                  <tbody>
                    {(stepRes?.trace || stepRes?.segments || []).map((s: any) => (
                      <tr key={s.index}><td className="num">{s.index}</td><td className="mono">{s.operation}</td><td>{s.phase}</td><td className="num">{s.slot}/{s.source_layer}</td><td className="mono small">[{s.shape?.join(",")}]</td><td className="mono small">{JSON.stringify(s.axes)}</td><td className="mono small">{String(s.address || "—").slice(0, 32)}…</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            {stepRes?.result && (
              <p className="small mono" style={{ marginTop: 6 }} data-testid="cross-step-result">{JSON.stringify(stepRes.result)}</p>
            )}
            <p className="faint small" style={{ marginTop: 6 }}>Each Step operation call advances the same Python generator one real boundary (encoder embed/norm/projection/attention/MLP or decoder self-attention/cross-attention/residual/logits). Nothing advances automatically.</p>
          </div>
        </Card>
      )}
    </div>
  );
}

export default CrossWorkbench;
