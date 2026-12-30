import React, { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { useLab } from "../store";
import { Card, Empty, Field, Loading, Stat } from "../components/ui";
import { LineChart } from "../components/charts";
import { fmt } from "../lib/color";

const StateGraph3D = lazy(() => import("../three/StateGraph3D"));

type Draft = {
  text: string;
  decayScale: string;
  editLayer: string;
  editToken: string;
  editChannel: string;
  editState: string;
  editValue: string;
  channels: string;
  inspectLayer: string;
  inspectToken: string;
  inspectChannel: string;
  inspectStateDim: string;
  attnLayer: string;
  attnHead: string;
  chunkSize: string;
};

const DEFAULT_DRAFT: Draft = {
  text: "the cat sat",
  decayScale: "1",
  editLayer: "",
  editToken: "",
  editChannel: "",
  editState: "",
  editValue: "",
  channels: "",
  inspectLayer: "",
  inspectToken: "",
  inspectChannel: "0",
  inspectStateDim: "0",
  attnLayer: "",
  attnHead: "0",
  chunkSize: "4",
};

function errText(e: any): string {
  const errors = e?.data?.error?.details?.errors;
  if (Array.isArray(errors) && errors.length) {
    return `${e.message}: ${errors.map((x: any) => `${x.field || "field"}: ${x.message}`).join("; ")}`;
  }
  return String(e?.data?.error?.message || e?.message || e || "unknown error");
}

function parseIntList(s: string): number[] {
  return String(s || "")
    .split(/[,\s]+/)
    .map((x) => x.trim())
    .filter((x) => x !== "")
    .map((x) => Number(x))
    .filter((x) => Number.isInteger(x));
}

function numOrNull(s: string): number | null {
  const t = String(s ?? "").trim();
  if (t === "") return null;
  const n = Number(t);
  return Number.isFinite(n) ? n : null;
}

function short(s: any, n = 8): string {
  const t = String(s ?? "").replace(/\n/g, "\\n");
  return t.length > n ? `${t.slice(0, n)}…` : t;
}

function StateHeatTable({
  layer, tokens, channels, states, stateDim, selected, onPick, testId,
}: {
  layer: number;
  tokens: any[];
  channels: number[];
  states: number[][][];
  stateDim: number;
  selected: { layer: number; token: number; channel: number };
  onPick: (layer: number, token: number, channel: number) => void;
  testId: string;
}) {
  const maxAbs = useMemo(() => {
    let m = 0.0001;
    for (const row of states || []) for (const ch of row || []) {
      const v = Math.abs(Number(ch?.[stateDim] ?? 0));
      if (Number.isFinite(v)) m = Math.max(m, v);
    }
    return m;
  }, [states, stateDim]);
  if (!states?.length) return <Empty>No state trajectory returned.</Empty>;
  return (
    <div data-testid={testId} style={{ marginTop: 6 }}>
      <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginBottom: 4 }}>
        <span className="pill accent">SSM layer {layer}</span>
        <span className="pill">state dim {stateDim}</span>
        <span className="pill">rows = token time × cols = channel {JSON.stringify(channels)}</span>
      </div>
      <div className="scroll-x" style={{ overflowX: "auto", maxWidth: "100%" }}>
        <table style={{ borderCollapse: "separate", borderSpacing: 1 }}>
          <thead>
            <tr>
              <th className="faint small" style={{ minWidth: 70, textAlign: "left" }}>time ↓ / ch →</th>
              {channels.map((c) => (
                <th key={c} className="mono small" style={{ minWidth: 46, fontWeight: 500 }}>ch{c}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {states.map((row, t) => (
              <tr key={t}>
                <th className="mono small" title={String(tokens[t]?.text ?? "")} style={{ textAlign: "right", paddingRight: 4, fontWeight: 500 }}>
                  t{t}:{short(tokens[t]?.text ?? "", 4)}
                </th>
                {(row || []).map((vec, ci) => {
                  const v = Number(vec?.[stateDim] ?? 0);
                  const alpha = Math.max(0, Math.min(1, Math.abs(v) / maxAbs));
                  const isSel = selected.layer === layer && selected.token === t && selected.channel === channels[ci];
                  return (
                    <td key={ci} style={{ padding: 0 }} title={`L${layer} t${t} ch${channels[ci]} state[${stateDim}] = ${fmt(v, 7)}`}>
                      <button
                        type="button"
                        data-testid={`${testId}-cell-${t}-${ci}`}
                        onClick={() => onPick(layer, t, channels[ci])}
                        style={{
                          width: 44, height: 20, border: "none", cursor: "pointer", padding: 0,
                          fontSize: 12, fontFamily: "monospace", color: alpha > 0.55 ? "#fff" : "var(--text)",
                          background: isSel ? "#facc15" : `rgba(37,99,235,${0.06 + alpha * 0.88})`,
                          outline: isSel ? "2px solid #f59e0b" : "1px solid var(--border)",
                        }}
                      >
                        {Math.abs(v) >= 0.001 || v === 0 ? fmt(v, 3) : ""}
                      </button>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function VecRow({ label, values, digits = 5 }: { label: string; values: any; digits?: number }) {
  if (!Array.isArray(values)) return null;
  return (
    <tr>
      <td className="mono small">{label}</td>
      <td className="mono small" style={{ wordBreak: "break-word" }}>
        [{values.map((v: any) => fmt(v, digits)).join(", ")}]
      </td>
    </tr>
  );
}

export function StateWorkbench() {
  const info = useLab((s) => s.info);
  const theme = useLab((s) => s.theme);
  const modelRev = Number(info?.model_revision ?? info?.model?.model_revision ?? useLab.getState().modelRevision ?? 0);
  const activeId = String(info?.model?.model_id || (info as any)?.model_id || useLab.getState().activeModelId || "");
  const [st, setSt] = useState<any | null>(null);
  const [draft, setDraft] = useState<Draft>(DEFAULT_DRAFT);
  const [result, setResult] = useState<any | null>(null);
  const [compareRes, setCompareRes] = useState<any | null>(null);
  const [parityRes, setParityRes] = useState<any | null>(null);
  const [gradRes, setGradRes] = useState<any | null>(null);
  const [replayRes, setReplayRes] = useState<any | null>(null);
  const [stepRes, setStepRes] = useState<any | null>(null);
  const [checkpointRes, setCheckpointRes] = useState<any | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [selectedInfo, setSelectedInfo] = useState<any | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const seqRef = useRef(0);

  const mode = st?.mode || st?.capabilities?.arch_mode || "";
  const isHybrid = mode === "hybrid";
  const stRev = Number(st?.state_revision ?? 0);
  const ssmLayers: number[] = st?.capabilities?.ssm_layers || st?.capabilities?.ssm?.ssm_layers || [];
  const attnLayers: number[] = st?.capabilities?.attention_layers || st?.capabilities?.ssm?.attention_layers || [];
  const stateDim = Number(st?.capabilities?.state_dim || st?.recurrence?.shapes?.state_dim || 1);
  const innerSize = Number(st?.capabilities?.inner_size || 1);
  const viewStateDim = Math.max(0, Math.min(stateDim - 1, Number(draft.inspectStateDim) || 0));
  const viewChannels = useMemo(() => {
    const list = parseIntList(draft.channels).filter((c) => c >= 0 && c < innerSize);
    return list.length ? list.slice(0, 16) : null;
  }, [draft.channels, innerSize]);

  const fetchState = useCallback(async (resetDraft = false) => {
    try {
      const r = await api.get<any>("/state/state");
      setSt(r);
      if (resetDraft && r?.available) {
        const iv = r.interventions || {};
        const rssm: number[] = r?.capabilities?.ssm_layers || r?.capabilities?.ssm?.ssm_layers || [];
        const rattn: number[] = r?.capabilities?.attention_layers || r?.capabilities?.ssm?.attention_layers || [];
        setDraft((d) => ({
          ...d,
          decayScale: String(iv.decay_scale ?? 1),
          editLayer: rssm[0] != null ? String(rssm[0]) : d.editLayer,
          inspectLayer: rssm[0] != null ? String(rssm[0]) : d.inspectLayer,
          attnLayer: rattn[0] != null ? String(rattn[0]) : d.attnLayer,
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
      setResult(null); setCompareRes(null); setParityRes(null); setGradRes(null);
      setReplayRes(null); setStepRes(null); setCheckpointRes(null);
      setSelectedId(null); setSelectedInfo(null);
      const r = await fetchState(true);
      if (cancelled) return;
      if (r?.available) setSt(r);
    })();
    return () => { cancelled = true; };
  }, [modelRev, activeId, fetchState]);

  const stateEdits = useMemo(() => {
    const layer = numOrNull(draft.editLayer);
    const token = numOrNull(draft.editToken);
    const channel = numOrNull(draft.editChannel);
    const state = numOrNull(draft.editState);
    const value = numOrNull(draft.editValue);
    if (layer == null || token == null || channel == null || state == null || value == null) return [];
    if (!Number.isInteger(layer) || !Number.isInteger(token) || !Number.isInteger(channel) || !Number.isInteger(state)) return [];
    return [{ layer, token, channel, state, value }];
  }, [draft.editLayer, draft.editToken, draft.editChannel, draft.editState, draft.editValue]);

  const baseBody = useCallback((extra: Record<string, any> = {}) => {
    const body: any = {
      text: draft.text,
      decay_scale: Number(draft.decayScale) || 1,
      state_edits: stateEdits,
      expected_model_revision: modelRev,
      expected_state_revision: stRev,
      ...extra,
    };
    if (viewChannels) body.channels = viewChannels;
    const il = numOrNull(draft.inspectLayer);
    if (il != null && Number.isInteger(il)) body.inspect_layer = il;
    const it = numOrNull(draft.inspectToken);
    if (it != null && Number.isInteger(it)) body.inspect_token = it;
    const ic = numOrNull(draft.inspectChannel);
    if (ic != null && Number.isInteger(ic)) body.inspect_channel = ic;
    const al = numOrNull(draft.attnLayer);
    if (al != null && Number.isInteger(al) && attnLayers.includes(al)) body.attn_layer = al;
    const ah = numOrNull(draft.attnHead);
    if (ah != null && Number.isInteger(ah)) body.attn_head = ah;
    const cs = numOrNull(draft.chunkSize);
    if (cs != null && Number.isInteger(cs)) body.chunk_size = cs;
    return body;
  }, [draft, stateEdits, modelRev, stRev, viewChannels, attnLayers]);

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
    const r = await api.post<any>("/state/inspect", baseBody());
    if (seq !== seqRef.current) return;
    setResult(r); setCompareRes(null); setParityRes(null);
    setSelectedId(null); setSelectedInfo(null);
    setDraft((d) => ({
      ...d,
      inspectToken: d.inspectToken === "" ? String(Math.max(0, r.token_count - 1)) : d.inspectToken,
    }));
    setNotice(`Inspected ${r.mode} at model rev ${r.model_revision} · state rev ${r.state_revision}. States, decays, single update and memory comparison are bound to this revision.`);
  });

  const applyIntervention = () => run("apply", async () => {
    const body: any = {
      decay_scale: Number(draft.decayScale) || 1,
      state_edits: stateEdits,
      expected_model_revision: modelRev,
      expected_state_revision: stRev,
    };
    const r = await api.post<any>("/state/apply", body);
    setNotice(`Applied recurrent-memory intervention (${(r.applied_fields || []).join(", ") || "no change"}) at state rev ${r.state_revision}.`);
    await fetchState(false);
    try { await useLab.getState().refresh(); } catch {}
    setResult((cur: any) => cur ? { ...cur, state_revision: r.state_revision, compute_revision: r.compute_revision } : cur);
  });

  const resetIntervention = () => run("reset", async () => {
    const r = await api.post<any>("/state/reset", { expected_model_revision: modelRev, expected_state_revision: stRev });
    setDraft((d) => ({ ...d, decayScale: "1", editLayer: d.editLayer, editToken: "", editChannel: "", editState: "", editValue: "" }));
    setNotice(`Reset applied recurrent-memory intervention (${r.changed ? "changed" : "already identity"}) at state rev ${r.state_revision}.`);
    await fetchState(false);
    try { await useLab.getState().refresh(); } catch {}
  });

  const compare = () => run("compare", async () => {
    const r = await api.post<any>("/state/compare", baseBody());
    setCompareRes(r);
    setResult(r.intervention);
    setNotice(`Compared baseline vs recurrent intervention at state rev ${r.state_revision}.`);
  });

  const parity = () => run("parity", async () => {
    const r = await api.post<any>("/state/parity", baseBody());
    setParityRes(r);
    setNotice(`${r.matched ? "Parity verified" : "Parity mismatch"} · sequential vs chunked logits Δ ${fmt(r.max_abs_diff, 8)} · grad Δ ${fmt(r.grad_max_abs_diff, 8)} · hand fixture ${r.hand_fixture?.matched ? "matched" : "mismatch"}.`);
  });

  const gradients = () => run("gradients", async () => {
    const r = await api.post<any>("/state/gradients", baseBody());
    setGradRes(r);
    setNotice(`Computed real autograd gradients through the recurrence: loss ${fmt(r.loss, 6)} · total grad norm ${fmt(r.total_grad_norm, 5)} · all finite=${String(r.all_finite)}.`);
  });

  const replay = () => run("replay", async () => {
    const r = await api.post<any>("/state/replay", baseBody());
    setReplayRes(r);
    setNotice(`Replay ${r.matched ? "matched" : "mismatch"} · logits Δ ${fmt(r.max_abs_diff, 8)} · final state Δ ${fmt(r.state_max_abs_diff, 8)} · recurrent memory ${Number(r.recurrent_memory?.bytes_total_fp32 || 0).toLocaleString()} B fixed.`);
    await fetchState(false);
  });

  const stepAction = (action: "start" | "next" | "finish" | "cancel") => run(`step-${action}`, async () => {
    const body: any = { action, expected_model_revision: modelRev, expected_state_revision: stRev };
    if (action === "start") Object.assign(body, baseBody());
    const r = await api.post<any>("/state/step", body);
    setStepRes(r);
    if (r.done) setNotice(`Stepping complete after ${r.steps} real operation boundaries.`);
    else if (action === "start") setNotice("Prepared real Python recurrent stepping continuation. Press Step operation to execute one boundary.");
    else setNotice(`Executed one operation boundary (${r.current?.operation}); ${r.steps} step(s) acknowledged.`);
  });

  const clearCaches = () => run("caches", async () => {
    const r = await api.post<any>("/state/caches/clear", { expected_model_revision: modelRev, expected_state_revision: stRev });
    setNotice(`Recurrent cache cleared: ${r.cleared ? "fixed-size recurrent state store dropped" : "already empty"}.`);
    await fetchState(false);
  });

  const checkpoint = () => run("checkpoint", async () => {
    const r = await api.post<any>("/state/checkpoint", { expected_model_revision: modelRev, expected_state_revision: stRev });
    setCheckpointRes(r);
    setNotice(`Saved immutable owner-private checkpoint snapshot ${r.saved_model_id || r.saved?.model_id} (${Number(r.saved?.params || 0).toLocaleString()} params); live revision unchanged.`);
  });

  const pickCell = (layer: number, token: number, channel: number) => {
    setDraft((d) => ({ ...d, inspectLayer: String(layer), inspectToken: String(token), inspectChannel: String(channel) }));
  };

  const stale = !!(result && (Number(result.model_revision) !== modelRev || Number(result.state_revision) !== stRev));
  const compareStale = !!(compareRes && Number(compareRes.state_revision) !== stRev);
  const memory = result?.memory || st?.memory_comparison;
  const growth = memory?.growth || [];
  const memSeries = [
    { name: "recurrent fixed (bytes)", values: growth.map((r: any) => r.recurrent_bytes_fp32) },
    { name: "attention KV (bytes)", values: growth.map((r: any) => r.kv_bytes_fp32) },
    { name: "total (bytes)", values: growth.map((r: any) => r.total_bytes_fp32) },
  ];
  const memX = growth.map((r: any) => String(r.tokens));
  const selected = {
    layer: Number(draft.inspectLayer) || ssmLayers[0] || 0,
    token: Number(draft.inspectToken ?? (result ? result.token_count - 1 : 0)),
    channel: Number(draft.inspectChannel) || 0,
  };
  const update = result?.single_update;
  const caps = st?.capabilities || {};
  const recurrence = st?.recurrence || st?.capabilities?.ssm?.recurrence;
  const inv = st?.parameter_inventory || result?.parameter_inventory;
  const unavailableAttn: string[] = st?.unavailable_attention_tools || caps?.attention?.unavailable_tools || [];

  return (
    <div data-testid="state-workbench">
      <Card
        title="Recurrent state-space & hybrid workbench"
        hint={st?.available ? `active ${activeId || "—"} · ${mode} · model rev ${modelRev} · state rev ${stRev}` : "tiny selective state-space / hybrid workbench"}
        actions={
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
            {result?.untrained && <span className="pill warn" data-testid="state-untrained-label">untrained built model</span>}
            <button type="button" className="btn sm" disabled={!!busy} data-testid="state-refresh" onClick={() => void fetchState(false)}>Refresh state</button>
          </div>
        }
      >
        {error && <div className="error" role="alert" data-testid="state-error">{error}</div>}
        {notice && <div className="pill ok" role="status" data-testid="state-notice" style={{ display: "block", whiteSpace: "normal", marginBottom: 8 }}>{notice}</div>}
        {!st && <Loading on label="reading recurrent state-space state…" />}
        {st && !st.available && (
          <div className="empty" data-testid="state-unavailable">
            <b>{st.reason === "not_state_model" ? "Active model is not a selective state-space model; recurrent-memory workbench is inactive." : "No state-space model is loaded."}</b>
            <p className="small faint">{st.hint || "In the Model builder above choose the llama_ssm_tiny or llama_hybrid_tiny preset (or set arch_mode=ssm/hybrid) and create the model. Decoder, encoder and encoder-decoder modes preserve existing behavior."}</p>
            <span className="pill">reason: {st.reason || "unavailable"}</span>
          </div>
        )}
        {st?.available && (
          <>
            <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginBottom: 8 }}>
              <span className="pill accent" data-testid="state-mode">{isHybrid ? "hybrid · causal attention + selective state-space" : "pure selective state-space · recurrent token memory"}</span>
              <span className="pill">SSM layers {JSON.stringify(ssmLayers)} · attention layers {JSON.stringify(attnLayers)}</span>
              <span className="pill">N={st.capabilities?.state_dim} · d_in={st.capabilities?.inner_size} · K={st.capabilities?.conv_kernel}</span>
              <span className="pill">recurrent memory {Number(st.recurrent_memory?.bytes_total_fp32 || 0).toLocaleString()} B fixed</span>
              <span className={`pill ${st.untrained ? "warn" : "ghost"}`}>{st.untrained ? "untrained random weights" : "local checkpoint"}</span>
              {!st.interventions?.identity && <span className="pill warn" data-testid="state-applied-pill">applied intervention active (state rev {stRev})</span>}
            </div>
            <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginBottom: 8 }} data-testid="state-capabilities">
              <span className={`pill ${caps.recurrent_memory?.supported ? "ok" : "danger"}`} data-testid="state-cap-recurrent">recurrent_memory {caps.recurrent_memory?.supported ? "supported" : "unavailable"}</span>
              <span className="pill ok" data-testid="state-cap-stepping">stepping supported</span>
              <span className="pill ok" data-testid="state-cap-gradients">gradients supported</span>
              <span className="pill ok" data-testid="state-cap-checkpoint">checkpoint supported</span>
              <span className="pill ok" data-testid="state-cap-replay">replay supported</span>
              <span className={`pill ${caps.attention?.supported ? "ok" : "warn"}`} data-testid="state-cap-attention">
                attention {caps.attention?.supported ? `layers ${JSON.stringify(attnLayers)}` : "unavailable (pure SSM)"}
              </span>
            </div>
            {unavailableAttn.length > 0 && (
              <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginBottom: 8 }} data-testid="state-attention-unavailable">
                <span className="pill warn">unavailable attention tools:</span>
                {unavailableAttn.map((t) => (
                  <span key={t} className="pill ghost" data-testid={`state-attention-unavailable-${t}`} title="not available for this architecture">{t} (unavailable)</span>
                ))}
              </div>
            )}
            {st.untrained && (
              <div className="dbg-alert dbg-alert-warn" role="status" data-testid="state-open-untrained" style={{ marginBottom: 10 }}>
                <strong>Untrained model</strong>
                <span>This active model was randomly initialized by the builder. Recurrent states, decay edits, losses, gradients, parity and replay below are real Python/PyTorch math, but the model has not learned useful language.</span>
              </div>
            )}
            <details open>
              <summary className="small"><b>Inputs, single-update inspection, decay/state edits and capability-routed actions</b></summary>
              <div className="grid2" style={{ marginTop: 8, alignItems: "end" }}>
                <Field label="Token sequence (causal language model; max 64 tokens)">
                  <textarea className="input mono" rows={2} value={draft.text} data-testid="state-text" aria-label="Token text" onChange={(e) => { setDraft((d) => ({ ...d, text: e.target.value })); setResult(null); }} />
                </Field>
                <Field label="Decay scale (editable multiplier on input-dependent time step Δ per SSM layer)">
                  <input className="input num" type="number" min={0.05} max={4} step={0.05} value={draft.decayScale} data-testid="state-decay-scale" aria-label="Decay scale" onChange={(e) => { setDraft((d) => ({ ...d, decayScale: e.target.value })); setResult(null); }} style={{ width: 110 }} />
                </Field>
              </div>
              <div className="row" style={{ gap: 8, marginTop: 8, alignItems: "flex-end", flexWrap: "wrap" }}>
                <Field label="Inspect layer (SSM)">
                  <select className="input" value={draft.inspectLayer} data-testid="state-inspect-layer" aria-label="Inspect SSM layer" onChange={(e) => { setDraft((d) => ({ ...d, inspectLayer: e.target.value })); setResult(null); }}>
                    {ssmLayers.map((l) => <option key={l} value={String(l)}>layer {l}</option>)}
                  </select>
                </Field>
                <Field label="Inspect token (time)">
                  <input className="input num" type="number" min={0} step={1} value={draft.inspectToken} placeholder="last" data-testid="state-inspect-token" aria-label="Inspect token" onChange={(e) => { setDraft((d) => ({ ...d, inspectToken: e.target.value })); setResult(null); }} style={{ width: 76 }} />
                </Field>
                <Field label="Inspect channel">
                  <input className="input num" type="number" min={0} max={Math.max(0, innerSize - 1)} step={1} value={draft.inspectChannel} data-testid="state-inspect-channel" aria-label="Inspect channel" onChange={(e) => { setDraft((d) => ({ ...d, inspectChannel: e.target.value })); setResult(null); }} style={{ width: 76 }} />
                </Field>
                <Field label="State dim (view/heatmap)">
                  <input className="input num" type="number" min={0} max={Math.max(0, stateDim - 1)} step={1} value={draft.inspectStateDim} data-testid="state-inspect-dim" aria-label="State dimension" onChange={(e) => setDraft((d) => ({ ...d, inspectStateDim: e.target.value }))} style={{ width: 72 }} />
                </Field>
                <Field label="Channels (comma list, blank = first 8)">
                  <input className="input mono" value={draft.channels} placeholder="0,1,2" data-testid="state-channels" aria-label="Channels" onChange={(e) => { setDraft((d) => ({ ...d, channels: e.target.value })); setResult(null); }} style={{ width: 130 }} />
                </Field>
                {isHybrid && (
                  <>
                    <Field label="Attention layer (hybrid only)">
                      <select className="input" value={draft.attnLayer} data-testid="state-attn-layer" aria-label="Attention layer" onChange={(e) => { setDraft((d) => ({ ...d, attnLayer: e.target.value })); setResult(null); }}>
                        {attnLayers.map((l) => <option key={l} value={String(l)}>layer {l}</option>)}
                      </select>
                    </Field>
                    <Field label="Attention head">
                      <input className="input num" type="number" min={0} step={1} value={draft.attnHead} data-testid="state-attn-head" aria-label="Attention head" onChange={(e) => { setDraft((d) => ({ ...d, attnHead: e.target.value })); setResult(null); }} style={{ width: 72 }} />
                    </Field>
                  </>
                )}
                <Field label="Chunk size (parity)">
                  <input className="input num" type="number" min={1} max={16} step={1} value={draft.chunkSize} data-testid="state-chunk-size" aria-label="Chunk size" onChange={(e) => setDraft((d) => ({ ...d, chunkSize: e.target.value }))} style={{ width: 72 }} />
                </Field>
              </div>
              <div className="row" style={{ gap: 8, marginTop: 8, alignItems: "flex-end", flexWrap: "wrap" }}>
                <Field label="State edit: layer (SSM)">
                  <select className="input" value={draft.editLayer} data-testid="state-edit-layer" aria-label="State edit layer" onChange={(e) => setDraft((d) => ({ ...d, editLayer: e.target.value }))}>
                    <option value="">none</option>
                    {ssmLayers.map((l) => <option key={l} value={String(l)}>layer {l}</option>)}
                  </select>
                </Field>
                <Field label="token">
                  <input className="input num" type="number" min={0} step={1} value={draft.editToken} placeholder="t" data-testid="state-edit-token" aria-label="State edit token" onChange={(e) => setDraft((d) => ({ ...d, editToken: e.target.value }))} style={{ width: 68 }} />
                </Field>
                <Field label="channel">
                  <input className="input num" type="number" min={0} max={Math.max(0, innerSize - 1)} step={1} value={draft.editChannel} placeholder="ch" data-testid="state-edit-channel" aria-label="State edit channel" onChange={(e) => setDraft((d) => ({ ...d, editChannel: e.target.value }))} style={{ width: 68 }} />
                </Field>
                <Field label="state index">
                  <input className="input num" type="number" min={0} max={Math.max(0, stateDim - 1)} step={1} value={draft.editState} placeholder="n" data-testid="state-edit-state" aria-label="State edit state index" onChange={(e) => setDraft((d) => ({ ...d, editState: e.target.value }))} style={{ width: 68 }} />
                </Field>
                <Field label="new value">
                  <input className="input num" type="number" step={0.1} value={draft.editValue} placeholder="value" data-testid="state-edit-value" aria-label="State edit value" onChange={(e) => setDraft((d) => ({ ...d, editValue: e.target.value }))} style={{ width: 84 }} />
                </Field>
                <span className="small faint">state_edits override one recurrent cell after that token's update; blank fields = no state edit</span>
              </div>
              <div className="row" style={{ gap: 8, marginTop: 10, flexWrap: "wrap" }}>
                <button type="button" className="btn primary" disabled={!!busy} data-testid="state-button-inspect" onClick={() => void inspect()}>{busy === "inspect" ? "Running Python…" : "Inspect recurrence"}</button>
                <button type="button" className="btn" disabled={!!busy} data-testid="state-button-compare" onClick={() => void compare()}>{busy === "compare" ? "Comparing…" : "Compare baseline ↔ decay/state edit"}</button>
                <button type="button" className="btn" disabled={!!busy} data-testid="state-button-apply" onClick={() => void applyIntervention()}>{busy === "apply" ? "Applying…" : "Apply decay/state edit"}</button>
                <button type="button" className="btn ghost" disabled={!!busy} data-testid="state-button-reset" onClick={() => void resetIntervention()}>Reset edits</button>
                <button type="button" className="btn sm" disabled={!!busy} data-testid="state-button-parity" onClick={() => void parity()}>{busy === "parity" ? "Comparing scans…" : "Parity: sequential ↔ chunked + gradients"}</button>
                <button type="button" className="btn sm" disabled={!!busy} data-testid="state-button-gradients" onClick={() => void gradients()}>{busy === "gradients" ? "Backpropagating…" : "Gradients (autograd)"}</button>
                <button type="button" className="btn sm" disabled={!!busy} data-testid="state-button-replay" onClick={() => void replay()}>{busy === "replay" ? "Replaying…" : "Replay deterministic"}</button>
                <button type="button" className="btn sm" disabled={!!busy} data-testid="state-button-clear-cache" onClick={() => void clearCaches()}>Clear recurrent cache</button>
                <button type="button" className="btn sm" disabled={!!busy} data-testid="state-button-checkpoint" onClick={() => void checkpoint()}>{busy === "checkpoint" ? "Saving snapshot…" : "Save checkpoint snapshot"}</button>
              </div>
              <div className="row" style={{ gap: 8, marginTop: 8, flexWrap: "wrap", alignItems: "center" }}>
                <span className="small faint">Real operation stepping (manual, routed via recurrent_memory.stepping):</span>
                <button type="button" className="btn sm" disabled={!!busy} data-testid="state-step-start" onClick={() => void stepAction("start")}>Start stepping</button>
                <button type="button" className="btn sm primary" disabled={!!busy} data-testid="state-step-next" onClick={() => void stepAction("next")}>Step operation</button>
                <button type="button" className="btn sm" disabled={!!busy} data-testid="state-step-finish" onClick={() => void stepAction("finish")}>Finish run</button>
                <button type="button" className="btn sm ghost" disabled={!!busy} data-testid="state-step-cancel" onClick={() => void stepAction("cancel")}>Cancel</button>
              </div>
            </details>
            <p className="faint small" style={{ marginTop: 8 }}>
              Recurrent state + causal conv buffer is fixed-size per SSM layer and independent of token count; attention KV (if any) is separate and grows with tokens. Attention tools are marked unavailable where the architecture has no attention layer.
            </p>
          </>
        )}
      </Card>

      {st?.available && (
        <div className="grid2" style={{ marginTop: 12, alignItems: "start" }}>
          <Card title="Recurrence, capability matrix & trainable parameter inventory" hint={`${inv?.tensor_count ?? "—"} tensors · ${Number(inv?.trainable_params ?? 0).toLocaleString()} trainable params`}>
            <div data-testid="state-recurrence">
              <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginBottom: 6 }}>
                <span className="pill accent">{recurrence?.name || "selective_zoh"}</span>
                <span className="pill">A = -softplus(A_log) &lt; 0</span>
                <span className="pill">dt ∈ [{st.capabilities?.dt_min}, {st.capabilities?.dt_max}]</span>
                <span className="pill">skip D</span>
                <span className="pill">gate silu(z)</span>
              </div>
              <ol className="small mono" style={{ margin: 0, paddingLeft: 18, display: "grid", gap: 3 }} data-testid="state-equations">
                {(recurrence?.equations || []).map((eq: string, i: number) => <li key={i}>{eq}</li>)}
              </ol>
              <p className="faint small" style={{ marginTop: 6 }}>{recurrence?.stability?.guarantee}</p>
            </div>
            <details style={{ marginTop: 8 }} open>
              <summary className="small"><b>Trainable parameter inventory ({inv?.tensors?.length ?? 0})</b></summary>
              <div className="scroll-x" style={{ maxHeight: 260, overflowY: "auto", marginTop: 6 }}>
                <table className="t" data-testid="state-param-table">
                  <thead><tr><th>tensor</th><th>shape</th><th>block</th><th style={{ textAlign: "right" }}>params</th><th>role</th></tr></thead>
                  <tbody>
                    {(inv?.tensors || []).map((t: any) => (
                      <tr key={t.name}>
                        <td className="mono small">{t.name}</td>
                        <td className="mono small">[{t.shape?.join("×")}]</td>
                        <td>{t.block}{t.layer != null ? ` L${t.layer}` : ""}</td>
                        <td className="num" style={{ textAlign: "right" }}>{Number(t.params).toLocaleString()}</td>
                        <td className="small faint">{t.role}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="small mono" style={{ marginTop: 4 }}>
                total trainable {Number(inv?.trainable_params || 0).toLocaleString()} = SSM {Number(inv?.ssm_params || 0).toLocaleString()} + attention layers {Number(inv?.attention_layer_params || 0).toLocaleString()} + embedding/head {Number(inv?.by_block?.embedding_head || 0).toLocaleString()} + final norm {Number(inv?.by_block?.final_norm || 0).toLocaleString()}
              </p>
            </details>
          </Card>
          <Card title="Memory comparison: fixed recurrent memory vs attention KV growth" hint="distinct stores · derived from Python config">
            <div data-testid="state-memory-comparison">
              <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
                <span className="pill accent">recurrent fixed {Number(memory?.recurrent?.bytes_total_fp32 || 0).toLocaleString()} B</span>
                <span className="pill">per SSM layer {Number(memory?.recurrent?.bytes_per_layer_fp32 || 0).toLocaleString()} B (state + conv buffer)</span>
                <span className="pill">attention KV / token {Number(memory?.kv?.bytes_per_token_fp32 || 0).toLocaleString()} B</span>
                <span className="pill">{memory?.distinct_from_kv ? "distinct from KV" : "—"}</span>
                <span className="pill">{memory?.recurrent?.independent_of_sequence_length ? "recurrent independent of T" : "—"}</span>
              </div>
              <p className="small faint" style={{ marginTop: 6 }}>{memory?.kv?.note} {memory?.note}</p>
              {growth.length > 0 && (
                <div style={{ marginTop: 6 }}>
                  <LineChart height={160} series={memSeries} xLabels={memX} yLabel="memory bytes (fp32)" yFormat={(v) => fmt(v, 0)} markers />
                </div>
              )}
              <div className="scroll-x"><table className="t" style={{ marginTop: 6 }}>
                <thead><tr><th>tokens</th><th style={{ textAlign: "right" }}>recurrent fixed (B)</th><th style={{ textAlign: "right" }}>attention KV (B)</th><th style={{ textAlign: "right" }}>total (B)</th></tr></thead>
                <tbody>
                  {growth.map((r: any) => (
                    <tr key={r.tokens}><td className="num">{r.tokens}</td><td className="num" style={{ textAlign: "right" }}>{Number(r.recurrent_bytes_fp32).toLocaleString()}</td><td className="num" style={{ textAlign: "right" }}>{Number(r.kv_bytes_fp32).toLocaleString()}</td><td className="num" style={{ textAlign: "right" }}>{Number(r.total_bytes_fp32).toLocaleString()}</td></tr>
                  ))}
                </tbody>
              </table></div>
              {st.caches?.recurrent && (
                <p className="small mono" style={{ marginTop: 6 }} data-testid="state-cache-summary">
                  recurrent cache present={String(st.caches.recurrent.present)} · tokens {st.caches.recurrent.tokens} · bytes {Number(st.caches.recurrent.bytes || 0).toLocaleString()} · hits {st.caches.recurrent.hits} · misses {st.caches.recurrent.misses} · invalidations {st.caches.recurrent.invalidations}
                  {" · "}KV available={String(st.caches.kv?.available)} ({Number(st.caches.kv?.bytes_per_token_fp32 || 0).toLocaleString()} B/token)
                </p>
              )}
            </div>
          </Card>
        </div>
      )}

      {st?.available && result && (
        <>
          {stale && (
            <div className="dbg-alert dbg-alert-warn" role="status" data-testid="state-stale-warning" style={{ marginTop: 10 }}>
              <strong>Displayed state result is stale</strong>
              <span>Result bound to model rev {result.model_revision} / state rev {result.state_revision}; live workspace is model rev {modelRev} / state rev {stRev}. Press Inspect recurrence to rebind.</span>
            </div>
          )}
          <div className="grid3" style={{ marginTop: 12 }} data-testid="state-result-summary">
            <Stat label="Loss (nats)" value={<span data-testid="state-loss-value">{result.loss?.mean == null ? "—" : fmt(result.loss.mean, 6)}</span>} sub={result.loss ? `${result.loss.mode} · ${result.loss.count} selected of ${result.loss.selection?.total_positions ?? 0} positions` : "need >= 2 tokens or explicit labels"} />
            <Stat label="Logits digest" value={<span className="mono small" data-testid="state-logits-digest">{String(result.logits?.digest || "—").slice(0, 18)}…</span>} sub={`shape [${(result.logits?.shape || []).join(" × ")}] · ${result.token_count} tokens`} />
            <Stat label="Revision binding" value={`model ${result.model_revision} · state ${result.state_revision}`} sub={`compute ${result.compute_revision} · model v${result.model_version} · ${result.untrained ? "untrained" : "local"}`} />
          </div>

          <div className="grid2" style={{ marginTop: 12, alignItems: "start" }}>
            <Card title="Per-channel state × time × layer" hint={`state dim ${viewStateDim} · channels ${JSON.stringify(result.ssm_layers?.[0]?.channels || [])}`}>
              <div data-testid="state-result">
                <p className="small faint" style={{ marginBottom: 6 }}>{result.labels?.states} {result.labels?.derived}</p>
                {(result.ssm_layers || []).map((l: any) => (
                  <StateHeatTable
                    key={l.layer}
                    layer={l.layer}
                    tokens={result.tokens}
                    channels={l.channels || []}
                    states={l.states || []}
                    stateDim={viewStateDim}
                    selected={selected}
                    onPick={pickCell}
                    testId={`state-heatmap-${l.layer}`}
                  />
                ))}
                <details style={{ marginTop: 8 }}>
                  <summary className="small">Per-layer decay (A_bar mean over state dims) & gate</summary>
                  {(result.ssm_layers || []).map((l: any) => (
                    <div key={l.layer} className="scroll-x" style={{ marginTop: 6 }}>
                      <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
                        <span className="pill accent">L{l.layer} decay A_bar</span>
                        <span className="pill">final state norm {l.final_state_norm?.map((v: number) => fmt(v, 4)).join(", ")}</span>
                        <span className="pill">conv buffer [{l.conv_buffer_shape?.join(" × ")}]</span>
                        <span className="pill">A negative finite: {String(l.A_negative)}</span>
                      </div>
                      <table className="t">
                        <thead><tr><th>time</th>{(l.channels || []).map((c: number) => <th key={c}>ch{c} decay / dt / gate</th>)}</tr></thead>
                        <tbody>
                          {(l.decay_mean || []).map((row: number[], t: number) => (
                            <tr key={t}>
                              <td className="num">t{t}</td>
                              {(l.channels || []).map((c: number, ci: number) => (
                                <td key={c} className="mono small">{fmt(row[ci], 4)} / {fmt(l.dt?.[t]?.[ci], 4)} / {fmt(l.gate?.[t]?.[ci], 4)}</td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  ))}
                </details>
              </div>
            </Card>
            <Card title="Single recurrent update inspector" hint={update ? `L${update.layer} · t${update.token} · ch${update.channel}` : "select a layer/token/channel"}>
              {update ? (
                <div data-testid="state-update">
                  <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginBottom: 6 }}>
                    <span className="pill accent">L{update.layer} · t{update.token} · ch{update.channel}</span>
                    <span className="pill">input token {JSON.stringify(update.input_token?.text ?? "")}</span>
                    <span className="pill">dt {fmt(update.dt, 5)} · decay_scale {fmt(update.decay_scale, 3)}</span>
                    <span className="pill">u_conv {fmt(update.u_conv, 5)} · skip D {fmt(update.skip_D, 4)}</span>
                    <span className="pill">y {fmt(update.y, 5)} · gate silu {fmt(update.gate_silu, 5)} · gated {fmt(update.gated_output, 5)}</span>
                    {update.edited && <span className="pill warn">state edit applied</span>}
                  </div>
                  <div className="scroll-x"><table className="t">
                    <tbody>
                      <VecRow label="prev_state s_{t-1}" values={update.prev_state} />
                      <VecRow label="A = -softplus(A_log)" values={update.A} />
                      <VecRow label="A_bar = exp(dt * A)" values={update.A_bar} />
                      <VecRow label="B_t" values={update.B_t} />
                      <VecRow label="C_t" values={update.C_t} />
                      <VecRow label="B_bar = dt * B_t" values={update.B_bar} />
                      <VecRow label="decay_term = A_bar * prev" values={update.decay_term} />
                      <VecRow label="input_term = B_bar * u_conv" values={update.input_term} />
                      <VecRow label="computed_state" values={update.computed_state} />
                      <VecRow label="new_state s_t" values={update.new_state} />
                    </tbody>
                  </table></div>
                  <p className="small mono" style={{ marginTop: 6 }}>{update.formula}</p>
                  {update.state_edits_applied?.length > 0 && (
                    <p className="small mono" style={{ marginTop: 4 }}>edits: {JSON.stringify(update.state_edits_applied)}</p>
                  )}
                  <p className="faint small" style={{ marginTop: 4 }}>{update.labels?.source}</p>
                </div>
              ) : (
                <Empty>No single update available for the requested layer; choose an SSM layer and inspect.</Empty>
              )}
            </Card>
          </div>

          <Card title="Recurrent state × time × layer 3D viewport" hint="shared Viewport · click state cells, tokens, layers or memory slabs" style={{ marginTop: 12 }}>
            {selectedInfo ? (
              <div className="pill" style={{ display: "block", whiteSpace: "normal", marginBottom: 8 }} data-testid="state-graph-selected">
                selected {selectedId} · kind {selectedInfo.kind}
                {selectedInfo.kind === "state" ? ` · L${selectedInfo.layer} t${selectedInfo.token} ch${selectedInfo.channel} state[${selectedInfo.stateDim}] = ${fmt(selectedInfo.value, 6)} · norm ${fmt(selectedInfo.norm, 6)}` : null}
                {selectedInfo.kind === "cache" ? ` · ${selectedInfo.cache} memory slab (see table)` : null}
              </div>
            ) : (
              <p className="faint small" style={{ marginBottom: 6 }}>Click a state cube, token node, SSM layer node or memory slab in the 3D viewport or table; clicking a state cell selects that layer/token/channel for single-update inspection.</p>
            )}
            <Suspense fallback={<div style={{ padding: 20 }}><Loading on label="loading 3D recurrent graph…" /></div>}>
              <StateGraph3D
                result={result}
                statePayload={st}
                theme={theme === "dark" ? "dark" : "light"}
                selectedId={selectedId}
                onSelect={(id, parsed) => {
                  setSelectedId(id);
                  setSelectedInfo(parsed || null);
                  if (parsed?.kind === "state") {
                    setDraft((d) => ({
                      ...d,
                      inspectLayer: String(parsed.layer),
                      inspectToken: String(parsed.token),
                      inspectChannel: String(parsed.channel),
                    }));
                  }
                }}
                selectedLayer={selected.layer}
                selectedToken={selected.token}
                selectedChannel={selected.channel}
                selectedStateDim={viewStateDim}
              />
            </Suspense>
          </Card>

          <div className="grid2" style={{ marginTop: 12, alignItems: "start" }}>
            <Card title="Attention layers & unavailable attention tools" hint={isHybrid ? `attention layers ${JSON.stringify(attnLayers)} · SSM layers ${JSON.stringify(ssmLayers)}` : "pure SSM: attention tools unavailable"}>
              {result.attention?.available ? (
                <div data-testid="state-attention-available">
                  <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginBottom: 6 }}>
                    <span className="pill accent">causal attention layer {result.attention.layer} · head {result.attention.head}</span>
                    <span className="pill">shape [{result.attention.shape?.join(" × ")}]</span>
                    <span className="pill danger">future visible: {String(result.attention.future_visible)}</span>
                    <span className="pill warn">cross_attention unavailable</span>
                  </div>
                  <div className="scroll-x" style={{ maxHeight: 240, overflowY: "auto" }}>
                    <table className="t" data-testid="state-attn-matrix">
                      <thead><tr><th>query ↓ / key →</th>{(result.tokens || []).map((t: any) => <th key={t.index} className="mono small">{short(t.text, 4)}</th>)}</tr></thead>
                      <tbody>
                        {(result.attention.matrix || []).map((row: number[], q: number) => (
                          <tr key={q}>
                            <th className="mono small">{q}:{short(result.tokens?.[q]?.text, 4)}</th>
                            {row.map((v, k) => (
                              <td key={k} className="mono small" style={{ background: `rgba(34,197,94,${0.05 + Math.min(1, v) * 0.85})`, color: v > 0.55 ? "#fff" : "var(--text)" }}>{fmt(v, 3)}</td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <p className="faint small" style={{ marginTop: 6 }}>{result.attention.mask}. {result.attention.note}. Cross-attention is unavailable for this architecture.</p>
                </div>
              ) : (
                <div data-testid="state-attention-unavailable-panel">
                  <Empty>Attention tools are unavailable for this pure selective state-space stack: there are no attention layers, attention patterns, attention heads or KV cache.</Empty>
                  <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginTop: 8 }}>
                    {(result.attention?.unavailable_tools || unavailableAttn).map((t: string) => (
                      <span key={t} className="pill ghost" title="unavailable">{t}: unavailable</span>
                    ))}
                  </div>
                  <p className="faint small" style={{ marginTop: 6 }}>{result.attention?.detail}</p>
                </div>
              )}
            </Card>
            <Card title="Applied recurrent interventions" hint={st.interventions?.identity ? "identity (no edits applied)" : "workspace-scoped applied state"}>
              <div data-testid="state-applied-interventions">
                <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
                  <span className="pill accent">decay_scale {st.interventions?.decay_scale ?? 1}</span>
                  <span className="pill">per-layer scales {JSON.stringify(st.interventions?.layer_decay_scales || {})}</span>
                  <span className="pill">state edits {(st.interventions?.state_edits || []).length}</span>
                  <span className={`pill ${st.interventions?.identity ? "ok" : "warn"}`}>{st.interventions?.identity ? "identity" : "active"}</span>
                </div>
                {(st.interventions?.state_edits || []).length > 0 && (
                  <div className="scroll-x"><table className="t" style={{ marginTop: 6 }}>
                    <thead><tr><th>layer</th><th>token</th><th>channel</th><th>state</th><th>value</th></tr></thead>
                    <tbody>
                      {(st.interventions.state_edits || []).map((e: any, i: number) => (
                        <tr key={i}><td className="num">{e.layer}</td><td className="num">{e.token}</td><td className="num">{e.channel}</td><td className="num">{e.state}</td><td className="num">{fmt(e.value, 5)}</td></tr>
                      ))}
                    </tbody>
                  </table></div>
                )}
                <p className="faint small" style={{ marginTop: 6 }}>{st.interventions?.binding}</p>
              </div>
            </Card>
          </div>
        </>
      )}

      {compareRes && (
        <Card title="Baseline ↔ recurrent intervention comparison" hint={`model rev ${compareRes.model_revision} · state rev ${compareRes.state_revision}`} style={{ marginTop: 12 }}>
          {compareStale && <div className="dbg-alert dbg-alert-warn" role="status" style={{ marginBottom: 8 }}>Comparison is stale relative to current state revision {stRev}; re-run Compare.</div>}
          <div data-testid="state-compare-result">
            <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
              <span className="pill accent">baseline loss {compareRes.comparison?.loss?.baseline == null ? "—" : fmt(compareRes.comparison.loss.baseline, 6)}</span>
              <span className="pill warn">intervention loss {compareRes.comparison?.loss?.intervention == null ? "—" : fmt(compareRes.comparison.loss.intervention, 6)}</span>
              <span className="pill">Δ loss {compareRes.comparison?.loss?.delta == null ? "—" : fmt(compareRes.comparison.loss.delta, 6)}</span>
              <span className="pill">logits max Δ {fmt(compareRes.comparison?.logits_max_abs_diff, 8)}</span>
              <span className="pill">{compareRes.comparison?.changed ? "intervention differs from baseline" : "intervention is identity"}</span>
            </div>
            <p className="small faint" style={{ marginTop: 6 }}>Baseline: {JSON.stringify(compareRes.comparison?.baseline_interventions)} · Intervention: {JSON.stringify(compareRes.comparison?.intervention)}. {compareRes.comparison?.why_state_changed}.</p>
            {(compareRes.comparison?.state_deltas || []).length > 0 && (
              <div className="scroll-x"><table className="t" data-testid="state-compare-deltas">
                <thead><tr><th>SSM layer</th><th style={{ textAlign: "right" }}>final state max Δ</th><th style={{ textAlign: "right" }}>trajectory max Δ</th><th>baseline final digest</th></tr></thead>
                <tbody>
                  {(compareRes.comparison.state_deltas || []).map((d: any) => (
                    <tr key={d.layer}><td>L{d.layer}</td><td className="num" style={{ textAlign: "right" }}>{fmt(d.final_state_max_abs_diff, 8)}</td><td className="num" style={{ textAlign: "right" }}>{fmt(d.trajectory_max_abs_diff, 8)}</td><td className="mono small">{String(d.baseline_final_digest || "").slice(0, 16)}…</td></tr>
                  ))}
                </tbody>
              </table></div>
            )}
            {(compareRes.comparison?.token_changes || []).length > 0 && (
              <div className="scroll-x"><table className="t" style={{ marginTop: 6 }}>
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
        <Card title="Sequential ↔ chunked parity, gradients, reset independence & branch isolation" hint={`model rev ${parityRes.model_revision} · state rev ${parityRes.state_revision}`} style={{ marginTop: 12 }}>
          <div data-testid="state-parity-result">
            <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
              <span className={`pill ${parityRes.matched ? "ok" : "danger"}`} data-testid="state-parity-status">{parityRes.matched ? "parity matched" : "parity mismatch"}</span>
              <span className="pill">logits max Δ {fmt(parityRes.max_abs_diff, 9)}</span>
              <span className="pill">loss Δ {fmt(parityRes.loss_diff, 9)}</span>
              <span className="pill">grad max Δ {fmt(parityRes.grad_max_abs_diff, 9)} · rel {fmt(parityRes.grad_relative_diff, 9)}</span>
              <span className="pill">chunk size {parityRes.chunk_size} · tolerance {parityRes.tolerance}</span>
              <span className={`pill ${parityRes.gradients_finite ? "ok" : "danger"}`}>gradients finite {String(parityRes.gradients_finite)}</span>
            </div>
            <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginTop: 6 }}>
              {Object.entries(parityRes.checks || {}).map(([k, v]) => (
                <span key={k} className={`pill ${v ? "ok" : "danger"}`}>{k}: {String(v)}</span>
              ))}
            </div>
            <div className="grid2" style={{ marginTop: 8 }}>
              <div>
                <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
                  <span className="pill accent">hand fixture first two updates</span>
                  <span className={`pill ${parityRes.hand_fixture?.matched ? "ok" : "danger"}`}>{parityRes.hand_fixture?.matched ? "matched" : "mismatch"}</span>
                  <span className="pill">state Δ {fmt(parityRes.hand_fixture?.max_state_diff, 9)} · output Δ {fmt(parityRes.hand_fixture?.max_output_diff, 9)}</span>
                </div>
                <div className="scroll-x"><table className="t" style={{ marginTop: 4 }}>
                  <thead><tr><th>step</th><th>manual state</th><th>scan state</th><th>manual output</th><th>scan output</th></tr></thead>
                  <tbody>
                    {[0, 1].map((i) => (
                      <tr key={i}>
                        <td className="num">t{i}</td>
                        <td className="num">{fmt(parityRes.hand_fixture?.manual_states?.[i], 8)}</td>
                        <td className="num">{fmt(parityRes.hand_fixture?.scan_states?.[i], 8)}</td>
                        <td className="num">{fmt(parityRes.hand_fixture?.manual_outputs?.[i], 8)}</td>
                        <td className="num">{fmt(parityRes.hand_fixture?.scan_outputs?.[i], 8)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table></div>
                <p className="faint small" style={{ marginTop: 4 }}>fixture A=-1, dt=[ln 2, ln 2], B=C=1, D=0.5, u=[1, 2]</p>
              </div>
              <div>
                <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
                  <span className={`pill ${parityRes.reset_independence?.matched ? "ok" : "danger"}`}>reset independence {parityRes.reset_independence?.matched ? "matched" : "mismatch"}</span>
                  <span className="pill">logits Δ {fmt(parityRes.reset_independence?.logits_max_abs_diff, 9)} · state Δ {fmt(parityRes.reset_independence?.state_max_abs_diff, 9)}</span>
                  <span className={`pill ${parityRes.branch_isolation?.matched ? "ok" : "danger"}`}>branch isolation {parityRes.branch_isolation?.matched ? "matched" : "mismatch"}</span>
                  <span className="pill">logits Δ {fmt(parityRes.branch_isolation?.logits_max_abs_diff, 9)} · state Δ {fmt(parityRes.branch_isolation?.state_max_abs_diff, 9)}</span>
                </div>
                <p className="small faint" style={{ marginTop: 4 }}>{parityRes.reset_independence?.note} {parityRes.branch_isolation?.note}</p>
                <p className="small mono" style={{ marginTop: 4 }}>loss sequential {fmt(parityRes.loss?.sequential, 6)} · chunked {fmt(parityRes.loss?.chunked, 6)}</p>
              </div>
            </div>
            <p className="faint small" style={{ marginTop: 6 }}>{parityRes.labels?.parity} {parityRes.labels?.reset} {parityRes.labels?.hand}</p>
          </div>
        </Card>
      )}

      {gradRes && (
        <Card title="Real autograd gradients through the recurrence" hint={`routed via ${gradRes.routed_via} · loss ${fmt(gradRes.loss, 6)}`} style={{ marginTop: 12 }}>
          <div data-testid="state-gradients-result">
            <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
              <span className={`pill ${gradRes.all_finite ? "ok" : "danger"}`}>all finite {String(gradRes.all_finite)}</span>
              <span className="pill">total grad norm {fmt(gradRes.total_grad_norm, 6)}</span>
              <span className="pill">params {Number(gradRes.parameter_count || 0).toLocaleString()} · with nonzero grad {gradRes.parameter_count_nonzero_grad}</span>
              <span className="pill">loss mode {gradRes.loss_mode}</span>
              <span className="pill">weights finite {String(gradRes.weights_finite)}</span>
            </div>
            <p className="small mono" style={{ marginTop: 6 }}>
              stable range checks: {JSON.stringify(gradRes.stable_range_checks?.A_finite_negative)} · dt [{gradRes.stable_range_checks?.dt_min}, {gradRes.stable_range_checks?.dt_max}]
            </p>
            <div className="scroll-x" style={{ maxHeight: 260, overflowY: "auto", marginTop: 6 }}>
              <table className="t" data-testid="state-gradients-table">
                <thead><tr><th>parameter</th><th>shape</th><th style={{ textAlign: "right" }}>grad norm</th><th style={{ textAlign: "right" }}>max |grad|</th><th>finite</th><th>nonzero</th></tr></thead>
                <tbody>
                  {(gradRes.parameters || []).map((p: any) => (
                    <tr key={p.name}>
                      <td className="mono small">{p.name}</td>
                      <td className="mono small">[{p.shape?.join("×")}]</td>
                      <td className="num" style={{ textAlign: "right" }}>{fmt(p.grad_norm, 6)}</td>
                      <td className="num" style={{ textAlign: "right" }}>{fmt(p.grad_max_abs, 6)}</td>
                      <td>{p.finite ? <span className="pill ok">yes</span> : <span className="pill danger">no</span>}</td>
                      <td>{p.nonzero ? "yes" : "no"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="faint small" style={{ marginTop: 6 }}>{gradRes.labels?.gradients} {gradRes.labels?.finite} {gradRes.labels?.untrained}</p>
          </div>
        </Card>
      )}

      {replayRes && (
        <Card title="Deterministic recurrent replay" hint={`routed via ${replayRes.routed_via} · model rev ${replayRes.model_revision} · state rev ${replayRes.state_revision}`} style={{ marginTop: 12 }}>
          <div data-testid="state-replay-result">
            <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
              <span className={`pill ${replayRes.matched ? "ok" : "danger"}`} data-testid="state-replay-status">{replayRes.matched ? "replay matched" : "replay mismatch"}</span>
              <span className="pill">logits max Δ {fmt(replayRes.max_abs_diff, 9)}</span>
              <span className="pill">final state max Δ {fmt(replayRes.state_max_abs_diff, 9)}</span>
              <span className="pill">trajectory max Δ {fmt(replayRes.trajectory_max_abs_diff, 9)}</span>
              <span className="pill">recurrent memory {Number(replayRes.recurrent_memory?.bytes_total_fp32 || 0).toLocaleString()} B fixed</span>
              <span className="pill">cache hit before replay {String(replayRes.cache?.prior_cache_hit)}</span>
            </div>
            <p className="small mono" style={{ marginTop: 6 }}>logits digest {replayRes.logits_digest} · replay digest {replayRes.replay_logits_digest}</p>
            <p className="small mono" style={{ marginTop: 4 }}>final state digests {JSON.stringify(replayRes.final_state_digests)}</p>
            <p className="small faint" style={{ marginTop: 4 }}>{replayRes.labels?.replay} {replayRes.labels?.cache}</p>
          </div>
        </Card>
      )}

      {(stepRes || st?.stepping) && (
        <Card title="Python operation stepping" hint="real generator boundaries · manual only · routed via recurrent_memory.stepping" style={{ marginTop: 12 }}>
          <div data-testid="state-step-panel">
            <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
              <span className={`pill ${stepRes?.status === "complete" ? "ok" : stepRes?.current ? "accent" : "ghost"}`} data-testid="state-step-status">status {stepRes?.status ?? st?.stepping?.status ?? "idle"}</span>
              <span className="pill">acknowledged steps {stepRes?.steps ?? st?.stepping?.steps ?? 0}</span>
              {stepRes?.result && (
                <span className="pill ok">
                  logits {JSON.stringify(stepRes.result.logits_shape)} · SSM layers {JSON.stringify(stepRes.result.ssm_layers_executed)} · attention layers {JSON.stringify(stepRes.result.attention_layers_executed)} · recurrent {Number(stepRes.result.recurrent_memory_bytes_fp32 || 0).toLocaleString()} B
                </span>
              )}
            </div>
            {stepRes?.current && (
              <div className="dbg-alert" style={{ marginTop: 8 }} data-testid="state-step-current">
                <strong>#{stepRes.current.index} · {stepRes.current.operation}</strong>
                <span>phase {stepRes.current.phase} · slot {stepRes.current.slot} · source_layer {stepRes.current.source_layer} · occurrence {stepRes.current.occurrence} · shape [{stepRes.current.shape?.join(" × ")}] · axes {JSON.stringify(stepRes.current.axes)} · dtype {stepRes.current.dtype}</span>
                <p className="mono small" style={{ marginTop: 4 }}>address {stepRes.current.address}</p>
              </div>
            )}
            {(stepRes?.trace || stepRes?.segments || []).length > 0 && (
              <div className="scroll-x" style={{ maxHeight: 220, overflowY: "auto", marginTop: 8 }}>
                <table className="t" data-testid="state-step-trace">
                  <thead><tr><th>#</th><th>operation</th><th>phase</th><th>slot/layer</th><th>shape</th><th>axes</th><th>address</th></tr></thead>
                  <tbody>
                    {(stepRes?.trace || stepRes?.segments || []).map((s: any) => (
                      <tr key={s.index}><td className="num">{s.index}</td><td className="mono">{s.operation}</td><td>{s.phase}</td><td className="num">{s.slot}/{s.source_layer}</td><td className="mono small">[{s.shape?.join(",")}]</td><td className="mono small">{JSON.stringify(s.axes)}</td><td className="mono small">{String(s.address || "—").slice(0, 32)}…</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            {stepRes?.result && <p className="small mono" style={{ marginTop: 6 }} data-testid="state-step-result">{JSON.stringify(stepRes.result)}</p>}
            <p className="faint small" style={{ marginTop: 6 }}>Each Step operation call advances the same Python generator one real boundary (embed, SSM norm/in_proj/conv1d/dt/B/C/discretize/state_update/output/gate/out_proj/add, optional attention/MLP, final norm/logits). Nothing advances automatically.</p>
          </div>
        </Card>
      )}

      {checkpointRes && (
        <Card title="Recurrent checkpoint snapshot" hint={`routed via ${checkpointRes.routed_via} · model rev ${checkpointRes.model_revision}`} style={{ marginTop: 12 }}>
          <div data-testid="state-checkpoint-result">
            <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
              <span className="pill ok">saved {checkpointRes.saved_model_id || checkpointRes.saved?.model_id}</span>
              <span className="pill">params {Number(checkpointRes.saved?.params || 0).toLocaleString()}</span>
              <span className="pill">tensors {checkpointRes.saved?.tensor_count}</span>
              <span className="pill">weight digest {String(checkpointRes.saved?.weight_digest || "").slice(0, 18)}</span>
              <span className="pill">activated {String(checkpointRes.activated)}</span>
            </div>
            <p className="small faint" style={{ marginTop: 6 }}>{checkpointRes.labels?.snapshot} {checkpointRes.labels?.reload} {checkpointRes.labels?.training}</p>
          </div>
        </Card>
      )}
    </div>
  );
}

export default StateWorkbench;
