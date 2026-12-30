import React, { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { useLab } from "../store";
import { Card, Check, Empty, Explain, Field, Loading, Seg, Skeleton, Stat } from "../components/ui";
import { big, fmt } from "../lib/color";

const MoeRoutes3D = lazy(() => import("../three/MoeRoutes3D"));

type Draft = {
  top_k: number;
  capacity_factor: number;
  forced_expert: number | null;
  aux_weight: number;
  router_coefficients: number[];
  overflow_policy: string;
  renormalize: boolean;
};

function errText(e: any): string {
  const errors = e?.data?.error?.details?.errors;
  if (Array.isArray(errors) && errors.length) {
    return `${e.message}: ${errors.map((x: any) => `${x.field || "field"}: ${x.message}`).join("; ")}`;
  }
  return String(e?.message || e || "unknown error");
}

function draftFromKnobs(st: any): Draft {
  const k = st?.knobs || {};
  const E = Number(st?.config?.num_experts || 1);
  const coeffs = Array.isArray(k.moe_router_coefficients)
    ? k.moe_router_coefficients.map((v: any) => Number(v) || 0)
    : Array(E).fill(0);
  while (coeffs.length < E) coeffs.push(0);
  return {
    top_k: Number(k.moe_top_k ?? st?.config?.num_experts_per_tok ?? 1),
    capacity_factor: Number(k.moe_capacity_factor ?? st?.config?.capacity_factor ?? 1),
    forced_expert: k.moe_forced_expert == null ? null : Number(k.moe_forced_expert),
    aux_weight: Number(k.moe_aux_weight ?? st?.config?.aux_loss_weight ?? 0),
    router_coefficients: coeffs.slice(0, E),
    overflow_policy: String(k.moe_overflow_policy ?? st?.config?.overflow_policy ?? "drop"),
    renormalize: !!(k.moe_renormalize ?? st?.config?.renormalize ?? true),
  };
}

function draftBody(d: Draft, text: string, expectedModel?: number, expectedState?: number): any {
  const body: any = {
    text: text === "" ? null : text,
    top_k: Number(d.top_k),
    capacity_factor: Number(d.capacity_factor),
    forced_expert: d.forced_expert == null || (d.forced_expert as any) === "" ? null : Number(d.forced_expert),
    aux_weight: Number(d.aux_weight),
    router_coefficients: d.router_coefficients.map((v) => Number(v)),
    overflow_policy: d.overflow_policy,
    renormalize: !!d.renormalize,
  };
  if (expectedModel !== undefined) body.expected_model_revision = expectedModel;
  if (expectedState !== undefined) body.expected_state_revision = expectedState;
  return body;
}

function UtilBars({ layer }: { layer: any }) {
  const experts: any[] = layer?.experts || [];
  const cap = Math.max(1, Number(layer?.capacity || 1));
  const maxRouted = Math.max(1, ...experts.map((e) => Number(e.routed || 0)), cap);
  const scaleMax = Math.max(cap, maxRouted);
  return (
    <div data-testid="moe-utilization">
      <div className="row small" style={{ gap: 8, flexWrap: "wrap", marginBottom: 6 }}>
        <span className="pill">tokens {layer?.counts?.tokens ?? 0}</span>
        <span className="pill">assignments {layer?.counts?.assignments ?? 0}</span>
        <span className="pill ok">accepted {layer?.counts?.accepted_assignments ?? 0}</span>
        <span className="pill danger">dropped {layer?.counts?.dropped_assignments ?? 0}</span>
        <span className="pill warn">overflow {layer?.counts?.overflow_assignments ?? 0}</span>
        <span className="pill">capacity / expert {layer?.capacity ?? "—"}</span>
        <span className="pill">dropped tokens {layer?.counts?.dropped_tokens ?? 0}</span>
        <span className="pill">unused experts {JSON.stringify(layer?.unused_experts || [])}</span>
      </div>
      {experts.map((e: any) => {
        const routedPct = Math.min(100, (Number(e.routed) / scaleMax) * 100);
        const acceptedPct = Math.min(100, (Number(e.accepted) / scaleMax) * 100);
        const capPct = Math.min(100, (cap / scaleMax) * 100);
        return (
          <div key={e.expert} className="moe-util-row" data-testid={`moe-util-expert-${e.expert}`} style={{ marginBottom: 8 }}>
            <div className="row small" style={{ justifyContent: "space-between", gap: 8 }}>
              <span><b>expert {e.expert}</b> <span className="faint">routed {e.routed} · accepted {e.accepted} · dropped {e.dropped} · overflow {e.overflow}</span></span>
              <span className="mono small">util {(Number(e.routed_capacity_utilization) * 100).toFixed(0)}% of capacity ({e.routed}/{e.capacity}) · load P {fmt(e.load_probability_mean, 4)} · dispatch f {fmt(e.dispatch_fraction, 4)}</span>
            </div>
            <div style={{ position: "relative", height: 14, background: "var(--surface-2)", borderRadius: 4, overflow: "hidden", border: "1px solid var(--border)" }}>
              <div style={{ position: "absolute", left: 0, top: 0, bottom: 0, width: `${routedPct}%`, background: "var(--accent-soft)" }} />
              <div style={{ position: "absolute", left: 0, top: 0, bottom: 0, width: `${acceptedPct}%`, background: e.accepted ? "#16a34a" : "#94a3b8", opacity: 0.65 }} />
              <div title={`capacity ${e.capacity}`} style={{ position: "absolute", left: `${Math.min(99.5, capPct)}%`, top: 0, bottom: 0, width: 2, background: "#dc2626" }} />
            </div>
            <div className="row small faint" style={{ gap: 8, marginTop: 2 }}>
              <span>bar: routed (light) / accepted (solid) vs capacity marker at {e.capacity}</span>
              {e.unused && <span className="pill">unused</span>}
              {e.overloaded && <span className="pill danger">overloaded</span>}
            </div>
          </div>
        );
      })}
      {experts.length === 0 && <Empty>No expert utilization for this layer.</Empty>}
    </div>
  );
}

export function MoeWorkbench() {
  const info = useLab((s) => s.info);
  const state = useLab((s) => s.state);
  const theme = useLab((s) => s.theme);
  const modelRev = Number(info?.model_revision ?? info?.model?.model_revision ?? useLab.getState().modelRevision ?? 0);
  const activeId = String(info?.model?.model_id || (info as any)?.model_id || useLab.getState().activeModelId || "");
  const [moeState, setMoeState] = useState<any | null>(null);
  const [draft, setDraft] = useState<Draft>({
    top_k: 1, capacity_factor: 1, forced_expert: null, aux_weight: 0,
    router_coefficients: [0], overflow_policy: "drop", renormalize: true,
  });
  const [routeText, setRouteText] = useState("");
  const [route, setRoute] = useState<any | null>(null);
  const [layerIdx, setLayerIdx] = useState(0);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [grad, setGrad] = useState<any | null>(null);
  const [replay, setReplay] = useState<any | null>(null);
  const [loading, setLoading] = useState(false);
  const [routingBusy, setRoutingBusy] = useState(false);
  const [applyBusy, setApplyBusy] = useState(false);
  const [gradBusy, setGradBusy] = useState(false);
  const [replayBusy, setReplayBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const routeSeq = useRef(0);
  const stateLoadedRef = useRef(false);
  const draftTouchedRef = useRef(false);
  const textRef = useRef(routeText);
  textRef.current = routeText;
  const draftRef = useRef(draft);
  draftRef.current = draft;
  const moeStateRef = useRef(moeState);
  moeStateRef.current = moeState;
  const modelRevRef = useRef(modelRev);
  modelRevRef.current = modelRev;

  const fetchState = useCallback(async (opts?: { resetDraft?: boolean }) => {
    try {
      const st = await api.get<any>("/moe/state");
      setMoeState(st);
      stateLoadedRef.current = true;
      if (st.available && (opts?.resetDraft !== false)) {
        draftTouchedRef.current = false;
        setDraft(draftFromKnobs(st));
      }
      return st;
    } catch (e: any) {
      setMoeState({ available: false, loaded: false, reason: "state_failed", hint: errText(e) });
      return null;
    }
  }, []);

  const routeNow = useCallback(async (stOverride?: any) => {
    const st = stOverride ?? moeStateRef.current;
    if (!st?.available) return;
    const seq = ++routeSeq.current;
    setRoutingBusy(true);
    setError(null);
    try {
      const body = draftBody(draftRef.current, textRef.current, Number(modelRevRef.current));
      const res = await api.post<any>("/moe/route", body);
      if (seq !== routeSeq.current) return;
      setRoute(res);
      setReplay(null);
      const nLayers = res.layers?.length || 0;
      setLayerIdx((i) => Math.min(i, Math.max(0, nLayers - 1)));
    } catch (e: any) {
      if (seq !== routeSeq.current) return;
      setError(`Routing failed: ${errText(e)}`);
    } finally {
      if (seq === routeSeq.current) setRoutingBusy(false);
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      setLoading(true);
      setRoute(null); setGrad(null); setReplay(null); setSelectedId(null); setError(null); setNotice(null);
      const st = await fetchState({ resetDraft: true });
      if (cancelled) return;
      setLoading(false);
      if (st?.available) {
        // initial route uses the just-loaded state/draft
        const body = draftBody(draftFromKnobs(st), textRef.current, Number(modelRevRef.current));
        const seq = ++routeSeq.current;
        setRoutingBusy(true);
        try {
          const res = await api.post<any>("/moe/route", body);
          if (!cancelled && seq === routeSeq.current) { setRoute(res); setLayerIdx(0); }
        } catch (e: any) {
          if (!cancelled) setError(`Routing failed: ${errText(e)}`);
        } finally {
          if (!cancelled && seq === routeSeq.current) setRoutingBusy(false);
        }
      }
    })();
    return () => { cancelled = true; };
  }, [fetchState, modelRev, activeId]);

  // Debounced preview whenever the draft or routing text changes (does not mutate live knobs).
  useEffect(() => {
    if (!moeState?.available) return;
    const handle = window.setTimeout(() => { void routeNow(); }, 260);
    return () => window.clearTimeout(handle);
  }, [draft, routeText, moeState?.available, moeState?.model_revision, routeNow]);

  const updateDraft = (patch: Partial<Draft>) => {
    draftTouchedRef.current = true;
    setDraft((d) => ({ ...d, ...patch }));
    setGrad(null);
    setReplay(null);
  };
  const setCoeff = (idx: number, value: number) => {
    updateDraft({ router_coefficients: draft.router_coefficients.map((v, i) => (i === idx ? value : v)) });
  };

  const applyRouting = async () => {
    if (!moeState?.available || applyBusy) return;
    setApplyBusy(true); setError(null); setNotice(null);
    try {
      const body = draftBody(draft, routeText, modelRev, moeState.state_revision);
      const res = await api.post<any>("/moe/apply", body);
      setRoute(res);
      setReplay(null);
      setGrad(null);
      setMoeState((prev: any) => ({
        ...(prev || {}),
        knobs: res.knobs,
        state_revision: res.state_revision,
        compute_revision: res.compute_revision,
        model_version: res.model_version,
        available: true,
      }));
      setNotice(`Applied routing knobs to live workspace (${(res.applied?.applied_fields || []).join(", ")}); state revision ${res.state_revision}. Cache/traces invalidated.`);
      try { await useLab.getState().refresh(); } catch {}
    } catch (e: any) {
      setError(`Apply rejected: ${errText(e)}`);
    } finally {
      setApplyBusy(false);
    }
  };

  const resetRouting = async () => {
    if (!moeState?.available || applyBusy) return;
    setApplyBusy(true); setError(null); setNotice(null);
    try {
      const res = await api.post<any>("/moe/reset", {
        text: routeText === "" ? null : routeText,
        expected_model_revision: modelRev,
        expected_state_revision: moeState.state_revision,
      });
      setRoute(res);
      setReplay(null);
      setGrad(null);
      const st = await fetchState({ resetDraft: true });
      const knobs = res.knobs || st?.knobs || moeState.knobs;
      setMoeState((prev: any) => ({
        ...(prev || {}),
        state_revision: res.state_revision,
        compute_revision: res.compute_revision,
        model_version: res.model_version,
        knobs: knobs,
        available: true,
      }));
      draftTouchedRef.current = false;
      setDraft(draftFromKnobs({ knobs, config: res.config || moeState.config }));
      setNotice(`Reset routing knobs to checkpoint defaults; state revision ${res.state_revision}.`);
      try { await useLab.getState().refresh(); } catch {}
    } catch (e: any) {
      setError(`Reset rejected: ${errText(e)}`);
    } finally {
      setApplyBusy(false);
    }
  };

  const computeGradients = async () => {
    if (!moeState?.available || gradBusy) return;
    setGradBusy(true); setError(null);
    try {
      const res = await api.post<any>("/moe/gradients", draftBody(draft, routeText, modelRev));
      setGrad(res);
      setNotice(`Computed autograd gradient probe on cloned weights: total loss ${fmt(res.objective?.total_loss, 5)} (live weights unchanged).`);
    } catch (e: any) {
      setError(`Gradient probe failed: ${errText(e)}`);
    } finally {
      setGradBusy(false);
    }
  };

  const replayLast = async () => {
    if (!route || replayBusy) return;
    setReplayBusy(true); setError(null);
    try {
      const req = route.request || {};
      const body: any = {
        text: req.text ?? null,
        top_k: req.top_k,
        capacity_factor: req.capacity_factor,
        forced_expert: req.forced_expert ?? null,
        aux_weight: req.aux_weight,
        router_coefficients: req.router_coefficients,
        overflow_policy: req.overflow_policy,
        renormalize: req.renormalize,
        expected_digest: route.route_digest,
        expected_model_revision: modelRev,
      };
      const res = await api.post<any>("/moe/replay", body);
      setReplay(res.replay);
      setNotice(res.replay?.match ? `Replay reproduced identical route digest and token identities (${String(res.replay.replay_digest).slice(0, 24)}…).` : "Replay digest differed: model state/input changed since the original route.");
    } catch (e: any) {
      setError(`Replay failed: ${errText(e)}`);
    } finally {
      setReplayBusy(false);
    }
  };

  const layers: any[] = route?.layers || [];
  const layer = layers[Math.min(layerIdx, Math.max(0, layers.length - 1))] || null;
  const selectedAssign = useMemo(() => {
    if (!layer || !selectedId) return null;
    return (layer.assignments || []).find((a: any) => a.id === selectedId) || null;
  }, [layer, selectedId]);
  const selectedToken = useMemo(() => {
    if (!layer || !selectedAssign) return null;
    return (layer.tokens || []).find((t: any) => t.index === selectedAssign.token_index) || null;
  }, [layer, selectedAssign]);
  const liveStateRev = Number(state?.revision ?? moeState?.state_revision ?? 0);
  const routeStale = !!(route && Number(route.state_revision) !== liveStateRev);
  const modelStale = !!(route && Number(route.model_revision) !== Number(modelRev));
  const cfg = route?.config || moeState?.config;
  const params = route?.params || moeState?.params;
  const E = Number(cfg?.num_experts || 1);
  const untrained = !!(moeState?.untrained || info?.model?.untrained || info?.model?.training_status === "untrained");
  const dropped = layer ? (layer.assignments || []).filter((a: any) => a.dropped) : [];
  const routeScope = route ? {
    revision: Number(route.state_revision),
    compute_revision: Number(route.compute_revision ?? 0),
    model_version: Number(route.model_version ?? 0),
    run_id: String(route.route_digest || "moe"),
    sequence: `${route.source?.kind || "session"}:${route.tokens?.length || 0}`,
  } : null;

  return (
    <div data-testid="moe-workbench">
      <Card
        title="Mixture-of-experts workbench"
        hint={moeState?.available ? `active ${activeId || "—"} · model rev ${moeState?.model_revision ?? modelRev} · state rev ${moeState?.state_revision ?? "—"}` : "optional sparse expert block"}
        actions={
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
            {untrained && <span className="pill warn" data-testid="moe-untrained-label">untrained built model</span>}
            <button type="button" className="btn sm" disabled={!moeState?.available || loading} data-testid="moe-refresh-state" onClick={() => void fetchState({ resetDraft: false }).then((st) => { if (st?.available) void routeNow(st); })}>
              Refresh state
            </button>
          </div>
        }
      >
        {error && <div className="error" role="alert" data-testid="moe-error">{error}</div>}
        {notice && <div className="pill ok" role="status" data-testid="moe-notice" style={{ display: "block", whiteSpace: "normal", marginBottom: 8 }}>{notice}</div>}
        {loading && <Loading on={loading} label="reading MoE state…" />}
        {!loading && moeState && !moeState.available && (
          <div className="empty" data-testid="moe-unavailable">
            <b>No mixture-of-experts block in the active model.</b>
            <p className="small faint">{moeState.hint || "Enable MoE in the Model builder specification above (or choose the llama_2l_moe preset) and create the model. Dense models keep their original dense MLP path; MoE functions explicitly report unavailable."}</p>
            <span className="pill">reason: {moeState.reason || "not_moe_model"}</span>
          </div>
        )}
        {moeState?.available && (
          <>
            {untrained && (
              <div className="dbg-alert dbg-alert-warn" role="status" data-testid="moe-open-untrained" style={{ marginBottom: 10 }}>
                <strong>Untrained expert block</strong>
                <span>This active model was randomly initialized from scratch by the builder. Router/expert outputs and gradients below are real Python/PyTorch math, but the model has not been trained to produce meaningful language.</span>
              </div>
            )}
            {!route && routingBusy && <Loading on={routingBusy} label="routing tokens through experts…" />}
            {cfg && (
              <div className="grid3" data-testid="moe-config-summary">
                <Stat label="MoE configuration" value={`${cfg.num_experts} experts · top-${cfg.num_experts_per_tok}`} sub={`layers ${JSON.stringify(cfg.layers)} · expert ff ${cfg.expert_intermediate_size} · ${cfg.renormalize ? "renormalized" : "raw softmax"} weights`} />
                <Stat label="Resident parameters" value={big(params?.resident_total_params ?? params?.resident ?? 0)} sub={<span data-testid="moe-resident-params">all stored router/expert/dense tensors · {Number(params?.resident_total_params ?? 0).toLocaleString()}</span>} />
                <Stat label="Active parameters (top-k bound)" value={big(params?.active_total_params ?? params?.active ?? 0)} sub={<span data-testid="moe-active-params">{cfg.shared_expert ? "shared branch always active" : "no shared expert"} · derived in Python</span>} />
              </div>
            )}
            {cfg && (
              <p className="faint small" style={{ marginTop: 6 }} data-testid="moe-params-note">
                Resident: {params?.resident_definition}. Active: {params?.active_definition}. Capacity policy: {cfg.overflow_policy}; shared expert: {String(cfg.shared_expert)}.
              </p>
            )}
            <div className="row" style={{ gap: 8, marginTop: 10, alignItems: "flex-end", flexWrap: "wrap" }}>
              <Field label="Route this text (blank = current session context)">
                <input
                  className="input"
                  value={routeText}
                  placeholder="blank uses the current session tokens"
                  data-testid="moe-route-text"
                  aria-label="MoE routing text"
                  onChange={(e) => { setRouteText(e.target.value); setReplay(null); setGrad(null); }}
                  style={{ minWidth: "min(280px, 100%)" }}
                />
              </Field>
              <button type="button" className="btn sm" disabled={routingBusy} data-testid="moe-route-btn" onClick={() => void routeNow()}>Route preview</button>
              <button type="button" className="btn sm primary" disabled={applyBusy || routingBusy} data-testid="moe-apply-btn" onClick={() => void applyRouting()}>{applyBusy ? "Applying…" : "Apply to live model"}</button>
              <button type="button" className="btn sm" disabled={applyBusy} data-testid="moe-reset-btn" onClick={() => void resetRouting()}>Reset routing</button>
              <button type="button" className="btn sm" disabled={gradBusy || routingBusy} data-testid="moe-gradients-btn" onClick={() => void computeGradients()}>{gradBusy ? "Backward…" : "Compute gradients"}</button>
              <button type="button" className="btn sm" disabled={!route || replayBusy} data-testid="moe-replay-btn" onClick={() => void replayLast()}>{replayBusy ? "Replaying…" : "Replay last route"}</button>
              {routingBusy && <span className="faint small" role="status">routing preview…</span>}
            </div>
            <div className="row" style={{ gap: 8, marginTop: 10, alignItems: "flex-end", flexWrap: "wrap" }}>
              <Field label={`Top-k (1..${E})`}>
                <input className="input num" type="number" min={1} max={E} step={1} value={draft.top_k} data-testid="moe-control-k" aria-label="MoE top-k" onChange={(e) => updateDraft({ top_k: Number(e.target.value) })} />
              </Field>
              <Field label="Capacity factor (capacity = ceil(factor × tokens / E))">
                <input className="input num" type="number" min={0.05} max={64} step={0.05} value={draft.capacity_factor} data-testid="moe-control-capacity" aria-label="MoE capacity factor" onChange={(e) => updateDraft({ capacity_factor: Number(e.target.value) })} />
              </Field>
              <Field label="Forced expert">
                <select className="input" value={draft.forced_expert == null ? "none" : String(draft.forced_expert)} data-testid="moe-control-forced" aria-label="MoE forced expert" onChange={(e) => { const v = e.target.value; updateDraft({ forced_expert: v === "none" ? null : Number(v) }); }}>
                  <option value="none">none (use router)</option>
                  {Array.from({ length: E }, (_, e) => <option key={e} value={e}>force expert {e} (k=1, weight 1)</option>)}
                </select>
              </Field>
              <Field label="Aux load-balance weight">
                <input className="input num" type="number" min={0} max={100} step={0.01} value={draft.aux_weight} data-testid="moe-control-aux" aria-label="MoE auxiliary weight" onChange={(e) => updateDraft({ aux_weight: Number(e.target.value) })} />
              </Field>
              <Field label="Overflow policy">
                <select className="input" value={draft.overflow_policy} data-testid="moe-control-overflow" aria-label="MoE overflow policy" onChange={(e) => updateDraft({ overflow_policy: e.target.value })}>
                  <option value="drop">drop overflow assignments</option>
                  <option value="drop_token">drop whole token on overflow</option>
                  <option value="keep">keep (capacity advisory)</option>
                </select>
              </Field>
              <div data-testid="moe-control-renormalize">
                <Check label={`renormalize top-k weights`} checked={draft.renormalize} onChange={(v) => updateDraft({ renormalize: v })} />
              </div>
            </div>
            <div className="row" style={{ gap: 8, marginTop: 10, alignItems: "flex-end", flexWrap: "wrap" }} data-testid="moe-router-coefficients">
              <span className="small faint">Router coefficients (additive logit offsets per expert; runtime editable, not checkpoint weights):</span>
              {Array.from({ length: E }, (_, ei) => (
                <Field key={ei} label={`e${ei}`}>
                  <input
                    className="input num"
                    type="number"
                    step={0.1}
                    min={-100}
                    max={100}
                    value={draft.router_coefficients[ei] ?? 0}
                    data-testid={`moe-router-coeff-${ei}`}
                    aria-label={`Router coefficient expert ${ei}`}
                    onChange={(ev) => setCoeff(ei, Number((ev.target as HTMLInputElement).value))}
                    style={{ width: 78 }}
                  />
                </Field>
              ))}
            </div>
                <p className="faint small" style={{ marginTop: 8 }}>
                  {draft.forced_expert != null ? `Forced expert ${draft.forced_expert}: all tokens select only that expert with weight 1.0 (capacity and overflow still apply). ` : ""}
                  Router coefficients add to router logits before softmax. Top-k selection uses probability descending with ties broken by lower expert index; capacity admission uses score descending with ties broken by lower token index.
                </p>
                <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginTop: 6 }}>
                  <span className="pill ok">differentiable: gate probabilities/weights · accepted expert MLPs{cfg?.shared_expert ? " · shared branch" : ""} · aux P_e</span>
                  <span className="pill warn">non-differentiable: top-k selection indices · capacity/drop masks{draft.forced_expert != null ? " · forced override" : ""}</span>
                </div>
            {route && (
              <>
                <div className="row small" style={{ gap: 8, flexWrap: "wrap", marginTop: 10 }}>
                  <span className={`pill ${routeStale || modelStale ? "danger" : "ok"}`} data-testid="moe-binding-status">
                    {routeStale || modelStale ? "stale: revision changed" : "bound to current revision"}
                  </span>
                  <span className="pill">model rev {route.model_revision}</span>
                  <span className="pill">state rev {route.state_revision}</span>
                  <span className="pill">compute rev {route.compute_revision}</span>
                  <span className="pill">{route.applied_to_live_knobs ? "live knobs applied" : "preview (not applied)"}</span>
                  <span className="pill mono" data-testid="moe-route-digest" title={route.route_digest}>{String(route.route_digest).slice(0, 30)}…</span>
                  <span className="pill">{route.source?.kind === "text" ? "text input" : "current session context"} · {route.source?.token_count ?? 0} tokens{route.source?.truncated ? ` (truncated from ${route.source?.total_tokens})` : ""}</span>
                </div>
                {routeStale && (
                  <div className="dbg-alert dbg-alert-warn" role="status" data-testid="moe-stale-warning" style={{ marginTop: 8 }}>
                    <strong>Displayed routing result is stale</strong>
                    <span>It was computed at state revision {route.state_revision} but the live workspace is at {liveStateRev}. Re-run route preview to bind to the current revision.</span>
                  </div>
                )}
                {replay && (
                  <div className={`pill ${replay.match ? "ok" : "danger"}`} role="status" data-testid="moe-replay-result" style={{ display: "block", whiteSpace: "normal", marginTop: 8 }}>
                    Replay {replay.match ? "matched" : "did not match"} · identities preserved: {String(replay.identities_preserved)} · deterministic: {String(replay.deterministic)} · digest {String(replay.replay_digest).slice(0, 30)}…
                  </div>
                )}
              </>
            )}
          </>
        )}
      </Card>
      {moeState?.available && (
        <>
          {route && layers.length > 1 && (
            <div className="row" style={{ gap: 8, margin: "12px 0", flexWrap: "wrap" }}>
              <span className="label">MoE layer</span>
              <Seg
                value={Math.min(layerIdx, layers.length - 1)}
                onChange={(v) => { setLayerIdx(Number(v)); setSelectedId(null); }}
                options={layers.map((l: any, i: number) => ({ v: i, l: `L${l.layer} · ${l.counts?.tokens ?? 0} tok` }))}
              />
            </div>
          )}
          {layer && (
            <div style={{ marginTop: 12 }}>
              <Card
                title={`Routing result · layer ${layer.layer} (slot ${layer.slot})`}
                hint={`capacity ${layer.capacity} · k ${layer.effective_k} (configured ${layer.top_k}) · ${layer.forced_expert != null ? `forced e${layer.forced_expert} · ` : ""}${layer.overflow_policy}${layer.renormalize ? " · renormalized" : ""}`}
                actions={
                  <div className="row" style={{ gap: 6 }}>
                    <span className="pill" data-testid="moe-aux-raw">aux raw {fmt(layer.aux_loss_unweighted, 5)}</span>
                    <span className="pill" data-testid="moe-aux-weighted">aux weighted {fmt(layer.aux_loss_weighted, 5)}</span>
                  </div>
                }
              >
                <UtilBars layer={layer} />
                <Explain title="Exact load-balance objective and gradients">
                  <p className="small mono">aux_loss = E × Σ_e f_e × P_e = {layer.num_experts} × Σ_e dispatch_fraction[e] × mean_router_prob[e] = {fmt(layer.aux_loss_unweighted, 6)}; weighted = aux_weight × aux_loss = {fmt(layer.aux_weight, 4)} × {fmt(layer.aux_loss_unweighted, 5)} = {fmt(layer.aux_loss_weighted, 6)}.</p>
                  <p className="small">f_e is the fraction of assignments dispatched to expert e (non-differentiable counts). P_e is the mean router probability for expert e across tokens (differentiable through softmax). Output combination uses each accepted assignment's applied weight; dropped assignments carry weight 0 and zero gradient. Top-k indices, capacity/drop masks{layer.forced_expert != null ? " and the forced expert override" : ""} are non-differentiable.</p>
                </Explain>
                <div style={{ marginTop: 14 }}>
                  <Suspense fallback={<div style={{ padding: 20 }}><Skeleton kind="three" /></div>}>
                    <MoeRoutes3D
                      layer={layer}
                      theme={theme}
                      selectedId={selectedId}
                      onSelect={(id) => setSelectedId(id)}
                      scope={routeScope}
                      currentRevision={Number(route.state_revision)}
                    />
                  </Suspense>
                </div>
                {selectedAssign ? (
                  <div className="moe-selected" data-testid="moe-selected-path" style={{ marginTop: 10 }}>
                    <div className="row small" style={{ gap: 8, flexWrap: "wrap" }}>
                      <span className="pill accent">selected path {selectedAssign.id}</span>
                      <span className="pill">token #{selectedAssign.token_index} · uid {selectedAssign.token_uid} · id {selectedAssign.token_id} · {JSON.stringify(selectedAssign.token_text)}</span>
                      <span className="pill">expert {selectedAssign.expert} · rank {selectedAssign.rank}</span>
                      <span className={`pill ${selectedAssign.accepted ? "ok" : "danger"}`}>{selectedAssign.status}{selectedAssign.drop_reason ? ` · ${selectedAssign.drop_reason}` : ""}</span>
                      <span className="pill">{selectedAssign.forced ? "forced override" : "router selected"}</span>
                    </div>
                    <p className="small mono" style={{ marginTop: 6 }}>
                      router logits [{selectedToken?.router_logits?.map((v: number) => fmt(v, 4)).join(", ")}] → probs [{selectedToken?.router_probs?.map((v: number) => fmt(v, 4)).join(", ")}] → gate prob {fmt(selectedAssign.gate_prob, 6)}; raw weight {fmt(selectedAssign.raw_weight, 6)}; normalized {fmt(selectedAssign.normalized_weight, 6)}; applied {fmt(selectedAssign.applied_weight, 6)}; capacity admission rank {selectedAssign.admission_rank ?? "—"}/{selectedAssign.capacity}.
                    </p>
                    <p className="small faint">
                      Differentiable: gate probability {String(selectedAssign.differentiable?.gate_probability)}, accepted expert/weight {String(selectedAssign.differentiable?.expert_and_weight)}; non-differentiable selection {String(selectedAssign.differentiable?.selection)} and capacity/drop mask {String(selectedAssign.differentiable?.capacity_or_drop_mask)}.
                      {selectedAssign.dropped ? " This assignment is dropped: zero weight and zero gradient contribution." : selectedAssign.forced ? " Forced selection bypasses the router choice for this step." : " Gradient flows through the gate weight and accepted expert MLP."}
                    </p>
                  </div>
                ) : (
                  <p className="faint small" style={{ marginTop: 8 }} data-testid="moe-selected-hint">Select a token→expert path in the 3D viewport or the exact table to inspect its router logits, weights, capacity admission and differentiability.</p>
                )}
              </Card>
            </div>
          )}
          {layer && (
            <div className="grid2" style={{ marginTop: 12 }}>
              <Card title="Dropped assignments" hint={`${dropped.length} dropped in layer ${layer.layer} · policy ${layer.overflow_policy}`}>
                {dropped.length === 0 ? (
                  <Empty>No assignments were dropped at capacity {layer.capacity}. Increase capacity factor or change overflow policy to compare.</Empty>
                ) : (
                  <div className="scroll-x" style={{ maxHeight: 260, overflowY: "auto" }}>
                    <table className="t" data-testid="moe-dropped-table">
                      <thead><tr><th>token</th><th>uid</th><th>rank</th><th>expert</th><th>gate prob</th><th>raw wt</th><th>capacity rank</th><th>reason</th></tr></thead>
                      <tbody>
                        {dropped.slice(0, 120).map((a: any) => (
                          <tr key={a.id} data-testid={`moe-dropped-${a.id}`} style={{ cursor: "pointer" }} onClick={() => setSelectedId(a.id)}>
                            <td className="mono small">#{a.token_index} {JSON.stringify(a.token_text)}</td>
                            <td className="num">{a.token_uid}</td>
                            <td className="num">{a.rank}</td>
                            <td className="num">{a.expert}</td>
                            <td className="num">{fmt(a.gate_prob, 5)}</td>
                            <td className="num">{fmt(a.raw_weight, 5)}</td>
                            <td className="num">{a.admission_rank ?? "—"}/{a.capacity}</td>
                            <td>{a.drop_reason || "capacity"}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
                <p className="faint small" style={{ marginTop: 6 }}>Dropped assignments are excluded from the weighted sum and receive zero gradient; overflow counts remain visible even under the advisory keep policy.</p>
              </Card>
              <Card title="Per-expert gradients" hint={grad ? `objective ${fmt(grad.objective?.total_loss, 5)} · MoE grad norm ${fmt(grad.moe_grad_norm, 5)}` : "run Compute gradients"}>
                {!grad ? (
                  <Empty>Press <b>Compute gradients</b> to run a real backward pass on cloned live weights for mean next-token cross-entropy + aux load-balance. Live weights are never mutated; selection/capacity masks are marked non-differentiable.</Empty>
                ) : (
                  <div data-testid="moe-gradients">
                    <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
                      <span className="pill">CE {fmt(grad.objective?.ce_loss, 5)}</span>
                      <span className="pill">aux raw {fmt(grad.objective?.aux_loss_raw, 5)}</span>
                      <span className="pill">aux weighted {fmt(grad.objective?.aux_loss_weighted, 5)}</span>
                      <span className="pill">total {fmt(grad.objective?.total_loss, 5)}</span>
                      <span className={`pill ${grad.objective?.live_weights_unchanged ? "ok" : "danger"}`}>{grad.objective?.live_weights_unchanged ? "live weights unchanged" : "live weights changed!"}</span>
                    </div>
                    <p className="faint small" style={{ marginTop: 6 }}>{grad.objective?.definition}. {grad.objective?.detail}.</p>
                    {(grad.layers || []).map((lg: any) => (
                      <div key={`g-${lg.layer}`} style={{ marginTop: 10 }}>
                        <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
                          <span className="pill accent">layer {lg.layer}</span>
                          <span className="pill" data-testid={`moe-grad-router-${lg.layer}`}>router grad norm {fmt(lg.router?.grad_norm, 6)}</span>
                          <span className="pill">affected tokens {JSON.stringify(lg.accepted_tokens)}</span>
                          <span className="pill">dropped assignments {lg.dropped_assignments}</span>
                        </div>
                        <div className="scroll-x"><table className="t" data-testid={`moe-grad-table-${lg.layer}`}>
                          <thead><tr><th>expert</th><th style={{ textAlign: "right" }}>grad norm</th><th style={{ textAlign: "right" }}>accepted tokens</th><th style={{ textAlign: "right" }}>routed tokens</th><th>flow</th></tr></thead>
                          <tbody>
                            {(lg.experts || []).map((ex: any) => (
                              <tr key={ex.expert} data-testid={`moe-grad-expert-${ex.expert}`}>
                                <td><b>e{ex.expert}</b></td>
                                <td className="num" style={{ textAlign: "right" }}>{fmt(ex.grad_norm, 6)}</td>
                                <td className="num" style={{ textAlign: "right" }}>{ex.accepted_tokens}</td>
                                <td className="num" style={{ textAlign: "right" }}>{ex.routed_tokens}</td>
                                <td className="small">{ex.gradient_flows ? "nonzero gradient" : (ex.zero_reason || "zero")}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table></div>
                        <p className="faint small">router row grad norms [{lg.router?.row_grad_norms?.map((v: number) => fmt(v, 5)).join(", ")}] · {lg.non_differentiable?.note}</p>
                        {lg.shared_expert?.enabled && (
                          <p className="faint small">shared expert grad norms: {(lg.shared_expert.tensors || []).map((t: any) => `${t.name.split(".").slice(-2).join(".")} ${fmt(t.grad_norm, 5)}`).join(" · ")}</p>
                        )}
                      </div>
                    ))}
                    <p className="faint small" style={{ marginTop: 8 }}>{grad.labels?.non_differentiable}</p>
                  </div>
                )}
              </Card>
            </div>
          )}
        </>
      )}
    </div>
  );
}

export default MoeWorkbench;
