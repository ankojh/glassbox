import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { Card, Check, Empty, Explain, Field, Stat } from "../components/ui";
import { useApi, useLab } from "../store";
import { openSection } from "../shell/sections";

type LayerDraft = { policy: "global" | "local"; window: number };

function fmtNum(v: any, digits = 4): string {
  if (v === null || v === undefined) return "—";
  if (typeof v !== "number") return String(v);
  if (Number.isInteger(v)) return String(v);
  if (Math.abs(v) !== 0 && (Math.abs(v) < 1e-4 || Math.abs(v) >= 1e5)) return v.toExponential(2);
  return v.toFixed(digits);
}

function fmtList(vals: any, max = 24): string {
  if (!Array.isArray(vals) || !vals.length) return "none";
  const shown = vals.slice(0, max).map((v) => (typeof v === "number" ? String(Number.isInteger(v) ? v : Number(v.toFixed(3))) : String(v)));
  return shown.join(", ") + (vals.length > max ? ` … (+${vals.length - max})` : "");
}

function biasText(biases: any): string {
  if (!biases) return "—";
  const names = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];
  const shown = names.map((n) => `${n.replace("_proj", "")}:${biases[n] ? "bias" : "no-bias"}`);
  return shown.join(" · ");
}

function Ruler({ status, onSelectQuery }: { status: any; onSelectQuery: (i: number) => void }) {
  const tokens = status?.context?.tokens || [];
  const cw = status?.window?.cache_window;
  const vis0 = status?.visibility?.layers?.[0];
  const visible0 = new Set<number>(vis0?.visible_key_indices || []);
  if (!tokens.length) return <Empty>There is no text to look at yet. Write a prompt in the Prompt panel and press <b>Apply prompt</b>, or use the demo prompt below.</Empty>;
  return (
    <div className="col" style={{ gap: 8 }} data-testid="context-ruler">
      <div className="scroll-x" style={{ paddingBottom: 6 }}>
        <div className="row" style={{ gap: 6, width: "max-content", alignItems: "stretch" }}>
          {tokens.map((t: any) => {
            const selected = !!t.selected_query;
            const state = t.evicted ? "evicted" : t.hidden ? "hidden" : t.cached ? "cached" : "pending";
            return (
              <button
                key={t.index}
                type="button"
                title={`context #${t.index} · uid ${t.uid} · id ${t.id} · absolute position ${t.absolute_position}`}
                onClick={() => onSelectQuery(t.index)}
                data-testid={`ruler-token-${t.index}`}
                className="btn sm"
                style={{
                  minWidth: 68,
                  display: "grid", gap: 2, justifyItems: "center",
                  borderColor: selected ? "var(--accent)" : undefined,
                  background: selected ? "var(--accent-soft)" : undefined,
                  opacity: state === "evicted" ? 0.65 : 1,
                  borderStyle: state === "evicted" || state === "hidden" ? "dashed" : undefined,
                }}
              >
                <span className="mono small">#{t.index} · p{t.absolute_position}</span>
                <span className="chip-tok" style={{ maxWidth: 96, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{JSON.stringify(t.text)}</span>
                <span className="faint small">
                  {state}{t.ring_slot !== null && t.ring_slot !== undefined ? ` · ring ${t.ring_slot}` : ""}
                </span>
                {visible0.has(t.index) && status?.visibility?.query_index !== t.index && (
                  <span className="pill ok small" style={{ fontSize: 12 }}>L0 visible</span>
                )}
              </button>
            );
          })}
        </div>
      </div>
      <p className="faint small" style={{ margin: 0 }}>
        Ruler shows slot index, token text and <b>absolute position</b> (positions never wrap when a cache window evicts old slots).
        {cw ? ` Ring slot is derived as floor(position) mod ${cw}.` : " Cache eviction is currently disabled."}
      </p>
    </div>
  );
}

function VisibilityPanel({ status }: { status: any }) {
  const layers = status?.visibility?.layers || [];
  if (!layers.length) return <Empty>Select a token in the ruler to inspect visible keys.</Empty>;
  return (
    <div className="col" style={{ gap: 8 }} data-testid="visibility-panel">
      <span className="small">
        Query <b className="mono">#{status.visibility.query_index}</b> at absolute position <b className="mono">{status.visibility.query_position}</b>:
        visible key positions per layer (from the same mask code as the authoritative forward pass).
      </span>
      <div className="scroll-x">
        <table className="t">
          <thead><tr><th>layer</th><th>policy</th><th>window</th><th>visible key positions</th><th>masked cached keys</th><th>unavailable / evicted</th></tr></thead>
          <tbody>
            {layers.map((l: any) => (
              <tr key={l.layer} data-testid={`visibility-layer-${l.layer}`}>
                <td className="mono">L{l.layer}</td>
                <td><span className={`pill ${l.policy === "local" ? "warn" : "ok"}`}>{l.policy}</span></td>
                <td className="num">{l.window ?? "∞"}</td>
                <td className="mono small">{fmtList(l.visible_key_positions)}</td>
                <td className="mono small faint">{fmtList(l.masked_available_key_positions)}</td>
                <td className="mono small faint">{fmtList(l.unavailable_key_positions)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function ProfileMapping({ status }: { status: any }) {
  const p = status?.profile || {};
  const a = status?.architecture || {};
  const ps = p.position_scaling || {};
  const lm = p.local_mask || {};
  const tpl = p.tokenizer_template || {};
  const rows: [string, string][] = [
    ["profile", `${p.profile || a.profile || "—"} · model_type ${a.model_type || "—"} · adapter ${a.adapter_id || "—"}`],
    ["projection biases", biasText(p.biases || a.projection_biases)],
    ["tie policy", `${p.tie_policy || a.tie_policy || "—"}${p.tie_source ? ` (${p.tie_source})` : ""}`],
    ["local / global mask", `${lm.kind || "—"} · local layers [${(lm.local_layers || []).join(", ")}] · global layers [${(lm.global_layers || []).join(", ")}] · ${lm.local_mask_rule || "—"}`],
    ["position scaling", (a.position_scheme ?? ps.scheme) === "learned_absolute_table" ? "learned position table, no RoPE and no scaling" : `RoPE θ=${a.rope_theta ?? ps.rope_theta ?? "—"} · scale=${a.rope_scale ?? ps.rope_scale ?? 1} (positions ÷ scale) · rope_scaling=${JSON.stringify(a.rope_scaling ?? ps.rope_scaling ?? null)}`],
    ["tokenizer template", `${tpl.selected || a.tokenizer_template?.selected || status?.architecture?.tokenizer_template?.selected || "—"} · preferred ${tpl.preferred || "—"}`],
  ];
  return (
    <div className="scroll-x" data-testid="variant-profile-mapping">
      <table className="t">
        <thead><tr><th>mapped flag</th><th>exact supported semantics</th></tr></thead>
        <tbody>
          {rows.map(([k, v]) => (
            <tr key={k}><td className="mono small">{k}</td><td className="small">{v}</td></tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ContextWorkbench({ compact = false }: { compact?: boolean }) {
  const state = useLab((s) => s.state);
  const info = useLab((s) => s.info);
  const refresh = useLab((s) => s.refresh);
  const modelUnloaded = !!info && (info.model_state === "unloaded" || info.model?.loaded === false);
  const [query, setQuery] = useState<number | null>(null);
  const params = useMemo(() => (query !== null ? { query } : {}), [query]);
  const { data: status, loading, error, setData: setStatus } = useApi<any>(modelUnloaded ? null : "/context/long", params);

  const [layerDraft, setLayerDraft] = useState<LayerDraft[]>([]);
  const [globalWindow, setGlobalWindow] = useState("3");
  const [evictOn, setEvictOn] = useState(false);
  const [cacheWindowInput, setCacheWindowInput] = useState("4");
  const [truncPolicy, setTruncPolicy] = useState("reject");
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const [chunkSize, setChunkSize] = useState("4");
  const [simPrompt, setSimPrompt] = useState("");
  const [simHidden, setSimHidden] = useState("");
  const [simUseCacheWindow, setSimUseCacheWindow] = useState(true);
  const [simCacheWindow, setSimCacheWindow] = useState("4");
  const [sim, setSim] = useState<any>(null);
  const [simBusy, setSimBusy] = useState(false);

  const lastSync = useRef<string>("");
  useEffect(() => {
    if (!status) return;
    const key = `${status.model_revision}:${status.session_revision}:${JSON.stringify(status.window?.effective || [])}:${status.window?.cache_window}:${status.prompt_truncation?.policy}`;
    if (key === lastSync.current) return;
    lastSync.current = key;
    const eff: (number | null)[] = status.window?.effective || [];
    const cfg: (number | null)[] = status.window?.configured || [];
    setLayerDraft(eff.map((w, i) => w ? { policy: "local", window: Number(w) } : { policy: "global", window: Number(cfg[i] || 3) }));
    setEvictOn(status.window?.cache_window !== null && status.window?.cache_window !== undefined);
    if (status.window?.cache_window) setCacheWindowInput(String(status.window.cache_window));
    setTruncPolicy(status.prompt_truncation?.policy || "reject");
    if (query !== null && status.context?.tokens?.length && query >= status.context.tokens.length) setQuery(null);
  }, [status, query]);

  if (modelUnloaded) {
    return (
      <div data-testid="long-context-workbench">
        <Card title="Long context & rotary variants">
          <Empty>Load a model to look at its positions (RoPE) and at what it does with a long text.</Empty>
        </Card>
      </div>
    );
  }
  if (!status) {
    return (
      <Card title="Long context & rotary variants">
        <Empty>{error ? `Long-context status unavailable: ${error}` : "Loading context ruler…"}</Empty>
      </Card>
    );
  }
  const L = status.layers?.length || 0;
  const effective = status.window?.effective || [];
  const layers = status.layers || [];

  const applyPolicies = async () => {
    setBusy(true); setActionError(null); setNotice(null);
    try {
      const lw = layerDraft.map((d) => (d.policy === "local" ? Math.max(1, Math.trunc(Number(d.window) || 1)) : null));
      const body: any = {
        layer_windows: lw,
        prompt_truncation_policy: truncPolicy,
        expected_session_revision: status.session_revision,
      };
      if (evictOn) body.cache_window = Math.max(1, Math.trunc(Number(cacheWindowInput) || 1));
      else if (status.window?.cache_window !== null && status.window?.cache_window !== undefined) body.cache_window = null;
      const r = await api.post<any>("/context/long/window", body);
      if (r.state) useLab.getState().setState(r.state);
      setStatus(r);
      setNotice(`Applied policies at session revision ${r.session_revision} (cache ${r.window?.cache_window ?? "unbounded"}). Live cache was reconciled with absolute positions preserved.`);
      await refresh();
    } catch (e: any) {
      setActionError(String(e?.message || e));
    } finally {
      setBusy(false);
    }
  };

  const resetPolicies = async () => {
    setBusy(true); setActionError(null); setNotice(null);
    try {
      const body: any = { reset_layer_windows: true, expected_session_revision: status.session_revision };
      if (status.window?.cache_window !== null && status.window?.cache_window !== undefined) body.cache_window = null;
      const r = await api.post<any>("/context/long/window", body);
      if (r.state) useLab.getState().setState(r.state);
      setStatus(r);
      setNotice("Restored configured per-layer window defaults and disabled live eviction.");
      await refresh();
    } catch (e: any) {
      setActionError(String(e?.message || e));
    } finally {
      setBusy(false);
    }
  };

  const applyGlobalWindow = (policy: "global" | "local") => {
    const w = Math.max(1, Math.trunc(Number(globalWindow) || 1));
    setLayerDraft(Array.from({ length: L }, (_, i) => ({
      policy,
      window: policy === "local" ? w : (layerDraft[i]?.window || Number((status.window?.configured || [])[i] || 3)),
    })));
  };

  const runSimulation = async () => {
    setSimBusy(true); setActionError(null);
    try {
      const body: any = {
        chunk_size: Math.max(1, Math.trunc(Number(chunkSize) || 1)),
        cache_window: simUseCacheWindow ? Math.max(1, Math.trunc(Number(simCacheWindow) || 1)) : null,
        layer_windows: layerDraft.map((d) => (d.policy === "local" ? Math.max(1, Math.trunc(Number(d.window) || 1)) : null)),
        prompt_truncation_policy: truncPolicy,
      };
      if (simPrompt.trim()) body.text = simPrompt;
      const hidden = simHidden.split(",").map((x) => x.trim()).filter((x) => x !== "").map((x) => Number(x));
      if (hidden.length) body.hidden_indices = hidden;
      const r = await api.post<any>("/context/long/simulate", body);
      setSim(r);
    } catch (e: any) {
      setActionError(String(e?.message || e));
    } finally {
      setSimBusy(false);
    }
  };

  if (compact) {
    const p = status.profile || {};
    return (
      <Card title="Rotary variant & long context" hint={`${p.profile || "—"} · derived profile mapping`}>
        <div className="grid3">
          <Stat label="profile" value={p.profile || "—"} sub={`tie ${p.tie_policy || "—"} · ${status.architecture?.tokenizer_template?.selected || p.tokenizer_template?.selected || "—"}`} />
          <Stat label="per-layer policy" value={`${(status.window?.local_layers || []).length} local / ${(status.window?.global_layers || []).length} global`} sub={`effective windows [${fmtList(effective, 12)}] · cache ${status.window?.cache_window ?? "unbounded"}`} />
          <Stat label="effective receptive field" value={`${status.receptive_field?.stack_effective_receptive_field_tokens ?? "—"} tokens`} sub="derived stack field · see long-context controls" />
        </div>
        <div className="row" style={{ marginTop: 8 }}>
          <button type="button" className="btn primary sm" onClick={() => openSection("context-length")} data-testid="open-long-context">Open long-context controls</button>
          <span className="faint small">model rev {status.model_revision} · session rev {status.session_revision}</span>
        </div>
      </Card>
    );
  }

  const comp = sim?.comparisons || {};
  const simCache = sim?.cache;
  return (
    <div className="col" style={{ gap: 16 }} data-testid="long-context-workbench">
      <Card
        title="Rotary variants & long-context controls"
        hint={`model rev ${status.model_revision} · session rev ${status.session_revision} · cache v${status.cache_version}`}
        actions={<button type="button" className="btn sm ghost" disabled={busy} onClick={() => void resetPolicies()}>Reset window defaults</button>}
      >
        {actionError && <div className="error" role="alert" style={{ marginBottom: 8 }}>{actionError}</div>}
        {notice && <div className="pill ok" role="status" style={{ display: "block", marginBottom: 8, whiteSpace: "normal" }}>{notice}</div>}
        <ProfileMapping status={status} />
      </Card>

      <Card title="Context ruler & visible keys" hint="absolute positions survive chunk seams and cache eviction">
        <Ruler status={status} onSelectQuery={(i) => setQuery(i)} />
        <div style={{ height: 12 }} />
        <VisibilityPanel status={status} />
        <div className="row" style={{ marginTop: 10, flexWrap: "wrap", gap: 8 }}>
          <Stat label="effective receptive field (derived)" value={`${status.receptive_field?.stack_effective_receptive_field_tokens ?? "—"} positions`} sub={status.receptive_field?.formula} />
          <Stat label="prompt truncation policy" value={status.prompt_truncation?.policy || "—"} sub={`${status.context?.length ?? 0} / ${status.prompt_truncation?.limit ?? "∞"} positions · within limit ${String(status.prompt_truncation?.within_limit)}`} />
          <Stat label="cache slots / evicted" value={`${status.cache?.slot_count ?? 0} / ${status.cache?.evicted_count ?? 0}`} sub={`window ${status.window?.cache_window ?? "unbounded"} · absolute positions preserved`} />
        </div>
        <Explain title="What you are looking at">
          <p>The ruler lists the real session context. Each layer uses either global causal attention or a local sliding window of W keys including the query: <span className="mono">key_pos in [query_pos - (W - 1), query_pos]</span>. The visibility table is computed with the same Python mask rule as the forward pass; evicted keys are unavailable even to global layers.</p>
        </Explain>
      </Card>

      <Card title="Editable window & per-layer policies" hint="applied to the live session; cache rebuilds or evicts honestly">
        <div className="row" style={{ flexWrap: "wrap", gap: 12, alignItems: "flex-end" }}>
          <Field label="global / all-layer window">
            <input className="input num" type="number" min={1} value={globalWindow} onChange={(e) => setGlobalWindow(e.target.value)} aria-label="global window size" data-testid="global-window-input" style={{ width: 100 }} />
          </Field>
          <button type="button" className="btn sm" onClick={() => applyGlobalWindow("local")}>Set all layers local</button>
          <button type="button" className="btn sm" onClick={() => applyGlobalWindow("global")}>Set all layers global</button>
          <span className="spacer" />
          <Check label={<span>bounded cache eviction</span>} checked={evictOn} onChange={setEvictOn} />
          <Field label="cache window">
            <input className="input num" type="number" min={1} value={cacheWindowInput} disabled={!evictOn} onChange={(e) => setCacheWindowInput(e.target.value)} aria-label="cache window size" data-testid="cache-window-input" style={{ width: 100 }} />
          </Field>
          <Field label="prompt truncation policy">
            <select className="input" value={truncPolicy} onChange={(e) => setTruncPolicy(e.target.value)} aria-label="prompt truncation policy" data-testid="truncation-policy-select">
              <option value="reject">reject prompts beyond limit</option>
              <option value="left">left truncate (keep newest)</option>
              <option value="right">right truncate (keep oldest)</option>
            </select>
          </Field>
        </div>
        <div className="scroll-x" style={{ marginTop: 10, maxHeight: 320, overflowY: "auto" }}>
          <table className="t" data-testid="layer-policy-table">
            <thead><tr><th>layer</th><th>configured</th><th>effective</th><th>policy</th><th>window</th><th>single-layer field</th></tr></thead>
            <tbody>
              {Array.from({ length: L }, (_, i) => {
                const d = layerDraft[i] || { policy: "global", window: 3 };
                const eff = effective[i];
                return (
                  <tr key={i} data-testid={`layer-policy-row-${i}`}>
                    <td className="mono">L{i}</td>
                    <td className="num faint">{status.window?.configured?.[i] ?? "global"}</td>
                    <td className="num"><b>{eff ?? "global"}</b></td>
                    <td>
                      <select className="input" value={d.policy} aria-label={`Layer ${i} policy`} onChange={(e) => {
                        const policy = e.target.value as "global" | "local";
                        setLayerDraft((prev) => prev.map((x, j) => (j === i ? { ...x, policy } : x)));
                      }}>
                        <option value="global">global</option>
                        <option value="local">local sliding window</option>
                      </select>
                    </td>
                    <td>
                      <input className="input num" type="number" min={1} value={d.window} disabled={d.policy !== "local"} aria-label={`Layer ${i} window`}
                        data-testid={`layer-window-input-${i}`}
                        onChange={(e) => {
                          const w = Number(e.target.value) || 1;
                          setLayerDraft((prev) => prev.map((x, j) => (j === i ? { ...x, window: w } : x)));
                        }} style={{ width: 90 }} />
                    </td>
                    <td className="small faint">{layers[i]?.receptive_field_tokens ?? (eff ?? status.context?.length ?? 0)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div className="row" style={{ marginTop: 10 }}>
          <button type="button" className="btn primary" disabled={busy} onClick={() => void applyPolicies()} data-testid="apply-window-policies">
            {busy ? "Applying…" : "Apply window policies to live session"}
          </button>
          <span className="faint small">Applying recomputes logits with the real Python mask; eviction removes oldest absolute positions.</span>
        </div>
      </Card>

      <Card title="Chunked prefill & cache eviction demo" hint="isolated Python runs on matched weights; live session untouched">
        <div className="row" style={{ flexWrap: "wrap", gap: 12, alignItems: "flex-end" }}>
          <Field label="chunk size">
            <input className="input num" type="number" min={1} value={chunkSize} onChange={(e) => setChunkSize(e.target.value)} aria-label="chunk size" data-testid="chunk-size-input" style={{ width: 90 }} />
          </Field>
          <Check label={<span>cache eviction</span>} checked={simUseCacheWindow} onChange={setSimUseCacheWindow} />
          <Field label="cache window">
            <input className="input num" type="number" min={1} disabled={!simUseCacheWindow} value={simCacheWindow} onChange={(e) => setSimCacheWindow(e.target.value)} aria-label="demo cache window" data-testid="demo-cache-window-input" style={{ width: 90 }} />
          </Field>
          <Field label="hidden / padding token indices (comma-separated)">
            <input className="input" value={simHidden} onChange={(e) => setSimHidden(e.target.value)} placeholder="e.g. 0,1" aria-label="hidden padding token indices" data-testid="hidden-indices-input" style={{ width: 150 }} />
          </Field>
          <Field label="demo prompt text (blank = live context)">
            <input className="input" value={simPrompt} onChange={(e) => setSimPrompt(e.target.value)} placeholder="leave blank to use current context" aria-label="demo prompt text" data-testid="demo-prompt-input" style={{ width: 290 }} />
          </Field>
          <button type="button" className="btn primary" disabled={simBusy} onClick={() => void runSimulation()} data-testid="run-long-context-demo">
            {simBusy ? "Running real passes…" : "Run full / windowed / chunked comparison"}
          </button>
        </div>
        <p className="faint small" style={{ marginTop: 8 }}>
          Full (global) and windowed runs share the exact same weights and positions. Chunked prefill exercises real chunk seams on an isolated Session; bounded cache eviction removes oldest slots after chunk commits. All logits and visibility come from Python; only derived fields (receptive field, seams, padding slots, ring slots) are labelled derived.
        </p>
        {!sim ? (
          <Empty>Run the comparison to see full-vs-windowed logits, chunk seams, eviction/wraparound positions and per-layer visible keys.</Empty>
        ) : (
          <div className="col" style={{ gap: 12, marginTop: 10 }} data-testid="long-context-demo-result">
            <div className="grid3">
              <Stat label="full vs windowed max |Δlogit|" value={fmtNum(comp.full_vs_windowed?.logits?.max_abs_diff_last)} sub={`all positions ${fmtNum(comp.full_vs_windowed?.logits?.max_abs_diff_all)} · changed top-1 ${String(comp.full_vs_windowed?.changed_top1_last)}`} />
              <Stat label="windowed one-shot vs chunked" value={fmtNum(comp.windowed_oneshot_vs_chunked_prefill?.logits?.max_abs_diff_last)} sub={`chunk size ${comp.windowed_oneshot_vs_chunked_prefill?.chunk_size} · close ${String(comp.windowed_oneshot_vs_chunked_prefill?.same_prefill_result)}`} />
              <Stat label="chunked clean vs eviction" value={fmtNum(comp.chunked_prefill_vs_chunked_eviction?.logits?.max_abs_diff_last)} sub={comp.chunked_prefill_vs_chunked_eviction?.note || `window ${comp.chunked_prefill_vs_chunked_eviction?.cache_window ?? "off"} · safe for all local ${String(simCache?.safe_eviction_for_all_local_windows)}`} />
            </div>
            <div className="grid3">
              <Stat label="chunks / seams" value={`${sim.chunk_plan?.chunk_count ?? 0} / ${(sim.chunk_plan?.seams || []).length}`} sub={`chunk size ${sim.chunk_plan?.chunk_size} · padding slots ${sim.chunk_plan?.chunk_padding_slots}`} />
              <Stat label="absolute positions after eviction" value={`max ${simCache?.max_absolute_position ?? "—"}`} sub={`wrapped ${String(simCache?.wrapped)} · slots ${simCache?.slot_count_after ?? 0} · preserved ${String(simCache?.absolute_positions_preserved)}`} />
              <Stat label="prompt truncation" value={sim.prompt_truncation?.truncated ? "truncated" : "kept"} sub={`policy ${sim.prompt_truncation?.policy} · dropped prefix ${sim.prompt_truncation?.dropped_prefix} / suffix ${sim.prompt_truncation?.dropped_suffix}`} />
            </div>
            <div className="scroll-x">
              <table className="t" data-testid="chunk-plan-table">
                <thead><tr><th>chunk</th><th>context indices</th><th>token ids</th><th>absolute positions</th><th>cache slots after</th><th>cache positions after</th><th>evicted after chunk</th></tr></thead>
                <tbody>
                  {(sim.chunk_plan?.chunks || []).map((c: any) => (
                    <tr key={c.chunk}>
                      <td className="mono">#{c.chunk}</td>
                      <td className="mono">{c.start_index}–{c.end_index} ({c.count})</td>
                      <td className="mono small">{fmtList(c.token_ids)}</td>
                      <td className="mono small">{fmtList(c.absolute_positions)}</td>
                      <td className="num">{c.cache_slots_after}</td>
                      <td className="mono small">{fmtList(c.cache_positions_after)}</td>
                      <td className="mono small faint">{fmtList((c.evicted_after_chunk || []).map((e: any) => e.absolute_position))}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {simCache?.wrapped && (
              <p className="small" role="status" data-testid="wraparound-note">
                Wraparound: the cache kept the most recent {simCache.window} slots, but absolute positions reached {simCache.max_absolute_position} and were not reset. Derived ring slots:
                {" "}{fmtList((simCache.slots_after || []).map((s: any) => `slot ${s.slot}→pos ${s.absolute_position} (ring ${s.ring_slot})`), 16)}.
              </p>
            )}
            {!!(simCache?.evicted || []).length && (
              <p className="small faint" data-testid="evicted-list">
                Evicted oldest absolute positions: {fmtList((simCache.evicted || []).map((e: any) => e.absolute_position), 32)}. They are unavailable to later queries unless recomputed, including global layers.
              </p>
            )}
            <VisibilityPanel status={sim} />
            <Explain title="Why chunk seams and windows agree">
              <p>Chunked prefill appends each chunk to the real KV cache and passes the absolute cache positions to the mask. A local layer at query position p masks keys before p-(W-1), independent of which chunk produced them. A bounded cache may drop keys older than its capacity; for an all-local model whose cache window is at least every layer window, dropped keys were already invisible, so chunked clean and eviction runs agree. Mixed/global models honestly differ when eviction removes keys a global layer needs.</p>
            </Explain>
          </div>
        )}
      </Card>
    </div>
  );
}

export default ContextWorkbench;
