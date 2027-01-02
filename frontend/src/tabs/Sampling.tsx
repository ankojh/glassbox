import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { generate } from "../gen";
import { useApi, useLab, useRun, viewportScopeKey } from "../store";
import { Search3D } from "../three/Search3D";
import { useViewportSelection } from "../three/viewport/selection";
import { Card, Check, Empty, Explain, Field, Loading, Seg, Slider, TabHead } from "../components/ui";
import { Info } from "../components/Info";
import { LineChart, ProbBars } from "../components/charts";
import { fmt, pct, vis } from "../lib/color";
import { FormattedNumber } from "../components/FormattedNumber";
import { TokenPicker } from "../panels/ContextPanel";
import { SpeculateWorkbench } from "../speculate/SpeculateWorkbench";
import { StructuredWorkbench } from "../structured/StructuredWorkbench";
import { Fold, Page } from "../shell/Page";
import { openSection } from "../shell/sections";

const STAGE_NAMES: Record<string, string> = {
  raw: "Raw logits → softmax", bias: "Logit bias", repetition: "Repetition penalty", frequency: "Frequency / presence",
  no_repeat_ngram: "No-repeat n-gram", temperature: "Temperature", top_k: "Top-k", top_p: "Top-p (nucleus)", min_p: "Min-p",
  typical: "Typical-p", xtc: "XTC", mirostat: "Mirostat", fallback: "All-filtered fallback",
};

const STAGE_INFO: Record<string, string> = {
  raw: "softmax",
  bias: "logit_bias",
  repetition: "repetition_penalty",
  frequency: "frequency_penalty",
  no_repeat_ngram: "no_repeat_ngram",
  temperature: "temperature",
  top_k: "top_k",
  top_p: "top_p",
  min_p: "min_p",
  typical: "typical_p",
  xtc: "xtc_probability",
  mirostat: "mirostat",
};

function Controls() {
  const { state, act } = useLab();
  const s = state!.sampler;
  const set = (patch: any) => act("/sampler", patch);
  const order: string[] = s.order;
  const move = (i: number, d: number) => {
    const o = [...order];
    const j = i + d;
    if (j < 0 || j >= o.length) return;
    [o[i], o[j]] = [o[j], o[i]];
    set({ order: o });
  };
  const [stop, setStop] = useState((s.stop_strings ?? []).join(" | "));
  return (
    <Card title="Sampler settings" info="sample_mode" actions={<button className="btn sm ghost" onClick={() => act("/sampler/reset")}>Reset to defaults</button>}>
      <div className="row">
        <Seg
          value={s.mode}
          onChange={(mode) => set({ mode })}
          label="Mode"
          info={s.mode === "greedy" ? "greedy" : s.mode === "mirostat" ? "mirostat" : "sample_mode"}
          options={[{ v: "sample", l: "Sample" }, { v: "greedy", l: "Greedy" }, { v: "mirostat", l: "Mirostat" }]}
        />
        <span className="faint">
          {s.mode === "greedy" ? (
            <>always the single most likely token <Info term="greedy" /></>
          ) : s.mode === "mirostat" ? (
            <>adaptive: aims for a target surprise <Info term="mirostat" /></>
          ) : (
            <>random draw from the filtered distribution <Info term="probability" /></>
          )}
        </span>
      </div>
      <div className="grid3">
        <Slider label="temperature" info="temperature" value={s.temperature} min={0} max={3} step={0.05} onCommit={(v) => set({ temperature: v })} />
        <Slider label="top-k (0 = off)" info="top_k" value={s.top_k} min={0} max={200} step={1} onCommit={(v) => set({ top_k: Math.round(v) })} />
        <Slider label="top-p" info="top_p" value={s.top_p} min={0.05} max={1} step={0.01} onCommit={(v) => set({ top_p: v })} />
        <Slider label="min-p" info="min_p" value={s.min_p} min={0} max={0.5} step={0.01} onCommit={(v) => set({ min_p: v })} />
      </div>
      <div className="row">
        <Field label="seed" info="seed">
          <div className="row">
            <input className="input num" type="number" value={s.seed ?? ""} disabled={s.seed === null} onChange={(e) => set({ seed: parseInt(e.target.value) || 0 })} aria-label="Seed" />
            <Check label="random every run" checked={s.seed === null} onChange={(v) => set({ seed: v ? null : 42 })} />
          </div>
        </Field>
      </div>
      <details className="more-samplers">
        <summary>More samplers</summary>
        <div className="more-samplers-body">
          <div className="grid3">
            <Slider label="typical-p" info="typical_p" value={s.typical_p} min={0.05} max={1} step={0.01} onCommit={(v) => set({ typical_p: v })} />
            <Slider label="repetition penalty" info="repetition_penalty" value={s.repetition_penalty} min={0.5} max={2} step={0.01} onCommit={(v) => set({ repetition_penalty: v })} />
            <Slider label="frequency penalty" info="frequency_penalty" value={s.frequency_penalty} min={-2} max={2} step={0.05} onCommit={(v) => set({ frequency_penalty: v })} />
            <Slider label="presence penalty" info="presence_penalty" value={s.presence_penalty} min={-2} max={2} step={0.05} onCommit={(v) => set({ presence_penalty: v })} />
            <Slider label="penalty window (tokens)" info="penalty_window" value={s.penalty_window} min={0} max={512} step={1} onCommit={(v) => set({ penalty_window: Math.round(v) })} />
            <Slider label="no-repeat n-gram (0 = off)" info="no_repeat_ngram" value={s.no_repeat_ngram} min={0} max={6} step={1} onCommit={(v) => set({ no_repeat_ngram: Math.round(v) })} />
            <Slider label="XTC probability" info="xtc_probability" value={s.xtc_probability} min={0} max={1} step={0.05} onCommit={(v) => set({ xtc_probability: v })} />
            <Slider label="XTC threshold" info="xtc_threshold" value={s.xtc_threshold} min={0.01} max={0.5} step={0.01} onCommit={(v) => set({ xtc_threshold: v })} />
            <Slider label="mirostat τ (target bits)" info="mirostat_tau" value={s.mirostat_tau} min={0.5} max={10} step={0.1} onCommit={(v) => set({ mirostat_tau: v })} />
            <Slider label="mirostat η (learning rate)" info="mirostat_eta" value={s.mirostat_eta} min={0.01} max={1} step={0.01} onCommit={(v) => set({ mirostat_eta: v })} />
          </div>
          <div className="row">
            <Check label="ignore end-of-turn token (keep going)" info="ignore_eos" checked={!!s.ignore_eos} onChange={(v) => set({ ignore_eos: v })} />
            <Field label="stop strings ( | separated )" info="stop_strings">
              <input className="input" value={stop} onChange={(e) => setStop(e.target.value)} onBlur={() => set({ stop_strings: stop.split("|").map((x: string) => x.trim()).filter(Boolean) })} />
            </Field>
          </div>
          <div className="col">
            <span className="label-row">
              <span className="label">Order of the sampler chain</span>
              <Info term="sampler_order" />
            </span>
            <div className="row" style={{ gap: 4 }}>
              {order.map((n, i) => (
                <span key={n} className="pill" style={{ gap: 2 }}>
                  <button className="btn ghost sm" style={{ padding: "0 3px" }} aria-label={`Move ${n} earlier`} onClick={() => move(i, -1)}>‹</button>
                  {n}
                  <button className="btn ghost sm" style={{ padding: "0 3px" }} aria-label={`Move ${n} later`} onClick={() => move(i, 1)}>›</button>
                </span>
              ))}
            </div>
            <span className="faint">Temperature before or after top-p gives different results: try moving it.</span>
          </div>
        </div>
      </details>
    </Card>
  );
}

function Pipeline({ rec, onPick }: { rec: any; onPick?: (id: number) => void }) {
  if (!rec) return null;
  const chosen = rec.chosen?.id;
  return (
    <div className="col">
      <div className="stages">
        {rec.stages.map((st: any, i: number) => (
          <div key={i} style={{ display: "contents" }}>
            {i > 0 && <span className="arrow-sep">→</span>}
            <div className="stage">
              <h5>
                <span>{STAGE_NAMES[st.stage] ?? st.stage}</span>
                {STAGE_INFO[st.stage] && <Info term={STAGE_INFO[st.stage]} />}
              </h5>
              <span className="note">{st.note}</span>
              <span className="faint num">
                <FormattedNumber value={st.alive} format={(v) => Math.round(v).toLocaleString()} /> tokens left · {fmt(st.entropy, 2)} bits
              </span>
              <ProbBars rows={st.top.slice(0, 8)} chosen={chosen} max={1} onPick={onPick} />
              {rec.chosen_path && <span className="faint">chosen token: <b className="num">{pct(rec.chosen_path[i], 2)}</b></span>}
            </div>
          </div>
        ))}
      </div>
      {rec.draw && !rec.draw.greedy && (
        <Draw rec={rec} />
      )}
      {rec.draw?.greedy && <p className="faint">Greedy: the highest-probability token is taken, no randomness involved.</p>}
    </div>
  );
}

function Draw({ rec }: { rec: any }) {
  const last = rec.stages[rec.stages.length - 1];
  const d = rec.draw;
  let acc = 0;
  return (
    <div className="col">
      <span className="label">The random draw: u = {fmt(d.u, 4)} landed in <span className="chip-tok">{vis(rec.chosen.text)}</span>'s slice (rank {d.rank + 1})</span>
      <svg width="100%" height="40" viewBox="0 0 1000 40" preserveAspectRatio="none" role="img" aria-label="Cumulative probability bar">
        {last.top.map((t: any, i: number) => {
          const x = acc * 1000;
          acc += t.p;
          return <rect key={i} x={x} y={8} width={Math.max(0.5, t.p * 1000 - 1)} height={20} fill={t.id === rec.chosen.id ? "var(--accent)" : i % 2 ? "var(--border-strong)" : "var(--border)"} />;
        })}
        <rect x={acc * 1000} y={8} width={(1 - acc) * 1000} height={20} fill="var(--surface-2)" />
        <line x1={d.u * 1000} x2={d.u * 1000} y1={0} y2={40} stroke="#e8590c" strokeWidth={3} />
      </svg>
      <span className="faint">Each token owns a slice of [0, 1] as wide as its probability. A uniform random number u picks the slice. With a fixed seed, u is the same every run.</span>
    </div>
  );
}

function NextToken({ previewRec, previewLoading, previewError, source, setSource, onPreview, onPick }: {
  previewRec: any; previewLoading: boolean; previewError: string | null;
  source: "last" | "peek"; setSource: (s: "last" | "peek") => void;
  onPreview: () => void; onPick: (id: number) => void;
}) {
  const { lastStep, generating } = useLab();
  const rec = source === "peek" ? previewRec : lastStep;
  return (
    <Card title="How the next token is chosen" info="logits" hint="every stage of the sampler, with the token that was picked"
      actions={<>
        <Seg value={source} onChange={setSource} label="Source" options={[{ v: "last", l: "last generated token" }, { v: "peek", l: "preview the next one" }]} />
        <button className="btn sm" disabled={generating} onClick={onPreview}>Preview next</button>
      </>}>
      <Loading on={source === "peek" && previewLoading} kind="bars" />
      {source === "peek" && previewError && !rec && <p className="error" role="alert">{previewError}</p>}
      {rec ? (
        <>
          <Pipeline rec={rec} onPick={source === "peek" ? onPick : undefined} />
          {source === "peek" && <p className="faint">Click any token above to append it yourself instead of sampling. That's teacher forcing.</p>}
        </>
      ) : <p className="faint">Press Draw a token or Preview next above.</p>}
      {source === "peek" && (
        <div className="col">
          <span className="label">…or force any token as the next one</span>
          <TokenPicker onPick={onPick} />
        </div>
      )}
    </Card>
  );
}

function History() {
  const { genLog } = useLab();
  const last = genLog.slice(-120);
  return (
    <Card title="Generation history" info="entropy" hint={genLog.length >= 2 ? `last ${last.length} tokens` : "needs two tokens"}>
      {genLog.length < 2 ? (
        <p className="faint">Draw at least two tokens to see how sure the model was at each one.</p>
      ) : (
        <>
          <LineChart height={170} series={[
            { name: "probability of chosen token", values: last.map((r) => r.chosen_final_p) },
            { name: "entropy before choosing (bits / 10)", values: last.map((r) => r.stages[0].entropy / 10) },
          ]} xLabels={last.map((r) => vis(r.chosen.text))} />
          <p className="faint">Low-probability picks are where randomness steered the text. High-entropy steps are where the model genuinely didn't know.</p>
        </>
      )}
    </Card>
  );
}

function SearchPayloadView({ payload, sceneKind }: { payload: any; sceneKind: string }) {
  const theme = useLab((s) => s.theme);
  const rev = useLab((s) => s.state?.revision ?? 0);
  const nodes = Array.isArray(payload?.nodes) ? payload.nodes : [];
  const edges = Array.isArray(payload?.edges) ? payload.edges : [];
  const items = useMemo(() => nodes.map((n: any) => ({ id: String(n.id) })), [nodes]);
  const scopeKey = `${sceneKind}|${viewportScopeKey(payload?.scope, rev)}|${payload?.job_id ?? ""}|${payload?.steps ?? 0}|${nodes.length}|${payload?.config?.width ?? ""}`;
  const sel = useViewportSelection({ scopeKey, items });
  const primary = useMemo(() => nodes.find((n: any) => String(n.id) === sel.primaryId) ?? null, [nodes, sel.primaryId]);
  if (!payload) return null;
  const final = Array.isArray(payload.final) ? payload.final : [];
  const totals = payload.pruning_totals || {};
  return (
    <div className="col" style={{ gap: 8 }} data-testid={`${sceneKind}-tree-panel`}>
      <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
        <span className="pill accent">{String(payload.mode)} · width {payload.config?.width ?? "?"} · {payload.complete ? `complete(${String(payload.stop_reason || "done")})` : `${payload.active_count ?? 0} active`}</span>
        <span className="pill">nodes {payload.node_count ?? nodes.length}/{payload.budget?.max_nodes ?? "?"}</span>
        <span className="pill ghost">pruning decisions {totals.total ?? 0} (beam_width {totals.beam_width ?? 0} · finished_rank {totals.finished_rank ?? 0} · node_budget {totals.node_budget ?? 0})</span>
        <span className="pill ghost">session rev {payload.binding?.session_revision ?? "—"} · model v{payload.binding?.model_version ?? "—"}</span>
      </div>
      <Search3D
        nodes={nodes}
        edges={edges}
        scope={payload.scope ?? null}
        currentRevision={Number(payload.binding?.session_revision ?? rev)}
        theme={theme === "dark" ? "dark" : "light"}
        selectedIds={sel.selectedIds}
        primaryId={sel.primaryId}
        onSelect={(id, additive) => sel.select(id, additive, "scene")}
        onClearSelection={() => sel.clear("clear")}
        height={320}
        sceneKind={sceneKind}
        viewKey={sceneKind}
        legend={
          <div className="vp-legend">
            <span><span className="swatch" style={{ background: "#059669" }} /> shared prompt root</span>
            <span><span className="swatch" style={{ background: "#0e7490" }} /> active (box)</span>
            <span><span className="swatch" style={{ background: "#7c3aed" }} /> stopped/frozen EOS (cone)</span>
            <span><span className="swatch" style={{ background: "#94a3b8" }} /> pruned (octahedron)</span>
            <span><span className="swatch" style={{ background: "#f07a1a" }} /> selected</span>
          </div>
        }
        derivedLabels={[
          String(payload.labels?.layout || "derived layout: x = depth, y = sibling lane, z = length-normalized score"),
          String(payload.labels?.derived || "derived in Python from authoritative model logprob scores; sampled branches record isolated seed/RNG digests"),
        ]}
        overlay={<div className="ckt-overlay-hint">{String(payload.mode)} · step {payload.steps}/{payload.config?.max_new_tokens ?? "?"} · {nodes.length} nodes · pruning total {totals.total ?? 0} · rev {payload.binding?.session_revision ?? "—"}</div>}
      />
      {primary && (
        <div className="small mono" style={{ overflowWrap: "anywhere" }} data-testid={`${sceneKind}-selected`}>
          selected {String(primary.id)} / {String(primary.edge_id)} · token {String(primary.token_text ?? "root")} · depth {primary.depth} · logprob {Number(primary.logprob).toFixed(5)} · cum {Number(primary.cumulative_score).toFixed(5)} · norm {Number(primary.normalized_score).toFixed(5)} · stopped {String(primary.stopped)}/{String(primary.stop_reason ?? "—")} · seed {primary.seed} · pruning {String(primary.pruning_reason ?? "retained")} · prefix {String(primary.prefix_id)}{primary.shared_prefix ? ` (shared with ${(primary.shared_prefix_with || []).join(", ")})` : ""} · cache {String(primary.cache_digest ?? "—")}
        </div>
      )}
      {final.length > 0 && (
        <div className="col" style={{ gap: 2 }} data-testid={`${sceneKind}-final`}>
          <span className="label">Ranked final rows (click to select in tree/table)</span>
          {final.slice(0, 8).map((f: any) => (
            <button key={String(f.node_id)} type="button" className="btn ghost sm" style={{ justifyContent: "flex-start", textAlign: "left" }} onClick={() => sel.select(String(f.node_id), false, "external")}>
              <span className="num faint">#{f.rank}</span> <span className="mono">{String(f.node_id)}</span> <span className="mono">{String(f.text ?? "").slice(0, 48)}</span> <span className="faint">cum {fmt(f.cumulative_score, 4)} · norm {fmt(f.normalized_score, 4)}</span> {f.stopped && <span className="pill ghost">{String(f.stop_reason || "frozen")}</span>}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

function Explore() {
  const samples = useRun<any>();
  const beam = useRun<any>();
  const [n, setN] = useState(6);
  const [beams, setBeams] = useState(3);
  const [depth, setDepth] = useState(6);
  return (
    <div className="col" style={{ gap: 18 }}>
      <Card title="Many futures" info="many_futures" hint="sample several continuations with the current settings">
        <div className="row">
          <Seg value={n} onChange={setN} label="Samples" options={[{ v: 4, l: "4" }, { v: 6, l: "6" }, { v: 10, l: "10" }]} />
          <button className="btn primary" onClick={() => samples.run("/samples", { n, length: 24 })}>Sample</button>
          <Loading on={samples.loading} />
        </div>
        {samples.data?.samples?.map((s: string, i: number) => (
          <div key={i} className="mono small" style={{ whiteSpace: "pre-wrap", borderLeft: "2px solid var(--border-strong)", paddingLeft: 8 }}>{s}</div>
        ))}
        {samples.data?.search && <SearchPayloadView payload={samples.data.search} sceneKind="search-sample" />}
        <p className="faint">Each branch uses an independent seed (base 1000 + branch index) on cloned isolated RNG with its own KV cache; shared prefixes are flagged by prefix ID. Raise the temperature and they diverge sooner.</p>
      </Card>
      <Card title="Beam search" info="beam_search" hint="keep the most probable partial sequences">
        <div className="row">
          <span className="label">beams</span><Seg value={beams} onChange={setBeams} label="Beams" options={[{ v: 2, l: "2" }, { v: 3, l: "3" }, { v: 4, l: "4" }]} />
          <span className="label">depth</span><Seg value={depth} onChange={setDepth} label="Depth" options={[{ v: 4, l: "4" }, { v: 6, l: "6" }, { v: 10, l: "10" }]} />
          <button className="btn primary" onClick={() => beam.run("/beam", { beams, depth })}>Search</button>
          <Loading on={beam.loading} />
        </div>
        {beam.data && <SearchPayloadView payload={beam.data.search} sceneKind="search-beam" />}
        {!beam.data?.search && beam.data && <BeamTree data={beam.data} />}
        <p className="faint">Select any node in the 3D tree or equivalent ranked table to inspect per-edge ID, logprob, cumulative and length-normalized score, stopped/frozen state, seed, pruning reason and shared-prefix identity.</p>
      </Card>
    </div>
  );
}

function BeamTree({ data }: { data: any }) {
  const nodes = data.nodes as any[];
  const byDepth: any[][] = [];
  nodes.forEach((n) => { (byDepth[n.depth] ||= []).push(n); });
  const W = Math.max(...byDepth.map((d) => d?.length ?? 0)) * 96;
  const pos: Record<number, [number, number]> = {};
  byDepth.forEach((d, di) => d.forEach((n, i) => { pos[n.id] = [di * 92 + 30, (i + 0.5) * (Math.max(W, 200) / d.length)]; }));
  const H = Math.max(W, 200);
  return (
    <div className="col">
      <div className="scroll-x">
        <svg width={byDepth.length * 92 + 60} height={H} role="img" aria-label="Beam search tree">
          {nodes.filter((n) => n.parent !== null).map((n) => {
            const a = pos[n.parent], b = pos[n.id];
            return <line key={n.id} x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} stroke={n.kept ? "var(--accent)" : "var(--border-strong)"} strokeWidth={n.kept ? 1.8 : 1} />;
          })}
          {nodes.map((n) => (
            <g key={n.id}>
              <circle cx={pos[n.id][0]} cy={pos[n.id][1]} r={4} fill={n.kept || n.id === 0 ? "var(--accent)" : "var(--surface)"} stroke="var(--accent)" />
              {n.id !== 0 && <text x={pos[n.id][0] + 6} y={pos[n.id][1] - 6} fontSize="12" fontFamily="var(--mono)" fill={n.kept ? "var(--text)" : "var(--text-3)"}>{vis(n.text).slice(0, 10)}</text>}
            </g>
          ))}
        </svg>
      </div>
      {data.final.map((f: any, i: number) => (
        <div key={i} className="row small"><span className="num faint">{fmt(f.score, 2)}</span><span className="mono" style={{ whiteSpace: "pre-wrap" }}>{f.text}</span></div>
      ))}
      <span className="faint">Filled dots survived each round; hollow ones were pruned. Scores are summed log-probabilities.</span>
    </div>
  );
}

function LogitBias() {
  const { act } = useLab();
  const [bias, setBias] = useState(-5);
  const [mode, setMode] = useState<"ban" | "bias">("ban");
  return (
    <Card title="Logit bias" info="logit_bias" hint="ban or boost specific tokens">
      <Seg value={mode} onChange={setMode} label="Bias mode" options={[{ v: "ban", l: "ban completely" }, { v: "bias", l: "add a bias" }]} />
      {mode === "bias" && <Slider label="bias to add to the logit" info="logit_bias" value={bias} min={-20} max={20} step={0.5} onChange={setBias} />}
      <TokenPicker placeholder={mode === "ban" ? "pick a token to ban…" : "pick a token to bias…"} onPick={(id) => api.get("/vocab", { q: `#${id}` }).then((d) => act("/interventions", { type: "logit_bias", token: id, bias, ban: mode === "ban", label: d.tokens[0]?.text }))} />
      <p className="faint">Every bias shows up in Active edits. Banning " the" or a punctuation mark is a quick way to see how the model routes around a missing option.</p>
    </Card>
  );
}

/**
 * The exact chances of the five highest tokens at temperature T, out of every token the model knows.
 * `free` holds T·log Σexp(score/T) on an even grid from 0, so any T can be read off without another request.
 */
export function chanceRows(rec: any, T: number) {
  const raw = (rec?.stages?.[0]?.top ?? []).filter((r: any) => typeof r.logit === "number" && Number.isFinite(r.logit)).slice(0, 5);
  if (!raw.length) return [];
  const free: number[] | undefined = rec?.temperature_curve?.free;
  if (T <= 0.001 || !free?.length) return raw.map((r: any, i: number) => ({ id: r.id, text: r.text, p: T <= 0.001 ? (i === 0 ? 1 : 0) : r.p }));
  // Slider stops fall on the grid. A value typed in between is read off the curve through its three nearest points.
  const at = Math.min(T / rec.temperature_curve.step, free.length - 1);
  const m = Math.max(1, Math.min(free.length - 2, Math.round(at))), d = at - m;
  const f = free[m] + (d * (free[m + 1] - free[m - 1])) / 2 + (d * d * (free[m + 1] - 2 * free[m] + free[m - 1])) / 2;
  return raw.map((r: any) => ({ id: r.id, text: r.text, p: Math.min(1, Math.exp((r.logit - f) / T)) }));
}

function ChancesPicture({ rec, loading, error, retry, temp, setTemp, onCommitTemp, greedy, hasText }: {
  rec: any; loading: boolean; error: string | null; retry: () => void;
  temp: number; setTemp: (v: number) => void; onCommitTemp: (v: number) => void;
  greedy: boolean; hasText: boolean;
}) {
  const rows = useMemo(() => chanceRows(rec, temp), [rec, temp]);
  const rawTop = rec?.stages?.[0]?.top?.[0] ?? null;
  const shownTop = rows[0] ?? null;
  const rawSame = rawTop && shownTop ? (rawTop.id === shownTop.id ? rawTop : (rec?.stages?.[0]?.top ?? []).find((r: any) => r.id === shownTop.id) ?? null) : null;
  const rest = Math.max(0, 1 - rows.reduce((a: number, r: any) => a + r.p, 0));
  return (
    <figure className="samp-pic" data-testid="sampling-picture" aria-label="Chances for the next token">
      <div className="samp-head">
        <span>Top chances for the <strong>next token</strong></span>
        {greedy && <span className="pill warn">greedy mode</span>}
      </div>
      {shownTop && rawSame && Math.abs(shownTop.p - rawSame.p) > 0.005 && (
        <p className="faint small" style={{ margin: 0 }}>
          <strong>{Math.round(shownTop.p * 100)}%</strong> with your settings, <strong>{Math.round(rawSame.p * 100)}%</strong> from the model.
        </p>
      )}
      {!hasText ? (
        <p className="faint">Write a prompt in “Your text” and press Apply prompt to see the chances.</p>
      ) : error && !rec ? (
        <div className="row" style={{ gap: 8 }}>
          <span className="error" role="alert">{error}</span>
          <button type="button" className="btn sm" onClick={retry}>Try again</button>
        </div>
      ) : rows.length === 0 ? (
        <Loading on={loading || !rec} kind="bars" rows={5} />
      ) : (
        <ProbBars rows={rows} max={1} />
      )}
      {hasText && (
        <div className="samp-temp">
          <Slider compact label="temperature" info="temperature" value={temp} min={0} max={3} step={0.05}
            format={(v) => v.toFixed(2)} disabled={greedy}
            onChange={setTemp} onCommit={onCommitTemp} />
          <p className="faint">
            {greedy
              ? "Greedy mode is on, so the top token always wins and temperature is ignored. Switch to Sample under More settings to use it."
              : "Lower temperature is steadier; higher is more varied."}
          </p>
        </div>
      )}
      {rows.length > 0 && (
        <figcaption className="faint">
          {rest >= 0.0005 && <>All the other tokens share the remaining <strong>{pct(rest)}</strong>. </>}
          Filters, penalties and bans can still change this before a token is drawn.
          {!greedy && Math.abs(temp - 1) > 0.001 && <> Flow shows the model’s own chances first, before temperature, so they differ.</>}
        </figcaption>
      )}
    </figure>
  );
}

function SamplingNext({ generating, hasText, onDraw, onPreview }: {
  generating: boolean; hasText: boolean; onDraw: () => void; onPreview: () => void;
}) {
  return (
    <>
      <button type="button" className="btn primary" data-testid="sampling-draw" disabled={generating || !hasText} onClick={onDraw}>
        {generating ? "Drawing…" : "Draw a token"}
      </button>
      <button type="button" className="btn ghost sm" data-testid="sampling-preview" disabled={generating || !hasText} onClick={onPreview}>
        Preview next
      </button>
      {generating && <span className="faint" role="status">Writing one token…</span>}
    </>
  );
}

function SamplingPage() {
  const state = useLab((s) => s.state);
  const act = useLab((s) => s.act);
  const lastStep = useLab((s) => s.lastStep);
  const generating = useLab((s) => s.generating);
  const hasText = !!state?.tokens?.length;
  const [nonce, setNonce] = useState(0);
  const [source, setSource] = useState<"last" | "peek">(useLab.getState().lastStep ? "last" : "peek");
  useEffect(() => { if (lastStep) setSource("last"); }, [lastStep]);
  const peek = useApi<any>(hasText ? "/peek" : null, undefined, [nonce]);
  const reload = () => setNonce((n) => n + 1);
  const onPreview = () => { setSource("peek"); reload(); };
  const previewAndShow = () => { onPreview(); openSection("sampling-stages"); };
  const onPick = (id: number) => { act("/pick", { id }).then(() => peek.setData(null)).catch(() => {}); };
  const samplerTemp = Number(state?.sampler?.temperature ?? 0.7);
  const [temp, setTemp] = useState(samplerTemp);
  useEffect(() => { setTemp(samplerTemp); }, [samplerTemp]);
  const greedy = state?.sampler?.mode === "greedy";
  const commitTemp = (v: number) => { void act("/sampler", { temperature: v }).catch(() => {}); };
  const draw = () => { void generate(1, false); };
  return (
    <Page
      tab="sampling"
      info="sample_mode"
      sentence="The model gives every token a chance. These settings decide how one gets picked."
      picture={<ChancesPicture rec={peek.data} loading={peek.loading} error={peek.error} retry={reload} temp={temp} setTemp={setTemp} onCommitTemp={commitTemp} greedy={greedy} hasText={hasText} />}
      about="The model gives every token a chance of coming next. The settings here decide which one is written: temperature reshapes the chances, filters drop unlikely tokens, and penalties hold back repeats."
      analogy="Like rolling a loaded die whose weights you can change. Lower randomness makes the text more predictable. It does not make it true or safe."
      next={<SamplingNext generating={generating} hasText={hasText} onDraw={draw} onPreview={previewAndShow} />}
    >
      <Fold id="sampler" hint="temperature, filters, penalties, seed, mirostat">
        <Controls />
        <Explain title="How temperature works">
          <p>Probability ∝ exp(score / T). Dividing by a small T stretches the gaps between the scores, so the leader takes everything. A large T shrinks them toward a uniform choice.</p>
        </Explain>
        <Explain title="Why filter at all?">
          <p>Even a good model spreads a few percent of probability over thousands of junk tokens. Sampling from the full distribution will eventually pick one, and one bad token can derail everything after it. Top-k, top-p, min-p and typical sampling cut that tail in different ways. Penalties fight the loops small models fall into.</p>
        </Explain>
      </Fold>
      <Fold id="sampling-stages" hint="every stage of the sampler, with the token that was picked">
        <NextToken previewRec={peek.data} previewLoading={peek.loading} previewError={peek.error} source={source} setSource={setSource} onPreview={onPreview} onPick={onPick} />
      </Fold>
      <Fold id="sampling-bias" hint="ban or boost specific tokens">
        <LogitBias />
      </Fold>
      <Fold id="futures" hint="sample several continuations, or keep the best branches">
        <Explore />
      </Fold>
      <Fold id="speculative" hint="a small model guesses ahead, a bigger one checks">
        <SpeculateWorkbench />
      </Fold>
      <Fold id="constrained" hint="force JSON or another format">
        <StructuredWorkbench />
      </Fold>
      <Fold id="sampling-history" hint="the chance and surprise of each token it wrote">
        <History />
      </Fold>
    </Page>
  );
}

export function Sampling() {
  const info = useLab((s) => s.info);
  if (info?.arch?.state?.enabled) {
    return (
      <>
        <TabHead
          title="Sampling"
          info="sample_mode"
          sub="The sampling controls here are made for ordinary text models, so they are off for the loaded state-space model (SSM). Use the state-space workbench in Overview."
        />
        <Card title="Sampling can’t use this model">
          <div data-testid="sampling-state-disabled" className="empty">
            <Empty data-testid="sampling-state-disabled-note">
              This {info.arch.state.arch_mode === "hybrid" ? "hybrid attention + state-space" : "pure selective state-space"} model is stepped, trained and replayed in its own workbench. The filters on this page, Step and Generate are off. Attention tools it does not have: {JSON.stringify(info.arch.state.unavailable_attention_tools)}.
            </Empty>
          </div>
        </Card>
      </>
    );
  }
  if (info?.arch?.cross?.enabled) {
    const mode = info.arch.cross.arch_mode;
    return (
      <>
        <TabHead
          title="Sampling"
          info="sample_mode"
          sub={mode === "encoder"
            ? "An encoder reads the whole text at once and fills in hidden tokens. It does not pick a next token, so there is nothing to sample here."
            : "An encoder and decoder pair needs a source text before it can write. Generate its tokens in the cross-attention workbench in Overview."}
        />
        <Card title="Sampling can’t use this model">
          <div data-testid="sampling-cross-disabled" className="empty">
            <Empty data-testid="sampling-cross-disabled-note">
            {mode === "encoder"
              ? "This model guesses hidden (masked) tokens inside a text. The filters on this page, Step and Generate are off."
              : "This model writes a target text based on a source text. The workbench generates it one token at a time, always taking the likeliest (greedy)."}
            </Empty>
          </div>
        </Card>
      </>
    );
  }
  return <SamplingPage />;
}
