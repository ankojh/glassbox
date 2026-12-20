import { useEffect, useState } from "react";
import { api } from "../api";
import { useLab, useRun } from "../store";
import { Card, Check, Explain, Field, Loading, Seg, Slider, TabHead } from "../components/ui";
import { Info } from "../components/Info";
import { LineChart, ProbBars } from "../components/charts";
import { fmt, pct, vis } from "../lib/color";
import { FormattedNumber } from "../components/FormattedNumber";
import { TokenPicker } from "../panels/ContextPanel";

const STAGE_NAMES: Record<string, string> = {
  raw: "Raw logits → softmax", bias: "Logit bias", repetition: "Repetition penalty", frequency: "Frequency / presence",
  no_repeat_ngram: "No-repeat n-gram", temperature: "Temperature", top_k: "Top-k", top_p: "Top-p (nucleus)", min_p: "Min-p",
  typical: "Typical-p", xtc: "XTC", mirostat: "Mirostat",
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

function NextToken() {
  const { act, lastStep, generating } = useLab();
  const peek = useRun<any>();
  const [tab, setTab] = useState<"last" | "peek">("last");
  useEffect(() => { if (lastStep) setTab("last"); }, [lastStep]);
  const rec = tab === "peek" ? peek.data : lastStep;
  return (
    <Card title="How the next token is chosen" info="logits" hint="every stage of the sampler, with the token that was picked"
      actions={<>
        <Seg value={tab} onChange={setTab} label="Source" options={[{ v: "last", l: "last generated token" }, { v: "peek", l: "preview the next one" }]} />
        <button className="btn sm" disabled={generating} onClick={() => { setTab("peek"); peek.run("/peek"); }}>Preview next</button>
      </>}>
      <Loading on={peek.loading} kind="bars" />
      {rec ? (
        <>
          <Pipeline rec={rec} onPick={tab === "peek" ? (id) => act("/pick", { id }).then(() => peek.setData(null)) : undefined} />
          {tab === "peek" && <p className="faint">Click any token above to append it yourself instead of sampling. That's teacher forcing.</p>}
        </>
      ) : <p className="faint">Press Step or Generate on the left, or Preview next.</p>}
      {tab === "peek" && (
        <div className="col">
          <span className="label">…or force any token as the next one</span>
          <TokenPicker onPick={(id) => act("/pick", { id })} />
        </div>
      )}
    </Card>
  );
}

function TemperatureLab() {
  const { lastStep } = useLab();
  const [T, setT] = useState(1);
  const raw = lastStep?.stages?.[0]?.top?.filter((r: any) => r.logit !== null).slice(0, 10) ?? [];
  if (!raw.length) return null;
  const ls = raw.map((r: any) => r.logit / Math.max(T, 1e-3));
  const m = Math.max(...ls);
  const ex = ls.map((l: number) => Math.exp(l - m));
  const z = ex.reduce((a: number, b: number) => a + b, 0);
  const rows = raw.map((r: any, i: number) => ({ id: r.id, text: r.text, p: T <= 0.001 ? (i === 0 ? 1 : 0) : ex[i] / z }));
  return (
    <Card title="Temperature, by hand" info="softmax" hint="the top 10 logits of the last step, renormalised among themselves">
      <Slider label="temperature" info="temperature" value={T} min={0} max={4} step={0.05} onChange={setT} />
      <ProbBars rows={rows} max={1} />
      <p className="faint">Probability ∝ exp(logit / T). Dividing by a small T stretches the gaps between logits, so the leader takes everything. A large T shrinks them toward a uniform choice.</p>
    </Card>
  );
}

function History() {
  const { genLog } = useLab();
  if (genLog.length < 2) return null;
  const last = genLog.slice(-120);
  return (
    <Card title="Generation history" info="entropy" hint={`last ${last.length} tokens`}>
      <LineChart height={170} series={[
        { name: "probability of chosen token", values: last.map((r) => r.chosen_final_p) },
        { name: "entropy before choosing (bits / 10)", values: last.map((r) => r.stages[0].entropy / 10) },
      ]} xLabels={last.map((r) => vis(r.chosen.text))} />
      <p className="faint">Low-probability picks are where randomness steered the text. High-entropy steps are where the model genuinely didn't know.</p>
    </Card>
  );
}

function Explore() {
  const samples = useRun<any>();
  const beam = useRun<any>();
  const [n, setN] = useState(6);
  const [beams, setBeams] = useState(3);
  const [depth, setDepth] = useState(6);
  return (
    <div className="grid2">
      <Card title="Many futures" info="many_futures" hint="sample several continuations with the current settings">
        <div className="row">
          <Seg value={n} onChange={setN} label="Samples" options={[{ v: 4, l: "4" }, { v: 6, l: "6" }, { v: 10, l: "10" }]} />
          <button className="btn primary" onClick={() => samples.run("/samples", { n, length: 24 })}>Sample</button>
          <Loading on={samples.loading} />
        </div>
        {samples.data?.samples.map((s: string, i: number) => (
          <div key={i} className="mono small" style={{ whiteSpace: "pre-wrap", borderLeft: "2px solid var(--border-strong)", paddingLeft: 8 }}>{s}</div>
        ))}
        <p className="faint">Each uses a different seed. Raise the temperature and they diverge sooner.</p>
      </Card>
      <Card title="Beam search" info="beam_search" hint="keep the most probable partial sequences">
        <div className="row">
          <span className="label">beams</span><Seg value={beams} onChange={setBeams} label="Beams" options={[{ v: 2, l: "2" }, { v: 3, l: "3" }, { v: 4, l: "4" }]} />
          <span className="label">depth</span><Seg value={depth} onChange={setDepth} label="Depth" options={[{ v: 4, l: "4" }, { v: 6, l: "6" }, { v: 10, l: "10" }]} />
          <button className="btn primary" onClick={() => beam.run("/beam", { beams, depth })}>Search</button>
          <Loading on={beam.loading} />
        </div>
        {beam.data && <BeamTree data={beam.data} />}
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
              {n.id !== 0 && <text x={pos[n.id][0] + 6} y={pos[n.id][1] - 6} fontSize="11" fontFamily="var(--mono)" fill={n.kept ? "var(--text)" : "var(--text-3)"}>{vis(n.text).slice(0, 10)}</text>}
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

export function Sampling() {
  return (
    <>
      <TabHead
        title="Sampling"
        info="sample_mode"
        sub="Decide which token is actually written from the model's probabilities using temperature, filters, and penalties."
        analogy="Like rolling a weighted dice whose faces you can reshape to make the model safer or more surprising."
      />
      <NextToken />
      <Controls />
      <div className="grid2">
        <TemperatureLab />
        <div className="col" style={{ gap: 18, alignContent: "start" }}>
          <LogitBias />
          <Explain title="Why filter at all?">
            <p>Even a good model spreads a few percent of probability over thousands of junk tokens. Sampling from the full distribution will eventually pick one, and one bad token can derail everything after it. Top-k, top-p, min-p and typical sampling cut that tail in different ways. Penalties fight the loops small models fall into.</p>
          </Explain>
        </div>
      </div>
      <History />
      <Explore />
    </>
  );
}
