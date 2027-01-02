import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { api, decode } from "../api";
import { useApi, useLab, layerName, layerOf, useRun } from "../store";
import { Card, Check, NoPrompt, Explain, Field, Loading, Seg, Skeleton, Slider, ErrorBox } from "../components/ui";
import { Info } from "../components/Info";
import { Heatmap } from "../components/Heatmap";
import { LineChart } from "../components/charts";
import { fmt, heatStyle, pct, vis } from "../lib/color";
import { TokenPicker } from "../panels/ContextPanel";
import { LayerPicker } from "./Attention";
import { NormWorkbench } from "../norm/NormWorkbench";
import { ReadoutWorkbench } from "../readout/ReadoutWorkbench";
import { some, useModelShape } from "../model/shape";
import { NotForModel } from "../components/NotForModel";
import { Fold, Page } from "../shell/Page";

const Trajectory3D = lazy(() => import("../three/Trajectory3D"));

function shortPct(v: number): string {
  if (!Number.isFinite(v) || v <= 0) return "0%";
  if (v < 0.005) return "<1%";
  return `${Math.round(v * 100)}%`;
}

/** First-screen picture: best guess for the chosen token after each layer, bottom to top. */
function GuessLadder() {
  const { state, selPos, select } = useLab();
  const toks = state!.tokens;
  const pos = Math.min(toks.length - 1, Math.max(0, selPos ?? toks.length - 1));
  const [showAll, setShowAll] = useState(false);
  const { data, loading, error } = useApi<any>("/lens", { start: pos, end: pos + 1, k: 1 });
  const rows: { layer: string; slot: number; text: string; p: number; isFinal: boolean }[] = useMemo(() => {
    if (!data?.rows) return [];
    const total = data.rows.length;
    return data.rows.map((r: any, ri: number) => ({
      layer: r.layer,
      slot: Math.max(0, ri - 1),
      text: r.cells?.[0]?.top?.[0]?.text ?? "",
      p: Number(r.cells?.[0]?.top?.[0]?.p ?? 0),
      isFinal: ri === total - 1,
    }));
  }, [data]);

  // Show the turning points (where the best guess changes) plus embed and final layer, ordered bottom → top.
  const [shown, skipped] = useMemo((): [typeof rows, boolean] => {
    if (showAll || rows.length <= 8) return [[...rows].reverse(), false];
    const picked: typeof rows = [];
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i];
      if (i === 0 || i === rows.length - 1 || r.text !== rows[i - 1].text) {
        picked.push(r);
      }
    }
    // Keep the most informative milestones if there are still more than 8.
    const trimmed = picked.length <= 8 ? picked : [picked[0], ...picked.slice(-7)];
    return [[...trimmed].reverse(), trimmed.length < picked.length];
  }, [rows, showAll]);

  return (
    <figure className="res-pic">
      <div className="res-head">
        <span>Next-token guess after <strong>{vis(toks[pos]?.text ?? "")}</strong> (token #{pos + 1})</span>
        <span className="num">{rows.length ? `${rows.length - 1} layers · top is final` : ""}</span>
      </div>
      {!rows.length ? (
        error && !loading ? <ErrorBox error={error} /> : <Loading on={loading} kind="bars" rows={5} />
      ) : (
        <ol className="res-ladder" aria-label={`Best guess after each layer for token ${pos + 1}, top is final layer`}>
          {shown.map((r, i) => (
            <li key={`${r.layer}-${i}`}>
              <button type="button" className={`res-step${r.isFinal ? " final" : ""}`} onClick={() => select({ selLayer: r.slot })}
                title={`${r.layer}: best guess ${vis(r.text)} (${pct(r.p, 1)}). Click to use this layer in the tools below.`}>
              <span className="res-layer num">{r.layer}</span>
              <span className="res-guess">{vis(r.text)}</span>
              <span className="res-track" aria-hidden="true">
                <span className="res-fill" style={{ width: `${Math.max(1, Math.min(100, r.p * 100)).toFixed(1)}%` }} />
              </span>
              <span className="res-prob num">{shortPct(r.p)}</span>
              </button>
            </li>
          ))}
        </ol>
      )}
      {rows.length > 8 && (
        <button type="button" className="link-btn" style={{ justifySelf: "start" }} aria-expanded={showAll} onClick={() => setShowAll(!showAll)}>
          {showAll ? "Show only where the guess changes" : `Show all ${rows.length} steps (embed through final layer)`}
        </button>
      )}
      <figcaption className="faint">
        Read from the bottom up. Each row is what the model would say if it stopped after that layer; L8 means layer 8, counted from 0, and “embed” is the token before any layer. Only the top row is its real answer.
        {!showAll && rows.length > shown.length && (skipped ? " You see the latest layers where the guess changes." : " You see the layers where the guess changes.")}
      </figcaption>
    </figure>
  );
}

/** Primary action: choose another token from the sentence to follow through the layers. */
function PickResidualToken() {
  const { state, selPos, select } = useLab();
  const toks = state?.tokens ?? [];
  const pos = Math.min(toks.length - 1, Math.max(0, selPos ?? toks.length - 1));
  const [open, setOpen] = useState(false);
  const start = useRef<HTMLButtonElement>(null);
  const wasOpen = useRef(false);
  useEffect(() => {
    if (!open && wasOpen.current) start.current?.focus();
    wasOpen.current = open;
  }, [open]);

  if (!open) {
    return (
      <button ref={start} type="button" className="btn primary" onClick={() => setOpen(true)}>
        Choose another token
      </button>
    );
  }
  return (
    <div className="emb-pick">
      <span className="label">Tap any token in your text to watch its guess form:</span>
      <div className="emb-pick-toks">
        {toks.map((t, i) => (
          <button key={t.uid} type="button" className={`btn sm${pos === i ? " on" : ""}`}
            onClick={() => { select({ selPos: i }); setOpen(false); }}>
            {vis(t.text)}
          </button>
        ))}
      </div>
      <div className="emb-pick-row">
        <button type="button" className="btn ghost sm" onClick={() => setOpen(false)}>Done</button>
      </div>
    </div>
  );
}

function LogitLens() {
  const { state, selPos, selLayer, select, theme } = useLab();
  const [show, setShow] = useState<"top" | "final">("top");
  const T = state!.tokens.length;
  const end = Math.min(T, Math.max((selPos ?? T - 1) + 6, 24));
  const start = Math.max(0, end - 24);
  const { data, loading, error } = useApi<any>("/lens", { start, end, k: 3 });
  return (
    <Card title="Logit lens" info="logit_lens" hint="decode the residual stream after every layer as if it were the last one"
      actions={<Seg value={show} onChange={setShow} label="Show" options={[{ v: "top", l: "best guess" }, { v: "final", l: "chance of final answer" }]} />}>
      <p className="muted small">
        Columns are positions (what the model predicts comes <i>after</i> that token), rows are layers from the embedding (top) to the last layer (bottom).
        {show === "top" ? " Each cell shows the top prediction at that depth, shaded by its probability." : " Each cell shows the probability the model already gives to its eventual final answer."}
      </p>
      {data ? (
        <div className="scroll-x" style={{ maxHeight: 620, overflowY: "auto" }}>
          <table className="lens-grid">
            <thead>
              <tr>
                <th className="rowh"></th>
                {data.tokens.map((t: string, j: number) => (
                  <th key={j} style={{ color: start + j === selPos ? "var(--accent)" : undefined }} title={`#${start + j}`}>{vis(t).slice(0, 8)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.rows.map((r: any, ri: number) => (
                <tr key={ri}>
                  <th className="rowh" style={{ color: ri - 1 === selLayer ? "var(--accent)" : undefined }}>{r.layer}</th>
                  {r.cells.map((c: any, j: number) => {
                    const v = show === "top" ? c.top[0].p : c.final_p;
                    const st = heatStyle("seq", 0.8 * Math.sqrt(v), theme === "dark");
                    return (
                      <td key={j} className={start + j === selPos ? "selcol" : ""}>
                        <div style={st} title={`${r.layer}, after #${start + j}\n${c.top.map((x: any) => `${vis(x.text)} ${pct(x.p)}`).join("\n")}\nfinal answer: ${pct(c.final_p)} (rank ${c.final_rank})`}
                          onClick={() => select({ selPos: start + j, selLayer: Math.max(0, ri - 1) })}>
                          {show === "top" ? vis(c.top[0].text) : pct(c.final_p, 0)}
                        </div>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : error && !loading ? <ErrorBox error={error} /> : <Loading on={loading} kind="heatmap" />}
      <Explain title="What the logit lens shows">
        <p>Because every layer adds into the same residual stream and the final step is just "normalise, then compare with every token's embedding", you can apply that final step early. Early layers usually just echo the input token; somewhere in the middle the real prediction appears; late layers refine its confidence.</p>
        <p>It's an approximation: middle layers weren't trained to be read this way, so some information is there but in a form the lens can't decode.</p>
      </Explain>
    </Card>
  );
}

function NormProfile() {
  const { state, selPos, select } = useLab();
  const { norm } = useModelShape();
  const pos = Math.min((state?.tokens.length ?? 1) - 1, Math.max(0, selPos ?? (state?.tokens.length ?? 1) - 1));
  const { data } = useApi<any>("/norms");
  if (!data) return <Loading on kind="line" />;
  const r = decode(data.resid)!, a = decode(data.attn)!, m = decode(data.mlp)!;
  const T = r.shape[1];
  const col = (arr: Float32Array) => Array.from({ length: r.shape[0] }, (_, l) => arr[l * T + pos]);
  return (
    <Card title="Vector sizes through the layers" info="norm" hint={`token #${pos + 1}`}>
      <LineChart height={190} log markers
        series={[{ name: "residual stream", values: [data.embed[pos], ...col(r.data)] }, { name: "attention wrote", values: [null, ...col(a.data)] }, { name: "MLP wrote", values: [null, ...col(m.data)] }]}
        xLabels={["emb", ...data.order.map((l: number) => `${l}`)]} onClickX={(i) => i > 0 && select({ selLayer: i - 1 })} />
      <p className="faint">Log scale. The residual grows as layers keep adding to it; {norm} rescales it before each block reads it.</p>
    </Card>
  );
}

function DLA() {
  const { state, selPos, select } = useLab();
  const pos = selPos ?? state!.tokens.length - 1;
  const { norm } = useModelShape();
  const [target, setTarget] = useState<number | null>(null);
  const [alt, setAlt] = useState<number | null>(null);
  const { data, loading, error } = useApi<any>("/dla", { pos, target: target ?? undefined, alt: alt ?? undefined });
  const heads = decode(data?.heads);
  return (
    <Card title="Who pushed for this prediction?" info="dla" hint={`direct logit attribution after token #${pos + 1}`}>
      <div className="row">
        <span className="label">Explain the logit of</span>
        {data && <span className="chip-tok">{vis(data.target.text)}</span>}
        {data?.alt && <><span className="faint">minus</span><span className="chip-tok">{vis(data.alt.text)}</span><Info term="logit_difference" /></>}
        <button className="btn sm ghost" onClick={() => { setTarget(null); setAlt(null); }}>use top prediction</button>
      </div>
      <div className="grid2" style={{ gap: 10 }}>
        <TokenPicker onPick={setTarget} placeholder="other target token" />
        <TokenPicker onPick={setAlt} placeholder="compare against (logit difference)" />
      </div>
      {data ? (
        <>
          <div className="row small" style={{ gap: 14 }}>
            <span>total logit <b className="num">{fmt(data.total, 2)}</b></span>
            <span>embedding <b className="num">{fmt(data.embed, 2)}</b></span>
            <span>all heads <b className="num">{fmt(heads ? heads.data.reduce((a, b) => a + b, 0) : 0, 2)}</b></span>
            <span>all MLPs <b className="num">{fmt(data.mlps.reduce((a: number, b: number) => a + b, 0), 2)}</b></span>
            {Math.abs(data.other) > 0.01 && <span className="faint">interventions/other {fmt(data.other, 2)}</span>}
          </div>
          <div className="grid2" style={{ gap: 14 }}>
            <div className="col">
              <span className="label">Each attention head (orange helps, blue hurts)</span>
              {heads && <Heatmap data={heads.data} rows={heads.shape[0]} cols={heads.shape[1]} ramp="div" symmetric cellH={12} maxCellW={40}
                rowLabels={data.order.map((l: number) => `L${l}`)} colLabels={Array.from({ length: heads.shape[1] }, (_, h) => `h${h}`)} labelW={36} labelH={26}
                tip={(r, c, v) => `L${data.order[r]} head ${c}: ${v > 0 ? "+" : ""}${fmt(v, 3)}`} onClick={(r, c) => select({ selLayer: r, selHead: c })} />}
            </div>
            <div className="col">
              <span className="label">Each MLP layer</span>
              <LineChart height={240} series={[{ name: "MLP contribution", values: data.mlps }]} xLabels={data.order.map((l: number) => String(l))} markers onClickX={(i) => select({ selLayer: i })} />
            </div>
          </div>
        </>
      ) : error && !loading ? <ErrorBox error={error} /> : <Loading on={loading} kind="heatmap" />}
      <Explain title="Why this decomposition is exact">
        <p>The final residual is the sum of the embedding plus everything each head and MLP added. The last step multiplies by the unembedding, which is linear once the final {norm}'s scale is fixed. So the logit splits exactly into one number per component. These are <i>direct</i> effects only: a head that helps by feeding a later MLP shows up under that MLP.</p>
      </Explain>
    </Card>
  );
}

function Trajectory() {
  const { selPos, select, theme } = useLab();
  const state = useLab((s) => s.state);
  const [norm, setNorm] = useState(true);
  const [skip, setSkip] = useState(true);
  const { data, loading, error } = useApi<any>("/pca", { normalize: norm, skip_first: skip });
  const arr = useMemo(() => decode(data?.coords), [data]);
  return (
    <Card title="Token journeys in 3D" info="pca" hint="each token's residual vector after every layer, projected to 3D"
      actions={<><Check label="unit length" checked={norm} onChange={setNorm} /><Check label="ignore first token" checked={skip} onChange={setSkip} /></>}>
      {arr ? (
        <Suspense fallback={<div style={{ padding: 20 }}><Skeleton kind="three" /></div>}>
          <Trajectory3D
            coords={arr.data}
            L={arr.shape[0]}
            T={arr.shape[1]}
            tokens={data.tokens}
            sel={selPos}
            onPick={(t) => select({ selPos: t })}
            onClearSelection={() => select({ selPos: null })}
            theme={theme}
            scope={data.scope}
            currentRevision={state?.revision}
            tokenUids={data.token_uids ?? state?.tokens.map((t) => t.uid)}
            labels={data.labels}
            hud={data ? `explained variance ${data.explained.map((v: number) => pct(v, 0)).join(" / ")}` : undefined}
            height={340}
          />
        </Suspense>
      ) : <div style={{ padding: 20 }}>{error && !loading ? <ErrorBox error={error} /> : <Loading on={loading} kind="three" />}</div>}
      <p className="faint">Tokens start spread out by identity and often converge as layers mix in context. The first token is excluded by default because its huge vector would dominate the projection.</p>
    </Card>
  );
}

function Steering() {
  const { state, selLayer, selPos, act } = useLab();
  const mk = useRun<any>();
  const [pos, setPos] = useState("I love this. What a wonderful, happy, joyful day!\nThis is great, I'm so delighted.");
  const [neg, setNeg] = useState("I hate this. What a terrible, sad, miserable day.\nThis is awful, I'm so upset.");
  const [name, setName] = useState("happy");
  const [reduce, setReduce] = useState<"mean" | "last">("mean");
  const [vec, setVec] = useState<string>("");
  const [coef, setCoef] = useState(4);
  const [hook, setHook] = useState("resid_pre");
  const [where, setWhere] = useState<"all" | "last" | "sel">("all");
  const li = layerOf(selLayer, state);
  const vname = vec || state!.vectors.at(-1)?.name || "";
  return (
    <Card title="Steering vectors" info="steering_vector" hint="add a direction to the residual stream while generating">
      <div className="grid2" style={{ gap: 14 }}>
        <div className="col">
          <span className="label">1. Build a vector from two sets of prompts (one per line) at {layerName(selLayer, state)}</span>
          <Field label="toward"><textarea className="input" rows={3} value={pos} onChange={(e) => setPos(e.target.value)} /></Field>
          <Field label="away from"><textarea className="input" rows={3} value={neg} onChange={(e) => setNeg(e.target.value)} /></Field>
          <div className="row">
            <input className="input" value={name} onChange={(e) => setName(e.target.value)} aria-label="Vector name" style={{ width: 120 }} />
            <Seg value={reduce} onChange={setReduce} label="Average over" options={[{ v: "mean", l: "all tokens" }, { v: "last", l: "last token" }]} />
            <button className="btn primary" onClick={async () => {
              const r = await mk.run("/vectors", { kind: "contrast", name, positive: pos.split("\n").filter(Boolean), negative: neg.split("\n").filter(Boolean), layer: li, hook: "resid_pre", reduce });
              if (r?.vector) setVec(r.vector.name);
            }}>Build</button>
            <Loading on={mk.loading} />
          </div>
          <div className="row small">
            <span className="faint">Other sources:</span>
            <button className="btn sm ghost" onClick={() => act("/vectors", { kind: "random", name: `random${Date.now() % 1000}`, unit: true })}>random direction</button>
            {selPos !== null && <button className="btn sm ghost" onClick={() => act("/vectors", { kind: "trace", layer: li, pos: selPos, name: `act_${li}_${selPos}` })}>residual of token #{selPos + 1}</button>}
          </div>
        </div>
        <div className="col">
          <span className="label">2. Apply it</span>
          {state!.vectors.length === 0 ? <span className="faint">No vectors yet. Build one on the left, or save one from Embeddings or MLP.</span> : (
            <>
              <div className="scroll-x"><table className="t">
                <thead><tr><th>vector</th><th>source</th><th style={{ textAlign: "right" }}>size</th><th></th></tr></thead>
                <tbody>
                  {state!.vectors.map((v) => (
                    <tr key={v.name} className={`click ${vname === v.name ? "sel" : ""}`} onClick={() => setVec(v.name)}>
                      <td className="mono">{v.name}</td><td className="small">{v.source}{v.layer !== undefined ? ` @L${v.layer}` : ""}</td><td className="num" style={{ textAlign: "right" }}>{fmt(v.norm, 1)}</td>
                      <td><button className="btn ghost sm" aria-label="Delete vector" onClick={(e) => { e.stopPropagation(); api.del(`/vectors/${encodeURIComponent(v.name)}`).then((s: any) => useLab.getState().setState(s)); }}>✕</button></td>
                    </tr>
                  ))}
                </tbody>
              </table></div>
              <Slider label={`coefficient for "${vname}"`} info="steering_coefficient" value={coef} min={-20} max={20} step={0.5} onChange={setCoef} />
              <div className="row">
                <select className="input" value={hook} onChange={(e) => setHook(e.target.value)} aria-label="Hook point">
                  <option value="resid_pre">before layer (resid_pre)</option>
                  <option value="resid_mid">between attention and MLP</option>
                  <option value="resid_post">after layer (resid_post)</option>
                </select>
                <Info term="hook_point" />
                <Seg value={where} onChange={setWhere} label="Positions" options={[{ v: "all", l: "every token" }, { v: "last", l: "new tokens" }, { v: "sel", l: `token #${selPos !== null ? selPos + 1 : "–"}` }]} />
              </div>
              <button className="btn primary" disabled={!vname} onClick={() => act("/interventions", { type: "steer", vector: vname, layer: li, coef, hook, positions: where === "all" ? "all" : where === "last" ? "last" : [selPos] })}>
                Add steering at {layerName(selLayer, state)}
              </button>
              <p className="faint">Then press Generate. Coefficients of 4–10 usually show an effect; too large and the text falls apart. Negative values steer away.</p>
            </>
          )}
        </div>
      </div>
      <ErrorBox error={mk.error} />
    </Card>
  );
}

export function Residual() {
  const { state } = useLab();
  const m = useModelShape();
  if (m.special) return <NotForModel title="Residual stream" info="residual_stream" special={m.special} />;
  if (!state?.tokens.length) return <NoPrompt />;
  const sentence = m.layers === null
    ? "The model's guess changes as it goes up through the layers."
    : m.layers === 1
      ? "The model's guess changes as it goes through its 1 layer."
      : `The model's guess changes as it goes up through ${m.layers} layers.`;
  return (
    <Page
      tab="residual"
      info="residual_stream"
      sentence={sentence}
      picture={<GuessLadder />}
      next={<PickResidualToken />}
      about={`Watch each token's ${m.width === null ? "" : `${m.width.toLocaleString()}-number `}list of numbers change through ${m.layers === 1 ? "the model's one layer" : `all ${some(m.layers, "layers")}`}. This running list is the residual stream. See which layers pushed the guess (attribution), and push it yourself (steering).`}
      analogy="Like a shared notepad passed down a line of editors, one for each layer, where each one reads it and jots down an update."
    >
      <Fold id="residual-grid" hint="logit lens: every layer by every token">
        <LogitLens />
      </Fold>
      <Fold id="residual-dla" hint="direct logit attribution per head and MLP">
        <DLA />
      </Fold>
      <Fold id="residual-steer" hint="build and add a steering vector">
        <div className="col" style={{ gap: 12 }}>
          <LayerPicker />
          <Steering />
          <Explain title="Features are directions" open>
            <p>The model represents concepts (sentiment, language, "this is a name") as directions in this {m.width === null ? "" : `${m.width.toLocaleString()}-dimensional `}space. Because nearly-perpendicular directions are plentiful in high dimensions, it stores far more features than it has dimensions (superposition).</p>
            <p>A steering vector is one such direction, estimated as the difference between average activations on two sets of prompts.</p>
          </Explain>
        </div>
      </Fold>
      <Fold id="residual-norms" hint="how big the residual, attention and MLP vectors get">
        <NormProfile />
      </Fold>
      <Fold id="residual-3d" hint="token journeys through all layers in 3D">
        <Trajectory />
      </Fold>
      <Fold id="residual-readout" hint="final norm and unembedding trace">
        <NormWorkbench mode="v1" />
        <ReadoutWorkbench mode="v1" />
      </Fold>
    </Page>
  );
}
