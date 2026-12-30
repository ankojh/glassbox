import { lazy, Suspense, useMemo, useState } from "react";
import { api, decode } from "../api";
import { useApi, useLab, layerName, layerOf, useRun } from "../store";
import { Card, Check, NoPrompt, Explain, Field, Loading, Seg, Skeleton, Slider, TabHead, ErrorBox } from "../components/ui";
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

const Trajectory3D = lazy(() => import("../three/Trajectory3D"));

function LogitLens() {
  const { state, selPos, selLayer, select } = useLab();
  const [show, setShow] = useState<"top" | "final">("top");
  const T = state!.tokens.length;
  const end = Math.min(T, Math.max((selPos ?? T - 1) + 6, 24));
  const start = Math.max(0, end - 24);
  const { data, loading } = useApi<any>("/lens", { start, end, k: 3 });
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
                    const st = heatStyle("seq", 0.8 * Math.sqrt(v));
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
      ) : <Loading on={loading} kind="heatmap" />}
      <Explain title="What the logit lens shows">
        <p>Because every layer adds into the same residual stream and the final step is just "normalise, then compare with every token's embedding", you can apply that final step early. Early layers usually just echo the input token; somewhere in the middle the real prediction appears; late layers refine its confidence.</p>
        <p>It's an approximation: middle layers weren't trained to be read this way, so some information is there but in a form the lens can't decode.</p>
      </Explain>
    </Card>
  );
}

function NormProfile() {
  const { selPos, select } = useLab();
  const { norm } = useModelShape();
  const { data } = useApi<any>("/norms");
  if (!data || selPos === null) return null;
  const r = decode(data.resid)!, a = decode(data.attn)!, m = decode(data.mlp)!;
  const T = r.shape[1];
  const col = (arr: Float32Array) => Array.from({ length: r.shape[0] }, (_, l) => arr[l * T + selPos]);
  return (
    <Card title="Vector sizes through the layers" info="norm" hint={`token #${selPos}`}>
      <LineChart height={190} log markers
        series={[{ name: "residual stream", values: [data.embed[selPos], ...col(r.data)] }, { name: "attention wrote", values: [null, ...col(a.data)] }, { name: "MLP wrote", values: [null, ...col(m.data)] }]}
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
  const { data, loading } = useApi<any>("/dla", { pos, target: target ?? undefined, alt: alt ?? undefined });
  const heads = decode(data?.heads);
  return (
    <Card title="Who pushed for this prediction?" info="dla" hint={`direct logit attribution after token #${pos}`}>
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
      ) : <Loading on={loading} kind="heatmap" />}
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
  const { data, loading } = useApi<any>("/pca", { normalize: norm, skip_first: skip });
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
      ) : <div style={{ padding: 20 }}><Loading on={loading} kind="three" /></div>}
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
            {selPos !== null && <button className="btn sm ghost" onClick={() => act("/vectors", { kind: "trace", layer: li, pos: selPos, name: `act_${li}_${selPos}` })}>residual of token #{selPos}</button>}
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
                <Seg value={where} onChange={setWhere} label="Positions" options={[{ v: "all", l: "every token" }, { v: "last", l: "new tokens" }, { v: "sel", l: `token #${selPos ?? "–"}` }]} />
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
  return (
    <>
      <TabHead
        title="Residual stream"
        info="residual_stream"
        sub={`Watch each token's ${m.width === null ? "" : `${m.width.toLocaleString()}-number `}list of numbers change through ${m.layers === 1 ? "the model's one layer" : `all ${some(m.layers, "layers")}`}. This running list is the residual stream. See which layers pushed the guess (attribution), and push it yourself (steering).`}
        analogy="Like a shared notepad passed down a line of editors, one for each layer, where each one reads it and jots down an update."
      >
        <LayerPicker />
      </TabHead>
      <LogitLens />
      <div className="grid2">
        <DLA />
        <div className="col" style={{ gap: 18, alignContent: "start" }}>
          <NormProfile />
          <Explain title="Features are directions" open>
            <p>The model represents concepts (sentiment, language, "this is a name") as directions in this {m.width === null ? "" : `${m.width.toLocaleString()}-dimensional `}space. Because nearly-perpendicular directions are plentiful in high dimensions, it stores far more features than it has dimensions (superposition).</p>
            <p>A steering vector is one such direction, estimated as the difference between average activations on two sets of prompts.</p>
          </Explain>
        </div>
      </div>
      <NormWorkbench mode="v1" />
      <ReadoutWorkbench mode="v1" />
      <Steering />
      <Trajectory />
    </>
  );
}
