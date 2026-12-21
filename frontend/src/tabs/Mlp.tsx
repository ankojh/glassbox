import { useState } from "react";
import { decode } from "../api";
import { useApi, useLab, layerName, layerOf } from "../store";
import { Card, Empty, Explain, Loading, Seg, TabHead } from "../components/ui";
import { Info } from "../components/Info";
import { Heatmap } from "../components/Heatmap";
import { ProbBars, TokenHeat } from "../components/charts";
import { fmt, vis } from "../lib/color";
import { LayerPicker } from "./Attention";
import { MlpWorkbench } from "../mlp/MlpWorkbench";

function SwiGLUDiagram() {
  const box = (x: number, y: number, w: number, t: string, s?: string) => (
    <g>
      <rect x={x} y={y} width={w} height={40} rx={7} fill="var(--surface)" stroke="var(--border-strong)" />
      <text x={x + w / 2} y={y + (s ? 17 : 25)} textAnchor="middle" fontSize="12.5" fontWeight={600} fill="var(--text)">{t}</text>
      {s && <text x={x + w / 2} y={y + 32} textAnchor="middle" fontSize="10.5" fill="var(--text-2)">{s}</text>}
    </g>
  );
  const ar = (d: string) => <path d={d} fill="none" stroke="var(--text-3)" strokeWidth={1.3} markerEnd="url(#mh)" />;
  return (
    <svg viewBox="0 0 620 170" style={{ width: "100%", maxWidth: 640 }} role="img" aria-label="SwiGLU MLP diagram">
      <defs><marker id="mh" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="var(--text-3)" /></marker></defs>
      {box(0, 65, 90, "x", "576")}
      {box(140, 15, 120, "gate = W_g x", "1536")}
      {box(140, 115, 120, "up = W_u x", "1536")}
      {box(300, 15, 90, "SiLU", "smooth gate")}
      {box(430, 65, 70, "×", "act")}
      {box(540, 65, 80, "W_d act", "→ 576")}
      {ar("M90,80L138,38")}{ar("M90,90L138,132")}{ar("M260,35H298")}{ar("M390,35L428,78")}{ar("M260,135L428,92")}{ar("M500,85H538")}
    </svg>
  );
}

function NeuronDetail({ layer, n }: { layer: number; n: number }) {
  const { act, select, selPos } = useLab();
  const { data, loading } = useApi<any>("/neuron", { layer, n });
  const [val, setVal] = useState(5);
  if (!data) return <Loading on={loading} kind="bars" />;
  return (
    <Card title={`Neuron L${layer}.${n}`} info="neuron" hint={`input weight size ${fmt(data.w_in_norm, 2)} · output weight size ${fmt(data.w_out_norm, 2)}`}>
      {data.acts && (
        <div className="col">
          <span className="label-row"><span className="label">Activation on each token of your context (blue negative, orange positive)</span><Info term="activation" /></span>
          <TokenHeat tokens={data.tokens} values={data.acts} symmetric onClick={(i) => select({ selPos: i })} sel={selPos} />
        </div>
      )}
      <div className="grid3">
        <div className="col"><span className="label">When it fires, it pushes up</span><ProbBars rows={data.promotes} valueFmt={(v) => fmt(v, 2)} /></div>
        <div className="col"><span className="label">…and pushes down</span><ProbBars rows={data.suppresses} valueFmt={(v) => fmt(v, 2)} /></div>
        <div className="col"><span className="label">Tokens whose embedding excites its gate</span><ProbBars rows={data.triggers} valueFmt={(v) => fmt(v, 2)} /></div>
      </div>
      <div className="row">
        <button className="btn sm" onClick={() => act("/interventions", { type: "neuron", layer, neurons: [n], mode: "set", value: 0 })}>Zero it</button>
        <input className="input num" type="number" value={val} step={0.5} onChange={(e) => setVal(+e.target.value)} aria-label="Clamp value" />
        <button className="btn sm primary" onClick={() => act("/interventions", { type: "neuron", layer, neurons: [n], mode: "set", value: val })}>Clamp to {val}</button>
        <button className="btn sm" onClick={() => act("/interventions", { type: "neuron", layer, neurons: [n], mode: "scale", value: val })}>Multiply by {val}</button>
        <button className="btn sm" onClick={() => act("/vectors", { kind: "neuron", layer, neuron: n, name: `n${layer}_${n}` })}>Save output as steering vector</button>
      </div>
      <p className="faint">"Pushes up/down" projects the neuron's output weights straight through the unembedding. It ignores everything later layers do with them, so treat it as a hint, not a verdict.</p>
    </Card>
  );
}

export function Mlp() {
  const { state, selLayer, selPos, select } = useLab();
  const [neuron, setNeuron] = useState<number | null>(null);
  const [k, setK] = useState(24);
  const pos = selPos ?? (state?.tokens.length ?? 1) - 1;
  const { data, loading } = useApi<any>(state?.tokens.length ? "/neurons" : null, { slot: selLayer, pos, k });
  if (!state?.tokens.length) return <Empty>Apply a prompt first.</Empty>;
  const toks = state.tokens.map((t) => t.text);
  const heat = decode(data?.heat);
  const lh = decode(data?.layer_heat);
  const li = layerOf(selLayer, state);
  return (
    <>
      <TabHead
        title="MLP and neurons"
        info="mlp"
        sub="Inspect the 1,536 gated neurons in each layer's MLP, see which tokens fire them, and clamp or zero them."
        analogy="Like a bank of specialist switches in every layer that recognise patterns and nudge the next-word prediction."
      />
      <Card title="Most active neurons" info="neuron" hint={`${layerName(selLayer, state)} · token #${pos} ${vis(toks[pos] ?? "")}`}
        actions={<><LayerPicker /><Seg value={k} onChange={setK} label="How many" options={[{ v: 12, l: "12" }, { v: 24, l: "24" }, { v: 48, l: "48" }]} /></>}>
        {data ? (
          <div className="grid2">
            <div className="col">
              <span className="label-row"><span className="label">Top {k} neurons by |activation| at this token</span><Info term="activation" /></span>
              <div className="scroll-x" style={{ maxHeight: 460, overflowY: "auto" }}>
                {heat && <Heatmap data={heat.data} rows={heat.shape[0]} cols={heat.shape[1]} ramp="div" symmetric cellH={13} maxCellW={24}
                  rowLabels={toks} colLabels={data.neurons.map((x: number) => `n${x}`)} labelW={80} labelH={44} selRow={pos}
                  selCol={neuron !== null ? data.neurons.indexOf(neuron) : null}
                  tip={(r, c, v) => `neuron ${data.neurons[c]} on #${r} ${vis(toks[r])}: ${fmt(v, 3)}`}
                  onClick={(r, c) => { setNeuron(data.neurons[c]); select({ selPos: r }); }} />}
              </div>
              <span className="faint">{(data.sparsity * 100).toFixed(0)}% of the 1,536 neurons are below 5% of the strongest at this token: activity is sparse <Info term="sparsity" />.</span>
            </div>
            <div className="col">
              <span className="label">Strongest 64 neuron magnitudes at this token, in every layer</span>
              {lh && <Heatmap data={lh.data} rows={lh.shape[0]} cols={lh.shape[1]} cellH={9} maxCellW={8} rowLabels={(state.knobs.layer_order ?? Array.from({ length: lh.shape[0] }, (_, i) => i)).map((l: number) => `L${l}`)} labelW={36}
                selRow={selLayer} tip={(r, c, v) => `L${r}: #${c + 1} strongest = ${fmt(v, 2)}`} onClick={(r) => select({ selLayer: r })} />}
              <table className="t">
                <thead><tr><th>neuron</th><th style={{ textAlign: "right" }}>activation</th></tr></thead>
                <tbody>
                  {data.neurons.slice(0, 10).map((nn: number, i: number) => (
                    <tr key={nn} className={`click ${neuron === nn ? "sel" : ""}`} onClick={() => setNeuron(nn)}>
                      <td className="num">L{li}.{nn}</td><td className="num" style={{ textAlign: "right" }}>{fmt(data.values[i], 3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : <Loading on={loading} kind="heatmap" />}
      </Card>
      {neuron !== null ? <NeuronDetail layer={li} n={neuron} /> : <Empty>Click a neuron in the heatmap or table to inspect it.</Empty>}
      <Card title="How the MLP computes" info="swiglu" hint="SwiGLU, as used by Llama, Qwen, Mistral and SmolLM">
        <SwiGLUDiagram />
        <Explain title="Reading and writing directions" open>
          <p>Each neuron <i>i</i> has an input direction (a row of the gate and up matrices) and an output direction (a column of the down matrix). It measures how much the token's vector points along its input direction, gates that through SiLU <Info term="activation_function" />, and adds its output direction scaled by the result to the residual stream.</p>
          <p>The gate multiplies rather than adds, so a neuron can switch a feature off entirely. Try "activation function" in Surgery to replace SiLU with ReLU or identity.</p>
        </Explain>
      </Card>
      <MlpWorkbench mode="v1" />
    </>
  );
}
