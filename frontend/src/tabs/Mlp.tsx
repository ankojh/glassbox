import { useState } from "react";
import { decode } from "../api";
import { useApi, useLab, layerName, layerOf } from "../store";
import { Card, Empty, NoPrompt, Explain, Loading, Seg, TabHead } from "../components/ui";
import { Info } from "../components/Info";
import { Heatmap } from "../components/Heatmap";
import { ProbBars, TokenHeat } from "../components/charts";
import { fmt, vis } from "../lib/color";
import { LayerPicker } from "./Attention";
import { MlpWorkbench } from "../mlp/MlpWorkbench";
import { useModelShape, type ModelShape } from "../model/shape";
import { NotForModel } from "../components/NotForModel";

const ACT_NAMES: Record<string, string> = { silu: "SiLU", swish: "SiLU", gelu: "GELU", gelu_new: "GELU", gelu_pytorch_tanh: "GELU", relu: "ReLU", sigmoid: "sigmoid", tanh: "tanh", identity: "identity" };
const actName = (a: string) => ACT_NAMES[a] ?? a;
/** The common names for gated MLPs, which depend on the function inside the gate. */
const gatedName = (a: string) => (actName(a) === "SiLU" ? "SwiGLU" : actName(a) === "GELU" ? "GEGLU" : `gated ${actName(a)}`);

function MlpDiagram({ m, act }: { m: ModelShape; act: string }) {
  const d = m.width === null ? "width" : String(m.width);
  const ff = m.neurons === null ? "neurons" : m.neurons.toLocaleString();
  const box = (x: number, y: number, w: number, t: string, s?: string) => (
    <g>
      <rect x={x} y={y} width={w} height={40} rx={7} fill="var(--surface)" stroke="var(--border-strong)" />
      <text x={x + w / 2} y={y + (s ? 17 : 25)} textAnchor="middle" fontSize="12.5" fontWeight={600} fill="var(--text)">{t}</text>
      {s && <text x={x + w / 2} y={y + 32} textAnchor="middle" fontSize="10.5" fill="var(--text-2)">{s}</text>}
    </g>
  );
  const ar = (d: string) => <path d={d} fill="none" stroke="var(--text-3)" strokeWidth={1.3} markerEnd="url(#mh)" />;
  const head = <defs><marker id="mh" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="var(--text-3)" /></marker></defs>;
  if (!m.gated) {
    return (
      <svg viewBox="0 0 620 70" style={{ width: "100%", maxWidth: 640 }} role="img" aria-label={`Plain MLP diagram: ${d} numbers to ${ff} neurons and back, with no gate`}>
        {head}
        {box(0, 15, 90, "x", d)}
        {box(140, 15, 130, "up = W_in x", ff)}
        {box(320, 15, 110, act, "act")}
        {box(480, 15, 130, "W_out act", `→ ${d}`)}
        {ar("M90,35H138")}{ar("M270,35H318")}{ar("M430,35H478")}
      </svg>
    );
  }
  return (
    <svg viewBox="0 0 620 170" style={{ width: "100%", maxWidth: 640 }} role="img" aria-label={`Gated MLP diagram: ${d} numbers to ${ff} neurons and back`}>
      {head}
      {box(0, 65, 90, "x", d)}
      {box(140, 15, 120, "gate = W_g x", ff)}
      {box(140, 115, 120, "up = W_u x", ff)}
      {box(300, 15, 90, act, "the gate")}
      {box(430, 65, 70, "×", "act")}
      {box(540, 65, 80, "W_d act", `→ ${d}`)}
      {ar("M90,80L138,38")}{ar("M90,90L138,132")}{ar("M260,35H298")}{ar("M390,35L428,78")}{ar("M260,135L428,92")}{ar("M500,85H538")}
    </svg>
  );
}

/** Neuron details need one gated MLP per layer. Say what still works on other models. */
function NoNeuronDetail({ layer, n, experts }: { layer: number; n: number; experts: boolean }) {
  const act = useLab((s) => s.act);
  const setTab = useLab((s) => s.setTab);
  return (
    <Card title={`Neuron L${layer}.${n}`} info="neuron">
      <p className="muted small" data-testid="neuron-detail-unavailable" style={{ margin: 0 }}>
        {experts
          ? `Layer ${layer} sends each token to a few experts, each with its own neurons, so there is no single set of input and output weights to describe here. The expert view in Model builder shows which experts each token goes to.`
          : "The word lists for one neuron are worked out from its gate, and this model's MLP has no gate. The neuron workbench below traces the same neuron through this model's own weights."}
      </p>
      <div className="row">
        {experts
          ? <button className="btn sm primary" onClick={() => setTab("builder")}>Open Model builder</button>
          : <button className="btn sm" onClick={() => act("/interventions", { type: "neuron", layer, neurons: [n], mode: "set", value: 0 })}>Zero it</button>}
      </div>
    </Card>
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

/** The server ranks the 64 strongest neurons of every layer, so a layer needs at least that many. */
const MIN_NEURONS = 64;

export function Mlp() {
  const { state, selLayer, selPos, select } = useLab();
  const [neuron, setNeuron] = useState<number | null>(null);
  const [k, setK] = useState(24);
  const m = useModelShape();
  const pos = selPos ?? (state?.tokens.length ?? 1) - 1;
  const tooFew = m.neurons !== null && m.neurons < MIN_NEURONS;
  const { data, loading } = useApi<any>(state?.tokens.length && m.neurons !== null && !tooFew && !m.special ? "/neurons" : null, { slot: selLayer, pos, k });
  if (m.special) return <NotForModel title="MLP and neurons" info="mlp" special={m.special} />;
  if (!state?.tokens.length) return <NoPrompt />;
  const toks = state.tokens.map((t) => t.text);
  const heat = decode(data?.heat);
  const lh = decode(data?.layer_heat);
  const li = layerOf(selLayer, state);
  const act = String(state.knobs.act_fn ?? m.activation);
  const order: number[] = state.knobs.layer_order ?? Array.from({ length: lh?.shape[0] ?? 0 }, (_, i) => i);
  const experts = m.expertLayers.includes(li);
  return (
    <>
      <TabHead
        title="MLP and neurons"
        info="mlp"
        sub={`Inspect the ${m.neurons === null ? "" : `${m.neurons.toLocaleString()} `}${m.gated ? "gated " : ""}neurons in each layer's MLP (multi-layer perceptron), the small network that works on each token alone. See which tokens make a neuron respond, then hold it at a value (clamp) or switch it off.`}
        analogy="Like a bank of specialist switches in every layer that recognise patterns and nudge the guess for the next token."
      />
      <Card title="Most active neurons" info="neuron" hint={`${layerName(selLayer, state)} · token #${pos} ${vis(toks[pos] ?? "")}`}
        actions={<><LayerPicker /><Seg value={k} onChange={setK} label="How many" options={[{ v: 12, l: "12" }, { v: 24, l: "24" }, { v: 48, l: "48" }]} /></>}>
        {tooFew ? (
          <p className="muted small" data-testid="neurons-too-few" style={{ margin: 0 }}>
            This view ranks the {MIN_NEURONS} strongest neurons in a layer, and this model has {m.neurons} per layer. The neuron workbench below can inspect them one at a time.
          </p>
        ) : data ? (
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
              <span className="faint">{(data.sparsity * 100).toFixed(0)}% of the {m.neurons === null ? "" : `${m.neurons.toLocaleString()} `}neurons are below 5% of the strongest at this token{data.sparsity >= 0.5 ? ": activity is sparse" : ""} <Info term="sparsity" />.</span>
            </div>
            <div className="col">
              <span className="label">Strongest 64 neuron magnitudes at this token, in every layer</span>
              {lh && <Heatmap data={lh.data} rows={lh.shape[0]} cols={lh.shape[1]} cellH={9} maxCellW={8} rowLabels={order.map((l) => `L${l}`)} labelW={36}
                selRow={selLayer} tip={(r, c, v) => `L${order[r]}: #${c + 1} strongest = ${fmt(v, 2)}`} onClick={(r) => select({ selLayer: r })} />}
              <div className="scroll-x"><table className="t">
                <thead><tr><th>neuron</th><th style={{ textAlign: "right" }}>activation</th></tr></thead>
                <tbody>
                  {data.neurons.slice(0, 10).map((nn: number, i: number) => (
                    <tr key={nn} className={`click ${neuron === nn ? "sel" : ""}`} onClick={() => setNeuron(nn)}>
                      <td className="num">L{li}.{nn}</td><td className="num" style={{ textAlign: "right" }}>{fmt(data.values[i], 3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table></div>
            </div>
          </div>
        ) : <Loading on={loading} kind="heatmap" />}
      </Card>
      {neuron !== null
        ? !m.gated || experts ? <NoNeuronDetail layer={li} n={neuron} experts={experts} /> : <NeuronDetail layer={li} n={neuron} />
        : !tooFew && <Empty>Click a neuron in the heatmap or table to inspect it.</Empty>}
      <Card title="How the MLP computes" info={m.gated ? "swiglu" : "mlp"} hint={m.gated ? `${gatedName(act)}: a gate decides how much of each neuron gets through` : `plain MLP with ${actName(act)}, no gate`}>
        <MlpDiagram m={m} act={actName(act)} />
        {m.expertLayers.length > 0 && (
          <p className="small" data-testid="mlp-experts-note" style={{ margin: 0 }}>
            {m.expertLayers.length === 1 ? `Layer ${m.expertLayers[0]} works` : `Layers ${m.expertLayers.join(", ")} work`} differently: each token goes to a few experts, and every expert is a small MLP like this one.
          </p>
        )}
        <Explain title="Reading and writing directions" open>
          {m.gated ? (
            <>
              <p>Each neuron <i>i</i> has an input direction (a row of the gate and up matrices) and an output direction (a column of the down matrix). It measures how much the token's vector points along its input direction, gates that through {actName(act)} <Info term="activation_function" />, and adds its output direction scaled by the result to the residual stream.</p>
              <p>The gate multiplies rather than adds, so a neuron can switch a feature off entirely. Try "activation function" in Surgery to put a different function in the gate.</p>
            </>
          ) : (
            <>
              <p>Each neuron <i>i</i> has one input direction and one output direction. It measures how much the token's vector points along its input direction, passes that through {actName(act)} <Info term="activation_function" />, and adds its output direction scaled by the result to the residual stream.</p>
              <p>There is no gate, so the function is all that decides whether a neuron stays quiet. Try "activation function" in Surgery to change it.</p>
            </>
          )}
        </Explain>
      </Card>
      <MlpWorkbench mode="v1" />
    </>
  );
}
