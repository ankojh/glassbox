import { useState } from "react";
import { api, decode } from "../api";
import { useFlowLook } from "../flow/useFlowLook";
import { useApi, useLab, layerName, layerOf } from "../store";
import { Card, Empty, NoPrompt, Explain, Loading, Seg } from "../components/ui";
import { Info } from "../components/Info";
import { Heatmap } from "../components/Heatmap";
import { ProbBars, TokenHeat } from "../components/charts";
import { fmt, vis } from "../lib/color";
import { LayerPicker, layerWords } from "./Attention";
import { MlpWorkbench } from "../mlp/MlpWorkbench";
import { useModelShape, type ModelShape } from "../model/shape";
import { NotForModel } from "../components/NotForModel";
import { Fold, Page } from "../shell/Page";
import { openSection } from "../shell/sections";

const ACT_NAMES: Record<string, string> = { silu: "SiLU", swish: "SiLU", gelu: "GELU", gelu_new: "GELU", gelu_pytorch_tanh: "GELU", relu: "ReLU", sigmoid: "sigmoid", tanh: "tanh", identity: "identity" };
const actName = (a: string) => ACT_NAMES[a] ?? a;
/** The common names for gated MLPs, which depend on the function inside the gate. */
const gatedName = (a: string) => (actName(a) === "SiLU" ? "SwiGLU" : actName(a) === "GELU" ? "GEGLU" : `gated ${actName(a)}`);

/** The server ranks the 64 strongest neurons of every layer, so a layer needs at least that many. */
const MIN_NEURONS = 64;
const TOP_BARS = 6;

/** Find the tokens in the current context that fire neuron column `col` most strongly. */
function topTriggers(heat: { data: Float32Array; shape: number[] } | null, toks: string[], col: number, count = 2): { i: number; text: string; v: number }[] {
  if (!heat) return [];
  const [T, K] = heat.shape;
  if (col < 0 || col >= K) return [];
  const rows: { i: number; text: string; v: number }[] = [];
  for (let r = 0; r < Math.min(T, toks.length); r++) {
    rows.push({ i: r, text: toks[r], v: heat.data[r * K + col] });
  }
  rows.sort((a, b) => Math.abs(b.v) - Math.abs(a.v));
  // The same token twice says nothing new.
  return rows.filter((r, i) => rows.findIndex((x) => x.text === r.text) === i).slice(0, count);
}

/** Check whether this neuron already has an active zero intervention on this layer. */
function findZeroIv(interventions: any[], layer: number, neuron: number) {
  return interventions.find((iv) =>
    iv.type === "neuron" && iv.enabled !== false && (iv.mode === "set" || iv.mode === undefined) &&
    Number(iv.value) === 0 && Number(iv.layer) === layer &&
    Array.isArray(iv.neurons) && iv.neurons.includes(neuron));
}

/** First-screen picture: strongest neurons for the chosen token as labelled signed bars. */
function TopNeurons({ data, loading, tooFew, neuronsCount, layer, slot, pos, toks, onPick }: {
  data: any; loading: boolean; tooFew: boolean; neuronsCount: number | null; layer: number; slot: number; pos: number; toks: string[];
  onPick: (n: number) => void;
}) {
  const { state } = useLab();
  const heat = decode(data?.heat);
  if (tooFew) {
    return (
      <p className="muted" data-testid="neurons-too-few">
        This view ranks the {MIN_NEURONS} strongest neurons in a layer, and this model has {neuronsCount} per layer. Open “Trace every number” below to inspect them one at a time.
      </p>
    );
  }
  if (!data) return <Loading on={loading} kind="bars" rows={5} />;
  const items = (data.neurons as number[]).slice(0, TOP_BARS).map((nn, col) => ({
    nn,
    val: Number(data.values[col]),
    triggers: topTriggers(heat, toks, col, 2),
    off: !!findZeroIv(state?.interventions ?? [], layer, nn),
  }));
  const maxAbs = Math.max(...items.map((x) => Math.abs(x.val)), 1e-6);
  return (
    <figure className="mlp-pic">
      <div className="mlp-head">
        <span>Strongest neurons at <strong>{vis(toks[pos] ?? "")}</strong> (token #{pos + 1})</span>
        <span className="num">{layerWords(slot, state)}</span>
      </div>
      <ul className="mlp-list" aria-label={`Strongest neurons in ${layerName(slot, state)} at token ${pos + 1}`}>
        {items.map((it) => {
          const pctW = Math.max(2, Math.min(100, (Math.abs(it.val) / maxAbs) * 100));
          const sign = it.val >= 0 ? "+" : "−";
          return (
            <li key={it.nn}>
              <button type="button" className={`mlp-row${it.off ? " off" : ""}`}
                onClick={() => { onPick(it.nn); openSection("mlp-neuron"); }}
                title={`Open details for neuron L${layer}.${it.nn}`}>
                <div className="mlp-row-top">
                  <span className="mlp-name">n{it.nn}{it.off ? " (off)" : ""}</span>
                  <span className="mlp-track" aria-hidden="true">
                    <span className={`mlp-fill ${it.val >= 0 ? "pos" : "neg"}`} style={{ width: `${pctW.toFixed(1)}%` }} />
                  </span>
                  <span className="mlp-val num">{sign}{fmt(Math.abs(it.val), 2)}</span>
                </div>
                {it.triggers.length > 0 && (
                  <div className="mlp-trig">
                    set off by:{it.triggers.map((tr) => (
                      <span key={tr.i} className="chip-tok">{vis(tr.text)}</span>
                    ))}
                  </div>
                )}
              </button>
            </li>
          );
        })}
      </ul>
      <figcaption className="faint">
        n{items[0]?.nn} means neuron number {items[0]?.nn}. Bar length shows how strongly each one responded at this token (blue positive, orange negative), and “set off by” names the tokens in your text it responds to most. Tap any bar to see what it pushes up or down.
      </figcaption>
    </figure>
  );
}

/** Active zero-value neuron interventions on this layer. */
function layerZeroIvs(interventions: any[], layer: number) {
  return interventions.filter((iv) =>
    iv.type === "neuron" && iv.enabled !== false && (iv.mode === "set" || iv.mode === undefined) &&
    Number(iv.value) === 0 && Number(iv.layer) === layer &&
    Array.isArray(iv.neurons) && iv.neurons.length > 0);
}

/** Primary action: switch off the strongest active neuron, with clear undo for any switched off here. */
function SwitchStrongest({ data, layer, disabled }: { data: any; layer: number; disabled: boolean }) {
  const { state, act } = useLab();
  const strongest: number | null = data?.neurons?.[0] ?? null;
  const offIvs = layerZeroIvs(state?.interventions ?? [], layer);
  const lastOff = offIvs.length ? offIvs[offIvs.length - 1] : null;
  const lastNeuron: number | null = lastOff ? Number(lastOff.neurons[0]) : null;
  const restore = async () => {
    if (!lastOff) return;
    const next = await api.del<any>(`/interventions/${lastOff.id}`);
    useLab.getState().setState(next);
  };
  return (
    <>
      <button
        type="button"
        className="btn primary"
        disabled={disabled || strongest === null}
        onClick={() => strongest !== null && void act("/interventions", { type: "neuron", layer, neurons: [strongest], mode: "set", value: 0 })}
      >
        {strongest === null ? "Switch off the strongest one" : `Switch off neuron n${strongest}`}
      </button>
      {lastOff ? (
        <>
          <button type="button" className="btn ghost sm" onClick={() => void restore()}>
            Switch {lastOff.neurons.length > 1 ? `${lastOff.neurons.length} neurons` : `n${lastNeuron}`} back on
          </button>
          <span className="faint" role="status">{lastOff.neurons.length > 1 ? `${lastOff.neurons.length} neurons are` : `Neuron ${lastNeuron} is`} off in layer {layer}</span>
        </>
      ) : (
        strongest !== null && <span className="faint">the strongest one in layer {layer}</span>
      )}
    </>
  );
}

function MlpDiagram({ m, act }: { m: ModelShape; act: string }) {
  const d = m.width === null ? "width" : String(m.width);
  const ff = m.neurons === null ? "neurons" : m.neurons.toLocaleString();
  const box = (x: number, y: number, w: number, t: string, s?: string) => (
    <g>
      <rect x={x} y={y} width={w} height={40} rx={7} fill="var(--surface)" stroke="var(--border-strong)" />
      <text x={x + w / 2} y={y + (s ? 17 : 25)} textAnchor="middle" fontSize="12.5" fontWeight={600} fill="var(--text)">{t}</text>
      {s && <text x={x + w / 2} y={y + 32} textAnchor="middle" fontSize="12" fill="var(--text-2)">{s}</text>}
    </g>
  );
  const ar = (d: string) => <path d={d} fill="none" stroke="var(--text-2)" strokeWidth={1.3} markerEnd="url(#mh)" />;
  const head = <defs><marker id="mh" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="var(--text-2)" /></marker></defs>;
  if (!m.gated) {
    return (
      <div className="scroll-x"><svg viewBox="0 0 620 70" style={{ width: "100%", minWidth: 620, maxWidth: 640 }} role="img" aria-label={`Plain MLP diagram: ${d} numbers to ${ff} neurons and back, with no gate`}>
        {head}
        {box(0, 15, 90, "x", d)}
        {box(140, 15, 130, "up = W_in x", ff)}
        {box(320, 15, 110, act, "act")}
        {box(480, 15, 130, "W_out act", `→ ${d}`)}
        {ar("M90,35H138")}{ar("M270,35H318")}{ar("M430,35H478")}
      </svg></div>
    );
  }
  return (
    <div className="scroll-x"><svg viewBox="0 0 620 170" style={{ width: "100%", minWidth: 620, maxWidth: 640 }} role="img" aria-label={`Gated MLP diagram: ${d} numbers to ${ff} neurons and back`}>
      {head}
      {box(0, 65, 90, "x", d)}
      {box(140, 15, 120, "gate = W_g x", ff)}
      {box(140, 115, 120, "up = W_u x", ff)}
      {box(300, 15, 90, act, "the gate")}
      {box(430, 65, 70, "×", "act")}
      {box(540, 65, 80, "W_d act", `→ ${d}`)}
      {ar("M90,80L138,38")}{ar("M90,90L138,132")}{ar("M260,35H298")}{ar("M390,35L428,78")}{ar("M260,135L428,92")}{ar("M500,85H538")}
    </svg></div>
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

export function Mlp() {
  const { state, selLayer, selPos, select } = useLab();
  const [neuron, setNeuron] = useState<number | null>(null);
  const [k, setK] = useState(24);
  const m = useModelShape();
  useFlowLook(!m.special && Boolean(state?.tokens.length));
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
  const sentence = m.neurons === null
    ? "After looking back, each token is worked on alone by small detectors (neurons)."
    : `After looking back, each token is worked on alone by ${m.neurons.toLocaleString()} small detectors (neurons).`;
  const activeNeuron = neuron ?? data?.neurons?.[0] ?? null;

  return (
    <Page
      tab="mlp"
      info="mlp"
      sentence={sentence}
      picture={<TopNeurons data={data} loading={loading} tooFew={tooFew} neuronsCount={m.neurons} layer={li} slot={selLayer} pos={pos} toks={toks} onPick={setNeuron} />}
      next={<SwitchStrongest data={data} layer={li} disabled={tooFew} />}
      about={`Inspect the ${m.neurons === null ? "" : `${m.neurons.toLocaleString()} `}${m.gated ? "gated " : ""}neurons in each layer's MLP (multi-layer perceptron), the small network that works on each token alone. See which tokens make a neuron respond, then hold it at a value (clamp) or switch it off.`}
      analogy="Like a bank of specialist switches in every layer that recognise patterns and nudge the guess for the next token."
    >
      <Fold id="mlp-heatmap" hint="top neurons across every token and layer">
        <Card title="Most active neurons" info="neuron" hint={`${layerName(selLayer, state)} · token #${pos + 1} ${vis(toks[pos] ?? "")}`}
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
                    tip={(r, c, v) => `neuron ${data.neurons[c]} on #${r + 1} ${vis(toks[r])}: ${fmt(v, 3)}`}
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
      </Fold>

      <Fold id="mlp-neuron" hint="what a neuron listens for, pushes up, and how the MLP computes">
        {activeNeuron !== null
          ? !m.gated || experts ? <NoNeuronDetail layer={li} n={activeNeuron} experts={experts} /> : <NeuronDetail layer={li} n={activeNeuron} />
          : !tooFew && <Empty>Click a neuron in the bars or heat map to inspect it.</Empty>}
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
      </Fold>

      <Fold id="mlp-trace" hint="gate, up, activation, down and isolated edits">
        <MlpWorkbench mode="v1" />
      </Fold>
    </Page>
  );
}
