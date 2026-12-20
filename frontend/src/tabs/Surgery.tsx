import { useEffect, useState } from "react";
import { useLab } from "../store";
import { Card, Explain, Slider, Switch, TabHead } from "../components/ui";
import { Info } from "../components/Info";

function LayerOrder() {
  const { state, info, act } = useLab();
  const L = info?.arch?.n_layers ?? 30;
  const cur: number[] = state!.knobs.layer_order ?? Array.from({ length: L }, (_, i) => i);
  const [order, setOrder] = useState<number[]>(cur);
  useEffect(() => setOrder(cur), [JSON.stringify(cur)]);
  const full = Array.from({ length: L }, (_, i) => i);
  const presets: [string, number[]][] = [
    ["original", full],
    ["skip layer 15", full.filter((i) => i !== 15)],
    ["drop last 5", full.slice(0, L - 5)],
    ["skip every other middle layer", full.filter((i) => i < 8 || i > 22 || i % 2 === 0)],
    ["repeat 10–14 twice", [...full.slice(0, 15), ...full.slice(10, 15), ...full.slice(15)]],
    ["swap 12 and 13", full.map((i) => (i === 12 ? 13 : i === 13 ? 12 : i))],
    ["reverse middle (8–22)", [...full.slice(0, 8), ...full.slice(8, 23).reverse(), ...full.slice(23)]],
    ["first 6 + last 6 only", [...full.slice(0, 6), ...full.slice(L - 6)]],
  ];
  const changed = JSON.stringify(order) !== JSON.stringify(cur);
  return (
    <Card title="Layer surgery" info="layer_order" hint="skip, repeat or reorder the 30 layers">
      <div className="row" style={{ gap: 3 }}>
        {order.map((l, i) => (
          <span key={i} className="pill" style={{ gap: 1, paddingRight: 2 }}>
            L{l}
            <button className="btn ghost sm" style={{ padding: "0 3px" }} aria-label={`Remove position ${i}`} onClick={() => setOrder(order.filter((_, j) => j !== i))}>✕</button>
            <button className="btn ghost sm" style={{ padding: "0 3px" }} aria-label={`Duplicate position ${i}`} onClick={() => setOrder([...order.slice(0, i + 1), l, ...order.slice(i + 1)])}>+</button>
          </span>
        ))}
      </div>
      <div className="row" style={{ gap: 4 }}>
        <span className="faint">presets:</span>
        {presets.map(([n, o]) => <button key={n} className="btn sm ghost" onClick={() => setOrder(o)}>{n}</button>)}
      </div>
      <div className="row">
        <button className="btn primary" disabled={!changed} onClick={() => act("/knobs", { layer_order: JSON.stringify(order) === JSON.stringify(full) ? null : order })}>Apply order ({order.length} layers)</button>
        {changed && <button className="btn ghost" onClick={() => setOrder(cur)}>discard</button>}
      </div>
      <p className="faint">✕ removes a layer from the run, + runs it again right after. The KV cache is rebuilt when the order changes.</p>
    </Card>
  );
}

export function Surgery() {
  const { state, info, act } = useLab();
  const k = state!.knobs;
  const d = state!.default_knobs;
  const set = (patch: any) => act("/knobs", patch);
  return (
    <>
      <TabHead
        title="Surgery"
        sub="Alter how the forward pass runs—position encoding, norms, attention, activation, and layer order—without changing weights."
        analogy="Like rewiring the engine while it runs — skipping cylinders, changing gears, or turning off safeguards."
      >
        <button className="btn" onClick={() => act("/knobs/reset")}>Reset all knobs</button>
      </TabHead>
      <div className="grid2">
        <Card title="Position (RoPE)" info="rope">
          <Slider label={`RoPE base θ (trained: ${d.rope_theta})`} info="rope" value={k.rope_theta} min={10} max={10000000} log onCommit={(v) => set({ rope_theta: v })} format={(v) => v.toLocaleString()} />
          <Slider label="position scale (positions ÷ this)" info="rope_frequency" value={k.rope_scale} min={0.1} max={16} log onCommit={(v) => set({ rope_scale: v })} />
          <div className="row">
            <Switch checked={k.use_rope} onChange={(v) => set({ use_rope: v })} label="use RoPE at all" />
            <Info term="rope" />
          </div>
          <Explain title="What these do">
            <p>The base θ sets the slowest rotation speed. A smaller base makes every pair spin faster, so distant tokens look further apart; a larger one does the opposite. <b>Position scale</b> divides positions, which is exactly the trick ("position interpolation") used to stretch a model to longer contexts.</p>
            <p>With RoPE turned off, the model has no idea of word order beyond what the causal mask implies. Ask it to repeat a sentence and see.</p>
          </Explain>
        </Card>
        <Card title="Attention" info="attention">
          <Slider label="score scale (× 1/√64)" info="attention_temperature" value={k.attn_scale} min={0.1} max={4} step={0.05} onCommit={(v) => set({ attn_scale: v })} />
          <div className="row">
            <Switch checked={k.causal} onChange={(v) => set({ causal: v })} label="causal mask (tokens can't see the future)" />
            <Info term="causal_mask" />
          </div>
          <Explain title="What these do">
            <p>Scores are divided by √(head size) so that softmax doesn't saturate. Scaling them up sharpens every head at once; scaling down blurs them. This is attention temperature for the whole model.</p>
            <p>Turning off the causal mask only matters when several tokens are processed together (a fresh prompt). Earlier tokens can then peek at later ones, which the model never saw in training. During one-token-at-a-time decoding there is no future to see.</p>
          </Explain>
        </Card>
        <Card title="Normalisation" info="rmsnorm">
          <Slider label={`RMSNorm ε (trained: ${d.rms_eps})`} info="epsilon" value={k.rms_eps} min={1e-8} max={10} log onCommit={(v) => set({ rms_eps: v })} format={(v) => v.toExponential(1)} />
          <div className="row">
            <Switch checked={k.layer_norms} onChange={(v) => set({ layer_norms: v })} label="RMSNorm inside layers" />
            <Info term="rmsnorm" />
          </div>
          <div className="row">
            <Switch checked={k.final_norm} onChange={(v) => set({ final_norm: v })} label="final RMSNorm" />
            <Info term="rmsnorm" />
          </div>
          <Explain title="What these do">
            <p>RMSNorm divides each vector by its size (plus a small ε) before a block reads it. A huge ε stops vectors from being normalised. Turning norms off entirely lets the residual's growing size leak straight into every block. Both usually break the model, which shows how much it relies on them.</p>
          </Explain>
        </Card>
        <Card title="MLP and output" info="mlp">
          <div className="row">
            <span className="label-row"><span className="label">MLP activation</span><Info term="activation_function" /></span>
            <select className="input" value={k.act_fn} onChange={(e) => set({ act_fn: e.target.value })} aria-label="Activation function">
              {(info?.activations ?? ["silu"]).map((a) => <option key={a}>{a}</option>)}
            </select>
            <span className="faint">trained with {d.act_fn}</span>
          </div>
          <Slider label="logit scale (× unembedding)" info="logit_scale" value={k.unembed_scale} min={0.1} max={4} step={0.05} onCommit={(v) => set({ unembed_scale: v })} />
          <Explain title="What these do">
            <p>SiLU is a smooth version of ReLU that lets small negative values through. Swapping it for ReLU is a mild change; identity removes the non-linearity entirely, so the MLP collapses into a single linear map.</p>
            <p>Scaling the logits is mathematically the same as dividing the temperature, but it happens inside the model, so it also changes what the logit lens and DLA report.</p>
          </Explain>
        </Card>
      </div>
      <LayerOrder />
    </>
  );
}
