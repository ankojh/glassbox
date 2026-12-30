import { useEffect, useState } from "react";
import { Section } from "../shell/SectionNavigation";
import { useLab } from "../store";
import { Card, Explain, Slider, Switch, TabHead } from "../components/ui";
import { Info } from "../components/Info";
import { SurgeryWorkbench } from "../surgery/SurgeryWorkbench";
import { ModelPicker } from "../model/ModelPicker";
import { ContextWorkbench } from "../context/ContextWorkbench";
import { CrossWorkbench } from "../cross/CrossWorkbench";
import { StateWorkbench } from "../state/StateWorkbench";
import { CompareWorkbench } from "../compare/CompareWorkbench";
import { layerPresets, useModelShape } from "../model/shape";

function LayerOrder() {
  const { layers } = useModelShape();
  // Without the layer count any order offered here would be a guess.
  return layers === null ? null : <LayerOrderCard key={layers} L={layers} />;
}

function LayerOrderCard({ L }: { L: number }) {
  const { state, act } = useLab();
  const cur: number[] = state!.knobs.layer_order ?? Array.from({ length: L }, (_, i) => i);
  const [order, setOrder] = useState<number[]>(cur);
  useEffect(() => setOrder(cur), [JSON.stringify(cur)]);
  const full = Array.from({ length: L }, (_, i) => i);
  const presets = layerPresets(L);
  const changed = JSON.stringify(order) !== JSON.stringify(cur);
  return (
    <Card title="Layer surgery" info="layer_order" hint={L === 1 ? "this model has one layer; you can repeat it" : `skip, repeat or reorder the ${L} layers`}>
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
        {presets.map((p) => <button key={p.name} className="btn sm ghost" onClick={() => setOrder(p.order)}>{p.name}</button>)}
      </div>
      <div className="row">
        <button className="btn primary" disabled={!changed || !order.length} onClick={() => act("/knobs", { layer_order: JSON.stringify(order) === JSON.stringify(full) ? null : order })}>Apply order ({order.length} {order.length === 1 ? "layer" : "layers"})</button>
        {changed && <button className="btn ghost" onClick={() => setOrder(cur)}>discard</button>}
      </div>
      <p className="faint">✕ removes a layer from the run, + runs it again right after. The KV cache is rebuilt when the order changes.</p>
    </Card>
  );
}

export function Surgery() {
  const { state, info, act } = useLab();
  if (info && (info.model_state === "unloaded" || info.model?.loaded === false)) {
    return (
      <>
        <TabHead
          title="Surgery"
          sub="Load a compatible local model below before rewiring RoPE, norms, attention, activation, and layer order."
          analogy="Like choosing an engine before changing its configuration."
        />
        <ModelPicker />
      </>
    );
  }
  if (info?.arch?.state?.enabled) {
    const s = info.arch.state;
    return (
      <>
        <TabHead
          title="Surgery"
          sub="State-space / hybrid models use explicit recurrent-memory capabilities. Edit decay or state cells in the workbench below; legacy layer-order and attention surgery controls are disabled."
          analogy="Like tuning the learned decay and state memory of a recurrent block instead of rewiring attention heads."
        />
        <ModelPicker />
        {info?.model?.untrained && (
          <div className="dbg-alert dbg-alert-warn" role="status" data-testid="surgery-state-untrained-label" style={{ marginTop: 12 }}>
            <strong>Untrained state-space model</strong>
            <span>This active model was randomly initialized from scratch; recurrent states, decay/state edits, gradients and replay are real math but not useful language.</span>
          </div>
        )}
        <div className="dbg-alert" role="status" data-testid="surgery-state-fixed" style={{ marginTop: 12 }}>
          <strong>{s.arch_mode === "hybrid" ? "Hybrid attention + selective state-space stack" : "Pure selective state-space stack"}</strong>
          <span>
            SSM layers {JSON.stringify(s.ssm_layers)} · attention layers {JSON.stringify(s.attention_layers)} · state dim N={s.state_dim}, inner size {s.inner_size}, conv kernel {s.conv_kernel}.
            {" "}Recurrent state + conv buffer is fixed-size and distinct from attention KV. Unavailable attention tools: {JSON.stringify(s.unavailable_attention_tools)}.
            {" "}Legacy attention/KV/cross-attention surgery controls and causal layer-order surgery are unsupported for this architecture.
          </span>
        </div>
        <div style={{ height: 16 }} />
        <StateWorkbench />
        <div style={{ height: 16 }} />
        <CompareWorkbench />
      </>
    );
  }
  if (info?.arch?.cross?.enabled) {
    const c = info.arch.cross;
    return (
      <>
        <TabHead
          title="Surgery"
          sub="Encoder / encoder-decoder models use fixed distinct masks and separate caches. Use the cross-attention workbench below for source span masking, cross-attention scaling/head ablation, stepping and cache interventions."
          analogy="Like rewiring only the cross-attention bridge while the bidirectional encoder and causal decoder keep their own fixed masks."
        />
        <ModelPicker />
        {info?.model?.untrained && (
          <div className="dbg-alert dbg-alert-warn" role="status" data-testid="surgery-cross-untrained-label" style={{ marginTop: 12 }}>
            <strong>Untrained cross model</strong>
            <span>This active model was randomly initialized from scratch; interventions, losses and attention are real math but not useful language.</span>
          </div>
        )}
        <div className="dbg-alert" role="status" data-testid="surgery-cross-fixed-masks" style={{ marginTop: 12 }}>
          <strong>{c.arch_mode === "encoder" ? "Encoder-only · bidirectional masked-token mode" : "Encoder-decoder · cross-attention generation"}</strong>
          <span>Source attention is bidirectional and target attention is causal; the causal mask and layer-order surgery controls are disabled for this architecture. {c.arch_mode === "encoder" ? "Causal generation, teacher forcing and target-cache parity are unsupported and disabled." : "Cross-attention interventions (source span, scale, head ablation) are editable in the workbench."}</span>
        </div>
        <div style={{ height: 16 }} />
        <CrossWorkbench />
        <div style={{ height: 16 }} />
        <CompareWorkbench />
      </>
    );
  }
  const k = state!.knobs;
  const d = state!.default_knobs;
  const a = info?.arch || {};
  const caps = info?.model?.capabilities || {};
  const ropeSupported = a.supports_rope !== false && caps?.rope?.supported !== false;
  const gateSupported = a.supports_gate !== false && caps?.gate?.supported !== false;
  const ropeReason = String(a.rope_disabled_reason || caps?.rope?.detail || "this model uses learned absolute position embeddings; RoPE controls are disabled.");
  const gateReason = String(a.gate_disabled_reason || caps?.gate?.detail || "this model has a plain MLP with no gate projection; gate controls are disabled.");
  const headDim = Number(a.d_head) || null;
  const normKind = a.norm_kind === "layernorm" ? "LayerNorm" : "RMSNorm";
  const set = (patch: any) => act("/knobs", patch);
  return (
    <>
      <TabHead
        title="Surgery"
        sub="Alter how the forward pass runs—position encoding, norms, attention, activation, and layer order—without changing weights. Changes stay scoped to this private workspace."
        analogy="Like rewiring the engine while it runs — skipping cylinders, changing gears, or turning off safeguards."
      >
        <button className="btn" onClick={() => act("/knobs/reset")}>Reset all knobs</button>
      </TabHead>
      <ModelPicker />
      {info?.model?.untrained && (
        <div className="dbg-alert dbg-alert-warn" role="status" data-testid="surgery-untrained-label" style={{ marginTop: 12 }}>
          <strong>Untrained model</strong>
          <span>This active checkpoint was randomly initialized from scratch by the model builder and has not been trained. Structural surgery and context controls still run the real model; outputs are not meaningful language yet. Shape-changing requests route to the model builder to create fresh compatible weights.</span>
        </div>
      )}
      <div style={{ height: 16 }} />
      <SurgeryWorkbench mode="v1" />
      <div className="grid2">
        <Card title={ropeSupported ? "Position (RoPE)" : "Position (learned absolute table)"} info={ropeSupported ? "rope" : undefined}>
          {!ropeSupported && (
            <div className="dbg-alert dbg-alert-warn" role="status" data-testid="rope-disabled-reason">
              <strong>RoPE controls disabled</strong>
              <span>{ropeReason}</span>
            </div>
          )}
          <Slider disabled={!ropeSupported} label={ropeSupported ? `RoPE base θ (trained: ${d.rope_theta})` : "RoPE base θ (disabled)"} info="rope" value={ropeSupported ? k.rope_theta : 10000} min={10} max={10000000} log onCommit={(v) => set({ rope_theta: v })} format={(v) => v.toLocaleString()} />
          <Slider disabled={!ropeSupported} label={ropeSupported ? "position scale (positions ÷ this)" : "RoPE position scale (disabled)"} info="rope_frequency" value={ropeSupported ? k.rope_scale : 1} min={0.1} max={16} log onCommit={(v) => set({ rope_scale: v })} />
          <div className="row">
            <Switch disabled={!ropeSupported} checked={ropeSupported ? !!k.use_rope : false} onChange={(v) => set({ use_rope: v })} label={ropeSupported ? "use RoPE at all" : "use RoPE at all (disabled)"} />
            <Info term="rope" />
          </div>
          {ropeSupported ? (
            <Explain title="What these do">
              <p>The base θ sets the slowest rotation speed. A smaller base makes every pair spin faster, so distant tokens look further apart; a larger one does the opposite. <b>Position scale</b> divides positions, which is exactly the trick ("position interpolation") used to stretch a model to longer contexts.</p>
              <p>With RoPE turned off, the model has no idea of word order beyond what the causal mask implies. Ask it to repeat a sentence and see.</p>
            </Explain>
          ) : (
            <Explain title="Why these are disabled">
              <p>{ropeReason}</p>
              <p>This model adds a learned position vector <span className="mono">wpe[position]</span> to the token embedding before block 0 and has no rotary pairs on q/k. Use the Position workbench to inspect the learned position table lookup and finite context overflow.</p>
            </Explain>
          )}
        </Card>
        <Card title="Attention" info="attention">
          <Slider label={headDim ? `score scale (× 1/√${headDim})` : "score scale (× 1/√head size)"} info="attention_temperature" value={k.attn_scale} min={0.1} max={4} step={0.05} onCommit={(v) => set({ attn_scale: v })} />
          <div className="row">
            <Switch checked={k.causal} onChange={(v) => set({ causal: v })} label="causal mask (tokens can't see the future)" />
            <Info term="causal_mask" />
          </div>
          <Explain title="What these do">
            <p>Scores are divided by √(head size) so that softmax doesn't saturate. Scaling them up sharpens every head at once; scaling down blurs them. This is attention temperature for the whole model.</p>
            <p>Turning off the causal mask only matters when several tokens are processed together (a fresh prompt). Earlier tokens can then peek at later ones, which the model never saw in training. During one-token-at-a-time decoding there is no future to see.</p>
          </Explain>
        </Card>
        <Card title="Normalisation" info={normKind === "LayerNorm" ? undefined : "rmsnorm"}>
          <Slider label={`${normKind} ε (trained: ${d.rms_eps})`} info="epsilon" value={k.rms_eps} min={1e-8} max={10} log onCommit={(v) => set({ rms_eps: v })} format={(v) => v.toExponential(1)} />
          <div className="row">
            <Switch checked={k.layer_norms} onChange={(v) => set({ layer_norms: v })} label={`${normKind} inside layers`} />
            {normKind === "RMSNorm" && <Info term="rmsnorm" />}
          </div>
          <div className="row">
            <Switch checked={k.final_norm} onChange={(v) => set({ final_norm: v })} label={`final ${normKind}`} />
            {normKind === "RMSNorm" && <Info term="rmsnorm" />}
          </div>
          <Explain title="What these do">
            <p>{normKind === "LayerNorm" ? "LayerNorm subtracts the mean, divides by the root mean square (plus ε) and applies a learned gain and bias." : "RMSNorm divides each vector by its size (plus a small ε) before a block reads it."} A huge ε stops vectors from being normalised. Turning norms off entirely lets the residual's growing size leak straight into every block. Both usually break the model, which shows how much it relies on them.</p>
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
          {!gateSupported && (
            <>
              <div className="dbg-alert dbg-alert-warn" role="status" data-testid="gate-disabled-reason">
                <strong>Gate controls disabled</strong>
                <span>{gateReason}</span>
              </div>
              <div className="row">
                <Switch disabled checked={false} onChange={() => {}} label="gated MLP / gate_proj (disabled)" />
                <span className="faint">plain MLP: c_fc → GELU → c_proj</span>
              </div>
            </>
          )}
          <Slider label="logit scale (× unembedding)" info="logit_scale" value={k.unembed_scale} min={0.1} max={4} step={0.05} onCommit={(v) => set({ unembed_scale: v })} />
          <Explain title="What these do">
            <p>SiLU and GELU are smooth versions of ReLU that let small negative values through. Swapping one for ReLU is a mild change; identity removes the curve entirely{gateSupported ? ", so all that is left is the gate multiplying two straight-line projections" : ", so the MLP collapses into a single linear map"}.</p>
            <p>Scaling the logits is mathematically the same as dividing the temperature, but it happens inside the model, so it also changes what the logit lens and DLA report.</p>
          </Explain>
        </Card>
      </div>
      <div style={{ height: 16 }} />
      <Section id="context-length"><ContextWorkbench /></Section>
      {!state!.knobs.graph && <LayerOrder />}
      <div style={{ height: 16 }} />
      <CompareWorkbench />
    </>
  );
}
