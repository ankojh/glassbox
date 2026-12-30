import { useEffect, useState } from "react";
import { useLab } from "../store";
import { Card, Explain, Slider, Switch, TabHead } from "../components/ui";
import { BeforeAfter, cacheEditsLost } from "../components/BeforeAfter";
import { Info } from "../components/Info";
import { SurgeryWorkbench } from "../surgery/SurgeryWorkbench";
import { ContextWorkbench } from "../context/ContextWorkbench";
import { CrossWorkbench } from "../cross/CrossWorkbench";
import { StateWorkbench } from "../state/StateWorkbench";
import { layerPresets, useModelShape, type ModelShape } from "../model/shape";
import { Fold, Page } from "../shell/Page";
import { openSection } from "../shell/sections";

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

type Knobs = Record<string, any>;
const KNOB_NAMES: Record<string, string> = {
  use_rope: "word order", rope_theta: "position base θ", rope_scale: "position scale", rms_eps: "norm ε", layer_norms: "norms inside layers",
  final_norm: "final norm", attn_scale: "attention score scale", causal: "causal mask", act_fn: "MLP activation", mlp_formula: "MLP formula",
  unembed_scale: "logit scale", embed_scale: "embedding scale", layer_order: "layer order", graph: "layer graph", layer_windows: "layer windows",
  moe_top_k: "experts per token", moe_capacity_factor: "expert capacity", moe_forced_expert: "forced expert", moe_aux_weight: "router loss weight",
  moe_router_coefficients: "router coefficients", moe_overflow_policy: "expert overflow", moe_renormalize: "expert renormalising",
};
const TURNED_OFF = new Set(["use_rope", "layer_norms", "final_norm", "causal"]);

/** What “Put every switch back” would undo, in words. */
export function changedSwitches(k: Knobs, d: Knobs): string[] {
  const same = (a: unknown, b: unknown) => JSON.stringify(a ?? null) === JSON.stringify(b ?? null);
  return [...new Set([...Object.keys(d), ...Object.keys(k)])].filter((key) => !same(k[key], d[key]))
    .map((key) => `${KNOB_NAMES[key] ?? key.replaceAll("_", " ")} ${TURNED_OFF.has(key) && k[key] === false ? "off" : "changed"}`);
}

/** One switch that shows a clear change on any text and is undone by the same button. */
export function firstSwitch(m: Pick<ModelShape, "rope" | "layers">, k: Knobs, d: Knobs): { off: boolean; label: string; back: string; why: string; patch: Knobs } {
  if (m.rope) {
    return k.use_rope === false
      ? { off: true, label: "Switch off word order", back: "Switch word order back on", why: "", patch: { use_rope: d.use_rope ?? true } }
      : { off: false, label: "Switch off word order", back: "Switch word order back on", why: "The model will no longer be told where each token stands in your text.", patch: { use_rope: false } };
  }
  const L = m.layers ?? 1;
  if (L > 1) {
    const cut = Array.from({ length: L - 1 }, (_, i) => i);
    return JSON.stringify(k.layer_order) === JSON.stringify(cut)
      ? { off: true, label: "Skip the last layer", back: "Put the last layer back", why: "", patch: { layer_order: null } }
      : { off: false, label: "Skip the last layer", back: "Put the last layer back", why: `The model will stop after ${L - 1} of its ${L} layers.`, patch: { layer_order: cut } };
  }
  return k.final_norm === false
    ? { off: true, label: "Switch off the final norm", back: "Switch the final norm back on", why: "", patch: { final_norm: d.final_norm ?? true } }
    : { off: false, label: "Switch off the final norm", back: "Switch the final norm back on", why: "The model’s last numbers will be scored without being brought to a normal size first.", patch: { final_norm: false } };
}

function SurgeryNext() {
  const state = useLab((s) => s.state)!;
  const act = useLab((s) => s.act);
  const m = useModelShape();
  const [busy, setBusy] = useState(false);
  const first = firstSwitch(m, state.knobs, state.default_knobs);
  const changed = changedSwitches(state.knobs, state.default_knobs);
  // aria-disabled, not disabled: a keyboard user keeps their place on the button while it works.
  const send = async (path: string, body?: any) => { if (busy) return; setBusy(true); try { await act(path, body); } catch { /* the app shows it */ } finally { setBusy(false); } };
  return (
    <>
      <button type="button" className="btn primary" data-testid="surgery-first" aria-disabled={busy || undefined} onClick={() => void send("/knobs", first.patch)}>
        {first.off ? first.back : first.label}
      </button>
      <button type="button" className="btn" data-testid="surgery-reset" aria-disabled={busy || !changed.length || undefined} onClick={() => { if (changed.length) void send("/knobs/reset"); }}>Put every switch back</button>
      <span className="wt-note faint" role="status">
        {changed.length ? `Changed: ${changed.join(", ")}. “Put every switch back” undoes ${changed.length === 1 ? "this" : "all of these"}. Your text, weights and other edits stay.` : `${first.why} You can switch it back.`}{cacheEditsLost(state)}
      </span>
    </>
  );
}

/** Both live in Overview, so this page links there. */
function ModelLinks() {
  return (
    <div className="row page-links">
      <button type="button" className="btn sm ghost" onClick={() => openSection("choose-model")}>Choose another model →</button>
      <button type="button" className="btn sm ghost" onClick={() => openSection("compare-models")}>Compare two models →</button>
    </div>
  );
}

export function Surgery() {
  const { state, info, act } = useLab();
  if (info?.arch?.state?.enabled) {
    const s = info.arch.state;
    return (
      <>
        <TabHead
          title="Surgery"
          sub="Change how the loaded state-space model (SSM) remembers: edit its decay or its memory cells in the workbench below. The switches for attention and layer order are off for this model."
          analogy="Like changing how quickly someone’s notes fade."
        />
        <ModelLinks />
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
            {" "}Switches for attention, KV cache, cross-attention and layer order do not work on this kind of model.
          </span>
        </div>
        <div style={{ height: 16 }} />
        <StateWorkbench />
      </>
    );
  }
  if (info?.arch?.cross?.enabled) {
    const c = info.arch.cross;
    return (
      <>
        <TabHead
          title="Surgery"
          sub="In the workbench below, hide part of the source text, scale how strongly the model looks at it (cross-attention), switch off heads, or change the caches. The masks of this kind of model are fixed."
          analogy="Like changing the bridge between two rooms while the rooms stay as they are."
        />
        <ModelLinks />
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
    <Page
      tab="surgery"
      sentence="Switch a part off and see what breaks."
      picture={(
        <>
          {info?.model?.untrained && (
            <div className="dbg-alert dbg-alert-warn" role="status" data-testid="surgery-untrained-label">
              <strong>Untrained model</strong>
              <span>Its numbers are random, so its words mean nothing yet. Look at how far the chances move.</span>
            </div>
          )}
          <BeforeAfter of="knobs" hasText={!!state!.tokens.length} same="Every switch is still as the model came." />
        </>
      )}
      next={<SurgeryNext />}
    >
      <Fold id="surgery-positions" hint={ropeSupported ? "rotary position embedding (RoPE)" : "learned position table"}>
        <p className="faint">Your changes are like rewiring an engine while it runs. The learned weights stay the same, and only your own workspace changes.</p>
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
      </Fold>
      <Fold id="surgery-attention" hint="causal mask and score scale">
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
      </Fold>
      <Fold id="surgery-norms" hint={normKind}>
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
      </Fold>
      <Fold id="surgery-mlp" hint="activation function and logit scale">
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
      </Fold>
      <Fold id="surgery-order" hint="layer order, and every setting of every layer">
        {info?.model?.untrained && <p className="faint">This active checkpoint was randomly initialized from scratch by the model builder and has not been trained. Structural surgery and context controls still run the real model; outputs are not meaningful language yet. Shape-changing requests route to the model builder to create fresh compatible weights.</p>}
        {state!.knobs.graph
          ? <p className="faint">A custom layer graph is running, so the simple layer list is hidden. Put every switch back, or undo the graph below, to get it back.</p>
          : <LayerOrder />}
        <SurgeryWorkbench mode="v1" />
      </Fold>
      <Fold id="context-length" hint="sliding windows, chunks and what each token can still see">
        <ContextWorkbench />
      </Fold>
      <ModelLinks />
    </Page>
  );
}
