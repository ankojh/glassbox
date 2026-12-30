import React from "react";
import { useLab, type TabId } from "../../store";
import { useJourney } from "../journey/data";
import { curveOf } from "./mlpShared";
import { xtcChoice } from "./out";
import { layerKinds, nameLayers, type LayerWeights, type WeightsSummary } from "./weights";

const fmtPct = (part: number, total: number) => {
  if (!total || part <= 0) return "0%";
  const p = (part / total) * 100;
  return p < 0.1 ? "<0.1%" : p < 10 ? `${p.toFixed(1)}%` : `${Math.round(p)}%`;
};

/** The learned numbers of each layer. Layers that are built alike share one line. */
export function LayerCounts({ weights, gated, normKind }: { weights: WeightsSummary; gated: boolean; normKind: string }) {
  const kinds = layerKinds(weights), n = (x: number) => <strong>{x.toLocaleString()}</strong>;
  const inside = (l: LayerWeights) => (
    <>
      {n(l.attention)} in Attention (queries, keys, values and output table), {n(l.mlp)} in the MLP (
      {l.experts > 0 ? (
        <>
          a <strong>mixture of experts</strong>: {l.expertNumbers.toLocaleString()} in {l.experts} smaller MLPs, the experts
          {l.shared > 0 && <>, {l.shared.toLocaleString()} in one that every token uses</>}
          {l.router > 0 && <>, and {l.router.toLocaleString()} in the router that picks the experts for each token</>}
        </>
      ) : gated ? "gate, widen and narrow tables" : "widen and narrow tables"}
      ), and {n(l.norms)} in its two {normKind} steps{l.other > 0 && <>. {n(l.other)} more belong to neither</>}.
    </>
  );
  if (kinds.length === 1) {
    const { each, layers } = kinds[0];
    return <p>{layers.length > 1 ? <>Each of the {layers.length} layers</> : "The only layer"} holds {n(each.total)} learned numbers: {inside(each)}</p>;
  }
  return (
    <>
      <p>The layers are not all alike, so here is each kind:</p>
      <ul>
        {kinds.map(({ each, layers }) => (
          <li key={layers[0]}><b>{nameLayers(layers)}</b>: {n(each.total)} learned numbers{layers.length > 1 && " each"}. {inside(each)}</li>
        ))}
      </ul>
    </>
  );
}

export function ModelFacts({
  weights,
  loading,
}: {
  weights: WeightsSummary | null;
  loading: boolean;
}) {
  const j = useJourney();
  const info = useLab((s) => s.info);
  const setTab = useLab((s) => s.setTab);
  const arch = info?.arch ?? {};

  const nLayers = Number(arch.n_layers ?? j.nLayers);
  const dModel = Number(arch.d_model ?? j.dim);
  const nHeads = Number(arch.n_heads ?? j.inside?.dims.heads ?? 0);
  const nKvHeads = Number(arch.n_kv_heads ?? j.inside?.dims.kv_heads ?? nHeads);
  const dHead = Number(arch.d_head ?? j.inside?.dims.head_dim ?? (nHeads ? Math.round(dModel / nHeads) : 0));
  const dFf = Number(arch.d_ff ?? j.inside?.mlp.width ?? 0);
  const vocab = Number(arch.vocab ?? j.vocab);
  const maxCtx = Number(arch.effective_context_limit ?? arch.max_position_embeddings ?? 0);
  const tied = Boolean(arch.tied_embeddings);
  const gated = Boolean(arch.supports_gate ?? (j.inside?.mlp.kind === "gated"));
  const normKind = arch.norm_kind === "layernorm" ? "LayerNorm" : arch.norm_kind ? "RMSNorm" : "Normalisation";
  const curve = curveOf(j.model.activation), activation = curve.name;
  const ropeOn = Boolean(arch.supports_rope ?? arch.position_scheme === "rope");
  const ropeTheta = arch.rope_theta ? Number(arch.rope_theta) : null;
  const familyRaw = arch.family ? String(arch.family) : null;
  const familyName = familyRaw
    ? ({ gpt2: "GPT-2", llama: "Llama", qwen2: "Qwen2", mistral: "Mistral" }[familyRaw.toLowerCase()] ??
       `${familyRaw.charAt(0).toUpperCase()}${familyRaw.slice(1)}`)
    : null;
  const variantDesc = arch.variant?.description ? String(arch.variant.description) : null;
  const slidingWindow = arch.variant?.local_mask?.sliding_window ? Number(arch.variant.local_mask.sliding_window) : null;

  const kinds = layerKinds(weights);
  const expertLayers = kinds.filter((k) => k.each.experts > 0).flatMap((k) => k.layers).sort((a, b) => a - b);
  const alike = weights ? kinds.length < 2 : !arch.variant?.moe;

  const segments = weights
    ? [
        { key: "mlp", label: expertLayers.length ? "MLP, with its experts" : "MLP", count: weights.allMlp, cls: "fi-seg-mlp" },
        {
          key: "emb",
          label: tied ? "Embedding (shared with output)" : "Embedding",
          count: weights.embedding,
          cls: "fi-seg-emb",
        },
        { key: "place", label: "Table of places", count: weights.positions, cls: "fi-seg-out" },
        { key: "attn", label: "Attention", count: weights.allAttention, cls: "fi-seg-attn" },
        ...(weights.output > 0 ? [{ key: "out", label: "Output table", count: weights.output, cls: "fi-seg-out" }] : []),
        { key: "norm", label: "Norms", count: weights.allNorms, cls: "fi-seg-norm" },
        ...(weights.other > 0 ? [{ key: "other", label: "Other", count: weights.other, cls: "fi-seg-norm" }] : []),
      ].filter((s) => s.count > 0)
    : [];

  const openTab = (tab: TabId) => setTab(tab);

  return (
    <>
      {/* At most two short plain sentences above the bar */}
      <p className="fi-lede">
        <strong>Decoder-only transformer</strong>
        {familyName ? ` (${familyName} family)` : ""}. It reads your text and gives each of the{" "}
        <strong>{vocab.toLocaleString()}</strong> tokens it knows a chance to come next.
        {weights ? ` ${weights.total.toLocaleString()} learned numbers do that work.` : ""}
      </p>

      {/* The single proportional bar of where all learned numbers sit */}
      <div className="fi-model-bar-wrap">
        <span className="fi-cap">
          {weights
            ? `Where all ${weights.total.toLocaleString()} learned numbers (parameters, or weights) sit`
            : loading
              ? "Loading exact learned-number counts…"
              : "Learned-number breakdown"}
        </span>
        {weights && segments.length > 0 && (
          <>
            <div
              className="fi-model-bar"
              role="img"
              aria-label={`Learned numbers breakdown: ${segments.map((s) => `${s.label} ${fmtPct(s.count, weights.total)}`).join(", ")}`}
            >
              {segments
                .filter((s) => s.count / weights.total >= 0.005)
                .map((s) => (
                  <span
                    key={s.key}
                    className={`fi-seg ${s.cls}`}
                    style={{ flexGrow: s.count, flexBasis: `${(s.count / weights.total) * 100}%` }}
                    title={`${s.label}: ${s.count.toLocaleString()} (${fmtPct(s.count, weights.total)})`}
                  />
                ))}
            </div>
            <div className="fi-legend">
              {segments.map((s) => (
                <span key={s.key} className="fi-legend-item">
                  <i className={`fi-swatch ${s.cls}`} aria-hidden="true" />
                  <span>
                    <b>{s.label}</b> · {s.count.toLocaleString()} ({fmtPct(s.count, weights.total)})
                  </span>
                </span>
              ))}
            </div>
          </>
        )}
      </div>

      {/* Every size, always saying what the number counts */}
      <div className="fi-facts-grid">
        <div className="fi-fact">
          <small>Layers</small>
          <strong>{nLayers.toLocaleString()}</strong>
          <span>
            one after another{alike ? ", all built the same way" : ", not all built the same way"}
            {weights ? ` (${weights.layersTotal.toLocaleString()} learned numbers together)` : ""}
          </span>
        </div>
        <div className="fi-fact">
          <small>Width</small>
          <strong>{dModel.toLocaleString()}</strong>
          <span>numbers in each token’s running notes (the residual stream), in every layer</span>
        </div>
        <div className="fi-fact">
          <small>Query heads</small>
          <strong>{nHeads.toLocaleString()}</strong>
          <span>searches that attention runs side by side in each layer</span>
        </div>
        <div className="fi-fact">
          <small>Key / value heads</small>
          <strong>{nKvHeads.toLocaleString()}</strong>
          <span>
            {nKvHeads < nHeads && nKvHeads > 0
              ? `sets of labels and offers, each shared by ${Math.round(nHeads / nKvHeads)} query heads. Sharing saves memory (grouped-query attention)`
              : "every query head has its own keys and values"}
          </span>
        </div>
        <div className="fi-fact">
          <small>Numbers per head</small>
          <strong>{dHead.toLocaleString()}</strong>
          <span>numbers in each head’s query, key and value</span>
        </div>
        <div className="fi-fact">
          <small>MLP neurons</small>
          <strong>{dFf.toLocaleString()}</strong>
          <span>
            {gated ? `in each layer. A learned gate opens each one like a dimmer (${curve.gated ? curve.gated + ", " : ""}with the ${activation} curve)` : `in each layer, with the ${activation} curve`}
            {expertLayers.length > 0 && `. ${nameLayers(expertLayers)} ${expertLayers.length === 1 ? "has" : "have"} experts instead, which are smaller MLPs`}
          </span>
        </div>
        <div className="fi-fact">
          <small>Vocabulary</small>
          <strong>{vocab.toLocaleString()}</strong>
          <span>
            tokens in its dictionary ({tied ? "one table for the way in and the way out" : "one table for the way in, another for the way out"})
          </span>
        </div>
        <div className="fi-fact">
          <small>Longest text</small>
          <strong>{maxCtx ? `${maxCtx.toLocaleString()} tokens` : "Not reported"}</strong>
          <span>
            {maxCtx
              ? `${j.flow.tokens.length.toLocaleString()} used now (${Math.min(100, (j.flow.tokens.length / maxCtx) * 100).toFixed(1)}% full)`
              : `${j.flow.tokens.length.toLocaleString()} tokens in the current text`}
            {slidingWindow ? ` · each token looks back at most ${slidingWindow.toLocaleString()} (sliding window)` : ""}
          </span>
        </div>
        <div className="fi-fact">
          <small>Position &amp; norm</small>
          <strong>{ropeOn ? "RoPE" : arch.position_scheme === "learned_absolute_table" ? "Learned positions" : arch.position_scheme ?? "Learned positions"} · {normKind}</strong>
          <span>
            {ropeOn
              ? `RoPE turns lists by their place in the text. ${normKind} evens the numbers out before each half of a layer`
              : `A learned table marks each place at the start. ${normKind} evens the numbers out before each half of a layer`}
          </span>
        </div>
      </div>

      {/* Collapsible explanations */}
      <div className="fi-sections">
        <details open>
          <summary>Where do the learned numbers come from?</summary>
          <div className="fi-sec-body">
            <p>
              All <strong>{weights ? weights.total.toLocaleString() : "the model’s"} learned numbers</strong> (parameters, or
              weights) started as random values. In training, the model read a huge amount of text and guessed the next token at every
              place. Each time it was measured how wrong the guess was, and every number was nudged a little to make it less wrong. This
              is called gradient descent.
            </p>
            <p>
              <strong>While you chat here, none of those learned numbers change.</strong> Every reply is worked
              out with the same stored numbers. They change only if you edit weights or run a training step under Tinker.
            </p>
          </div>
        </details>

        <details>
          <summary>How a decoder-only transformer differs</summary>
          <div className="fi-sec-body">
            <p>
              <strong>Decoder-only</strong> means that every token can look only at itself and earlier ones, and that text is written one
              token at a time{variantDesc ? ` (${variantDesc})` : ""}. <strong>Encoder</strong> models such as BERT read a whole sentence in
              both directions, to sort texts or fill in blanks. <strong>Encoder–decoder</strong> models have both halves, for tasks like
              translation.
            </p>
            {ropeOn && ropeTheta && (
              <p>
                The place of a token is marked with <strong>RoPE</strong> (rotary position embedding, base θ ={" "}
                {ropeTheta.toLocaleString()}). <strong>{normKind}</strong> comes before attention and before the MLP.
              </p>
            )}
          </div>
        </details>

        {kinds.length > 0 && weights && (
          <details>
            <summary>Per-layer learned numbers</summary>
            <div className="fi-sec-body">
              <LayerCounts weights={weights} gated={gated} normKind={normKind} />
              <p>
                Outside the layers: <strong>{weights.embedding.toLocaleString()}</strong> in the embedding table
                {tied ? " (reused for unembedding)" : `, ${weights.output.toLocaleString()} in the separate output table`}{weights.positions > 0 && `, ${weights.positions.toLocaleString()} in the table of places`}, and{" "}
                <strong>{weights.finalNorm.toLocaleString()}</strong> in the final {normKind}.
              </p>
            </div>
          </details>
        )}

        <details>
          <summary>Which parts use learned numbers, fixed arithmetic, or chance?</summary>
          <div className="fi-sec-body">
            <p>
              <strong>Arithmetic with learned numbers:</strong> the embedding table{!ropeOn ? ", learned position table" : ""},{" "}
              norms ({normKind === "LayerNorm" ? "gain and bias" : "gain"}), the query, key, value and
              output tables in attention, the {gated ? "widen, gate and narrow" : "widen and narrow"} tables in the MLP{expertLayers.length > 0 && " (and in its experts, with the router that picks them)"}, and unembedding.
            </p>
            <p>
              <strong>Fixed arithmetic (no learned numbers):</strong> {ropeOn ? "the turns that mark position (RoPE), " : ""}the scores in
              attention, the causal mask, softmax, the weighted sum, both additions, and your {xtcChoice(j) ? "other " : ""}sampling settings.
            </p>
            <p>
              <strong>Chance:</strong>{" "}
              {j.preview.greedy
                ? "none now, because greedy mode always takes the best token."
                : xtcChoice(j)
                  ? "two steps with your settings. XTC uses a random number to decide whether the most obvious tokens are dropped, and then comes the draw at the very end. Greedy mode removes both."
                  : "only the draw, at the very end. Greedy mode removes even that."}
            </p>
          </div>
        </details>

        <details>
          <summary>See also</summary>
          <div className="fi-sec-body">
            <div className="fi-links">
              <button type="button" className="fi-pill-link tool" onClick={() => openTab("overview")}>
                Explore › Overview
              </button>
              <button type="button" className="fi-pill-link tool" onClick={() => openTab("weights")}>
                Tinker › Weights
              </button>
              <button type="button" className="fi-pill-link tool" onClick={() => openTab("training")}>
                Tinker › Training
              </button>
              <button type="button" className="fi-pill-link tool" onClick={() => openTab("surgery")}>
                Tinker › Surgery
              </button>
            </div>
          </div>
        </details>
      </div>
    </>
  );
}
