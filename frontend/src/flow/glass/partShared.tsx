import React from "react";
import { useLab } from "../../store";
import { layerName } from "../layerOrder";
import { useJourney, type Journey } from "../journey/data";
import { visible } from "../journey/parts";
import { isPart } from "./moments";
import { xtcChoice } from "./out";
import { nextPart, parentOf, partById, partLabel, prevPart, type PartId } from "./parts";
import { layerKinds, weightsForLayer, type WeightsSummary } from "./weights";

export type ShapeRow = { label: React.ReactNode; shape: React.ReactNode; note?: React.ReactNode };
export type ShapesInfo = {
  rows: ShapeRow[];
  learned: React.ReactNode;
};

export const isByteOnly = (info: any): boolean => Boolean(info?.tokenizer?.byte_only);

export const modelDisplayName = (info: any): string | null => {
  const m = info?.model;
  const name = m?.provenance?.name ?? m?.builder?.name ?? m?.name ?? info?.arch?.name ?? null;
  return typeof name === "string" && name.trim() ? name.trim() : null;
};

export const cleanWord = (text: string) => {
  if (isPart(text)) return "part of a character";
  if (/^ +$/.test(text)) return text.length === 1 ? "space" : `${text.length} spaces`;
  const bare = text.replace(/^ +| +$/g, "");
  if (bare.length > 0) return visible(bare);
  return visible(text);
};

export const quotedWord = (text: string) => {
  if (isPart(text)) return "part of a character";
  if (/^ +$/.test(text)) return text.length === 1 ? "a space" : `${text.length} spaces`;
  return `“${cleanWord(text)}”`;
};

export const isBreak = (text: string) => /^[ \t]*[\r\n]+[ \t]*$/.test(text);
/** The first time a page names a token: “↵” means nothing to someone who has not met it. */
export const namedWord = (text: string) => `${quotedWord(text)}${isBreak(text) ? " (a line break)" : ""}`;

/** Bidirectional bar strip matching the flow-inside design (bars grow up for +, down for -). */
export function BidiStrip({
  values,
  scale,
  color = "var(--fi-ink)",
  label,
  className = "",
}: {
  values: number[];
  scale?: number;
  color?: string;
  label: string;
  className?: string;
}) {
  if (!values.length) {
    return (
      <span className={`fi-m fi-m-placeholder ${className}`} aria-hidden="true">
        <span className="fi-m-calm" />
      </span>
    );
  }
  const max = scale ?? Math.max(...values.map((v) => Math.abs(v)), 1e-9);
  const n = values.length;
  const w = n * 4;
  return (
    <span className={`fi-m ${className}`}>
      <svg className="fi-svg" viewBox={`0 0 ${w} 40`} preserveAspectRatio="none" role="img" aria-label={label}>
        <line x1="0" y1="20" x2={w} y2="20" stroke="var(--fi-edge)" strokeWidth="0.7" />
        {values.map((x, i) => {
          const h = Math.max(0.8, (Math.abs(x) / max) * 19);
          return (
            <rect
              key={i}
              x={i * 4}
              y={x >= 0 ? 20 - h : 20}
              width="2.4"
              height={h}
              fill={color}
            />
          );
        })}
      </svg>
    </span>
  );
}

/** Positive-only sparkline matching the flow-inside design tiles. */
export function UpBars({
  values,
  hotIndex = -1,
  label,
}: {
  values: number[];
  hotIndex?: number;
  label: string;
}) {
  if (!values.length) {
    return (
      <span className="fi-m fi-m-placeholder" aria-hidden="true">
        <span className="fi-m-calm" />
      </span>
    );
  }
  const max = Math.max(...values.map((v) => Math.max(0, v)), 1e-6);
  const w = values.length * 10;
  return (
    <span className="fi-m">
      <svg className="fi-svg" viewBox={`0 0 ${w} 40`} preserveAspectRatio="none" role="img" aria-label={label}>
        {values.map((v, i) => {
          const h = Math.max(1.5, (Math.max(0, v) / max) * 40);
          return (
            <rect
              key={i}
              x={i * 10}
              y={40 - h}
              width="7"
              height={h}
              rx="1.5"
              fill={i === hotIndex ? "var(--fi-spark)" : "var(--fi-line)"}
            />
          );
        })}
      </svg>
    </span>
  );
}

/** Compute live input/output shapes and exact learned-number counts for any part. */
export function shapesForPart(
  partId: PartId,
  j: Journey,
  arch: Record<string, any> | undefined,
  weights: WeightsSummary | null,
): ShapesInfo | null {
  const T = j.flow.tokens.length;
  const dModel = Number(arch?.d_model ?? j.dim);
  const nHeads = Number(arch?.n_heads ?? j.inside?.dims.heads ?? 0);
  const nKv = Number(arch?.n_kv_heads ?? j.inside?.dims.kv_heads ?? nHeads);
  const dHead = Number(arch?.d_head ?? j.inside?.dims.head_dim ?? (nHeads ? Math.round(dModel / nHeads) : 0));
  const dFf = Number(arch?.d_ff ?? j.inside?.mlp.width ?? 0);
  const vocab = Number(arch?.vocab ?? j.vocab);
  const nLayers = Number(arch?.n_layers ?? j.nLayers);
  const tied = Boolean(arch?.tied_embeddings);
  const gated = Boolean(arch?.supports_gate ?? (j.inside?.mlp.kind === "gated"));
  const normKind = arch?.norm_kind === "layernorm" ? "LayerNorm" : "RMSNorm";
  const layerNum = j.flow.layers[j.slot + 1]?.layer ?? j.slot;
  const lw = weightsForLayer(weights, layerNum);

  const count = (n: number | undefined, suffix = "") =>
    n !== undefined ? `${n.toLocaleString()} learned numbers${suffix}` : "Loading count…";

  switch (partId) {
    case "text":
      return {
        rows: [
          { label: "In", shape: "Plain text", note: "your messages and any system prompt" },
          { label: "Out", shape: "One text", note: `${T.toLocaleString()} tokens long${j.turns ? ", chat markers included" : ""}` },
        ],
        learned: "None: joining the text follows fixed rules.",
      };
    case "prompt":
      return null;
    case "template":
      return {
        rows: [
          { label: "In", shape: j.turns ? `${j.turns.length} turns` : "Your text", note: j.turns ? "each with a speaker and words" : "no turns are in use" },
          { label: "Out", shape: "One text", note: `${T.toLocaleString()} tokens long` },
        ],
        learned: "None: the template is a fixed rule. What the markers mean was learned by the model.",
      };
    case "openturn":
      return null;
    case "tokenizer":
      return {
        rows: [
          { label: "In", shape: "Text string" },
          { label: "Out", shape: `${T.toLocaleString()} token pieces`, note: `drawn from ${vocab.toLocaleString()} dictionary entries` },
        ],
        learned: "None in the model itself: the tokenizer’s list of merges was fixed before the model was trained.",
      };
    case "ids":
      return {
        rows: [
          { label: "In", shape: `${T.toLocaleString()} token pieces` },
          { label: "Out", shape: `${T.toLocaleString()} integer IDs`, note: `each between 0 and ${(vocab - 1).toLocaleString()}` },
        ],
        learned: "None: each token is looked up in a fixed list.",
      };
    case "embedding":
      return {
        rows: [
          { label: "In", shape: `${T.toLocaleString()} token IDs` },
          { label: "Table", shape: `${vocab.toLocaleString()} × ${dModel.toLocaleString()}`, note: "one row per vocabulary token" },
          { label: "Out", shape: `${T.toLocaleString()} × ${dModel.toLocaleString()}`, note: `${dModel} numbers per token` },
        ],
        learned: weights
          ? `${weights.embedding.toLocaleString()} learned numbers in the embedding table${tied ? " (shared with unembedding)" : ""}${weights.positions ? `, and ${weights.positions.toLocaleString()} in the table of places` : ""}.`
          : count(undefined),
      };
    case "stream":
      return {
        rows: [
          { label: "Shape", shape: `${T.toLocaleString()} × ${dModel.toLocaleString()}`, note: `${T} tokens × ${dModel} numbers wide` },
        ],
        learned: "None: these are results for this text, passed on from layer to layer.",
      };
    case "layers":
      return {
        rows: [
          { label: "In / Out", shape: `${T.toLocaleString()} × ${dModel.toLocaleString()}`, note: `same width across all ${nLayers} layers` },
          { label: "Depth", shape: `${nLayers} layers`, note: "each layer has learned numbers of its own" },
        ],
        learned: weights
          ? `${weights.layersTotal.toLocaleString()} learned numbers across all ${nLayers} layers${lw ? layerKinds(weights).length < 2 ? ` (${lw.total.toLocaleString()} per layer)` : ". They are not all alike: see Model facts" : ""}.`
          : count(undefined),
      };
    case "layer":
      return {
        rows: [
          { label: "In / Out", shape: `${T.toLocaleString()} × ${dModel.toLocaleString()}`, note: `the running notes going into and out of layer ${layerNum}` },
        ],
        learned: lw
          ? `${lw.total.toLocaleString()} learned numbers in layer ${layerNum} (${lw.attention.toLocaleString()} attention, ${lw.mlp.toLocaleString()} MLP, ${lw.norms.toLocaleString()} norms).`
          : count(undefined),
      };
    case "norm1":
      return {
        rows: [
          { label: "In / Out", shape: `${T.toLocaleString()} × ${dModel.toLocaleString()}`, note: `${normKind}, token by token` },
          { label: normKind === "LayerNorm" ? "Gain & bias" : "Gain vector", shape: normKind === "LayerNorm" ? `2 × ${dModel.toLocaleString()}` : `${dModel.toLocaleString()}` },
        ],
        learned: lw ? count(lw.norm1, ` in layer ${layerNum}’s norm before attention.`) : count(undefined),
      };
    case "norm2":
      return {
        rows: [
          { label: "In / Out", shape: `${T.toLocaleString()} × ${dModel.toLocaleString()}`, note: `${normKind}, token by token` },
          { label: normKind === "LayerNorm" ? "Gain & bias" : "Gain vector", shape: normKind === "LayerNorm" ? `2 × ${dModel.toLocaleString()}` : `${dModel.toLocaleString()}` },
        ],
        learned: lw ? count(lw.norm2, ` in layer ${layerNum}’s norm before the MLP.`) : count(undefined),
      };
    case "attention":
      return {
        rows: [
          { label: "In / Out", shape: `${T.toLocaleString()} × ${dModel.toLocaleString()}`, note: "tokens × numbers per token" },
          { label: "Heads", shape: `${nHeads} × ${dHead}`, note: `heads × numbers per query; ${nKv < nHeads ? `${nKv} sets of keys and values are shared` : "each has its own keys and values"}` },
        ],
        learned: lw
          ? `${lw.attention.toLocaleString()} learned numbers in layer ${layerNum}’s attention (Q, K, V and output tables).`
          : count(undefined),
      };
    case "qkv":
      return {
        rows: [
          { label: "Queries (Q)", shape: `${T} × ${nHeads} × ${dHead}`, note: `tokens × heads × numbers; made from ${dModel} per token` },
          { label: "Keys (K)", shape: `${T} × ${nKv} × ${dHead}`, note: `tokens × sets × numbers; made from ${dModel} per token` },
          { label: "Values (V)", shape: `${T} × ${nKv} × ${dHead}`, note: `tokens × sets × numbers; made from ${dModel} per token` },
        ],
        learned: lw
          ? `${lw.qkv.toLocaleString()} learned numbers in layer ${layerNum} (Q: ${lw.q.toLocaleString()}, K: ${lw.k.toLocaleString()}, V: ${lw.v.toLocaleString()}).`
          : count(undefined),
      };
    case "position":
      return {
        rows: [
          { label: "Queries turned", shape: `${T} × ${nHeads} × ${dHead}`, note: `tokens × heads × numbers, turned as ${Math.floor(dHead / 2)} pairs` },
          { label: "Keys turned", shape: `${T} × ${nKv} × ${dHead}`, note: "tokens × sets of keys × numbers; values are not turned" },
        ],
        learned: "None: the turns are fixed arithmetic (sine and cosine), set by each token’s place.",
      };
    case "scores":
      return {
        rows: [
          { label: "In", shape: `Q (${nHeads} × ${T} × ${dHead}) · K (${nKv} × ${T} × ${dHead})`, note: "heads × tokens × numbers" },
          { label: "Out", shape: `${nHeads} × ${T} × ${T}`, note: "heads × asking tokens × tokens looked at, one score each" },
        ],
        learned: "None: multiplying, adding up and dividing by √" + dHead + " is fixed arithmetic.",
      };
    case "mask":
      return {
        rows: [
          { label: "In / Out", shape: `${nHeads} × ${T} × ${T}`, note: "heads × asking tokens × tokens looked at; later ones set to −∞" },
        ],
        learned: "None: the triangle is a fixed rule, and so are hidden tokens and windows.",
      };
    case "softmax":
      return {
        rows: [
          { label: "In / Out", shape: `${nHeads} × ${T} × ${T}`, note: "heads × asking tokens × tokens looked at; each row adds up to 100%" },
        ],
        learned: "None: softmax is a fixed piece of arithmetic.",
      };
    case "sum":
      return {
        rows: [
          { label: "In", shape: `Shares (${nHeads} × ${T} × ${T}) × V (${nKv} × ${T} × ${dHead})`, note: "heads × tokens × tokens, and heads × tokens × numbers" },
          { label: "Out", shape: `${T} × ${nHeads} × ${dHead}`, note: "tokens × heads × numbers" },
        ],
        learned: "None: multiplying and adding up is fixed arithmetic.",
      };
    case "heads":
      return {
        rows: [
          { label: "Parallel heads", shape: `${nHeads} × ${dHead}`, note: `heads × numbers each; ${nKv} sets of keys and values` },
          { label: "Joined", shape: `${T} × ${nHeads * dHead}`, note: "tokens × numbers, all heads end to end" },
        ],
        learned: lw
          ? `Shared across the Q, K, V and output tables: ${lw.attention.toLocaleString()} learned numbers total in layer ${layerNum}’s attention.`
          : count(undefined),
      };
    case "map":
      return {
        rows: [
          { label: "Attention grid", shape: `${nHeads} × ${T} × ${T}`, note: "heads × asking tokens × tokens looked at" },
        ],
        learned: "None: the map is worked out afresh for every text.",
      };
    case "output":
      return {
        rows: [
          { label: "In", shape: `${T} × ${nHeads * dHead}`, note: `tokens × numbers, ${nHeads} heads joined end to end` },
          { label: <>Output table (W<sub>O</sub>)</>, shape: `${nHeads * dHead} × ${dModel}`, note: "numbers in × numbers out" },
          { label: "Out", shape: `${T} × ${dModel}`, note: "tokens × numbers, one update per token" },
        ],
        learned: lw ? <>{lw.o.toLocaleString()} learned numbers in layer {layerNum}’s output table (W<sub>O</sub>).</> : count(undefined),
      };
    case "add1":
    case "add2":
      return {
        rows: [
          { label: "In", shape: `Stream (${T} × ${dModel}) + Update (${T} × ${dModel})` },
          { label: "Out", shape: `${T} × ${dModel}` },
        ],
        learned: "None: it is a plain addition, number by number.",
      };
    case "mlp":
      return {
        rows: [
          { label: "In / Out", shape: `${T} × ${dModel}`, note: "each token on its own" },
          { label: "Hidden width", shape: `${dFf.toLocaleString()} neurons`, note: gated ? "with a gate" : "no gate" },
        ],
        learned: lw ? count(lw.mlp, ` in layer ${layerNum}’s MLP.`) : count(undefined),
      };
    case "widen":
      return {
        rows: [
          { label: "In", shape: `${T} × ${dModel}`, note: "tokens × numbers per token" },
          { label: "Out", shape: `${gated ? "2 × " : ""}${T} × ${dFf.toLocaleString()}`, note: `${gated ? "gate and content, " : ""}tokens × neurons; ${Number((dFf / Math.max(1, dModel)).toFixed(2))} times as wide` },
        ],
        learned: !lw ? count(undefined)
          : gated && lw.gate && lw.up
            ? <>{count(lw.gate + lw.up, ` in layer ${layerNum}`)}: {lw.gate.toLocaleString()} in the gate table (W<sub>gate</sub>) and {lw.up.toLocaleString()} in the content table (W<sub>up</sub>).</>
            : count(lw.up || lw.mlp, ` in layer ${layerNum}’s widen table.`),
      };
    case "gate":
      return {
        rows: [
          { label: "In", shape: `${gated ? "2 × " : ""}${T} × ${dFf.toLocaleString()}`, note: gated ? "gate and content, tokens × neurons" : "tokens × neurons" },
          { label: "Out", shape: `${T} × ${dFf.toLocaleString()}`, note: "tokens × neurons, one result each" },
        ],
        learned: gated
          ? <>None in this step: the curve and the multiplication are fixed arithmetic. The gate itself was made by the gate table{lw?.gate ? <>, whose {lw.gate.toLocaleString()} learned numbers are counted under Widen</> : ""}.</>
          : "None: the curve is fixed arithmetic, and this model has no gate table.",
      };
    case "neurons":
      return {
        rows: [
          { label: "Active width", shape: `${T} × ${dFf.toLocaleString()}`, note: `${dFf.toLocaleString()} neurons per token` },
        ],
        learned: "None of its own: what a neuron answers follows from the widen and gate tables.",
      };
    case "narrow":
      return {
        rows: [
          { label: "In", shape: `${T} × ${dFf.toLocaleString()}`, note: "tokens × neurons" },
          { label: "Out", shape: `${T} × ${dModel}`, note: "tokens × numbers, as wide as the stream again" },
        ],
        learned: lw ? count(lw.down, ` in layer ${layerNum}’s narrow (down) table.`) : count(undefined),
      };
    case "finalnorm":
      return {
        rows: [
          { label: "In / Out", shape: `${dModel.toLocaleString()}`, note: "numbers in the last token’s list" },
        ],
        learned: weights ? count(weights.finalNorm, " in the final norm.") : count(undefined),
      };
    case "unembedding":
      return {
        rows: [
          { label: "In", shape: `${dModel.toLocaleString()}`, note: "numbers in the last token’s list" },
          { label: "Table", shape: `${vocab.toLocaleString()} × ${dModel.toLocaleString()}` },
          { label: "Out", shape: `${vocab.toLocaleString()} scores`, note: "one for every token, also called logits" },
        ],
        learned: weights
          ? tied
            ? `Shares the embedding table’s ${weights.embedding.toLocaleString()} learned numbers, so nothing is added here.`
            : `${weights.output.toLocaleString()} learned numbers in the output table.`
          : count(undefined),
      };
    case "probabilities":
      return {
        rows: [
          { label: "In", shape: `${vocab.toLocaleString()} logits` },
          { label: "Out", shape: `${vocab.toLocaleString()} chances`, note: "none below zero, 100% together" },
        ],
        learned: "None: softmax is a fixed piece of arithmetic.",
      };
    case "sampling":
      return {
        rows: [
          { label: "In", shape: `${vocab.toLocaleString()} scores`, note: "one for every token in the dictionary" },
          { label: "Out", shape: `${vocab.toLocaleString()} chances`, note: `${j.preview.alive.toLocaleString()} of them above zero` },
        ],
        learned: `None: every setting is a rule that you choose.${xtcChoice(j) ? " XTC also uses a random number." : ""}`,
      };
    case "draw":
      return {
        rows: [
          { label: "In", shape: `${vocab.toLocaleString()} chances`, note: j.preview.greedy ? "no random number in greedy mode" : "and one random number between 0 and 1" },
          { label: "Out", shape: "1 token ID", note: "the next piece of text" },
        ],
        learned: j.preview.greedy ? "None: greedy mode simply takes the best token." : `None: chance decides here${xtcChoice(j) ? ", and with your settings also in XTC before it" : ", and nowhere else"}.`,
      };
    case "next":
      return {
        rows: [
          { label: "In", shape: `${T.toLocaleString()} tokens + 1 new` },
          { label: "Out", shape: `${(T + 1).toLocaleString()} tokens`, note: "the text for the next round" },
        ],
        learned: "None: the new token is put at the end, that is all.",
      };
    case "loop":
      return {
        rows: [
          { label: "Each round", shape: "1 new token", note: `through ${nLayers} layers` },
          { label: "Out", shape: "1 token", note: "which goes in again" },
        ],
        learned: "None of its own. Every round uses the same learned numbers, and none of them change.",
      };
    case "stopping":
      return null;
    case "cache":
      return {
        rows: [
          { label: "Kept per layer", shape: `2 × ${T} × ${nKv} × ${dHead}`, note: "keys and values, tokens, sets, numbers" },
          { label: "Whole model", shape: `${nLayers} × that`, note: "one store for every layer" },
        ],
        learned: "None: these are results for this text, not something the model has learned.",
      };
    default:
      return null;
  }
}

export function ShapesSection({ shapes }: { shapes: ShapesInfo }) {
  return (
    <details>
      <summary>Shapes and learned numbers</summary>
      <div className="fi-sec-body">
        <div className="fi-shapes">
          {shapes.rows.map((r, i) => (
            <div key={i} className="fi-shape-item">
              <small>{r.label}</small>
              <strong>{r.shape}</strong>
              {r.note && <span>{r.note}</span>}
            </div>
          ))}
        </div>
        <p>
          <strong>Learned numbers:</strong> {shapes.learned}
        </p>
      </div>
    </details>
  );
}

export function SeeAlsoSection({ partId, onOpen }: { partId: PartId; onOpen: (id: PartId) => void }) {
  const j = useJourney();
  const setTab = useLab((s) => s.setTab);
  const layerNum = layerName(j.flow.layers, j.slot);
  const part = partById[partId];
  const prev = prevPart(partId);
  const next = nextPart(partId);
  const parent = parentOf(partId);

  const neighbours: PartId[] = [];
  if (prev && prev !== "transformer") neighbours.push(prev);
  if (next) neighbours.push(next);
  if (parent && parent !== "transformer" && !neighbours.includes(parent)) neighbours.push(parent);
  const explore = part.explore ?? [];

  if (!neighbours.length && !explore.length) return null;

  return (
    <details>
      <summary>See also</summary>
      <div className="fi-sec-body">
        {neighbours.length > 0 && (
          <div className="fi-links">
            {neighbours.map((nid) => (
              <button key={nid} type="button" className="fi-pill-link" onClick={() => onOpen(nid)}>
                {partLabel(nid, layerNum)} ›
              </button>
            ))}
          </div>
        )}
        {explore.length > 0 && (
          <div className="fi-links">
            {explore.map((e) => (
              <button key={e.tab} type="button" className="fi-pill-link tool" onClick={() => setTab(e.tab)}>
                {e.group} › {e.label}
              </button>
            ))}
          </div>
        )}
      </div>
    </details>
  );
}
