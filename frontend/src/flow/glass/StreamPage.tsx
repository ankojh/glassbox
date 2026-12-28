import React, { useMemo, useState } from "react";
import { useDetail } from "./attnShared";
import { decode, type Enc } from "../../api";
import { fmt } from "../../lib/color";
import { useLab } from "../../store";
import { layerName } from "../layerOrder";
import { useJourney } from "../journey/data";
import { Note, Tok } from "../journey/parts";
import { stepById } from "../journey/steps";
import { tokenCaption } from "../narratorScript";
import type { PartId } from "./parts";
import { SeeAlsoSection, ShapesSection, cleanWord, quotedWord, shapesForPart, namedWord } from "./partShared";
import type { WeightsSummary } from "./weights";

type NormsPayload = {
  order: number[];
  resid: Enc;
  resid_pre: Enc;
  attn: Enc;
  mlp: Enc;
  embed: number[];
};

/** Residual stream screen: one column per token, stream strength after every layer, attention vs MLP added per layer. */
export function StreamPage({
  onOpen,
  weights,
}: {
  onOpen: (id: PartId) => void;
  weights: WeightsSummary | null;
}) {
  const j = useJourney();
  const arch = useLab((s) => s.info?.arch);
  const { data: norms, error: normsErr } = useDetail<NormsPayload>("/norms", {});
  const [pickedTok, setPickedTok] = useState<number | null>(null);

  const T = j.flow.tokens.length;
  const tokIdx = pickedTok !== null && pickedTok >= 0 && pickedTok < T ? pickedTok : j.flow.pos;
  const chosenTok = j.flow.tokens[tokIdx] ?? j.last;
  const shapes = shapesForPart("stream", j, arch, weights);
  const streamStep = stepById.stream;
  const streamPlain = typeof streamStep.plain === "function" ? streamStep.plain(j) : streamStep.plain;
  const streamMaths = typeof streamStep.maths === "function" ? streamStep.maths(j) : streamStep.maths;

  // Decode per-layer series for the chosen token.
  const series = useMemo(() => {
    const order = norms?.order ?? j.flow.layers.slice(1).map((l) => l.layer);
    const L = order.length;
    const residDec = decode(norms?.resid);
    const attnDec = decode(norms?.attn);
    const mlpDec = decode(norms?.mlp);
    const embedNorm = norms?.embed?.[tokIdx] ?? j.flow.embeddings.norms[tokIdx] ?? 0;

    if (residDec && attnDec && mlpDec && residDec.shape[0] === L && residDec.shape[1] === T) {
      const resid: number[] = [];
      const attn: number[] = [];
      const mlp: number[] = [];
      for (let s = 0; s < L; s++) {
        const idx = s * T + tokIdx;
        resid.push(residDec.data[idx] ?? 0);
        attn.push(attnDec.data[idx] ?? 0);
        mlp.push(mlpDec.data[idx] ?? 0);
      }
      return { ready: true, order, embedNorm, resid, attn, mlp };
    }

    if (tokIdx === j.flow.pos) {
      const attn = j.flow.layers.slice(1).map((l) => l.attn_norm ?? 0);
      const mlp = j.flow.layers.slice(1).map((l) => l.mlp_norm ?? 0);
      return { ready: false, order, embedNorm, resid: [] as number[], attn, mlp };
    }

    return { ready: false, order, embedNorm, resid: [] as number[], attn: [] as number[], mlp: [] as number[] };
  }, [norms, tokIdx, T, j.flow]);

  // Visible token columns: show up to last 8 tokens plus the chosen token if earlier.
  const visibleTokenIndices = useMemo(() => {
    if (T <= 10) return Array.from({ length: T }, (_, i) => i);
    const tail = Array.from({ length: 8 }, (_, k) => T - 8 + k);
    if (!tail.includes(tokIdx)) return [tokIdx, ...tail];
    return tail;
  }, [T, tokIdx]);
  const hiddenEarlierCount = Math.max(0, T - visibleTokenIndices.length);

  const activeLayerNum = layerName(j.flow.layers, j.slot);
  const activeResid = series.resid[j.slot];
  const activeAttn = series.attn[j.slot];
  const activeMlp = series.mlp[j.slot];

  const maxResid = Math.max(series.embedNorm, ...series.resid, 1e-6);
  const maxDelta = Math.max(...series.attn, ...series.mlp, 1e-6);

  const peakAttnSlot = useMemo(() => {
    if (!series.attn.length) return -1;
    let best = 0;
    series.attn.forEach((v, i) => { if (v > series.attn[best]) best = i; });
    return best;
  }, [series.attn]);

  const peakMlpSlot = useMemo(() => {
    if (!series.mlp.length) return -1;
    let best = 0;
    series.mlp.forEach((v, i) => { if (v > series.mlp[best]) best = i; });
    return best;
  }, [series.mlp]);

  // Detect when one huge update (e.g. final layer MLP ~1,000 vs typical ~36) dwarfs the rest of the chart.
  const scaleOutlierNote = useMemo(() => {
    const entries: { val: number; layer: number; kind: "attention" | "MLP" }[] = [];
    series.order.forEach((li, s) => {
      const av = series.attn[s] ?? 0;
      const mv = series.mlp[s] ?? 0;
      if (av > 0) entries.push({ val: av, layer: li, kind: "attention" });
      if (mv > 0) entries.push({ val: mv, layer: li, kind: "MLP" });
    });
    if (entries.length < 4) return null;
    entries.sort((a, b) => a.val - b.val);
    const top = entries[entries.length - 1];
    const rest = entries.slice(0, -1);
    const median = rest[Math.floor(rest.length / 2)].val;
    if (median <= 1e-6 || top.val < median * 4) return null;
    return `Layer ${top.layer}’s ${top.kind} update is much stronger than the rest (+${fmt(top.val, 1)} against a typical +${fmt(median, 1)}), so the other bars look short. Press any bar to see its strength.`;
  }, [series.order, series.attn, series.mlp]);

  return (
    <>
      <div className="fi-picture">
        {/* 1. One column per token + token picker */}
        <div className="fi-stream-block" data-testid="stream-columns">
          <div className="fi-subbar">
            <div className="fi-subhead">
              <h2>One column per token</h2>
              <small>
                Each token has its own running notes: a list of {j.dim.toLocaleString()} numbers. All {j.nLayers} layers add to it.{" "}
                {hiddenEarlierCount > 0
                  ? `These are the last ${visibleTokenIndices.length} of ${T.toLocaleString()}; pick any other in the Token list.`
                  : "Press one to follow it."}
              </small>
            </div>
            <label className="jr-pickers">
              Token{" "}
              <select
                className="input"
                aria-label="Choose token column to inspect across all layers"
                value={tokIdx}
                onChange={(e) => setPickedTok(Number(e.target.value))}
              >
                {j.flow.tokens.map((t, i) => (
                  <option key={i} value={i}>
                    {i} · {tokenCaption(t.text)}{i === j.flow.pos ? " (last)" : ""}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <div className="fi-lanes" role="group" aria-label="Residual stream columns by token">
            {visibleTokenIndices.map((ti) => {
              const t = j.flow.tokens[ti];
              const isSelected = ti === tokIdx;
              const isLast = ti === j.flow.pos;
              const startNorm = norms?.embed?.[ti] ?? j.flow.embeddings.norms[ti];
              return (
                <button
                  key={ti}
                  type="button"
                  className={`fi-lane${isSelected ? " on" : ""}`}
                  aria-pressed={isSelected}
                  onClick={() => setPickedTok(ti)}
                  title={`Place ${ti}: ${cleanWord(t.text)} (starts at strength ${fmt(startNorm, 1)})`}
                >
                  <Tok text={t.text} on={isSelected} />
                  <span className="fi-lane-bar" aria-hidden="true" />
                  <small className="num">{j.dim}</small>
                  {isLast && <em className="fi-lane-tag">predicts next</em>}
                </button>
              );
            })}
          </div>
        </div>

        {/* 2. Strength after every layer for the chosen token */}
        <div className="fi-stream-block" data-testid="stream-size-chart">
          <div className="fi-subhead">
            <h2>Its strength after every layer</h2>
            <small>
              Strength is one number for a whole list: the bigger its numbers, the stronger it is. For {namedWord(chosenTok.text)}, at place {tokIdx}, it starts at {fmt(series.embedNorm, 1)}
              {series.resid.length ? ` and ends at ${fmt(series.resid.at(-1)!, 1)}` : ""}.
            </small>
          </div>

          {series.ready ? (
            <>
              <div
                className="fi-bar-chart"
                role="img"
                aria-label={`Residual stream strength for ${cleanWord(chosenTok.text)} from embedding to layer ${series.order.at(-1) ?? 0}`}
              >
                <div className="fi-bc-col" title={`Embedding (before layers): strength ${fmt(series.embedNorm, 2)}`}>
                  <span className="fi-bc-track">
                    <i style={{ height: `${Math.max(2, (series.embedNorm / maxResid) * 100)}%` }} className="emb" />
                  </span>
                </div>
                {series.resid.map((val, s) => {
                  const li = series.order[s];
                  const active = s === j.slot;
                  return (
                    <button
                      key={`${li}-${s}`}
                      type="button"
                      className={`fi-bc-col${active ? " on" : ""}`}
                      disabled={j.locked}
                      onClick={() => j.setSlot(s)}
                      title={`After layer ${li}: stream strength ${fmt(val, 2)}`}
                      aria-label={`Layer ${li}, stream strength ${fmt(val, 1)}`}
                    >
                      <span className="fi-bc-track">
                        <i style={{ height: `${Math.max(2, (val / maxResid) * 100)}%` }} />
                      </span>
                    </button>
                  );
                })}
              </div>
              <div className="fi-chart-axis num">
                <span>embed ({fmt(series.embedNorm, 1)})</span>
                <span className="fi-axis-sel">
                  selected: <strong>layer {activeLayerNum}</strong> ({fmt(activeResid, 1)})
                </span>
                <span>layer {series.order.at(-1) ?? j.nLayers - 1} ({fmt(series.resid.at(-1), 1)})</span>
              </div>
            </>
          ) : (
            <Note>{normsErr ? `Could not load per-layer stream strengths: ${normsErr}` : "Loading stream strengths across all layers…"}</Note>
          )}
        </div>

        {/* 3. What attention and the MLP each added per layer */}
        <div className="fi-stream-block" data-testid="stream-deltas-chart">
          <div className="fi-subbar">
            <div className="fi-subhead">
              <h2>What attention and the MLP each added</h2>
              <small>The strength of what each half added to {quotedWord(chosenTok.text)}, layer by layer</small>
            </div>
            <div className="fi-legend">
              <span className="fi-legend-item">
                <i className="fi-swatch fi-sw-attn" /> Attention
              </span>
              <span className="fi-legend-item">
                <i className="fi-swatch fi-sw-mlp" /> MLP
              </span>
            </div>
          </div>

          {series.attn.length > 0 ? (
            <>
              <div
                className="fi-pair-chart"
                role="img"
                aria-label={`Attention and MLP update strengths per layer for ${cleanWord(chosenTok.text)}`}
              >
                {series.order.map((li, s) => {
                  const av = series.attn[s] ?? 0;
                  const mv = series.mlp[s] ?? 0;
                  const active = s === j.slot;
                  return (
                    <button
                      key={`${li}-${s}`}
                      type="button"
                      className={`fi-pc-col${active ? " on" : ""}`}
                      disabled={j.locked}
                      onClick={() => j.setSlot(s)}
                      title={`Layer ${li}: +${fmt(av, 1)} attention, +${fmt(mv, 1)} MLP`}
                      aria-label={`Layer ${li}: attention ${fmt(av, 1)}, MLP ${fmt(mv, 1)}`}
                    >
                      <span className="fi-pc-pair">
                        <i className="attn" style={{ height: `${av > 0 ? Math.max(3, (av / maxDelta) * 100) : 0}%` }} />
                        <i className="mlp" style={{ height: `${mv > 0 ? Math.max(3, (mv / maxDelta) * 100) : 0}%` }} />
                      </span>
                    </button>
                  );
                })}
              </div>
              {scaleOutlierNote && <Note>{scaleOutlierNote}</Note>}
              <div className="fi-stream-summary">
                <span className="num">
                  <strong>Layer {activeLayerNum}:</strong>{" "}
                  {activeResid !== undefined ? `stream ${fmt(activeResid, 1)} · ` : ""}
                  attention <strong>+{fmt(activeAttn, 1)}</strong> · MLP <strong>+{fmt(activeMlp, 1)}</strong>
                </span>
                <button type="button" className="fi-link-btn" onClick={() => onOpen("layer")}>
                  Open layer {activeLayerNum} ›
                </button>
              </div>
            </>
          ) : (
            <Note>Loading attention and MLP updates per layer…</Note>
          )}
        </div>
      </div>

      {/* Collapsible sections in exact ground-rule order */}
      <div className="fi-sections">
        <details open>
          <summary>What happens</summary>
          <div className="fi-sec-body">
            <p>{streamPlain}</p>
            <p>
              <strong>Why add, and not replace?</strong> Whatever a layer does, the notes from before are still there for the next one.
              It also makes learning possible: what training has to teach can reach every one of the {j.nLayers} layers directly. Without
              this, models with many layers hardly learn at all.
            </p>
          </div>
        </details>

        <details>
          <summary>In your text</summary>
          <div className="fi-sec-body">
            <p>
              <strong>{T}</strong> lists of <strong>{j.dim.toLocaleString()}</strong> numbers go through <strong>{j.nLayers}</strong> layers. The
              one for {quotedWord(chosenTok.text)} (place {tokIdx}) starts at strength <strong>{fmt(series.embedNorm, 1)}</strong>
              {series.resid.length > 0 && (
                <> and reaches <strong>{fmt(series.resid.at(-1)!, 1)}</strong> after layer {series.order.at(-1)}</>
              )}
              .
              {peakAttnSlot >= 0 && (
                <>
                  {" "}Attention adds the most in <strong>layer {series.order[peakAttnSlot]}</strong> (+{fmt(series.attn[peakAttnSlot], 1)})
                </>
              )}
              {peakMlpSlot >= 0 && (
                <>
, and the MLP in <strong>layer {series.order[peakMlpSlot]}</strong> (+{fmt(series.mlp[peakMlpSlot], 1)}).
                </>
              )}
            </p>
          </div>
        </details>

        <details>
          <summary>The exact maths</summary>
          <div className="fi-sec-body">
            <p>{streamMaths}</p>
            <p>
              Written out for all {j.nLayers} layers:{" "}
              <code>x<sub>L</sub> = x<sub>0</sub> + ∑<sub>l</sub> attn<sub>l</sub> + ∑<sub>l</sub> mlp<sub>l</sub></code>.
              The start, <code>x<sub>0</sub></code>, is simply added in. So when training asks how the end changes with the start
              (<code>∂x<sub>L</sub>/∂x<sub>0</sub></code>), a plain <code>1</code> is always part of the answer. Through that 1 the training
              signal (the gradient) reaches even the first layer, in models with dozens or hundreds of layers.
            </p>
          </div>
        </details>

        {shapes && <ShapesSection shapes={shapes} />}

        {streamStep.mixup && (
          <details>
            <summary>Common mix-up</summary>
            <div className="fi-sec-body">
              <p>{streamStep.mixup}</p>
            </div>
          </details>
        )}

        <SeeAlsoSection partId="stream" onOpen={onOpen} />
      </div>
    </>
  );
}
