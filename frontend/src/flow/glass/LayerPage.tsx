import React, { useMemo } from "react";
import { decode } from "../../api";
import { fmt, pct } from "../../lib/color";
import { useLab } from "../../store";
import { layerName } from "../layerOrder";
import { useJourney, type Guess } from "../journey/data";
import { Note } from "../journey/parts";
import { stepById } from "../journey/steps";
import { QuizBox } from "../journey/Tutorials";
import type { PartId } from "./parts";
import {
  BidiStrip,
  SeeAlsoSection,
  ShapesSection,
  UpBars,
  quotedWord,
  shapesForPart, namedWord } from "./partShared";
import type { WeightsSummary } from "./weights";

/** Compact early-guess card for one point inside the layer (pre, mid, post). */
function EarlyGuessCard({ label, top }: { label: string; top: Guess[] }) {
  const best = top[0];
  return (
    <div className="fi-guess-card">
      <small>{label}</small>
      {best ? (
        <>
          <div className="fi-guess-top">
            <strong>{quotedWord(best.text)}</strong>
            <span className="num">{pct(best.p, 0)}</span>
          </div>
          {top.length > 1 && (
            <div className="fi-guess-alt">
              {top.slice(1, 3).map((g) => (
                <span key={g.id}>
                  {quotedWord(g.text)} {pct(g.p, 0)}
                </span>
              ))}
            </div>
          )}
        </>
      ) : (
        <span className="fi-guess-empty">–</span>
      )}
    </div>
  );
}

/** Layer screen: circuit drawing (Norm -> Attention -> + -> Norm -> MLP -> +), Residual stream, 5 sums, early guesses. */
export function LayerPage({
  onOpen,
  stations,
  weights,
}: {
  onOpen: (id: PartId) => void;
  stations: Record<string, () => React.ReactNode>;
  weights: WeightsSummary | null;
}) {
  const j = useJourney();
  const state = useLab((s) => s.state);
  const info = useLab((s) => s.info);
  const arch = info?.arch;

  const d = j.inside;
  const activeLayerObj = j.flow.layers[j.slot + 1];
  const layerNum = d?.layer ?? activeLayerObj?.layer ?? j.slot;
  const nextLayerObj = j.flow.layers[j.slot + 2];
  const nextLabel = nextLayerObj ? `goes to layer\u00a0${nextLayerObj.layer}` : "goes to final norm";

  const nTotalLayers = Number(arch?.n_layers ?? j.nLayers);
  const fullOrder = useMemo(
    () => Array.from({ length: nTotalLayers }, (_, i) => i),
    [nTotalLayers],
  );
  const runOrder = useMemo(
    () => j.flow.layers.slice(1).map((l) => l.layer),
    [j.flow.layers],
  );
  const skippedInRun = useMemo(
    () => fullOrder.filter((li) => !runOrder.includes(li)),
    [fullOrder, runOrder],
  );
  const orderChanged = useMemo(() => {
    if (runOrder.length !== fullOrder.length) {
      for (let i = 1; i < runOrder.length; i++) {
        if (runOrder[i] <= runOrder[i - 1]) return true;
      }
      return false;
    }
    return runOrder.some((li, idx) => li !== idx);
  }, [runOrder, fullOrder]);

  // Strongest single-head attended word per layer slot, already present in flow.looks (no extra requests).
  const layerLookWords = useMemo(() => {
    const looks = decode(j.flow.looks?.w);
    const tokens = j.flow.tokens;
    const T = tokens.length;
    const out: (string | null)[] = [];
    for (let s = 0; s < j.nLayers; s++) {
      if (looks && T > 0) {
        const base = s * T;
        let bestT = 0;
        let bestW = -1;
        for (let t = 0; t < T; t++) {
          const v = looks.data[base + t] ?? 0;
          if (v > bestW) {
            bestW = v;
            bestT = t;
          }
        }
        out.push(bestW > 0 && tokens[bestT] ? namedWord(tokens[bestT].text) : null);
      } else {
        const topAtt = j.flow.layers[s + 1]?.attends?.[0];
        out.push(topAtt && topAtt.w > 0 ? namedWord(topAtt.text) : null);
      }
    }
    return out;
  }, [j.flow.looks, j.flow.tokens, j.flow.layers, j.nLayers]);

  // Detect active or pending off/skipped states for this layer.
  const attnOffInRun = Boolean(d && d.stream.attn.norm === 0);
  const mlpOffInRun = Boolean(d && d.stream.mlp.norm === 0);
  const norm1OffInRun = Boolean(d && !d.norm1.enabled);
  const norm2OffInRun = Boolean(d && !d.mlp.norm.enabled);

  const attnOffIv = state?.interventions.some(
    (iv) => iv.enabled && iv.type === "component" && iv.component === "attn" && iv.layer === layerNum && Number(iv.scale) === 0,
  );
  const mlpOffIv = state?.interventions.some(
    (iv) => iv.enabled && iv.type === "component" && iv.component === "mlp" && iv.layer === layerNum && Number(iv.scale) === 0,
  );
  const pendingOrder: number[] = state?.knobs?.layer_order ?? fullOrder;
  const skippedPending = !pendingOrder.includes(layerNum);

  // Attention tile bars, top target, and whether the displayed head is the strongest head in this layer.
  const attnInfo = useMemo(() => {
    if (!d || !d.query.keys.length) {
      return { vals: [] as number[], hot: -1, best: null as null | { text: string; w: number }, isStrongest: false };
    }
    const ks = d.query.keys.slice(-28);
    const vals = ks.map((k) => k.w);
    let hot = 0;
    vals.forEach((v, i) => { if (v > vals[hot]) hot = i; });
    const best = ks[hot] ? { text: ks[hot].text, w: ks[hot].w } : null;
    const strongestHead = d.heads.reduce((a, b) => (b.top.w > a.top.w ? b : a), d.heads[0]);
    const isStrongest = Boolean(strongestHead && strongestHead.head === d.head);
    return { vals, hot, best, isStrongest };
  }, [d]);

  const mlpBars = useMemo(() => (d?.mlp.bars ? d.mlp.bars.slice(0, 48) : []), [d]);

  // Scale the three stream strips (pre, mid, post) together; orange update strips scale to themselves so they stay visible.
  const streamScale = useMemo(() => {
    if (!d) return undefined;
    const all = [...d.stream.pre.strip, ...d.stream.mid.strip, ...d.stream.post.strip];
    return Math.max(...all.map((v) => Math.abs(v)), 1e-9);
  }, [d]);

  const prevLayerObj = j.slot > 0 ? j.flow.layers[j.slot] : null;
  const shapes = shapesForPart("layer", j, arch, weights);
  const mapStep = stepById.map;
  const mapPlain = typeof mapStep.plain === "function" ? mapStep.plain(j) : mapStep.plain;
  const mapNow = mapStep.now?.(j);
  const mapMaths = typeof mapStep.maths === "function" ? mapStep.maths(j) : mapStep.maths;

  // Build explicit status messages when anything is switched off, skipped, or reordered.
  // Use non-breaking space in "+\u00a00.0" so "+" is never stranded at a line end on 390px screens.
  const statusNotices: string[] = [];
  if (attnOffInRun) statusNotices.push(`Attention is switched off in layer ${layerNum}, so it adds +\u00a00.0 to the residual stream.`);
  else if (attnOffIv && j.locked) statusNotices.push(`Attention is marked off in layer ${layerNum}. Press Rerun to see +\u00a00.0.`);
  if (mlpOffInRun) statusNotices.push(`MLP is switched off in layer ${layerNum}, so it adds +\u00a00.0 to the residual stream.`);
  else if (mlpOffIv && j.locked) statusNotices.push(`MLP is marked off in layer ${layerNum}. Press Rerun to see +\u00a00.0.`);
  if (norm1OffInRun) statusNotices.push(`The norm before attention is off in layer ${layerNum}.`);
  if (norm2OffInRun) statusNotices.push(`The norm before the MLP is off in layer ${layerNum}.`);
  if (skippedPending && j.locked) statusNotices.push(`Layer ${layerNum} is set to be skipped. Press Rerun to apply it.`);
  if (skippedInRun.length > 0) {
    const shown = skippedInRun.slice(0, 5).map((li) => `L${li}`).join(", ");
    const more = skippedInRun.length > 5 ? ` (+${skippedInRun.length - 5} more)` : "";
    statusNotices.push(
      `${skippedInRun.length === 1 ? "1 layer is" : `${skippedInRun.length} layers are`} skipped in this run: ${shown}${more}.`,
    );
  }
  if (orderChanged) {
    statusNotices.push(`Custom layer order is active: layer ${layerNum} is running at step ${j.slot + 1} of ${j.nLayers}.`);
  }

  if (j.nLayers < 1) {
    return (
      <div className="fi-picture">
        <Note>Every layer is switched off, so the embedding goes straight to the final norm.</Note>
      </div>
    );
  }

  return (
    <>
      {/* Compact single-row layer picker: prev, "Layer 13 ▾", next */}
      <div className="fi-layer-bar" role="region" aria-label="Choose a layer">
        <button
          type="button"
          className="fi-step-btn"
          disabled={j.locked || j.slot <= 0}
          onClick={() => j.setSlot(j.slot - 1)}
          aria-label={prevLayerObj ? `Previous layer, layer ${layerName(j.flow.layers, j.slot - 1)}` : "Previous layer"}
        >
          ‹ {prevLayerObj ? `Layer ${prevLayerObj.layer}` : "Prev"}
        </button>

        <div className={`fi-layer-picker-pill${j.locked ? " is-disabled" : ""}`}>
          <span className="fi-layer-picker-face" aria-hidden="true">
            Layer {layerName(j.flow.layers, j.slot)}
            <span className="fi-caret">▾</span>
          </span>
          <select
            className="fi-layer-select"
            aria-label="Choose a layer"
            value={j.slot}
            disabled={j.locked}
            title={j.locked ? "Rerun your change first, so these numbers match the rest of the page" : undefined}
            onChange={(e) => j.setSlot(Number(e.target.value))}
          >
            {j.flow.layers.slice(1).map((l, i) => {
              const lookWord = layerLookWords[i];
              const guess = quotedWord(l.guess.text);
              const posTag = orderChanged ? ` (step ${i + 1})` : "";
              const attnZero = (l.attn_norm ?? 1) === 0;
              const desc = attnZero
                ? `attention off, leaning to ${guess}`
                : lookWord
                  ? `looks hardest at ${lookWord}, leaning to ${guess}`
                  : `leaning to ${guess}`;
              return (
                <option key={`${l.layer}-${i}`} value={i}>
                  Layer {layerName(j.flow.layers, i)}{posTag}: {desc}
                </option>
              );
            })}
          </select>
        </div>

        <button
          type="button"
          className="fi-step-btn"
          disabled={j.locked || j.slot >= j.nLayers - 1}
          onClick={() => j.setSlot(j.slot + 1)}
          aria-label={nextLayerObj ? `Next layer, layer ${layerName(j.flow.layers, j.slot + 1)}` : "Next layer"}
        >
          {nextLayerObj ? `Layer ${nextLayerObj.layer}` : "Next"} ›
        </button>
      </div>

      {/* Explicit notice for switched-off halves, skipped layers, or custom layer order */}
      {statusNotices.length > 0 && (
        <div className="fi-layer-notice" role="status" data-testid="layer-edit-notice">
          {statusNotices.map((msg, i) => (
            <p key={i}>{msg}</p>
          ))}
        </div>
      )}

      {/* Main circuit drawing with clear, quiet branch lines connecting stream -> Norm -> Attention/MLP -> + */}
      <div className="fi-circuit" data-testid="layer-circuit">
        {/* Narrow-only top anchor for the vertical residual stream line */}
        <button
          type="button"
          className="fi-narrow-stream-head"
          data-part="stream"
          onClick={() => onOpen("stream")}
        >
          <span className="fi-narrow-dot" aria-hidden="true" />
          <b>Residual stream</b>
          <span className="num">{d ? `strength ${fmt(d.stream.pre.norm, 1)} comes in` : "loading…"}</span>
        </button>

        <div className="fi-path">
          {/* 1. Norm 1 */}
          <button
            type="button"
            className={`fi-tile fi-node-norm1${norm1OffInRun ? " is-off" : ""}`}
            data-part="norm1"
            onClick={() => onOpen("norm1")}
          >
            {/* Desktop branch: copy rises straight up from the residual stream rail into Norm 1 */}
            <svg className="fi-wire fi-wire-up" viewBox="0 0 20 48" aria-hidden="true">
              <circle cx="10" cy="45" r="3.4" fill="var(--fi-wire)" />
              <line x1="10" y1="45" x2="10" y2="5" stroke="var(--fi-wire)" strokeWidth="2.1" />
              <path d="M 5 11 L 10 3.5 L 15 11" fill="none" stroke="var(--fi-wire)" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            {/* Desktop branch: Norm 1 feeds right into Attention */}
            <svg className="fi-wire fi-wire-right" viewBox="0 0 18 18" aria-hidden="true">
              <line x1="0" y1="9" x2="14" y2="9" stroke="var(--fi-wire)" strokeWidth="2.1" />
              <path d="M 8.5 4 L 15.5 9 L 8.5 14" fill="none" stroke="var(--fi-wire)" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            {/* Mobile branch: copy peels right off vertical rail into Norm 1 */}
            <svg className="fi-mwire fi-mwire-from-rail" viewBox="0 0 30 18" aria-hidden="true">
              <circle cx="3" cy="9" r="3" fill="var(--fi-wire)" />
              <line x1="3" y1="9" x2="25.5" y2="9" stroke="var(--fi-wire)" strokeWidth="2.1" />
              <path d="M 20 4 L 27 9 L 20 14" fill="none" stroke="var(--fi-wire)" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            {/* Mobile branch: Norm 1 feeds down into Attention (centered) */}
            <svg className="fi-mwire fi-mwire-down" viewBox="0 0 18 14" aria-hidden="true">
              <line x1="9" y1="0" x2="9" y2="10.5" stroke="var(--fi-wire)" strokeWidth="2.1" />
              <path d="M 4 6 L 9 12 L 14 6" fill="none" stroke="var(--fi-wire)" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <b>Norm {norm1OffInRun && <span className="fi-off-pill">off</span>}</b>
            <small className="fi-norm-size">
              {d
                ? norm1OffInRun
                  ? `${fmt(d.norm1.before, 1)}, as it was`
                  : <>evens a copy<br />{`${fmt(d.norm1.before, 1)} → ${fmt(d.norm1.after, 1)}`}</>
                : "Before attention"}
            </small>
          </button>

          {/* 2. Attention */}
          <button
            type="button"
            className={`fi-tile big fi-node-attn${attnOffInRun ? " is-off" : ""}`}
            data-part="attention"
            onClick={() => onOpen("attention")}
          >
            {/* Mobile branch: Attention feeds down toward + (centered) */}
            <svg className={`fi-mwire fi-mwire-down${attnOffInRun ? " is-off" : ""}`} viewBox="0 0 18 14" aria-hidden="true">
              <line x1="9" y1="0" x2="9" y2="10.5" stroke="var(--fi-wire)" strokeWidth="2.1" strokeDasharray={attnOffInRun ? "3 2.5" : undefined} />
              <path d="M 4 6 L 9 12 L 14 6" fill="none" stroke="var(--fi-wire)" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <b>Attention {attnOffInRun && <span className="fi-off-pill">off</span>}</b>
            <small>
              {attnOffInRun
                ? "Switched off. Adds nothing to the stream."
                : d && attnInfo.best
                  ? `Looks back at itself and earlier tokens. ${attnInfo.isStrongest ? `Strongest head (head ${d.head})` : `Head ${d.head}`} looks hardest at ${namedWord(attnInfo.best.text)}.`
                  : "Looks back at itself and earlier tokens."}
            </small>
            {attnOffInRun ? (
              <span className="fi-m fi-m-off" aria-hidden="true">
                <span>Switched off · + 0.0</span>
              </span>
            ) : (
              <UpBars
                values={attnInfo.vals}
                hotIndex={attnInfo.hot}
                label={`Attention weights for head ${d?.head ?? 0} in layer ${layerNum}`}
              />
            )}
          </button>

          {/* 3. + (Add attention to residual stream) */}
          <button
            type="button"
            className={`fi-plus fi-node-add1${attnOffInRun ? " is-off" : ""}`}
            data-part="add1"
            aria-label={
              d
                ? `Add attention to residual stream: ${attnOffInRun ? "+ 0.0 (off)" : `+ ${fmt(d.stream.attn.norm, 1)}`}, giving ${fmt(d.stream.mid.norm, 1)}`
                : "Add attention to residual stream"
            }
            onClick={() => onOpen("add1")}
          >
            {/* Desktop branch: leaves bottom of Attention, turns right, enters top of + */}
            <svg className={`fi-wire fi-wire-down${attnOffInRun ? " is-off" : ""}`} viewBox="0 0 80 28" aria-hidden="true">
              <path
                d="M 8 0 L 8 6 Q 8 12 14 12 L 66 12 Q 72 12 72 18 L 72 25"
                fill="none"
                stroke="var(--fi-wire)"
                strokeWidth="2.1"
                strokeDasharray={attnOffInRun ? "4 3" : undefined}
              />
              <path d="M 67 20 L 72 26.5 L 77 20" fill="none" stroke="var(--fi-wire)" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <span className="fi-plus-orb" aria-hidden="true">+</span>
            <span className="fi-plus-narrow">
              {/* Mobile branch: arrow back left into + orb on the vertical stream */}
              <svg className={`fi-mwire fi-mwire-left${attnOffInRun ? " is-off" : ""}`} viewBox="0 0 18 18" aria-hidden="true">
                <line x1="18" y1="9" x2="4" y2="9" stroke="var(--fi-wire)" strokeWidth="2.1" strokeDasharray={attnOffInRun ? "3 2.5" : undefined} />
                <path d="M 9 4 L 2.5 9 L 9 14" fill="none" stroke="var(--fi-wire)" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              <strong>{attnOffInRun ? "Attention off (+\u00a00.0)" : d ? `Add attention (+\u00a0${fmt(d.stream.attn.norm, 1)})` : "Add attention"}</strong>
              <small className="num">{d ? `stream strength now ${fmt(d.stream.mid.norm, 1)}` : ""}</small>
            </span>
          </button>

          {/* 4. Norm 2 */}
          <button
            type="button"
            className={`fi-tile fi-node-norm2${norm2OffInRun ? " is-off" : ""}`}
            data-part="norm2"
            onClick={() => onOpen("norm2")}
          >
            <svg className="fi-wire fi-wire-up" viewBox="0 0 20 48" aria-hidden="true">
              <circle cx="10" cy="45" r="3.4" fill="var(--fi-wire)" />
              <line x1="10" y1="45" x2="10" y2="5" stroke="var(--fi-wire)" strokeWidth="2.1" />
              <path d="M 5 11 L 10 3.5 L 15 11" fill="none" stroke="var(--fi-wire)" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <svg className="fi-wire fi-wire-right" viewBox="0 0 18 18" aria-hidden="true">
              <line x1="0" y1="9" x2="14" y2="9" stroke="var(--fi-wire)" strokeWidth="2.1" />
              <path d="M 8.5 4 L 15.5 9 L 8.5 14" fill="none" stroke="var(--fi-wire)" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <svg className="fi-mwire fi-mwire-from-rail" viewBox="0 0 30 18" aria-hidden="true">
              <circle cx="3" cy="9" r="3" fill="var(--fi-wire)" />
              <line x1="3" y1="9" x2="25.5" y2="9" stroke="var(--fi-wire)" strokeWidth="2.1" />
              <path d="M 20 4 L 27 9 L 20 14" fill="none" stroke="var(--fi-wire)" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <svg className="fi-mwire fi-mwire-down" viewBox="0 0 18 14" aria-hidden="true">
              <line x1="9" y1="0" x2="9" y2="10.5" stroke="var(--fi-wire)" strokeWidth="2.1" />
              <path d="M 4 6 L 9 12 L 14 6" fill="none" stroke="var(--fi-wire)" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <b>Norm {norm2OffInRun && <span className="fi-off-pill">off</span>}</b>
            <small className="fi-norm-size">
              {d
                ? norm2OffInRun
                  ? `${fmt(d.mlp.norm.before, 1)}, as it was`
                  : <>evens a copy<br />{`${fmt(d.mlp.norm.before, 1)} → ${fmt(d.mlp.norm.after, 1)}`}</>
                : "Before MLP"}
            </small>
          </button>

          {/* 5. MLP */}
          <button
            type="button"
            className={`fi-tile big fi-node-mlp${mlpOffInRun ? " is-off" : ""}`}
            data-part="mlp"
            onClick={() => onOpen("mlp")}
          >
            <svg className={`fi-mwire fi-mwire-down${mlpOffInRun ? " is-off" : ""}`} viewBox="0 0 18 14" aria-hidden="true">
              <line x1="9" y1="0" x2="9" y2="10.5" stroke="var(--fi-wire)" strokeWidth="2.1" strokeDasharray={mlpOffInRun ? "3 2.5" : undefined} />
              <path d="M 4 6 L 9 12 L 14 6" fill="none" stroke="var(--fi-wire)" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <b>MLP {mlpOffInRun && <span className="fi-off-pill">off</span>}</b>
            <small>
              {mlpOffInRun
                ? "Switched off. Adds nothing to the stream."
                : d?.mlp.busy != null && d.mlp.width
                  ? `Thinks about what it found. ${d.mlp.busy.toLocaleString()} of ${d.mlp.width.toLocaleString()} neurons respond.`
                  : "Thinks about what it found."}
            </small>
            {mlpOffInRun ? (
              <span className="fi-m fi-m-off" aria-hidden="true">
                <span>Switched off · + 0.0</span>
              </span>
            ) : (
              <UpBars
                values={mlpBars}
                label={`MLP neuron activity in layer ${layerNum}`}
              />
            )}
          </button>

          {/* 6. + (Add MLP to residual stream) */}
          <button
            type="button"
            className={`fi-plus fi-node-add2${mlpOffInRun ? " is-off" : ""}`}
            data-part="add2"
            aria-label={
              d
                ? `Add MLP to residual stream: ${mlpOffInRun ? "+ 0.0 (off)" : `+ ${fmt(d.stream.mlp.norm, 1)}`}, giving ${fmt(d.stream.post.norm, 1)}`
                : "Add MLP to residual stream"
            }
            onClick={() => onOpen("add2")}
          >
            <svg className={`fi-wire fi-wire-down${mlpOffInRun ? " is-off" : ""}`} viewBox="0 0 80 28" aria-hidden="true">
              <path
                d="M 8 0 L 8 6 Q 8 12 14 12 L 66 12 Q 72 12 72 18 L 72 25"
                fill="none"
                stroke="var(--fi-wire)"
                strokeWidth="2.1"
                strokeDasharray={mlpOffInRun ? "4 3" : undefined}
              />
              <path d="M 67 20 L 72 26.5 L 77 20" fill="none" stroke="var(--fi-wire)" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <span className="fi-plus-orb" aria-hidden="true">+</span>
            <span className="fi-plus-narrow">
              <svg className={`fi-mwire fi-mwire-left${mlpOffInRun ? " is-off" : ""}`} viewBox="0 0 18 18" aria-hidden="true">
                <line x1="18" y1="9" x2="4" y2="9" stroke="var(--fi-wire)" strokeWidth="2.1" strokeDasharray={mlpOffInRun ? "3 2.5" : undefined} />
                <path d="M 9 4 L 2.5 9 L 9 14" fill="none" stroke="var(--fi-wire)" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              <strong>{mlpOffInRun ? "MLP off (+\u00a00.0)" : d ? `Add MLP (+\u00a0${fmt(d.stream.mlp.norm, 1)})` : "Add MLP"}</strong>
              <small className="num">{d ? `stream strength ${fmt(d.stream.post.norm, 1)} · ${nextLabel}` : ""}</small>
            </span>
          </button>
        </div>

        {/* Named Residual stream horizontal rail (desktop) */}
        <div className="fi-rail-block">
          <div className="fi-rail" aria-hidden="true" />
          <button
            type="button"
            className="fi-rail-label"
            data-part="stream"
            onClick={() => onOpen("stream")}
          >
            Residual stream ›
          </button>
          <span className="fi-rail-what">each token’s running notes, which both halves add to</span>
        </div>

        {/* 5 sums matching flow-inside design: no boxes, large page-typeface numbers, orange strips scaled to themselves */}
        <div
          className="fi-sums"
          data-testid="layer-sums"
          aria-label="Residual stream strengths through this layer; the two orange update strips are scaled to their own values so their patterns stay visible"
        >
          <button type="button" className="fi-sum-btn" data-sum="pre" onClick={() => onOpen("stream")}>
            <BidiStrip
              values={d?.stream.pre.strip ?? []}
              scale={streamScale}
              color="var(--fi-ink)"
              label={d ? `Incoming residual stream, strength ${fmt(d.stream.pre.norm, 1)}` : "Incoming residual stream"}
            />
            <strong>{d ? fmt(d.stream.pre.norm, 1) : "–"}</strong>
            <small>comes in</small>
          </button>

          <button
            type="button"
            className={`fi-sum-btn${attnOffInRun ? " is-off" : ""}`}
            data-sum="attn"
            onClick={() => onOpen("add1")}
          >
            <BidiStrip
              values={d?.stream.attn.strip ?? []}
              color={attnOffInRun ? "var(--fi-dim)" : "var(--fi-spark)"}
              label={
                d
                  ? `Added from attention, strength + ${fmt(d.stream.attn.norm, 1)} (orange strip scaled to its own values so its pattern is visible)`
                  : "Added from attention"
              }
            />
            <strong>{d ? `+ ${fmt(d.stream.attn.norm, 1)}` : "–"}</strong>
            <small>{attnOffInRun ? "from attention (off)" : "from attention"}</small>
          </button>

          <button type="button" className="fi-sum-btn" data-sum="mid" onClick={() => onOpen("add1")}>
            <BidiStrip
              values={d?.stream.mid.strip ?? []}
              scale={streamScale}
              color="var(--fi-ink)"
              label={d ? `Residual stream in between, strength ${fmt(d.stream.mid.norm, 1)}` : "Residual stream in between"}
            />
            <strong>{d ? fmt(d.stream.mid.norm, 1) : "–"}</strong>
            <small>in between</small>
          </button>

          <button
            type="button"
            className={`fi-sum-btn${mlpOffInRun ? " is-off" : ""}`}
            data-sum="mlp"
            onClick={() => onOpen("add2")}
          >
            <BidiStrip
              values={d?.stream.mlp.strip ?? []}
              color={mlpOffInRun ? "var(--fi-dim)" : "var(--fi-spark)"}
              label={
                d
                  ? `Added from the MLP, strength + ${fmt(d.stream.mlp.norm, 1)} (orange strip scaled to its own values so its pattern is visible)`
                  : "Added from the MLP"
              }
            />
            <strong>{d ? `+ ${fmt(d.stream.mlp.norm, 1)}` : "–"}</strong>
            <small>{mlpOffInRun ? "from the MLP (off)" : "from the MLP"}</small>
          </button>

          <button type="button" className="fi-sum-btn" data-sum="post" onClick={() => onOpen("add2")}>
            <BidiStrip
              values={d?.stream.post.strip ?? []}
              scale={streamScale}
              color="var(--fi-ink)"
              label={d ? `Outgoing residual stream, strength ${fmt(d.stream.post.norm, 1)}` : "Outgoing residual stream"}
            />
            <strong>{d ? fmt(d.stream.post.norm, 1) : "–"}</strong>
            <small>{nextLabel}</small>
          </button>
        </div>
        <p className="fi-sums-note">
          Strength is one number for a whole list of {j.dim.toLocaleString()} numbers: the bigger they are, the stronger it is. {d && !attnOffInRun && Math.abs(d.stream.pre.norm + d.stream.attn.norm - d.stream.mid.norm) >= 1
            ? <>Here {fmt(d.stream.pre.norm, 1)} and {fmt(d.stream.attn.norm, 1)} make {fmt(d.stream.mid.norm, 1)}, not {fmt(d.stream.pre.norm + d.stream.attn.norm, 1)}. Strengths add up in full only when both lists push every number the same way.</>
            : <>Strengths add up in full only when both lists push every number the same way.</>}{" "}
          <button type="button" className="fi-link-btn" data-action="why-sizes" onClick={() => onOpen("add1")}>See why ›</button>
        </p>
      </div>

      {/* Early guesses inside the layer (pre, mid, post) */}
      {d && (
        <div className="fi-layer-subblock" data-testid="layer-early-guesses">
          <div className="fi-subhead">
            <h2>If it stopped here and guessed</h2>
            <small>An early reading, not its answer: which token do the notes lean to at this point? This is called the logit lens.</small>
          </div>
          <div className="fi-guess-row">
            <EarlyGuessCard label="Before attention" top={d.stream.pre.top} />
            <EarlyGuessCard label="After attention" top={d.stream.mid.top} />
            <EarlyGuessCard label="After the MLP" top={d.stream.post.top} />
          </div>
        </div>
      )}

      {/* Collapsible sections (preserves stepById.map's text, maths, quiz, shapes, Change it, See also) */}
      <div className="fi-sections">
        <details open>
          <summary>What happens</summary>
          <div className="fi-sec-body">
            <p>{mapPlain}</p>
          </div>
        </details>

        {mapNow && (
          <details>
            <summary>In your text</summary>
            <div className="fi-sec-body">
              <p>{mapNow}</p>
            </div>
          </details>
        )}

        <details>
          <summary>The exact maths</summary>
          <div className="fi-sec-body">
            {/* Clickable one-line formula moved here to keep the top of the layer screen calm */}
            <div className="fi-formula-bar" aria-label="Layer equations with links to each part" data-testid="layer-formula">
              <span className="fi-formula-cap">In one line</span>
              <div className="fi-formula-eqs">
                <span className="fi-formula">
                  <button type="button" className="fi-formula-link" onClick={() => onOpen("stream")}>x</button>
                  {" = "}
                  <button type="button" className="fi-formula-link" onClick={() => onOpen("stream")}>x</button>
                  {" "}
                  <button type="button" className="fi-formula-link op" onClick={() => onOpen("add1")}>+</button>
                  {" "}
                  <button type="button" className="fi-formula-link" onClick={() => onOpen("attention")}>attention</button>
                  {"("}
                  <button type="button" className="fi-formula-link" onClick={() => onOpen("norm1")}>norm</button>
                  {"("}
                  <button type="button" className="fi-formula-link" onClick={() => onOpen("stream")}>x</button>
                  {"))"}
                </span>
                <span className="fi-formula-sep" aria-hidden="true">·</span>
                <span className="fi-formula">
                  <button type="button" className="fi-formula-link" onClick={() => onOpen("stream")}>x</button>
                  {" = "}
                  <button type="button" className="fi-formula-link" onClick={() => onOpen("stream")}>x</button>
                  {" "}
                  <button type="button" className="fi-formula-link op" onClick={() => onOpen("add2")}>+</button>
                  {" "}
                  <button type="button" className="fi-formula-link" onClick={() => onOpen("mlp")}>mlp</button>
                  {"("}
                  <button type="button" className="fi-formula-link" onClick={() => onOpen("norm2")}>norm</button>
                  {"("}
                  <button type="button" className="fi-formula-link" onClick={() => onOpen("stream")}>x</button>
                  {"))"}
                </span>
              </div>
            </div>
            {mapMaths && <p>{mapMaths}</p>}
            <p>In the picture, each orange strip is drawn to its own scale, so that its pattern stays visible. The dark ones share one scale.</p>
          </div>
        </details>

        {shapes && <ShapesSection shapes={shapes} />}

        {mapStep.quiz && (
          <details>
            <summary>Quick check</summary>
            <div className="fi-sec-body">
              <QuizBox quiz={mapStep.quiz} />
            </div>
          </details>
        )}

        {stations.repeat && (
          <details>
            <summary>Change it</summary>
            <div className="fi-sec-body fi-change">{stations.repeat()}</div>
          </details>
        )}

        <SeeAlsoSection partId="layer" onOpen={onOpen} />
      </div>
    </>
  );
}
