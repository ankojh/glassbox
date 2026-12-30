import React, { useMemo } from "react";
import { fmt, getRamp, pct, rgb, vis } from "../../lib/color";
import { useLab } from "../../store";
import { layerName, rowOf } from "../layerOrder";
import { useJourney } from "../journey/data";
import { stepById } from "../journey/steps";
import type { PartId } from "./parts";
import { SeeAlsoSection, ShapesSection, cleanWord, quotedWord, shapesForPart, namedWord } from "./partShared";
import type { WeightsSummary } from "./weights";

/** WCAG 2.1 AA-safe tile background + text color for a sequential ramp intensity. */
function lensCellStyle(t: number): { background: string; color: string } {
  const c = getRamp("seq")(t);
  const lin = (v: number) => {
    const s = v / 255;
    return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  };
  const lum = 0.2126 * lin(c[0]) + 0.7152 * lin(c[1]) + 0.0722 * lin(c[2]);
  // Contrast with #fff is 1.05 / (lum + 0.05); >= 4.5 requires lum <= 0.183.
  return { background: rgb(c), color: lum <= 0.183 ? "#fff" : "#111" };
}

/** All layers screen: guess after every layer, winning word's chance climbing (with earlier leader if different), What it looked at & per-layer controls. */
export const rivalChance = (p?: number) => p === undefined ? "–" : pct(p, 1);

export function AllLayersPage({
  onOpen,
  stations,
  weights,
}: {
  onOpen: (id: PartId) => void;
  stations: Record<string, () => React.ReactNode>;
  weights: WeightsSummary | null;
}) {
  const j = useJourney();
  const arch = useLab((s) => s.info?.arch);
  const selLayerNum = useLab((s) => s.flowState.selLayerNum);
  const selLayerTime = useLab((s) => s.flowState.selLayerTime);
  const setFlowState = useLab((s) => s.setFlowState);

  const layers = j.flow.layers;
  const activeLayerObj = layers[j.slot + 1];
  const activeLayerNum = layerName(layers, j.slot);
  // One place in the run, not every place with this layer's number: a layer can run more than once.
  const found = selLayerNum === null ? -1 : rowOf(layers, selLayerNum, selLayerTime);
  const selectedRow = found >= 0 ? found : j.slot + 1;
  const selectedLayerObj = layers[selectedRow];
  const selectedLayerNum = selectedLayerObj?.layer ?? -1;
  const selectedName = layerName(layers, selectedRow - 1);
  const winner = j.flow.final.winner;
  const nHeads = Number(arch?.n_heads ?? j.flow.looks?.heads ?? 0);
  const firstHalfIdx = layers.findIndex((l) => l.final_p >= 0.5);
  const shapes = shapesForPart("layers", j, arch, weights);

  const firstGuess = layers[0]?.guess;
  const lastGuess = layers.at(-1)?.guess;

  // Check if a different token (e.g. lower-case "the" vs "The") led in the run right before the final winner took over.
  const earlierLeader = useMemo(() => {
    if (layers.length < 3) return null;
    // Find the first index of the final contiguous run where winner leads.
    let takeoverIdx = layers.length - 1;
    while (takeoverIdx > 0 && layers[takeoverIdx - 1].guess.id === winner.id) {
      takeoverIdx--;
    }
    if (takeoverIdx <= 1) return null;
    const prevIdx = takeoverIdx - 1;
    const rival = layers[prevIdx].guess;
    if (!rival || rival.id === winner.id) return null;
    // Find exact contiguous run where this rival led right before takeover.
    let firstRivalIdx = prevIdx;
    while (firstRivalIdx > 0 && layers[firstRivalIdx - 1].guess.id === rival.id) {
      firstRivalIdx--;
    }
    const ledCount = layers.filter((l) => l.guess.id === rival.id).length;
    const sameWordDiffPiece = cleanWord(rival.text).toLowerCase() === cleanWord(winner.text).toLowerCase();
    if (ledCount < 2 && !sameWordDiffPiece) return null;

    const rivalProbs = layers.map((l) => {
      if (l.guess.id === rival.id) return l.guess.p;
      return l.top.find((g) => g.id === rival.id)?.p;
    });
    return {
      rival,
      sameWordDiffPiece,
      firstRivalLayer: layers[firstRivalIdx].layer,
      lastRivalLayer: layers[prevIdx].layer,
      takeoverLayer: layers[takeoverIdx].layer,
      rivalProbs,
    };
  }, [layers, winner]);

  const repeatStep = stepById.repeat;
  const confStep = stepById.confidence;
  const repeatPlain = typeof repeatStep.plain === "function" ? repeatStep.plain(j) : repeatStep.plain;
  const repeatNow = repeatStep.now?.(j);
  const repeatMaths = typeof repeatStep.maths === "function" ? repeatStep.maths(j) : repeatStep.maths;
  const confNow = confStep.now?.(j);

  const selectedAttnOff = Boolean(selectedLayerObj && selectedLayerObj.layer >= 0 && (selectedLayerObj.attn_norm ?? 1) === 0);

  const rivalRangeText = earlierLeader
    ? earlierLeader.firstRivalLayer === earlierLeader.lastRivalLayer
      ? earlierLeader.lastRivalLayer < 0
        ? "at the embedding"
        : `at layer ${earlierLeader.lastRivalLayer}`
      : `from ${earlierLeader.firstRivalLayer < 0 ? "the embedding" : `layer ${earlierLeader.firstRivalLayer}`} through layer ${earlierLeader.lastRivalLayer}`
    : "";

  return (
    <>
      <div className="fi-picture">
        {/* Clear note that these are early readings (logit lens), not real guesses */}
        <div className="fi-early-note" role="note" data-testid="early-reading-note">
          <strong>Early readings, not answers.</strong> The model answers only after its last layer. Each box asks early: which token
          would it be if it stopped here? This way of looking is called the <em>logit lens</em>.
        </div>

        {/* 1. Guess after every layer */}
        <div className="fi-all-block" data-testid="all-layers-grid">
          <div className="fi-subbar">
            <div className="fi-subhead">
              <h2>Guess after every layer</h2>
              <small>
                {firstGuess && lastGuess
                  ? `The readings go from ${namedWord(firstGuess.text)} to ${quotedWord(lastGuess.text)} over ${j.nLayers} layers. Press a layer to look at it.`
                  : "Press a layer to see below what it looked at, or open it to see inside."}
              </small>
            </div>
            {j.nLayers > 0 && (
              <button
                type="button"
                className="fi-link-btn"
                onClick={() => onOpen("layer")}
              >
                Open layer {activeLayerNum} ›
              </button>
            )}
          </div>

          <div className="fi-lens-grid">
            {layers.map((l, idx) => {
              const isSelected = idx === selectedRow;
              const st = lensCellStyle(0.58 * Math.sqrt(l.guess.p));
              const label = l.layer < 0 ? "embed" : `L${l.layer}`;
              return (
                <button
                  key={`${l.name}-${idx}`}
                  type="button"
                  className={`fi-lens-cell${isSelected ? " sel" : ""}`}
                  style={st}
                  aria-pressed={isSelected}
                  title={`${l.layer < 0 ? "Before layer 0 (embedding)" : `After layer ${l.layer}`}: ${vis(l.guess.text)} (${pct(l.guess.p, 1)})`}
                  onClick={() => {
                    if (l.layer < 0) {
                      setFlowState({ selLayerNum: -1 });
                    } else {
                      j.setSlot(idx - 1);
                    }
                  }}
                >
                  <small>{label}</small>
                  <b>{cleanWord(l.guess.text)}</b>
                  <em className="num">{pct(l.guess.p, 0)}</em>
                </button>
              );
            })}
          </div>
        </div>

        {/* 2. Winning word's chance climbing (plus earlier leader if a different piece led before the final switch) */}
        <div className="fi-all-block" data-testid="all-layers-confidence">
          <div className="fi-subbar">
            <div className="fi-subhead">
              <h2>The chance of {quotedWord(winner.text)}, layer by layer</h2>
              <small>
                {earlierLeader ? (
                  earlierLeader.sameWordDiffPiece ? (
                    <>
                      {quotedWord(earlierLeader.rival.text)} and {quotedWord(winner.text)} are two different tokens.{" "}
                      {quotedWord(earlierLeader.rival.text)} led {rivalRangeText}, before{" "}
                      {quotedWord(winner.text)} took over at layer {earlierLeader.takeoverLayer} ({pct(layers.at(-1)?.final_p ?? 0, 0)}).
                    </>
                  ) : (
                    <>
                      {quotedWord(earlierLeader.rival.text)} led {rivalRangeText}, before{" "}
                      {quotedWord(winner.text)} took over at layer {earlierLeader.takeoverLayer} ({pct(layers.at(-1)?.final_p ?? 0, 0)}).
                    </>
                  )
                ) : firstHalfIdx < 0 ? (
                  `${quotedWord(winner.text)} never passes 50%. It ends at ${pct(layers.at(-1)?.final_p ?? 0, 0)}.`
                ) : (
                  `First passes 50% ${layers[firstHalfIdx].layer < 0 ? "before layer 0" : `after layer ${layers[firstHalfIdx].layer}`}, ending at ${pct(layers.at(-1)?.final_p ?? 0, 0)}.`
                )}
              </small>
            </div>
            {earlierLeader && (
              <div className="fi-legend">
                <span className="fi-legend-item">
                  <i className="fi-swatch fi-sw-mlp" /> {quotedWord(winner.text)} (final)
                </span>
                <span className="fi-legend-item">
                  <i className="fi-swatch fi-sw-attn" /> {quotedWord(earlierLeader.rival.text)} (earlier leader)
                </span>
              </div>
            )}
          </div>

          <div className="fi-conf-wrap">
            <div className="fi-chart-y num" aria-hidden="true">
              <span>100%</span>
              <span>50%</span>
              <span>0%</span>
            </div>
            <div
              className="fi-conf-chart"
              role="img"
              aria-label={
                earlierLeader
                  ? `Chance of ${cleanWord(winner.text)} and earlier leader ${cleanWord(earlierLeader.rival.text)} after each layer, ending at ${pct(layers.at(-1)?.final_p ?? 0, 0)}`
                  : `Chance of ${cleanWord(winner.text)} after each layer, ending at ${pct(layers.at(-1)?.final_p ?? 0, 0)}`
              }
            >
              {layers.map((l, idx) => {
                const isSelected = idx === selectedRow;
                const rivalP = earlierLeader ? earlierLeader.rivalProbs[idx] : 0;
                const winH = l.final_p >= 0.004 ? Math.max(2, l.final_p * 100) : 0;
                const rivH = rivalP !== undefined && rivalP >= 0.004 ? Math.max(2, rivalP * 100) : 0;
                return (
                  <button
                    key={`${l.name}-${idx}`}
                    type="button"
                    className={`fi-conf-col${isSelected ? " on" : ""}`}
                    title={
                      earlierLeader
                        ? `${l.layer < 0 ? "Before layer 0" : `After layer ${l.layer}`}: ${cleanWord(winner.text)} ${pct(l.final_p, 1)}, ${cleanWord(earlierLeader.rival.text)} ${rivalChance(rivalP)}`
                        : `${l.layer < 0 ? "Before layer 0" : `After layer ${l.layer}`}: ${pct(l.final_p, 2)}`
                    }
                    aria-label={`${l.layer < 0 ? "Start" : `Layer ${l.layer}`}: ${pct(l.final_p, 0)}`}
                    onClick={() => {
                      if (l.layer < 0) setFlowState({ selLayerNum: -1 });
                      else j.setSlot(idx - 1);
                    }}
                  >
                    {earlierLeader ? (
                      <span className="fi-pc-pair">
                        <i className="attn" style={{ height: `${rivH}%` }} />
                        <i className="mlp" style={{ height: `${winH}%` }} />
                      </span>
                    ) : (
                      <span className="fi-conf-track">
                        <i style={{ height: `${winH}%` }} />
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          </div>
          <div className="fi-chart-axis num">
            <span>embed ({pct(layers[0]?.final_p ?? 0, 0)})</span>
            <span className="fi-axis-sel">
              {selectedLayerNum < 0
                ? "selected: embed"
                : `selected: layer ${selectedName} (${pct(selectedLayerObj?.final_p ?? 0, 0)})`}
            </span>
            <span>layer {layers.at(-1)?.layer ?? j.nLayers - 1} ({pct(layers.at(-1)?.final_p ?? 0, 0)})</span>
          </div>
        </div>

        {/* 3. Existing "What it looked at" (AttentionBeams) and per-layer control view */}
        {stations.repeat && (
          <div className="fi-all-block fi-all-controls" data-testid="all-layers-controls">
            <div className="fi-subbar">
              <div className="fi-subhead">
                <h2>What it looked at, and what you can change</h2>
                <small>
                  {selectedLayerNum < 0
                    ? "This is before the first layer. Press a numbered layer above to change it."
                    : selectedAttnOff
                      ? `Layer ${selectedName} · its attention is switched off`
                      : `Layer ${selectedName} · the average of its ${nHeads || ""} heads. Open the layer to see each one.`}
                </small>
              </div>
              {selectedLayerNum >= 0 && (
                <button
                  type="button"
                  className="fi-pill-link"
                  onClick={() => onOpen("layer")}
                >
                  Open layer {selectedName} ›
                </button>
              )}
            </div>
            <div className="fi-change fi-all-station-wrap">{stations.repeat()}</div>
          </div>
        )}
      </div>

      {/* Collapsible sections in exact ground-rule order */}
      <div className="fi-sections">
        <details open>
          <summary>What happens</summary>
          <div className="fi-sec-body">
            <p>{repeatPlain}</p>
            <p>{confStep.plain as React.ReactNode}</p>
          </div>
        </details>

        <details>
          <summary>In your text</summary>
          <div className="fi-sec-body">
            {repeatNow && <p>{repeatNow}</p>}
            {confNow && <p>{confNow}</p>}
            {activeLayerObj && activeLayerObj.layer >= 0 && (
              <p>
                After layer <strong>{activeLayerObj.layer}</strong> it leans to{" "}
                <strong>{quotedWord(activeLayerObj.guess.text)}</strong> ({pct(activeLayerObj.guess.p, 0)}). In that layer attention added a
                list of strength <strong>{fmt(activeLayerObj.attn_norm, 1)}</strong> and the MLP one of strength{" "}
                <strong>{fmt(activeLayerObj.mlp_norm, 1)}</strong>. Strength is one number for a whole list: the bigger its numbers, the stronger it is.
              </p>
            )}
          </div>
        </details>

        <details>
          <summary>The exact maths</summary>
          <div className="fi-sec-body">
            {repeatMaths && <p>{repeatMaths}</p>}
            <p>{confStep.maths as React.ReactNode}</p>
          </div>
        </details>

        {shapes && <ShapesSection shapes={shapes} />}

        <details>
          <summary>Common mix-up</summary>
          <div className="fi-sec-body">
            <p>
              Odd signs or unrelated tokens in the early layers do <strong>not</strong> mean that the model was confused. Its notes are
              half done there, and they are not written for the dictionary yet. In training, only the notes after the last layer had to
              turn into a token.
            </p>
          </div>
        </details>

        <SeeAlsoSection partId="layers" onOpen={onOpen} />
      </div>
    </>
  );
}
