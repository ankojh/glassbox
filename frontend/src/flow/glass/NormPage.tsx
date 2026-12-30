import React from "react";
import { fmt } from "../../lib/color";
import { useLab } from "../../store";
import { useJourney } from "../journey/data";
import { LayerPicker, Note } from "../journey/parts";
import type { Quiz } from "../journey/steps";
import { QuizBox } from "../journey/Tutorials";
import type { PartId } from "./parts";
import { signed } from "./pictures";
import { BidiStrip, SeeAlsoSection, ShapesSection, quotedWord, shapesForPart } from "./partShared";
import type { WeightsSummary } from "./weights";

function fmtEps(eps: number | undefined): string {
  if (eps === undefined || !Number.isFinite(eps)) return "1e-6";
  if (eps === 0) return "0";
  return eps < 1e-3 ? eps.toExponential(0) : String(eps);
}

/** Norm screen (both pre-attention norm1 and pre-MLP norm2, each with its own real values). */
export function NormPage({
  which,
  onOpen,
  weights,
}: {
  which: "norm1" | "norm2";
  onOpen: (id: PartId) => void;
  weights: WeightsSummary | null;
}) {
  const j = useJourney();
  const arch = useLab((s) => s.info?.arch);
  const d = j.inside;
  const n = d ? (which === "norm2" ? d.mlp.norm : d.norm1) : null;
  const layerNum = d?.layer ?? j.flow.layers[j.slot + 1]?.layer ?? j.slot;
  const isLayerNorm = (n?.kind ?? arch?.norm_kind) === "layernorm";
  const normName = isLayerNorm ? "LayerNorm" : "RMSNorm";
  const normPlacement = arch?.norm_placement;
  const isPreNorm = normPlacement === "pre";
  const targetName = which === "norm1" ? "attention" : "the MLP";
  const shapes = shapesForPart(which, j, arch, weights);

  const eps = n?.eps ?? 1e-6;
  const rms = n?.rms ?? 0;
  const denom = isLayerNorm
    ? Math.sqrt((n?.var ?? 0) + eps)
    : Math.sqrt(rms * rms + eps);
  const x0 = n?.sample_before[0];
  const g0 = n?.sample_gain?.[0];
  const b0 = n?.sample_bias?.[0];
  const y0 = n?.sample_after[0];
  const scaleFactor = n && n.after > 1e-9 ? n.before / n.after : null;

  const quiz: Quiz = {
    q: "Why is only a copy evened out, and not the notes themselves?",
    options: [
      {
        t: "So that the notes stay whole, with a direct path from the first layer to the last",
        ok: true,
        why: "Right. Attention and the MLP read an evened-out copy. The notes go past the norm untouched, and that makes training work.",
      },
      {
        t: "Because the norm would delete the token IDs",
        why: "The IDs are gone long before: they were only used to look up the first list. The copy is there so that the notes themselves stay whole.",
      },
    ],
  };

  return (
    <>
      <div className="fi-picture">
        {/* Layer picker + switch between pre-attention and pre-MLP norms */}
        <div className="fi-subbar">
          <LayerPicker />
          <div className="fi-seg-switch" role="group" aria-label="Which norm in this layer">
            <button
              type="button"
              className={which === "norm1" ? "on" : ""}
              aria-pressed={which === "norm1"}
              onClick={() => onOpen("norm1")}
            >
              Before attention
            </button>
            <button
              type="button"
              className={which === "norm2" ? "on" : ""}
              aria-pressed={which === "norm2"}
              onClick={() => onOpen("norm2")}
            >
              Before MLP
            </button>
          </div>
        </div>

        {n ? (
          <>
            {!n.enabled && (
              <div className="fi-layer-notice" role="status">
                <p>
                  This norm is switched off in layer {layerNum}, so the numbers pass straight into {targetName} unchanged.
                </p>
              </div>
            )}

            {/* Clean strength transition before anything is opened (no unexplained symbols) */}
            <div
              className="fi-eq"
              data-testid="norm-worked-eq"
              aria-label={`Norm in layer ${layerNum}: strength ${fmt(n.before, 1)} to ${fmt(n.after, 1)}`}
            >
              <span>
                {fmt(n.before, 1)}
                <small>strength before</small>
              </span>
              <u>→</u>
              <span>
                {fmt(n.after, 1)}
                <small>strength after</small>
              </span>
            </div>

            {/* Before and after strips & consistent 1-decimal strengths (exact 2-3 decimals in The exact maths) */}
            <div className="fi-strip-pairs">
              <div className="fi-strip-row">
                <div className="fi-strip-head">
                  <b>Before</b>
                  <span className="num">strength {fmt(n.before, 1)}</span>
                </div>
                <BidiStrip
                  values={n.strip_before}
                  color="var(--fi-ink)"
                  label={`Residual stream before ${which === "norm1" ? "pre-attention" : "pre-MLP"} norm, strength ${fmt(n.before, 1)}, scaled to its own tallest bar`}
                />
              </div>
              <div className="fi-strip-row">
                <div className="fi-strip-head">
                  <b>After {normName}</b>
                  <span className="num">strength {fmt(n.after, 1)}</span>
                </div>
                <BidiStrip
                  values={n.strip_after}
                  color="var(--fi-blue)"
                  label={`Levelled copy after ${normName}, strength ${fmt(n.after, 1)}, scaled to its own tallest bar`}
                />
              </div>
            </div>

            <p className="fa-say">
              Strength is one number for the whole list of {j.dim.toLocaleString()}: the bigger its numbers, the stronger it is.{" "}
              {n.enabled && <>This model evens it out with <strong>{normName}</strong>: {isLayerNorm
                ? "every number is measured from the average and divided by how far they spread."
                : "every number is divided by the typical size of them all."}{" "}</>}
              Only this copy goes to {targetName}; the token’s notes stay at {fmt(n.before, 1)}.
            </p>
          </>
        ) : (
          <Note>
            {j.detailError ? `Could not load layer ${layerNum}: ${j.detailError}` : `Loading norm values for layer ${layerNum}…`}
          </Note>
        )}
      </div>

      {/* Collapsible sections in ground-rule order */}
      <div className="fi-sections">
        <details open>
          <summary>What happens</summary>
          <div className="fi-sec-body">
            <p>
              Every layer adds to a token’s running notes (the <strong>residual stream</strong>), so the numbers grow and get uneven.
              Before {targetName} reads them, a copy is brought to a steady level, like evening out the volume of a recording. The notes
              themselves stay as they are, and the next <strong>+</strong> adds to them.
            </p>
            <p>
              {isPreNorm ? (
                <>
                  In this model the norm comes before each half (<strong>pre-norm</strong>). The first transformers had it after the
                  addition (<em>post-norm</em>). That broke the direct path from layer to layer, and models with many layers were harder
                  to train.
                </>
              ) : (
                <>
                  In this model the norm works on a copy, right before {targetName}. So the notes keep a direct path from the first
                  layer to the last.
                </>
              )}
            </p>
          </div>
        </details>

        {n && (
          <details>
            <summary>In your text</summary>
            <div className="fi-sec-body">
              <p>
                For the last token {quotedWord(j.last.text)} in layer {layerNum} ({which === "norm1" ? "before attention" : "before the MLP"}),{" "}
                {normName} takes the list of {j.dim.toLocaleString()} numbers from strength <strong>{fmt(n.before, 2)}</strong> to{" "}
                <strong>{fmt(n.after, 2)}</strong>{scaleFactor && scaleFactor > 1.05 ? `, which is about ${fmt(scaleFactor, 1)} times smaller` : ""}.
                In the picture each strip is drawn to its own scale, so that you can compare the patterns.
              </p>
            </div>
          </details>
        )}

        <details>
          <summary>The exact maths</summary>
          <div className="fi-sec-body">
            <p>
              {isLayerNorm ? (
                <>
                  <strong>LayerNorm:</strong> <code>y = ((x − mean(x)) ÷ √(var(x) + ε)) × g + b</code>. Taking away the
                  mean (the average) centres the list on 0. Dividing by <code>√(var + ε)</code> sets its spread to 1. The tiny{" "}
                  <code>ε</code> prevents a division by zero. Two learned lists come last: <code>g</code> (gain) multiplies each number
                  and <code>b</code> (bias) shifts it, so each of the {j.dim.toLocaleString()} places can have a level of its own.
                </>
              ) : (
                <>
                  <strong>RMSNorm:</strong> <code>y = (x ÷ √(RMS² + ε)) × g</code>. RMS stands for root mean square,{" "}
                  <code>√(mean(x²))</code>: how large a typical one of the {j.dim.toLocaleString()} numbers is. Dividing by it brings the
                  list to a steady level, and the tiny <code>ε</code> prevents a division by zero. The learned list <code>g</code> (gain)
                  then multiplies each number, so each of the {j.dim.toLocaleString()} places can have a level of its own.
                </>
              )}
            </p>

            {n && (
              <>
                <div className="fi-math-chips" aria-label={`Layer ${layerNum} norm values`}>
                  <span className="fi-math-chip"><strong>In layer {layerNum}:</strong></span>
                  {isLayerNorm ? (
                    <>
                      <span className="fi-math-chip">mean = <code>{signed(n.mean ?? 0, 3)}</code></span>
                      <span className="fi-math-chip">var = <code>{fmt(n.var ?? 0, 3)}</code></span>
                      <span className="fi-math-chip"><code>ε = {fmtEps(eps)}</code></span>
                      <span className="fi-math-chip">divisor <code>√(var + ε) = {fmt(denom, 3)}</code></span>
                    </>
                  ) : (
                    <>
                      <span className="fi-math-chip">root mean square <code>RMS = {fmt(rms, 3)}</code></span>
                      <span className="fi-math-chip"><code>ε = {fmtEps(eps)}</code></span>
                      <span className="fi-math-chip">divisor <code>√(RMS² + ε) = {fmt(denom, 3)}</code></span>
                    </>
                  )}
                </div>

                {/* Concrete worked arithmetic on number #1 (each operator glued to its following operand) */}
                {n.enabled && x0 !== undefined && y0 !== undefined && (
                  <div className="fi-worked-box" data-testid="norm-worked-first">
                    <span className="fi-cap">The first of {j.dim.toLocaleString()} numbers, worked out</span>
                    <div className="fi-worked-line">
                      {isLayerNorm ? (
                        <>
                          <span className="fi-op-term">
                            <span>({signed(x0, 3)} − {(n.mean ?? 0) < 0 ? `(${signed(n.mean ?? 0, 3)})` : signed(n.mean ?? 0, 3)})<small>x₁ − mean</small></span>
                          </span>
                          <span className="fi-op-term">
                            <u>÷</u>
                            <span>{denom.toFixed(3)}<small>√(var + ε)</small></span>
                          </span>
                          {g0 !== undefined && (
                            <span className="fi-op-term">
                              <u>×</u>
                              <span>{signed(g0, 3)}<small>gain g₁</small></span>
                            </span>
                          )}
                          {b0 !== undefined && (
                            <span className="fi-op-term">
                              <u>+</u>
                              <span>{b0 < 0 ? `(${signed(b0, 3)})` : signed(b0, 3)}<small>bias b₁</small></span>
                            </span>
                          )}
                          <span className="fi-op-term">
                            <u>=</u>
                            <strong>{signed(y0, 3)}<small>output y₁</small></strong>
                          </span>
                        </>
                      ) : (
                        <>
                          <span className="fi-op-term">
                            <span>{signed(x0, 3)}<small>input x₁</small></span>
                          </span>
                          <span className="fi-op-term">
                            <u>÷</u>
                            <span>{denom.toFixed(3)}<small>√(RMS² + ε)</small></span>
                          </span>
                          {g0 !== undefined && (
                            <span className="fi-op-term">
                              <u>×</u>
                              <span>{signed(g0, 3)}<small>gain g₁</small></span>
                            </span>
                          )}
                          <span className="fi-op-term">
                            <u>=</u>
                            <strong>{signed(y0, 3)}<small>output y₁</small></strong>
                          </span>
                        </>
                      )}
                    </div>
                  </div>
                )}

                {/* First 4 numbers table, sized cleanly so all 4 columns fit at 390 px */}
                <div className="jr-scroll">
                  <table className="jr-tbl fi-num-tbl" aria-label="First 4 numbers before and after normalization">
                    <thead>
                      <tr>
                        <th>First 4</th>
                        {n.sample_before.map((_, i) => (
                          <th key={i}>#{i + 1}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td>Before (x)</td>
                        {n.sample_before.map((x, i) => (
                          <td key={i} className="num">{signed(x, 3)}</td>
                        ))}
                      </tr>
                      {n.sample_gain && (
                        <tr>
                          <td>Gain (g)</td>
                          {n.sample_gain.map((g, i) => (
                            <td key={i} className="num">{signed(g, 3)}</td>
                          ))}
                        </tr>
                      )}
                      {isLayerNorm && n.sample_bias && (
                        <tr>
                          <td>Bias (b)</td>
                          {n.sample_bias.map((b, i) => (
                            <td key={i} className="num">{signed(b, 3)}</td>
                          ))}
                        </tr>
                      )}
                      <tr>
                        <td><b>After (y)</b></td>
                        {n.sample_after.map((y, i) => (
                          <td key={i} className="num"><b>{signed(y, 3)}</b></td>
                        ))}
                      </tr>
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </div>
        </details>

        <details>
          <summary>RMSNorm or LayerNorm?</summary>
          <div className="fi-sec-body">
            <div className="fi-compare-wrap" data-testid="norm-comparison">
              <div className="fi-compare-head">
                <span className="fi-model-badge">This model uses {normName}</span>
                <small>
                  {isPreNorm
                    ? `On a copy, right before ${targetName} (pre-norm)`
                    : `On a copy, right before ${targetName}`}
                </small>
              </div>
              <div className="fi-compare-grid">
                <div className={`fi-compare-card${!isLayerNorm ? " active" : ""}`}>
                  <b>RMSNorm</b>
                  <code>y = (x ÷ √(mean(x²) + ε)) × g</code>
                  <p>
                    Divides by the typical size of the {j.dim.toLocaleString()} numbers, then multiplies by the learned gain{" "}
                    <code>g</code>. It takes no mean away and has no bias, so it is simpler and faster, and works about as well.
                  </p>
                </div>
                <div className={`fi-compare-card${isLayerNorm ? " active" : ""}`}>
                  <b>LayerNorm</b>
                  <code>y = ((x − mean(x)) ÷ √(var(x) + ε)) × g + b</code>
                  <p>
                    Moves the list so that its average is 0 and divides by its spread (the standard deviation). Then come a learned
                    gain <code>g</code> and a learned bias <code>b</code>. Used in GPT-2 and other older transformers.
                  </p>
                </div>
              </div>
            </div>
          </div>
        </details>

        {shapes && <ShapesSection shapes={shapes} />}

        <details>
          <summary>Common mix-up</summary>
          <div className="fi-sec-body">
            <p>
              The norm does <strong>not</strong> shrink the token’s notes. Only the copy that goes into {targetName} is evened out. In the
              drawing of the layer you can see it: the notes go past the norm and meet the result of {targetName} at the{" "}
              <strong>+</strong>.
            </p>
          </div>
        </details>

        <details>
          <summary>Quick check</summary>
          <div className="fi-sec-body">
            <QuizBox quiz={quiz} />
          </div>
        </details>

        <SeeAlsoSection partId={which} onOpen={onOpen} />
      </div>
    </>
  );
}
