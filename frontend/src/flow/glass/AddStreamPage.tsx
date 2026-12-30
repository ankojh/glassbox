import React, { useMemo } from "react";
import { fmt, pct } from "../../lib/color";
import { useLab } from "../../store";
import { useJourney } from "../journey/data";
import { LayerPicker, Note } from "../journey/parts";
import { stepById, type Quiz } from "../journey/steps";
import { QuizBox } from "../journey/Tutorials";
import type { PartId } from "./parts";
import { signed } from "./pictures";
import { BidiStrip, SeeAlsoSection, ShapesSection, quotedWord, shapesForPart } from "./partShared";
import type { WeightsSummary } from "./weights";

/** Shorten a segment end by `trim` pixels along its direction so arrowheads meet a joint cleanly without colliding. */
function shortenEnd(x1: number, y1: number, x2: number, y2: number, trim: number): [number, number] {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len <= trim + 2) return [x2, y2];
  const f = (len - trim) / len;
  return [x1 + dx * f, y1 + dy * f];
}

/** Geometric 2D triangle showing why |old + new| depends on the angle between the two lists of numbers. */
function VectorTriangle({
  oldNorm,
  newNorm,
  resNorm,
  angleDeg,
  halfLabel,
}: {
  oldNorm: number;
  newNorm: number;
  resNorm: number;
  angleDeg: number | null | undefined;
  halfLabel: string;
}) {
  if (newNorm <= 1e-9 || angleDeg == null) {
    return (
      <div className="fi-vec-explain" data-testid="add-direction-card">
        <p>
          <strong>Nothing is added (+&nbsp;0.0).</strong> {halfLabel === "MLP" ? "The MLP" : "Attention"} is switched off, so the list stays as it was, at
          strength <strong>{fmt(resNorm, 1)}</strong>.
        </p>
      </div>
    );
  }

  // Exact 2D projection in the plane spanned by (old, new):
  // old = (oldNorm, 0)
  // new = (newNorm * cos(theta), newNorm * sin(theta))
  // res = old + new -> exact length equals resNorm.
  const rad = (angleDeg * Math.PI) / 180;
  const ax = oldNorm;
  const rx = ax + newNorm * Math.cos(rad);
  const ry = Math.max(newNorm * Math.sin(rad), 0);

  // Reserve space for the 0° dotted reference extension past p1 so the angle arc always fits inside the box.
  const extData = Math.max(oldNorm * 0.24, newNorm * 0.4);
  const minX = Math.min(0, ax, rx);
  const maxX = Math.max(0, ax + extData, rx);
  const spanX = Math.max(maxX - minX, 1e-6);

  const W = 360;
  const padL = 22;
  const padR = 24;
  const padT = 36;
  const padB = 34;
  const maxTriH = 148;
  const scale = Math.min((W - padL - padR) / spanX, maxTriH / Math.max(ry, 1e-6));
  const triH = Math.max(46, ry * scale);
  const H = Math.ceil(padT + triH + padB);

  const usedW = spanX * scale;
  const ox = padL + (W - padL - padR - usedW) / 2 - minX * scale;
  const oy = padT + triH;

  const p0: [number, number] = [ox, oy];
  const p1: [number, number] = [ox + ax * scale, oy];
  const p2: [number, number] = [ox + rx * scale, oy - ry * scale];

  // Shorten orange and blue arrows cleanly before p2 so their arrowheads never stack into one blob.
  const [addEndX, addEndY] = shortenEnd(p1[0], p1[1], p2[0], p2[1], 6);
  const [resEndX, resEndY] = shortenEnd(p0[0], p0[1], p2[0], p2[1], 6);
  const [oldEndX, oldEndY] = shortenEnd(p0[0], p0[1], p1[0], p1[1], 4);

  // Draw the actual angle arc at p1 between the 0° forward continuation of `old` and the orange `+ half` arrow.
  const newPxLen = Math.hypot(p2[0] - p1[0], p2[1] - p1[1]);
  const arcR = Math.min(28, Math.max(15, newPxLen * 0.44));
  const extEndX = Math.min(W - 8, p1[0] + arcR + 12);
  const arcStartX = p1[0] + arcR;
  const arcStartY = p1[1];
  const arcEndX = p1[0] + arcR * Math.cos(rad);
  const arcEndY = p1[1] - arcR * Math.sin(rad);
  const largeArc = angleDeg > 180 ? 1 : 0;
  const arcPath = `M ${arcStartX.toFixed(1)} ${arcStartY.toFixed(1)} A ${arcR.toFixed(1)} ${arcR.toFixed(1)} 0 ${largeArc} 0 ${arcEndX.toFixed(1)} ${arcEndY.toFixed(1)}`;
  const wedgePath = `M ${p1[0].toFixed(1)} ${p1[1].toFixed(1)} L ${arcStartX.toFixed(1)} ${arcStartY.toFixed(1)} A ${arcR.toFixed(1)} ${arcR.toFixed(1)} 0 ${largeArc} 0 ${arcEndX.toFixed(1)} ${arcEndY.toFixed(1)} Z`;

  // Position angle degree tag right next to the arc midpoint.
  const halfRad = rad / 2;
  const angLblR = arcR + 14;
  const angLblX = Math.min(W - 10, Math.max(20, p1[0] + angLblR * Math.cos(halfRad)));
  const angLblY = Math.max(20, p1[1] - angLblR * Math.sin(halfRad) + 4);

  const addMidX = (p1[0] + p2[0]) / 2;
  const addMidY = (p1[1] + p2[1]) / 2;
  const resMidX = (p0[0] + p2[0]) / 2;
  const resMidY = (p0[1] + p2[1]) / 2;

  // Keep labels crisp (>= 13.5px on screen at 390px) and strictly inside the SVG viewBox.
  const addNearRight = addMidX > W * 0.56;
  const addLblX = addNearRight ? W - 6 : Math.min(W - 6, addMidX + 10);
  const addLblY = addNearRight ? Math.max(18, p2[1] - 15) : Math.max(20, addMidY - 8);
  const addAnchor = addNearRight ? "end" : "start";

  const resNearLeft = resMidX < 114;
  const resLblX = resNearLeft ? Math.max(6, resMidX + 10) : Math.max(6, resMidX - 10);
  const resLblY = Math.max(20, resMidY - 9);
  const resAnchor = resNearLeft ? "start" : "end";

  const plainSum = oldNorm + newNorm;
  const who = halfLabel === "MLP" ? "the MLP" : halfLabel;
  const relation =
    angleDeg < 80
      ? `Here ${who} pushes partly the same way, so the strength grows to ${fmt(resNorm, 1)}. It would be ${fmt(plainSum, 1)} only if both arrows pointed exactly the same way.`
      : angleDeg > 100
        ? `Here ${who} pushes partly against what was there, so the strength goes from ${fmt(oldNorm, 1)} to ${fmt(resNorm, 1)}.`
        : `Here ${who} pushes almost sideways, so ${fmt(oldNorm, 1)} and ${fmt(newNorm, 1)} make ${fmt(resNorm, 1)}, not ${fmt(plainSum, 1)}.`;

  return (
    <div className="fi-vec-explain" data-testid="add-direction-card">
      <div className="fi-vec-head">
        <b>Why strengths don’t simply add up</b>
        <span className="num">angle {angleDeg.toFixed(1)}°</span>
      </div>
      <svg
        className="fi-vec-svg"
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`Arrow addition drawing: old stream ${fmt(oldNorm, 1)} plus ${halfLabel} ${fmt(newNorm, 1)} at an angle of ${angleDeg.toFixed(1)} degrees gives new stream ${fmt(resNorm, 1)}`}
      >
        <defs>
          <marker id="fi-arr-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--fi-ink)" />
          </marker>
          <marker id="fi-arr-spark" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--fi-spark)" />
          </marker>
          <marker id="fi-arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--fi-blue)" />
          </marker>
        </defs>

        {/* Dotted 0° forward continuation of old stream + shaded angle arc */}
        <line
          x1={p1[0]} y1={p1[1]} x2={extEndX} y2={p1[1]}
          stroke="var(--fi-dim)" strokeWidth="1.4" strokeDasharray="3 3"
        />
        <path d={wedgePath} fill="var(--fi-spark)" opacity="0.16" />
        <path d={arcPath} fill="none" stroke="var(--fi-spark-ink)" strokeWidth="1.6" />
        <text
          x={angLblX}
          y={angLblY}
          textAnchor={angleDeg < 110 ? "start" : "middle"}
          fill="var(--fi-spark-ink)"
          fontSize="16"
          fontWeight="600"
        >
          {angleDeg.toFixed(0)}°
        </text>

        {/* Old stream arrow */}
        <line
          x1={p0[0]} y1={p0[1]} x2={oldEndX} y2={oldEndY}
          stroke="var(--fi-ink)" strokeWidth="2.8" markerEnd="url(#fi-arr-ink)"
        />
        {/* Added update arrow from tip of old */}
        <line
          x1={p1[0]} y1={p1[1]} x2={addEndX} y2={addEndY}
          stroke="var(--fi-spark)" strokeWidth="2.8" markerEnd="url(#fi-arr-spark)"
        />
        {/* Resultant arrow */}
        <line
          x1={p0[0]} y1={p0[1]} x2={resEndX} y2={resEndY}
          stroke="var(--fi-blue)" strokeWidth="2.8" strokeDasharray="6 4" markerEnd="url(#fi-arr-blue)"
        />
        {/* Clean shared endpoint dot so the two arrowheads never collide into one blob */}
        <circle cx={p2[0]} cy={p2[1]} r="3.6" fill="var(--fi-blue)" />

        {/* Labels: 16px in 360px viewBox renders >= 13.5px even on a 390px phone */}
        <text
          x={Math.min(W - 60, Math.max(56, (p0[0] + p1[0]) / 2))}
          y={oy + 24}
          textAnchor="middle"
          fill="var(--fi-ink)"
          fontSize="16"
          fontWeight="600"
        >
          old {fmt(oldNorm, 1)}
        </text>
        <text
          x={addLblX}
          y={addLblY}
          textAnchor={addAnchor}
          fill="var(--fi-spark-ink)"
          fontSize="16"
          fontWeight="600"
        >
          + {halfLabel} {fmt(newNorm, 1)}
        </text>
        <text
          x={resLblX}
          y={resLblY}
          textAnchor={resAnchor}
          fill="var(--fi-link)"
          fontSize="16"
          fontWeight="600"
        >
          result {fmt(resNorm, 1)}
        </text>
      </svg>
      <p>
        The arrows show which way each list points. At 0° both push the same way, at 90° sideways, at 180° against each other.{" "}
        {relation}
      </p>
    </div>
  );
}

/** Add to the stream screen (both add1 after attention and add2 after MLP). */
export function AddStreamPage({
  which,
  onOpen,
  weights,
}: {
  which: "add1" | "add2";
  onOpen: (id: PartId) => void;
  weights: WeightsSummary | null;
}) {
  const j = useJourney();
  const arch = useLab((s) => s.info?.arch);
  const d = j.inside;
  const layerNum = d?.layer ?? j.flow.layers[j.slot + 1]?.layer ?? j.slot;
  const isAttn = which === "add1";
  const halfLabel = isAttn ? "attention" : "MLP";
  const shapes = shapesForPart(which, j, arch, weights);

  const from = d ? (isAttn ? d.stream.pre : d.stream.mid) : null;
  const add = d ? (isAttn ? d.stream.attn : d.stream.mlp) : null;
  const to = d ? (isAttn ? d.stream.mid : d.stream.post) : null;
  const cols = isAttn ? [0, 1, 2] : [2, 3, 4];

  // Share scale between old and new stream strips; scale the orange update strip to itself so its pattern stays clearly visible.
  const streamScale = useMemo(() => {
    if (!from || !to) return undefined;
    return Math.max(...[...from.strip, ...to.strip].map(Math.abs), 1e-9);
  }, [from, to]);

  const quiz: Quiz = isAttn
    ? {
        q: "Can adding a list of strength 30 make the total strength smaller?",
        options: [
          {
            t: "Yes, if it points partly the other way and cancels some of what was there",
            ok: true,
            why: "Right. It is like walking forward and then partly back: you end up closer to where you started.",
          },
          {
            t: "No, adding always makes the total bigger",
            why: "A strength is never below zero, but the numbers inside the lists can be. A plus and a minus cancel each other.",
          },
        ],
      }
    : stepById.addmlp.quiz!;

  return (
    <>
      <div className="fi-picture">
        <div className="fi-subbar">
          <LayerPicker />
          <div className="fi-seg-switch" role="group" aria-label="Which addition in this layer">
            <button
              type="button"
              className={isAttn ? "on" : ""}
              aria-pressed={isAttn}
              onClick={() => onOpen("add1")}
            >
              After attention
            </button>
            <button
              type="button"
              className={!isAttn ? "on" : ""}
              aria-pressed={!isAttn}
              onClick={() => onOpen("add2")}
            >
              After MLP
            </button>
          </div>
        </div>

        {d && from && add && to ? (
          <>
            {add.norm === 0 && (
              <div className="fi-layer-notice" role="status">
                <p>
                  <strong>{isAttn ? "Attention" : "MLP"} is switched off in layer {layerNum}</strong>, so it adds{" "}
                  <strong>+&nbsp;0.0</strong> and nothing changes.
                </p>
              </div>
            )}

            {/* Strengths headline equation */}
            <div
              className="fi-eq"
              data-testid="add-worked-eq"
              aria-label={`Stream addition: ${fmt(from.norm, 1)} plus ${fmt(add.norm, 1)} gives ${fmt(to.norm, 1)}`}
            >
              <span>
                {fmt(from.norm, 1)}
                <small>the notes before</small>
              </span>
              <u>+</u>
              <span className="fi-eq-spark">
                {fmt(add.norm, 1)}
                <small>from {halfLabel}</small>
              </span>
              <span className="fi-eq-res">
                <u>→</u>
                <span>
                  {fmt(to.norm, 1)}
                  <small>the notes after</small>
                </span>
              </span>
            </div>

            <p className="fa-say">
              A token’s running notes, the <strong>residual stream</strong>, are a list of {j.dim.toLocaleString()} numbers. Strength is one number for a whole list: the bigger its numbers, the stronger it is.
            </p>

            {/* Larger, tighter arrow drawing with drawn angle arc and non-overlapping arrowheads */}
            <VectorTriangle
              oldNorm={from.norm}
              newNorm={add.norm}
              resNorm={to.norm}
              angleDeg={add.angle_deg}
              halfLabel={halfLabel}
            />
          </>
        ) : (
          <Note>
            {j.detailError ? `Could not load layer ${layerNum}: ${j.detailError}` : `Loading addition values for layer ${layerNum}…`}
          </Note>
        )}
      </div>

      {/* Collapsible sections in exact ground-rule order */}
      <div className="fi-sections">
        <details open>
          <summary>What happens</summary>
          <div className="fi-sec-body">
            <p>
              {isAttn
                ? "Attention’s result is added to the token’s notes, number by number. Nothing is wiped: the token keeps what it had, and gains what attention brought from earlier tokens."
                : "The MLP’s result is added to the token’s notes, number by number. That ends the layer: the list leaves as long as it came in, ready for the next layer."}
            </p>
          </div>
        </details>

        {d && from && add && to && (
          <details>
            <summary>In your text</summary>
            <div className="fi-sec-body">
              <p>
                In layer {layerNum}, {isAttn ? "attention" : "the MLP"} adds a list of strength <strong>{fmt(add.norm, 2)}</strong> to notes
                of strength <strong>{fmt(from.norm, 2)}</strong>
                {add.angle_deg != null && (
                  <>
                    , at an angle of <strong>{add.angle_deg.toFixed(1)}°</strong>
                  </>
                )}
                . The result has strength <strong>{fmt(to.norm, 2)}</strong>.
              </p>

              {/* Old & Result share one scale; orange update strip scales to itself so its pattern stays visible */}
              <div className="fi-strip-pairs">
                <div className="fi-strip-row">
                  <div className="fi-strip-head">
                    <b>Before</b>
                    <span className="num">strength {fmt(from.norm, 1)}</span>
                  </div>
                  <BidiStrip
                    values={from.strip}
                    scale={streamScale}
                    color="var(--fi-ink)"
                    label={`Old residual stream before ${halfLabel} addition, strength ${fmt(from.norm, 1)}`}
                  />
                </div>
                <div className="fi-strip-row">
                  <div className="fi-strip-head">
                    <b>+ {halfLabel}</b>
                    <span className="num">strength {fmt(add.norm, 1)} · drawn to its own scale</span>
                  </div>
                  <BidiStrip
                    values={add.strip}
                    color="var(--fi-spark)"
                    label={`Update added by ${halfLabel}, strength ${fmt(add.norm, 1)}, scaled to its own tallest bar so its pattern stays visible`}
                  />
                </div>
                <div className="fi-strip-row">
                  <div className="fi-strip-head">
                    <b>= Result</b>
                    <span className="num">strength {fmt(to.norm, 1)}</span>
                  </div>
                  <BidiStrip
                    values={to.strip}
                    scale={streamScale}
                    color="var(--fi-blue)"
                    label={`New residual stream after ${halfLabel} addition, strength ${fmt(to.norm, 1)}`}
                  />
                </div>
              </div>

              {from.top[0] && to.top[0] && (
                <p>
                  Had the model to answer right here, it would lean to {quotedWord(from.top[0].text)} ({pct(from.top[0].p, 0)}) before this
                  step and to {quotedWord(to.top[0].text)} ({pct(to.top[0].p, 0)}) after it. This is only an early reading.
                </p>
              )}
            </div>
          </details>
        )}

        <details>
          <summary>The exact maths</summary>
          <div className="fi-sec-body">
            <p>
              {isAttn ? (
                <><code>x<sub>mid</sub> = x + attention(norm(x))</code></>
              ) : (
                <><code>x<sub>out</sub> = x<sub>mid</sub> + mlp(norm(x<sub>mid</sub>))</code></>
              )}
: each of the {j.dim.toLocaleString()} numbers is added to its partner. The strength of the result follows from the angle θ between
              the two lists (the law of cosines): <code>|a + b|² = |a|² + |b|² + 2|a||b|cos θ</code>. Here <code>|a|</code> is the strength of list a: square all its numbers, add them up, take the root
              {add && add.angle_deg != null && add.cos != null && (
                <>
. In your text <code>θ = {add.angle_deg.toFixed(1)}°</code> and{" "}
                  <code>cos θ = {add.cos >= 0 ? "+" : ""}{signed(add.cos, 2)}</code>
                </>
              )}
              . Strengths simply add up only when <code>θ = 0°</code>.
            </p>

            {d && (
              <div className="jr-scroll">
                <table className="jr-tbl fi-num-tbl" aria-label="First 4 numbers: old plus new equals result">
                  <thead>
                    <tr>
                      <th>First 4</th>
                      <th>Old</th>
                      <th>+ {halfLabel}</th>
                      <th>= Result</th>
                    </tr>
                  </thead>
                  <tbody>
                    {d.stream.sample.map((row, i) => (
                      <tr key={i}>
                        <td>#{i + 1}</td>
                        <td className="num">{signed(row[cols[0]], 3)}</td>
                        <td className="num">{row[cols[1]] >= 0 ? "+" : ""}{signed(row[cols[1]], 3)}</td>
                        <td className="num"><b>{signed(row[cols[2]], 3)}</b></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            <p>
              <strong>Why add, and not replace?</strong> Adding leaves a direct path from the first layer to the last. In training,
              the correction for every mistake (the gradient) travels back along that path. Without it, the correction would fade on
              its way through {j.nLayers} layers, and the first ones would hardly learn.
            </p>
          </div>
        </details>

        {shapes && <ShapesSection shapes={shapes} />}

        <details>
          <summary>Common mix-up</summary>
          <div className="fi-sec-body">
            <p>
              A smaller strength after adding does not mean that something went wrong. When a result points more than 90° away from the
              notes, it cancels part of them. That is how a layer can take back a wrong guess, or clear a note that has done its job.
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
