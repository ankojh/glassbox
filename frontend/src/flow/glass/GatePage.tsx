import React, { useMemo } from "react";
import type { OpenMlp } from "../journey/data";
import { stepById } from "../journey/steps";
import { PartLink, Say, Sec, StepTail, ToolLink, signed, useWidth, type AttnPageProps } from "./attnShared";
import { EditedMlp, MlpBar, MlpWaiting, curveOf, decimalsFor, useMlp, useNeurons, val } from "./mlpShared";
import { WorkedNeuronSum } from "./pictures";

const range = (a: number, b: number, n: number) => Array.from({ length: n + 1 }, (_, i) => a + ((b - a) * i) / n);

/** The curve in small, with the followed neuron on it. */
export function MiniCurve({ m }: { m: OpenMlp }) {
  const f = curveOf(m.activation).f;
  if (!f) return <span className="fi-m fi-m-off">{m.activation}</span>;
  const hi = Math.max(3, m.neuron.gate * 1.15), lo = Math.min(-4, m.neuron.gate * 1.15);
  const ys = range(lo, hi, 60).map(f), top = Math.max(...ys, m.neuron.opened), low = Math.min(...ys, 0);
  const X = (v: number) => ((v - lo) / (hi - lo)) * 150 + 5, Y = (v: number) => 39 - ((v - low) / (top - low || 1)) * 34;
  return (
    <span className="fi-m">
      <svg className="fa-mini" viewBox="0 0 160 44" preserveAspectRatio="xMinYMid meet" role="img" aria-label={`The ${curveOf(m.activation).name} curve with neuron ${m.neuron.n} on it`}>
        <polyline points={range(lo, hi, 60).map((v, i) => `${X(v)},${Y(ys[i])}`).join(" ")} fill="none" stroke="var(--fi-line)" strokeWidth="2.5" strokeLinejoin="round" strokeLinecap="round" />
        <circle cx={X(m.neuron.gate)} cy={Y(m.neuron.opened)} r="5" fill="var(--fi-spark)" />
      </svg>
    </span>
  );
}

/** The curve with every neuron of this word at its real place. */
function Curve({ m, into }: { m: OpenMlp; into: Float32Array }) {
  const [ref, w] = useWidth<HTMLDivElement>();
  const c = curveOf(m.activation), f = c.f, nr = m.neuron, gated = m.kind === "gated";
  const H = 270, L = 12, R = 12, T = 22, B = 34;
  const geo = useMemo(() => {
    if (!f) return null;
    let lo = -4, hi = 3;
    for (const v of into) { if (v < lo) lo = v; if (v > hi) hi = v; }
    const pad = (hi - lo) * 0.04;
    lo -= pad; hi += pad;
    const ys = range(lo, hi, 160).map(f);
    return { lo, hi, low: Math.min(0, ...ys), top: Math.max(...ys) };
  }, [f, into]);
  if (!f || !geo) return <p className="fa-say">The curve of this model, {m.activation}, is not drawn here. The numbers above are its real ones.</p>;
  const X = (v: number) => L + ((v - geo.lo) / (geo.hi - geo.lo)) * (w - L - R), Y = (v: number) => T + (1 - (v - geo.low) / (geo.top - geo.low)) * (H - T - B);
  const x = X(nr.gate), y = Y(nr.opened);
  const left = x > w * 0.6;
  return (
    <div ref={ref} className="fm-curve">
      {w > 0 && (
        <svg width={w} height={H} role="img" aria-label={`The ${c.name} curve. Neuron ${nr.n} comes in at ${signed(nr.gate, 2)} and comes out at ${signed(nr.opened, 2)}.`}>
          <line x1={L} x2={w - R} y1={Y(0)} y2={Y(0)} className="axis" />
          <line x1={X(0)} x2={X(0)} y1={T} y2={Y(0) + 6} className="axis" />
          <polyline points={range(geo.lo, geo.hi, 160).map((v) => `${X(v)},${Y(f(v))}`).join(" ")} className="line" />
          {/* One path with a round dot per neuron: far lighter than a circle each. */}
          <path d={Array.from(into, (v) => `M${X(v).toFixed(1)} ${Y(f(v)).toFixed(1)}h0`).join("")} className="dots" />
          <polyline points={`${x},${Y(0)} ${x},${y} ${X(0)},${y}`} className="guide" />
          <circle cx={x} cy={y} r="8" className="now" />
          <text x={x + (left ? -14 : 14)} y={Math.max(16, y - 8)} textAnchor={left ? "end" : "start"} className="now-name">neuron {nr.n}</text>
          <text x={L} y={H - 8}>{gated ? "shut" : "held back"}</text>
          <text x={X(0)} y={H - 8} textAnchor="middle">0</text>
          <text x={w - R} y={H - 8} textAnchor="end">{gated ? "wide open" : "let through"}</text>
        </svg>
      )}
    </div>
  );
}

/** The sum behind one neuron: 1.22 opens to 0.94, × 2.61 = 2.45. */
export function WorkedNeuron({ m }: { m: OpenMlp }) {
  return <WorkedNeuronSum nr={m.neuron} />;
}

export function GatePage({ onOpen, weights }: AttnPageProps) {
  const { j, m } = useMlp();
  const data = useNeurons(m);
  const step = stepById.neurons;
  const nr = m?.neuron, gated = m?.kind !== "plain", c = m ? curveOf(m.activation) : null;
  const silu = m?.activation === "silu";
  const shut = nr && nr.opened < 0.05;
  // Sum shown in the maths section: g × sigmoid(g), with as many decimals as it takes to come out right.
  const sig = nr ? 1 / (1 + Math.exp(-nr.gate)) : 0, k = nr ? Math.max(3, decimalsFor(nr.gate, sig, nr.opened, 2)) : 3;

  return (
    <>
      <div className="fi-picture">
        <MlpBar />
        {m && <EditedMlp m={m} />}
        {m && nr && data ? (
          <>
            <WorkedNeuron m={m} />
            <Curve m={m} into={data.into} />
            <Say>
              {gated
                ? <>Each dot is one neuron; the curve turns its gate into how far it opens, from shut on the left to wide open on the right. {shut ? `Neuron ${nr.n} stays as good as shut, so little of its content gets out.` : `Neuron ${nr.n} opens to ${signed(nr.opened, 2)}, and its content is multiplied by that.`}</>
                : <>Each dot is one neuron. The curve holds back those on the left and lets those on the right through: neuron {nr.n} goes in at {signed(nr.gate, 2)} and comes out at {val(nr.act)}.</>}
            </Say>
          </>
        ) : <MlpWaiting />}
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open>
          <p>{gated ? step.plain as React.ReactNode : "Every number goes through the same curve. Clearly negative numbers come out close to zero, large ones almost unchanged. Without this bend, many layers could do no more than one."}</p>
          {gated && c?.gated === "SwiGLU" && <p>A gate with this curve is called <strong>SwiGLU</strong>: “Swi” from Swish, another name for the curve, and “GLU” for gated linear unit.</p>}
        </Sec>
        {m && nr && (
          <Sec t="In your text">
            <p>
              For the last token, {m.open.toLocaleString()} of {m.width.toLocaleString()} {gated ? "gates are" : "numbers are"} above zero and the others below. {step.now?.(j)}
            </p>
            {gated && nr.up !== null && (
              <p>
                {nr.act < 0 ? `Neuron ${nr.n} has a result below zero, because ${nr.up < 0 && nr.opened > 0 ? "its content is negative" : "its gate comes out slightly below zero"}. It then pushes the opposite way; it is not weaker for that.`
                  : "A result can also be below zero. Such a neuron pushes the opposite way; it is not weaker for that."}
              </p>
            )}
          </Sec>
        )}
        <Sec t="The exact maths">
          {gated ? <p>{silu ? <><code>result = SiLU(gate) × content</code>, where <code>SiLU(g) = g × sigmoid(g)</code>: close to 0 for clearly negative g, close to g for large g.</> : <><code>result = {c?.name}(gate) × content</code>. The curve can be different in another model.</>}</p>
            : <p><code>result = {c?.name}(h)</code>, applied to each of the {m?.width.toLocaleString()} numbers.{m && (m.activation === "gelu_new" || m.activation === "gelu_pytorch_tanh") && <> This checkpoint uses the tanh approximation (<code>{m.activation}</code>).</>}</p>}
          {m && nr && silu && (
            <p>
              For neuron {nr.n}: <code>sigmoid({signed(nr.gate, k)}) = {sig.toFixed(k)}</code>, so{" "}
              <code>SiLU = {signed(nr.gate, k)} × {sig.toFixed(k)} = {signed(nr.opened, 2)}</code>. Sigmoid squeezes any number into the range from 0 to 1.
            </p>
          )}
        </Sec>
        <Sec t={gated ? "Which curve, and what if there is no gate?" : "This model has no gate"}>
          {gated ? (
            <>
              <p>This model uses {c?.name}{c?.gated && <>; together with the gate that is called <strong>{c.gated}</strong></>}. Other models use GELU or ReLU, which bend in much the same way.</p>
              <p>Older models such as GPT-2 have no gate. They widen the list once, and what comes out of the curve is the result: no second list, no multiplication.</p>
            </>
          ) : (
            <p>It widens the list once, and what comes out of the {c?.name} curve is the result. Many newer models make a second list, the gate, and multiply the two; that is called a gated MLP, for example <strong>SwiGLU</strong>.</p>
          )}
        </Sec>
        <StepTail
          partId="gate" onOpen={onOpen} weights={weights}
          mixup={gated
            ? <p>“Opened” is not a percentage. It can be far above 1, and then the content is made stronger.{silu && " Nor is a shut gate exactly 0: this curve dips to −0.28 before it settles near zero, so a little always leaks through."}</p>
            : <p>The curve does not choose which tokens matter. It acts on each number by itself.</p>}
          quiz={gated ? { q: "A neuron has a huge content, but its gate is far below zero. What comes out?", options: [
            { t: "Almost nothing", ok: true, why: "Right. A shut gate multiplies the content by nearly zero." },
            { t: "Something huge", why: "The two are multiplied, and a number far below zero opens the gate to almost 0." },
          ] } : undefined}
          change={<><p>Try another curve for the whole model in Surgery, or see one neuron on every token in Explore.</p><div className="fi-links"><ToolLink tab="surgery">Tinker: Surgery</ToolLink><ToolLink tab="mlp">Explore: MLP</ToolLink><PartLink to="neurons" onOpen={onOpen}>Neurons</PartLink></div></>}
        />
      </div>
    </>
  );
}
