import React from "react";
import { fmt } from "../../lib/color";
import { stepById } from "../journey/steps";
import { BidiStrip } from "./partShared";
import { Asker, PartLink, Say, Sec, StepTail, ToolLink, signed, type AttnPageProps } from "./attnShared";
import { EditedMlp, MlpBar, MlpWaiting, decimalsFor, place, useMlp, val } from "./mlpShared";

export function NarrowPage({ onOpen, weights }: AttnPageProps) {
  const { j, d, m, layerNum } = useMlp();
  const step = stepById.addmlp;
  const nr = m?.neuron;
  const rows = m ? [...m.writers].sort((a, b) => b.size - a.size) : [];
  // One scale for all strips, so the reader can see how little a single neuron adds to the whole.
  const scale = m ? Math.max(...rows.flatMap((r) => r.strip), ...m.others.strip, ...m.answer.strip, ...[...rows.flatMap((r) => r.strip), ...m.others.strip, ...m.answer.strip].map((v) => -v), 1e-9) : 1;
  const loud = rows[0];
  const sizeK = nr ? decimalsFor(Math.abs(nr.act), nr.column, nr.size) : 2;
  const alone = m && loud ? rows.reduce((s, r) => s + r.toward, 0) / Math.max(m.answer.norm, 1e-9) : 0;
  // A real case of a bigger value writing a smaller list, if this text has one.
  const upset = m ? m.top.flatMap((a) => rows.filter((b) => Math.abs(b.act) < Math.abs(a.act) * 0.98 && b.size > a.size * 1.02).map((b) => ({ a, b })))[0] : undefined;

  return (
    <>
      <div className="fi-picture">
        <MlpBar />
        {m && <EditedMlp m={m} />}
        {m && nr && loud ? (
          <>
            <div className="fa-add fm-add">
              {rows.map((r, i) => (
                <button key={r.n} type="button" disabled={j.locked} aria-pressed={r.n === nr.n} className={r.n === nr.n ? "hot" : ""} onClick={() => j.setNeuron(r.n)}>
                  <span><i>{i ? "+" : ""}</i>Neuron <b>{r.n}</b></span>
                  <BidiStrip values={r.strip} scale={scale} color="var(--fi-line)" label={`What neuron ${r.n} writes, strength ${fmt(r.size, 1)}`} />
                </button>
              ))}
              {m.others.n > 0 && (
                <div>
                  <span><i>+</i><b>{m.others.n.toLocaleString()}</b> others</span>
                  <BidiStrip values={m.others.strip} scale={scale} color="var(--fi-line)" label={`The other ${m.others.n} neurons together, strength ${fmt(m.others.size, 1)}`} />
                </div>
              )}
              {m.bias && <div><span><i>+</i>a fixed <b>bias</b></span><BidiStrip values={m.bias.strip} scale={scale} color="var(--fi-line)" label="A learned list that is always added" /></div>}
              <div className="res">
                <span><i>=</i><b>The MLP’s answer</b></span>
                <BidiStrip values={m.answer.strip} scale={scale} color="var(--fi-spark)" label={`The answer: ${m.d_model} numbers, strength ${fmt(m.answer.norm, 1)}`} />
              </div>
            </div>
            <Say>
              Each neuron has its own list of {m.d_model.toLocaleString()} learned numbers and writes it as strongly as it fired. Added up, they are one update for <Asker j={j} />.
            </Say>
          </>
        ) : <MlpWaiting />}
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open>
          <p>
            The wide list has done its job. One last learned table folds it back to the width of the token’s own list, so the result can be added
            to it. With that, one layer is complete.
          </p>
          <div className="fi-links"><PartLink to="add2" onOpen={onOpen}>Next: added to the stream</PartLink></div>
        </Sec>
        {m && nr && loud && (
          <Sec t="In your text">
            <p>
              Strength is one number for a whole list: the bigger its numbers, the stronger it is. Neuron {nr.n} writes a list of strength {fmt(nr.size, 1)}, {place(nr.size_rank, "strongest")}; the finished answer has strength {fmt(m.answer.norm, 1)}.
            </p>
            <div className="jr-scroll">
              <table className="jr-tbl fi-num-tbl">
                <thead><tr><th>Neuron</th><th>result</th><th>strength it writes</th><th>part of the answer</th></tr></thead>
                <tbody>
                  {rows.map((r) => <tr key={r.n}><td>{r.n}</td><td className="num">{val(r.act)}</td><td className="num">{fmt(r.size, 1)}</td><td className="num">{signed(r.toward, 2)}</td></tr>)}
                  {m.others.n > 0 && <tr><td>{m.others.n.toLocaleString()} others</td><td /><td className="num">{fmt(m.others.size, 1)}</td><td className="num">{signed(m.others.toward, 2)}</td></tr>}
                  {m.bias && <tr><td>bias</td><td /><td className="num">{fmt(m.bias.size, 1)}</td><td className="num">{signed(m.bias.toward, 2)}</td></tr>}
                  <tr><td><b>together</b></td><td /><td /><td className="num"><b>{fmt(m.answer.norm, 2)}</b></td></tr>
                </tbody>
              </table>
            </div>
            <p>The strengths do not add up, because the lists point in different directions and partly cancel. The last column counts only what points the same way as the finished answer, and that does add up.</p>
          </Sec>
        )}
        {m && nr && loud && (
          <Sec t="Why a strong neuron may change little">
            <p>
              {alone >= 0 && alone <= 1
                ? <>The {rows.length} neurons listed above make up {Math.round(alone * 100)}% of the answer; the other {m.others.n.toLocaleString()} make the rest. {alone < 0.5 ? "It is the sum of many small pushes, not the work of a few stars." : "In this layer a few neurons do most of the work."}</>
                : <>The neurons listed above and the other {m.others.n.toLocaleString()} pull against each other here, so part of what the strongest ones write is cancelled.</>}
            </p>
            {upset && <p>The result alone does not decide it either. Neuron {upset.a.n} has the larger result, {val(upset.a.act)} against {val(upset.b.act)}, yet neuron {upset.b.n} writes more, because its own list holds larger numbers.</p>}
            {d && <p>The answer, of strength {fmt(m.answer.norm, 1)}, is then added to the token’s own list, which already has strength {fmt(d.stream.mid.norm, 1)}.</p>}
          </Sec>
        )}
        <Sec t="The exact maths">
          <p><code>answer = W<sub>down</sub> · result{m?.bias ? " + b" : ""}</code>, the same as adding up <code>result[n] × column n of W<sub>down</sub></code> for every neuron.</p>
          {m && nr && <p>The column of neuron {nr.n} has strength {nr.column.toFixed(sizeK)}, so it writes <code>{Math.abs(nr.act).toFixed(sizeK)} × {nr.column.toFixed(sizeK)} = {nr.size.toFixed(2)}</code>{nr.act < 0 && ", turned the other way round because its result is below zero"}.</p>}
          <p>{typeof step.maths === "function" && step.maths(j)}</p>
        </Sec>
        <StepTail
          partId="narrow" onOpen={onOpen} weights={weights}
          mixup={<p>Folding back does not undo the widening. {m?.kind === "plain" ? "The curve" : "The gate"} in between has changed what is there, so what comes out is a new list, not the one that went in.</p>}
          quiz={step.quiz}
          change={<><p>Change the numbers of this table in Weights, or switch the MLP of layer {layerNum} off in Surgery.</p><div className="fi-links"><ToolLink tab="weights">Tinker: Weights</ToolLink><ToolLink tab="surgery">Tinker: Surgery</ToolLink></div></>}
        />
      </div>
    </>
  );
}
