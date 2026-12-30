import React from "react";
import { decode } from "../../api";
import { fmt, pct } from "../../lib/color";
import { childrenOf, type PartId } from "./parts";
import { BidiStrip, SeeAlsoSection, ShapesSection, UpBars, cleanWord, quotedWord, shapesForPart, namedWord } from "./partShared";
import { Asker, PartLink, Say, Sec, ToolLink, wordPlaces, type AttnPageProps } from "./attnShared";
import { QuizBox } from "../journey/Tutorials";
import { stepFor } from "../journey/steps";
import { EditedMlp, Flare, MiniTie, MlpBar, MlpWaiting, curveOf, peaks, useMlp, useNeurons } from "./mlpShared";
import { MiniCurve } from "./GatePage";
import { fmtCompactLearned, weightsForLayer } from "./weights";

/** Where the learned numbers of the whole model sit. */
function LearnedShare({ weights, layerNum }: Pick<AttnPageProps, "weights"> & { layerNum: number }) {
  if (!weights) return <p>Loading the count…</p>;
  const lw = weightsForLayer(weights, layerNum);
  const rows = [
    { name: "All MLPs", n: weights.allMlp }, { name: "All attention", n: weights.allAttention },
    { name: weights.output ? "Token tables, in and out" : "Token table", n: weights.embedding + weights.output },
    { name: "Table of places", n: weights.positions },
    { name: "Everything else", n: weights.total - weights.allMlp - weights.allAttention - weights.embedding - weights.positions - weights.output },
  ].filter((r) => r.n > 0);
  const top = Math.max(...rows.map((r) => r.n));
  return (
    <>
      <div className="fm-shares">
        {rows.map((r) => (
          <div key={r.name} className={r.name === "All MLPs" ? "hot" : ""}>
            <b>{r.name}</b>
            <span className="fa-track"><i style={{ width: `${(r.n / top) * 100}%` }} /></span>
            <em>{pct(r.n / weights.total, r.n / weights.total < 0.01 ? 2 : 0)}</em>
          </div>
        ))}
      </div>
      <p>
        Of this model’s {fmtCompactLearned(weights.total)} learned numbers, {fmtCompactLearned(weights.allMlp)} are in its MLPs
        {lw && lw.mlp > 0 && <>, {lw.mlp.toLocaleString()} of them in layer {layerNum} alone{lw.attention > 0 && <>, against {lw.attention.toLocaleString()} for that layer’s attention</>}</>}.
      </p>
    </>
  );
}

/** The MLP: every word goes through the same narrow, wide, narrow shape, and none sees another. */
export function MlpPage({ onOpen, weights, stations }: AttnPageProps & { stations: Record<string, () => React.ReactNode> }) {
  const { j, d, m, arch, layerNum } = useMlp();
  const data = useNeurons(m);
  const kids = childrenOf("mlp");
  const shapes = shapesForPart("mlp", j, arch, weights);
  const last = j.flow.tokens.length - 1;
  const mine = wordPlaces(j).filter((i) => i !== last);
  const places = [...mine.slice(-8), last];
  const bars = m ? decode(m.tokens.bars) : null;
  const share = m ? Math.min(1, m.d_model / m.width) : 0.4;
  const busy = mine.length && m ? [...mine].sort((a, b) => m.tokens.busy[b] - m.tokens.busy[a]) : [];
  const curve = m ? curveOf(m.activation) : null;
  const step = stepFor("mlp", j);

  const wait = <span className="fi-m fi-m-placeholder" aria-hidden="true"><span className="fi-m-calm" /></span>;
  const tile = (id: PartId): { name?: string; line: string; art: React.ReactNode } => {
    if (!m || !data) return { line: "", art: wait };
    switch (id) {
      case "widen": return { line: `${m.d_model.toLocaleString()} numbers become ${m.width.toLocaleString()}`, art: (
        <span className="fi-m fm-half"><span style={{ width: `${share * 100}%` }} /><Flare share={share} /><i /></span>) };
      case "gate": return m.kind === "gated"
        ? { line: "How far does each one open?", art: <MiniCurve m={m} /> }
        : { name: "Activation", line: "A curve holds most of them back", art: <MiniCurve m={m} /> };
      case "neurons": return { line: `${m.busy.toLocaleString()} clearly respond`, art: <UpBars values={peaks(data.act, 28).map(Math.abs)} label="The strongest response in each stretch of neurons" /> };
      default: return { line: `Back to ${m.d_model.toLocaleString()}, one update`, art: <BidiStrip values={m.answer.strip} color="var(--fi-spark)" label="The finished update" /> };
    }
  };

  return (
    <>
      <div className="fi-picture">
        <MlpBar neuron={false} />
        {m && <EditedMlp m={m} />}
        {m && data && bars ? (
          <>
            <div className="fm-each" role="img" aria-label={`${places.length} tokens, each going through the same MLP on its own`}>
              {places.map((i) => (
                <span key={i} className={i === last ? "on" : ""}>
                  <b>{cleanWord(j.flow.tokens[i].text)}</b>
                  <MiniTie bars={Array.from(bars.data.slice(i * bars.shape[1], (i + 1) * bars.shape[1]))} share={share} on={i === last} />
                </span>
              ))}
            </div>
            <div className="fm-tie">
              <span className="fm-cap">{namedWord(j.last.text)} up close</span>
              <div className="fm-end" style={{ width: `${share * 100}%` }}><BidiStrip values={m.input.strip} color="var(--fi-ink)" label={`The ${m.d_model} numbers that come in`} /></div>
              <Flare share={share}>{m.d_model.toLocaleString()} numbers opened out to {m.width.toLocaleString()}</Flare>
              <div className="fm-wide"><UpBars values={peaks(data.act, 72).map(Math.abs)} hotIndex={-1} label={`${m.width} neurons, ${m.busy} clearly respond`} /></div>
              <Flare share={share} close>{m.kind === "gated" ? "a gate" : "a curve"} lets some through,<br />and that folds back to {m.d_model.toLocaleString()}</Flare>
              <div className="fm-end" style={{ width: `${share * 100}%` }}><BidiStrip values={m.answer.strip} color="var(--fi-spark)" label="The update that goes out" /></div>
            </div>
            <Say>
              <b>MLP</b> is short for multilayer perceptron, an old name for this kind of small network. In its middle sit {m.width.toLocaleString()} pattern detectors, called <b>neurons</b>:{" "}
              {m.busy.toLocaleString()} of them clearly respond to this last token.
            </Say>
          </>
        ) : <MlpWaiting />}
      </div>

      <div className="fi-grid fa-tiles fm-tiles">
        {kids.map((child, n) => {
          const t = tile(child.id);
          return (
            <button key={child.id} type="button" className="fi-tile" data-part={child.id} onClick={() => onOpen(child.id)}>
              <b><span><i className="fa-n">{n + 1}</i>{t.name ?? child.name}</span></b>
              <small>{t.line}</small>
              {t.art}
            </button>
          );
        })}
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open>
          <p>
            Attention has just brought in what other tokens had to offer. Now each token works with what it has, on its own. Its list of numbers is
            opened out wide, {m?.kind === "plain" ? "a curve" : "a gate"} lets some of it through, and what is left is folded back and added to the token’s own list.
          </p>
          <p>Every token goes through the same shape, and none sees another. Many papers call the MLP a <strong>feed-forward network</strong>, or FFN.</p>
        </Sec>
        {m && d && (
          <Sec t="In your text">
            {busy.length > 1 && (
              <p>
                The same {m.width.toLocaleString()} neurons check every token, and each token wakes its own set: {m.tokens.busy[busy[0]].toLocaleString()} for{" "}
                {quotedWord(j.flow.tokens[busy[0]].text)}, {m.tokens.busy[busy[busy.length - 1]].toLocaleString()} for {quotedWord(j.flow.tokens[busy[busy.length - 1]].text)}{" "}
                and {m.busy.toLocaleString()} for the last token. A neuron counts when it reaches at least 5% of the strongest one for that token.
              </p>
            )}
            <p>
              For the last token the MLP writes a list of strength {fmt(m.answer.norm, 1)}. Strength is one number for a whole list: the bigger its numbers, the stronger it is. Attention in this layer
              wrote {fmt(d.stream.attn.norm, 1)}.
            </p>
          </Sec>
        )}
        <Sec t="What is it for?">
          <p>
            Attention moves information between tokens; the MLP does something with it. Much of what the model knows, such as which city belongs to
            which country, seems to sit in the MLP tables: in experiments, changing a few of them changed a single fact.
          </p>
          <p>That is a finding, not a rule. Facts are spread over many neurons and layers, attention takes part too, and nobody can point at the one place where a fact is kept.</p>
        </Sec>
        <Sec t="The exact maths">
          {m?.kind === "plain"
            ? <p><code>MLP(x) = W<sub>down</sub> · {curve!.name}(W<sub>up</sub> · x)</code>, where <code>x</code> is the token’s evened-out list. This model has no gate.</p>
            : <p>
                <code>MLP(x) = W<sub>down</sub> · ({curve?.name ?? "SiLU"}(W<sub>gate</sub> · x) ⊙ (W<sub>up</sub> · x))</code>, where <code>x</code> is the token’s evened-out
                list and ⊙ means: multiply number by number.
              </p>}
          <p>The four tiles are this one line, a piece at a time. {typeof step.maths === "function" && step.maths(j)}</p>
        </Sec>
        <Sec t="Its share of the learned numbers"><LearnedShare weights={weights} layerNum={layerNum} /></Sec>
        {shapes && <ShapesSection shapes={shapes} />}
        <Sec t="Common mix-up"><p>{step.mixup} Whatever a token knows about the others here, attention brought in before.</p></Sec>
        <Sec t="Quick check">
          <QuizBox quiz={{ q: `Which tokens can the MLP look at while it works on ${quotedWord(j.flow.tokens[busy[0] ?? last].text)}?`, options: [
            { t: "Only that token", ok: true, why: "Right. It works with that token’s own list, which already holds what attention brought in." },
            { t: "That token and everything before it", why: "That is attention. The MLP gets one token’s list and never sees another." },
          ] }} />
        </Sec>
        <Sec t="Change it">
          <p>Switch the MLP off in a layer, or skip layers, and run the text again to see what it was worth.</p>
          {stations.repeat && <div className="fi-change">{stations.repeat()}</div>}
          <div className="fi-links"><ToolLink tab="mlp">Explore: MLP</ToolLink><ToolLink tab="surgery">Tinker: Surgery</ToolLink><PartLink to="layer" onOpen={onOpen}>Layer {layerNum}</PartLink></div>
        </Sec>
        <SeeAlsoSection partId="mlp" onOpen={onOpen} />
      </div>
    </>
  );
}
