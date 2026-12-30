import React from "react";
import { decode } from "../../api";
import type { OpenMlp } from "../journey/data";
import { stepById } from "../journey/steps";
import { BidiStrip } from "./partShared";
import { Asker, Say, Sec, StepTail, ToolLink, signed, type AttnPageProps } from "./attnShared";
import { EditedMlp, Flare, MlpBar, MlpWaiting, peaks, useMlp, useNeurons } from "./mlpShared";
import { Products } from "./ScoresPage";

/** One long list, with the followed neuron marked at its place. */
export function WideList({ data, n, color, name, value }: { data: ArrayLike<number>; n: number; color: string; name: React.ReactNode; value: number }) {
  const top = Math.max(...Array.from(data, Math.abs), 1e-9), at = ((n + 0.5) / data.length) * 100;
  return (
    <div className="fm-list">
      <span className="fm-list-head"><b>{name}</b><em>neuron {n}: <b>{signed(value, 2)}</b></em></span>
      <div className="fm-list-bars">
        <BidiStrip values={peaks(data, 96)} scale={top} color={color} label={`${data.length} numbers; neuron ${n} has ${signed(value, 2)}`} />
        <i aria-hidden="true" style={{ left: `${at}%` }} />
      </div>
    </div>
  );
}

/** How one row of a table and the word's list make one number. */
function RowSum({ m, row, bias, total, what }: { m: OpenMlp; row: Float32Array; bias: number; total: number; what: string }) {
  const x = decode(m.input.list)!.data, all = Array.from(row, (w, i) => w * x[i]);
  const per = Math.max(1, Math.ceil(all.length / 48));
  // Neighbouring products are added up in small groups, so the bars still add up to exactly the total.
  const groups = Array.from({ length: Math.ceil(all.length / per) }, (_, g) => all.slice(g * per, (g + 1) * per).reduce((a, b) => a + b, 0));
  const dot = groups.reduce((a, b) => a + b, 0);
  const big = all.map((p, i) => ({ p, i })).sort((a, b) => Math.abs(b.p) - Math.abs(a.p)).slice(0, 3);
  const rest = dot - big.reduce((s, b) => s + b.p, 0);
  return (
    <>
      <div className="fa-sumup">
        <Products m={{ products: groups, dot }} />
        <div className="fa-legend">
          <span><i style={{ background: "var(--fi-spark)" }} />running total, ending at {signed(dot, 2)}</span>
          <span><i style={{ background: "var(--fi-blue)" }} />pushes it up</span>
          <span><i style={{ background: "var(--fi-line)" }} />pulls it down</span>
          {per > 1 && <span>each bar is {per} products added up</span>}
        </div>
      </div>
      <div className="jr-scroll">
        <table className="jr-tbl fi-num-tbl">
          <thead><tr><th>Number</th><th>in the token’s list</th><th>× in the row</th><th>= product</th></tr></thead>
          <tbody>
            {big.map(({ p, i }) => <tr key={i}><td>#{i + 1}</td><td className="num">{signed(x[i], 3)}</td><td className="num">{signed(row[i], 3)}</td><td className="num">{signed(p, 3)}</td></tr>)}
            <tr><td colSpan={3}>the other {(all.length - big.length).toLocaleString()} products</td><td className="num">{signed(rest, 3)}</td></tr>
            {bias !== 0 && <tr><td colSpan={3}>a fixed learned number, the bias</td><td className="num">{signed(bias, 3)}</td></tr>}
            <tr><td colSpan={3}><b>{what}</b></td><td className="num"><b>{signed(total, 3)}</b></td></tr>
          </tbody>
        </table>
      </div>
    </>
  );
}

export function WidenPage({ onOpen, weights }: AttnPageProps) {
  const { j, m, layerNum } = useMlp();
  const data = useNeurons(m);
  const step = stepById.mlp;
  const nr = m?.neuron, gated = m?.kind === "gated";
  const share = m ? Math.min(1, m.d_model / m.width) : 0.4;
  const row = nr ? decode(nr.into_row)!.data : null;
  const times = m ? m.width / m.d_model : 1;

  return (
    <>
      <div className="fi-picture">
        <MlpBar />
        {m && <EditedMlp m={m} />}
        {m && nr && data ? (
          <>
            <div className="fm-tie">
              <div className="fm-end" style={{ width: `${share * 100}%` }}><BidiStrip values={m.input.strip} color="var(--fi-ink)" label={`The ${m.d_model} numbers of this token`} /></div>
              <Flare share={share}>{m.d_model.toLocaleString()} numbers opened out to {m.width.toLocaleString()}{gated && ", twice"}</Flare>
              <WideList data={data.into} n={nr.n} color="var(--fi-blue)" name={gated ? "Gate" : "Widened list"} value={nr.gate} />
              {data.content && nr.up !== null && <WideList data={data.content} n={nr.n} color="var(--fi-line)" name="Content" value={nr.up} />}
            </div>
            <Say>
              {gated
                ? <>Each neuron gets two numbers for <Asker j={j} />: a <b>gate</b>, which says how well its pattern fits, and the <b>content</b> it could pass on. The orange line is neuron {nr.n}.</>
                : <>Each neuron gets one number for <Asker j={j} />: how well its pattern fits. The orange line is neuron {nr.n}.</>}
            </Say>
          </>
        ) : <MlpWaiting />}
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open>
          <p>
            Think of a neuron as a detector for one pattern. Its pattern is a row of learned numbers, as long as the token’s own list. The two are
            compared, and a good fit gives a high number. {m && <>Layer {layerNum} does this with {m.width.toLocaleString()} neurons at once, so the list becomes {Number(times.toFixed(2))} times as long.</>}
          </p>
        </Sec>
        {m && nr && (
          <Sec t="In your text">
            <p>{step.now?.(j)}</p>
            <p>
              Neuron {nr.n} gets {signed(nr.gate, 2)} {gated ? "for its gate" : "from its row"}{nr.up !== null && <> and {signed(nr.up, 2)} for its content</>}.
              Above zero, the token’s list points the same way as the {gated ? "gate’s " : ""}pattern; below zero, it points away. Here {m.open.toLocaleString()} of {m.width.toLocaleString()} are above zero.
            </p>
            <p>Each bar in the long strips stands for about {Math.round(m.width / Math.min(96, m.width))} neurons and shows the one furthest from zero.</p>
          </Sec>
        )}
        {m && nr && row && (
          <Sec t={`How neuron ${nr.n} gets ${signed(nr.gate, 2)}`}>
            <p>
              Multiply the token’s {m.d_model.toLocaleString()} numbers with the neuron’s {m.d_model.toLocaleString()} learned ones, pair by pair, and add it all up. This is the same{" "}
              <strong>dot product</strong> attention uses for its scores.
            </p>
            <RowSum m={m} row={row} bias={nr.into_bias} total={nr.gate} what={gated ? "gate" : "result"} />
            {nr.content_row && nr.up !== null && <p>Its content is made the same way from a second row of learned numbers, and comes to {signed(nr.up, 2)}. The gate asks “does this fit?”, the content says what would be passed on.</p>}
          </Sec>
        )}
        <Sec t="The exact maths">
          <p>
            {gated === false ? <><code>h = W<sub>up</sub> · x</code></> : <><code>gate = W<sub>gate</sub> · x</code> and <code>content = W<sub>up</sub> · x</code></>}, where <code>x = norm(x<sub>mid</sub>)</code>{" "}
            is the token’s list after attention, evened out. {m && (nr!.into_bias !== 0 ? "A learned bias is added to each." : "No bias is added.")}
          </p>
          {m && nr && <p>For neuron {nr.n} that is row {nr.n} of {gated ? "each table" : "the table"}: {gated ? <><code>gate = {signed(nr.gate, 2)}</code> and <code>content = {signed(nr.up!, 2)}</code></> : <code>h = {signed(nr.gate, 2)}</code>}.</p>}
        </Sec>
        <StepTail
          partId="widen" onOpen={onOpen} weights={weights} mixup={<p>A wider list does not mean new information came in. Both the {gated ? "gate and the content are" : "wide list is"} made from the token’s own numbers and nothing else; there is only more room to tell patterns apart.</p>}
          quiz={{ q: "What does one neuron compare its pattern with?", options: [
            { t: "The list of the one token being worked on", ok: true, why: "Right. The same neuron then does this for every other token, separately." },
            { t: "All the tokens of the text", why: "Looking at other tokens is attention’s job. Here each token is alone." },
          ] }}
          change={<><p>Change the numbers in these tables in Weights, or follow a neuron through every token in Explore.</p><div className="fi-links"><ToolLink tab="weights">Tinker: Weights</ToolLink><ToolLink tab="mlp">Explore: MLP</ToolLink></div></>}
        />
      </div>
    </>
  );
}
