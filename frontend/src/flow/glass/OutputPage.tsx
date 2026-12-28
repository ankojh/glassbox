import React from "react";
import { fmt } from "../../lib/color";
import { BidiStrip } from "./partShared";
import { tableOf } from "./QkvPage";
import {
  Asker, AttnBar, EditedNote, PartLink, Say, Sec, StepTail, ToolLink, Waiting, numberWord, useAttention, type AttnPageProps,
} from "./attnShared";

export function OutputPage({ onOpen, weights }: AttnPageProps) {
  const { j, d, layerNum } = useAttention();
  const o = d?.output;
  const table = tableOf(weights, layerNum, "o");
  const H = d?.dims.heads ?? 0, dh = d?.dims.head_dim ?? 0;
  const top = o ? Math.max(...o.joined.flat().map(Math.abs), 1e-9) : 1;
  const parts = o?.parts ?? null;
  const loud = parts?.reduce((a, b) => (b.norm > a.norm ? b : a), parts[0]);
  const most = loud?.norm ?? 1;
  const partScale = parts ? Math.max(...parts.flatMap((p) => p.strip.map(Math.abs)), 1e-9) : 1;
  const same = d ? Math.abs(d.stream.attn.norm - (o?.norm ?? 0)) < 0.05 : true;

  return (
    <>
      <div className="fi-picture">
        <AttnBar />
        {d && <EditedNote d={d} />}
        {d && o ? (
          <>
            <div className="fa-out">
              <span className="fa-step"><b>Joined</b> {H} {H === 1 ? "list" : "lists"} of {dh} make {(H * dh).toLocaleString()} numbers</span>
              <div className="fa-joined">
                {o.joined.map((v, h) => (
                  <button key={h} type="button" disabled={j.locked} aria-pressed={h === d.head} aria-label={`Head ${h}, result of strength ${fmt(o.joined_norms[h], 1)}`} onClick={() => j.setHead(h)}>
                    <BidiStrip values={v} scale={top} color={h === d.head ? "var(--fi-spark)" : "var(--fi-line)"} label={`Result of head ${h}`} />
                    <small>{h}</small>
                  </button>
                ))}
              </div>
              <span className="fa-mix" aria-hidden="true"><i />mixed by one table of numbers learned in training<i /></span>
              <span className="fa-step"><b>One update</b> {j.dim.toLocaleString()} numbers, strength {fmt(o.norm, 1)}</span>
              <BidiStrip className="fa-tall" values={o.strip} color="var(--fi-spark)" label={`The finished update, strength ${fmt(o.norm, 1)}`} />
            </div>
            <Say>
              The small numbers name the heads; head {d.head} is lit. The one update is then added to the numbers carried by <Asker j={j} />.
            </Say>
          </>
        ) : <Waiting what="the output" />}
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open>
          <p>
            Each head found something of its own. Their short lists are laid end to end, and one last table, the{" "}
            <strong>output projection</strong>, mixes them into a single list as wide as the token’s own. That list is all attention adds in this layer.
          </p>
        </Sec>
        {d && parts && loud && (
          <Sec t="In your text">
            <p>
              What each head adds in layer {d.layer}, after the table. Head {loud.head} writes the most: a list of strength {fmt(loud.norm, 1)}. Each
              bar in these strips is the average of about {Math.round(j.dim / o!.strip.length)} neighbouring numbers.
            </p>
            <div className="fa-parts">
              {parts.map((p) => (
                <button key={p.head} type="button" disabled={j.locked} aria-pressed={p.head === d.head} onClick={() => j.setHead(p.head)}>
                  <b>Head {p.head}</b>
                  <BidiStrip values={p.strip} scale={partScale} color={p.head === d.head ? "var(--fi-spark)" : "var(--fi-line)"} label={`What head ${p.head} adds`} />
                  <span className="fa-track"><i style={{ width: `${(p.norm / most) * 100}%` }} /></span>
                  <em>{fmt(p.norm, 1)}</em>
                </button>
              ))}
              <div className="res">
                <b>Together</b>
                <BidiStrip values={o!.strip} scale={Math.max(partScale, ...o!.strip.map(Math.abs))} color="var(--fi-ink)" label="All heads added up" />
                <span />
                <em>{fmt(o!.norm, 1)}</em>
              </div>
            </div>
            <p>
              The strengths add up to {fmt(parts.reduce((s, p) => s + p.norm, 0), 1)}, not {fmt(o!.norm, 1)}, because the heads push in different directions and partly cancel.
              {!same && <> One of your edits changes what is really added to the stream: strength {fmt(d.stream.attn.norm, 1)}.</>}
            </p>
          </Sec>
        )}
        <Sec t="The exact maths">
          <p>
            <code>update = [z<sub>0</sub>, z<sub>1</sub>, …{H > 0 && <>, z<sub>{H - 1}</sub></>}] · W<sub>O</sub></code>, where each <code>z</code> is one head’s blend of {dh || "its"} numbers
            {table ? <> and W<sub>O</sub> is a table of {table.from.toLocaleString()} × {table.to.toLocaleString()} = {table.count.toLocaleString()} learned numbers</> : ""}
            {o?.bias_norm != null ? `, plus a fixed learned list (bias) of strength ${fmt(o.bias_norm, 1)}` : ""}.
          </p>
          {d && parts && (
            <>
              <p>
                Because a table treats each head’s block on its own, the update is exactly the sum of the heads’ parts
                {d.checks.heads_sum ? " (checked here against the model’s own result)" : ""}. Measured along the direction of the finished update, the parts even add up as plain numbers:
              </p>
              <p className="num">
                {parts.map((p, i) => `${i ? (p.toward < 0 ? " − " : " + ") : p.toward < 0 ? "−" : ""}${Math.abs(p.toward).toFixed(1)}`).join("")}
                {o!.bias_norm != null ? " + bias" : ""} = {fmt(o!.norm, 1)}
              </p>
              {loud && o!.norm > 0 && <p>Head {loud.head} brings {loud.toward.toFixed(1)} of the {fmt(o!.norm, 1)}. A minus means a head pushes against the others.</p>}
            </>
          )}
          {d && d.checks.heads_sum === false && <p>One of your edits changes attention after this step, so the parts no longer add up to what the layer adds.</p>}
        </Sec>
        <StepTail
          partId="output" onOpen={onOpen} weights={weights}
          mixup={<p>The heads do not vote, and none of them wins. Every head’s result is used, weighted by the table.</p>}
          quiz={{ q: "What does this step need the learned table for?", options: [
            { t: "To combine all heads’ short lists into one list the stream can take", ok: true, why: "Right. It decides where in the token’s own list each head’s finding goes." },
            { t: "To pick the best head and drop the rest", why: "Nothing is dropped: all heads are mixed together." },
          ] }}
          change={<><p>Switch a head off and see how the update shrinks, or edit the table itself.</p><div className="fi-links"><ToolLink tab="surgery">Tinker: Surgery</ToolLink><PartLink to="add1" onOpen={onOpen}>See it added to the stream</PartLink></div></>}
        />
      </div>
    </>
  );
}
