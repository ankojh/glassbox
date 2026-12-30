import React from "react";
import { fmt } from "../../lib/color";
import { stepById } from "../journey/steps";
import { percent } from "./moments";
import { BidiStrip, quotedWord } from "./partShared";
import { Asker, AttnBar, EditedNote, handsOnOther, RowName, Say, Sec, StepTail, ToolLink, Waiting, topLook, useAttention, type AttnPageProps } from "./attnShared";

export function SumPage({ onOpen, weights }: AttnPageProps) {
  const { j, d } = useAttention();
  const step = stepById.blend;
  const keys = d?.query.keys ?? [];
  const best = topLook(keys);
  const blend = d?.query.blend;
  const parts = blend?.rows.slice(0, 4) ?? [];
  // Whatever is not listed on its own is one last strip, so the strips really add up to the result.
  const others = blend ? blend.rows.slice(4).reduce((sum, r) => sum.map((x, i) => x + r.part[i]), blend.rest) : [];
  const nOthers = keys.length - parts.length, wOthers = blend ? blend.rest_w + blend.rows.slice(4).reduce((s, r) => s + keys[r.i].w, 0) : 0;
  const scale = d ? Math.max(...d.query.mixed.map(Math.abs), ...parts.flatMap((p) => p.part.map(Math.abs)), 1e-9) : 1;
  const byGives = [...keys].filter((k) => k.allowed).sort((a, b) => b.gives - a.gives).slice(0, 6);
  const total = keys.reduce((s, k) => s + k.gives, 0);
  // A real case of a smaller share giving more, if this text has one worth showing.
  const upset = byGives.flatMap((a) => byGives.filter((b) => b.w > a.w * 1.02 && a.gives > b.gives * 1.02 && b.gives > 0.01).map((b) => ({ a, b })))[0];
  const biggest = keys.length ? keys.reduce((a, b) => (b.v_norm > a.v_norm ? b : a)) : undefined;

  return (
    <>
      <div className="fi-picture">
        <AttnBar />
        {d && <EditedNote d={d} />}
        {d && best && blend ? (
          <>
            <div className="fa-add">
              {parts.map((p, n) => (
                <div key={p.i} className={p.i === best.i ? "hot" : ""}>
                  <span><i>{n ? "+" : ""}</i><b className="num">{percent(keys[p.i].w)}</b> of {quotedWord(keys[p.i].text)}</span>
                  <BidiStrip values={p.part} scale={scale} color="var(--fi-line)" label={`${percent(keys[p.i].w)} of the value of ${quotedWord(keys[p.i].text)}`} />
                </div>
              ))}
              {nOthers > 0 && (
                <div>
                  <span><i>+</i><b className="num">{percent(wOthers)}</b> of {nOthers} {nOthers === 1 ? "other" : "others"}</span>
                  <BidiStrip values={others} scale={scale} color="var(--fi-line)" label={`The other ${nOthers} tokens together`} />
                </div>
              )}
              <div className="res">
                <span><i>=</i><b>What head {d.head} found</b></span>
                <BidiStrip values={d.query.mixed} scale={scale} color={handsOnOther(d) ? "var(--fi-line)" : "var(--fi-spark)"} label={`The blend: ${d.query.mixed.length} numbers, strength ${fmt(d.query.mixed_norm, 2)}`} />
              </div>
              {handsOnOther(d) && (
                <div className="res" data-testid="head-gave">
                  <span><i>→</i><b>What it hands on: {d.query.used_norm < 1e-6 ? "nothing" : `strength ${fmt(d.query.used_norm, 2)}`}</b></span>
                  <BidiStrip values={d.query.used} scale={scale} color="var(--fi-spark)" label={`What head ${d.head} really hands on after your edit, strength ${fmt(d.query.used_norm, 2)}`} />
                </div>
              )}
            </div>
            <Say>
              Asking is <Asker j={j} />: it takes a share of each token’s value, a list of {d.dims.head_dim} numbers, and adds them up. All strips
              use one scale, so small shares look almost flat.
            </Say>
          </>
        ) : <Waiting what="the blend" />}
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open><p>{step.plain as React.ReactNode}</p></Sec>
        {d && best && (
          <Sec t="In your text">
            <p>
              Strength is one number for a whole list: the bigger its numbers, the stronger it is. Share × strength of the value = how much a token gives:
            </p>
            <div className="jr-scroll">
              <table className="jr-tbl fi-num-tbl">
                <thead><tr><th>Token</th><th>share</th><th>× value strength</th><th>= gives</th></tr></thead>
                <tbody>{byGives.map((k) => <tr key={k.i}><td><RowName k={k} rows={byGives} /></td><td className="num">{(k.w * 100).toFixed(1)}%</td><td className="num">{k.v_norm.toFixed(2)}</td><td className="num">{k.gives.toFixed(2)}</td></tr>)}</tbody>
              </table>
            </div>
            <p>
              The blend has strength {fmt(d.query.mixed_norm, 2)}. That is {Math.abs(total - d.query.mixed_norm) < 0.02 ? "the same as" : "less than"} all the gifts counted one by one
              ({fmt(total, 2)}){Math.abs(total - d.query.mixed_norm) < 0.02 ? "." : ", because lists that point different ways partly cancel."}
            </p>
          </Sec>
        )}
        <Sec t="Why a small share can still matter">
          {upset ? (
            <p>
              Here {quotedWord(upset.a.text)} gets a smaller share than {quotedWord(upset.b.text)} ({(upset.a.w * 100).toFixed(1)}% against {(upset.b.w * 100).toFixed(1)}%) but
              gives more ({upset.a.gives.toFixed(2)} against {upset.b.gives.toFixed(2)}), because its value is larger.
            </p>
          ) : biggest && (
            <p>
              Values differ in strength. The strongest one here belongs to {quotedWord(biggest.text)} ({biggest.v_norm.toFixed(2)}): each percent of attention on it
              brings more than a percent spent elsewhere.
            </p>
          )}
          <p>And what counts in the end is not only how much arrives, but whether the rest of the model can use it.</p>
        </Sec>
        <Sec t="The exact maths"><p>{typeof step.maths === "function" ? step.maths(j) : step.maths}</p></Sec>
        <StepTail
          partId="sum" onOpen={onOpen} weights={weights}
          mixup={<p>Nothing is moved or used up. {best ? quotedWord(best.text) : "The other token"} keeps its value, and every later token can take from it again.</p>}
          quiz={{ q: "A token gets a 60% share. What is taken from it?", options: [
            { t: "Its value, with every number multiplied by 0.6", ok: true, why: "Right. All the shrunken lists are then added together." },
            { t: "The first 60% of its numbers", why: "Every number is taken, but shrunk to 60% of its size." },
          ] }}
          change={<><p>Switch this head off, or replace what it finds, and see whether the next token changes.</p><div className="fi-links"><ToolLink tab="surgery">Tinker: Surgery</ToolLink></div></>}
        />
      </div>
    </>
  );
}
