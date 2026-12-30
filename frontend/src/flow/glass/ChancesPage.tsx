import React from "react";
import { stepById } from "../journey/steps";
import { chance } from "../samplerPreview";
import { ExpNumber, PartLink, Say, Sec, StepTail, shortShare, signed, useAttention } from "./attnShared";
import type { Candidate } from "./out";
import { Finished, CandidateBar, TwoSoftmaxes, WhichSoftmax, nameOf, odds, spoken, useFollowed, useOut, type OutPageProps } from "./outShared";
import { quotedWord } from "./partShared";

/** Softmax for the next word. The other softmax, inside attention, is SoftmaxPage. */
export function ChancesPage({ onOpen, weights, stations }: OutPageProps) {
  const { j } = useAttention();
  const { data } = useOut();
  const { c, best } = useFollowed(data);
  const step = stepById.probs;
  const rows: Candidate[] = j.flow.top.slice(0, 6).map((t, i) => ({ ...t, rank: i + 1 }));
  if (!rows.some((r) => r.id === c.id)) rows.push(c);
  const rest = Math.max(0, 1 - rows.reduce((s, r) => s + r.p, 0)), others = j.vocab - rows.length;
  // The total of all e^score follows from any one word: its own e^score divided by its chance.
  const total = best.logit - Math.log(best.p);
  const low = Math.min(...rows.map((r) => r.logit)) - 1, top = best.logit;
  const second = rows[1];

  return (
    <>
      <div className="fi-picture">
        <Finished j={j} />
        {data?.fresh && !j.flow.fresh && <div className="fi-layer-notice" role="status"><p>The last step was missing, so these numbers come from a fresh run.</p></div>}
        <WhichSoftmax here="probabilities" onOpen={onOpen} />
        <CandidateBar c={c} />
        <div className="fa-two fo-two" role="table" aria-label="Score and chance of the most likely tokens">
          <div role="row" className="head"><span role="columnheader" /><span role="columnheader">Score</span><span role="columnheader">Chance</span></div>
          {rows.map((r) => (
            <div role="row" key={r.id} className={r.id === c.id ? "hot" : ""}>
              <b role="rowheader">{nameOf(r.text)}</b>
              <span role="cell"><span className="fa-track"><i style={{ width: `${((r.logit - low) / (top - low)) * 100}%` }} /></span><em>{signed(r.logit, 2)}</em></span>
              <span role="cell"><span className="fa-track"><i style={{ width: `${r.p * 100}%` }} /></span><em>{shortShare(r.p)}</em></span>
            </div>
          ))}
          <div role="row" className="rest">
            <b role="rowheader">all others</b><span role="cell" />
            <span role="cell"><span className="fa-track"><i style={{ width: `${rest * 100}%` }} /></span><em>{shortShare(rest)}</em></span>
          </div>
          <div role="row" className="sum"><b role="rowheader">Together</b><span role="cell" /><span role="cell"><span /><em>100%</em></span></div>
        </div>
        <Say>
          Each extra point of score makes a chance about 2.7 times as big, and then all chances are scaled to add up to 100%.
          So the model’s answer is never just one token: it is a chance for each of the {j.vocab.toLocaleString()} it knows.
        </Say>
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open>
          <p>{step.plain as React.ReactNode}</p>
          <p>That is why a small lead in score becomes a large lead in chance. The 2.7 above is <strong>e</strong>, a fixed number of about 2.718 that mathematicians use for this kind of sharing out.</p>
        </Sec>
        <Sec t="In your text">
          <p>{step.now?.(j)}</p>
          <p>{spoken(c.text)}, the token you follow, has {chance(c.p)} and is number {c.rank.toLocaleString()} on the list.</p>
          <p>The {others.toLocaleString()} tokens not listed by name share {odds(rest)}.</p>
          <p>These are the model’s own chances. Your sampling settings change them in the next step, so you will meet other numbers for the same tokens there.</p>
        </Sec>
        <Sec t="Which softmax is this?"><TwoSoftmaxes here="probabilities" onOpen={onOpen} /></Sec>
        <Sec t="Likely is not the same as true">
          <p>A high chance means “a text like this usually goes on like this”. It does not mean “this is right”. If many texts repeat a mistake, the mistake gets a high chance.</p>
          <p>Nothing in this step checks a fact, which is one reason why a model can say something wrong and sound sure of it.</p>
        </Sec>
        <Sec t="The exact maths">
          <p><code>chance = e<sup>score</sup> ÷ sum of e<sup>score</sup> over all tokens</code>. The number e is about 2.718. Raising it to a score always gives a positive number, however low the score.</p>
          <div className="jr-scroll">
            <table className="jr-tbl fi-num-tbl">
              <thead><tr><th>Token</th><th>score</th><th>e<sup>score</sup></th><th>chance</th></tr></thead>
              <tbody>
                {rows.map((r) => <tr key={r.id}><td>{nameOf(r.text)}</td><td className="num">{signed(r.logit, 2)}</td><td className="num"><ExpNumber score={r.logit} /></td><td className="num">{chance(r.p)}</td></tr>)}
                <tr><td colSpan={2}><b>all {j.vocab.toLocaleString()} added up</b></td><td className="num"><b><ExpNumber score={total} /></b></td><td className="num"><b>100%</b></td></tr>
              </tbody>
            </table>
          </div>
          <p>So {quotedWord(c.text)} gets <ExpNumber score={c.logit} /> ÷ <ExpNumber score={total} /> = {chance(c.p)}.</p>
          {second && <p>{quotedWord(best.text)} is {(best.logit - second.logit).toFixed(2)} points ahead of {quotedWord(second.text)}, and {(best.p / second.p).toFixed(1)} times as likely: e<sup>{(best.logit - second.logit).toFixed(2)}</sup> = {Math.exp(best.logit - second.logit).toFixed(1)}.</p>}
        </Sec>
        <StepTail
          partId="probabilities" onOpen={onOpen} weights={weights}
          mixup={<p>The model does not know that it is unsure. It can only spread its chances: one token far ahead, or many tokens close together. You see the difference here, but a chat app shows you just the token.</p>}
          quiz={{ q: `The model gives ${quotedWord(best.text)} a chance of ${odds(best.p)}. What does that tell you?`, options: [
            { t: "Texts like this one often go on that way", ok: true, why: "Right. The chance is about what usually comes next, not about what is true." },
            { t: "It is right with that certainty", why: "No fact has been checked. The number is about how such a text usually goes on." },
          ] }}
          change={<>
            <p>Press a token below to ban it, boost it (add 5 to its score) or pick it yourself.</p>
            <div className="fi-change">{stations.probs?.()}</div>
            <div className="fi-links"><PartLink to="sampling" onOpen={onOpen}>See what the settings do next</PartLink></div>
          </>}
        />
      </div>
    </>
  );
}
