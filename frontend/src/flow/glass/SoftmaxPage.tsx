import React from "react";
import { stepById } from "../journey/steps";
import { percent } from "./moments";
import { TwoSoftmaxes, WhichSoftmax } from "./outShared";
import { quotedWord } from "./partShared";
import {
  AttnBar, EditedNote, ExpNumber, RowName, Say, Sec, StepTail, ToolLink, Waiting,
  listHeads, pickRows, sameShare, shareTotal, shortShare, signed, topLook, useAttention, wordPlaces, type AttnPageProps,
} from "./attnShared";

export function SoftmaxPage({ onOpen, weights }: AttnPageProps) {
  const { j, d } = useAttention();
  const step = stepById.shares;
  const keys = d?.query.keys ?? [], open = keys.filter((k) => k.allowed);
  const edited = d?.query.edits.some((e) => e.where === "shares");
  const sum = shareTotal(keys.reduce((n, k) => n + k.w, 0));
  const best = topLook(keys);
  const { rows, rest, restW } = pickRows(keys, wordPlaces(j), 8);
  const top = Math.max(...open.map((k) => k.score), 1e-9), low = Math.min(0, ...rows.filter((k) => k.allowed).map((k) => k.score));
  // Work with the exponent of the total, so a very high score cannot overflow.
  const total = open.length ? top + Math.log(open.reduce((s, k) => s + Math.exp(k.score - top), 0)) : 0;
  const ranked = [...open].sort((a, b) => b.score - a.score);
  const [a, b] = ranked, lead = a && b ? a.score - b.score : 0;
  // The model works with rounded numbers, so its share can differ from the sum in the last digit.
  // Then whole percents are shown, in the table and in the sum, and both say the same.
  const { agree, text: shareText, sum: exact } = sameShare(a?.w ?? 0, a ? Math.exp(a.score - total) : 0);
  const firstHeads = d?.heads.filter((h) => h.top.i === 0) ?? [];

  return (
    <>
      <div className="fi-picture">
        <WhichSoftmax here="softmax" onOpen={onOpen} />
        <AttnBar />
        {d && <EditedNote d={d} />}
        {d && best ? (
          <>
            <div className="fa-two" role="table" aria-label="Score and share of each token">
              <div role="row" className="head"><span role="columnheader" /><span role="columnheader">Score</span><span role="columnheader">Share</span></div>
              {rows.map((k) => (
                <div role="row" key={k.i} className={k === best ? "hot" : ""}>
                  <b role="rowheader"><RowName k={k} rows={rows} /></b>
                  <span role="cell"><span className="fa-track"><i style={{ width: `${k.allowed ? Math.max(0, (k.score - low) / (top - low)) * 100 : 0}%` }} /></span><em>{k.allowed ? signed(k.score, 2) : "−∞"}</em></span>
                  <span role="cell"><span className="fa-track"><i style={{ width: `${Math.min(1, Math.max(0, k.w)) * 100}%` }} /></span><em>{shortShare(k.w)}</em></span>
                </div>
              ))}
              {rest > 0 && (
                <div role="row" className="rest">
                  <b role="rowheader">{rest} other{rest === 1 ? "" : "s"}</b>
                  <span role="cell" />
                  <span role="cell"><span className="fa-track"><i style={{ width: `${Math.min(1, Math.max(0, restW)) * 100}%` }} /></span><em>{shortShare(restW)}</em></span>
                </div>
              )}
              <div role="row" className="sum"><b role="rowheader">Together</b><span role="cell" /><span role="cell"><span /><em>{sum}</em></span></div>
            </div>
            <Say>
              {edited ? <>Your edit changed the shares after softmax. They now add up to {sum}.</> : <>
              {a && b && a === best
                ? <>{quotedWord(a.text)} is {lead < 4 ? "only " : ""}{lead.toFixed(1)} points ahead of the next best, {quotedWord(b.text)}{lead < 4 ? ", yet" : ", and"} takes {percent(a.w)} of the attention.</>
                : <>{quotedWord(best.text)} takes {percent(best.w)} of the attention.</>}{" "}
              Each extra point of score makes a share about 2.7 times as big, and then all shares are scaled to add up to 100%.</>}
            </Say>
          </>
        ) : <Waiting what="shares" />}
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open>
          <p>{step.plain as React.ReactNode}</p>
          <p>Why the name? A plain “max” would give everything to the highest score. <strong>Softmax</strong> is the softer version: the highest gets the most, and the others keep a little.</p>
          <p>The 2.7 above is <strong>e</strong>, a fixed number of about 2.718 that mathematicians use for this kind of sharing out. The exact maths, below, shows how.</p>
        </Sec>
        {d && best && (
          <Sec t="In your text">
            <p>{!edited && step.now?.(j)} In all, {edited ? keys.filter((k) => k.w !== 0).length : open.length} tokens share the attention of {quotedWord(j.last.text)} in head {d.head}.</p>
          </Sec>
        )}
        <Sec t="Which softmax is this?"><TwoSoftmaxes here="softmax" onOpen={onOpen} /></Sec>
        <Sec t="The exact maths">
          <p>{step.maths as React.ReactNode}</p>
          {edited ? <p>Your edit replaced the shares after this step. The new total is {sum}.</p> : d && best && (
            <>
              <p>The number e is about 2.718. Raising it to a score gives a positive number, however low the score:</p>
              <div className="jr-scroll">
                <table className="jr-tbl fi-num-tbl">
                  <thead><tr><th>Token</th><th>score</th><th>e<sup>score</sup></th><th>share</th></tr></thead>
                  <tbody>
                    {ranked.slice(0, 5).map((k) => <tr key={k.i}><td><RowName k={k} rows={ranked.slice(0, 5)} /></td><td className="num">{signed(k.score, 2)}</td><td className="num"><ExpNumber score={k.score} /></td><td className="num">{shareText(k.w)}</td></tr>)}
                    <tr><td colSpan={2}><b>all {open.length} added up</b></td><td className="num"><b><ExpNumber score={total} /></b></td><td className="num"><b>{sum}</b></td></tr>
                  </tbody>
                </table>
              </div>
              <p>So {quotedWord(ranked[0].text)} gets <ExpNumber score={ranked[0].score} /> ÷ <ExpNumber score={total} /> = {exact}.
                {a && !agree && <> The table says {shareText(a.w)}, because the model rounds its numbers while it works. {shareText(a.w)} is what it really used.</>}</p>
              {a && b && lead > 0.005 && (
                <p>
                  Each point ahead multiplies the share by 2.7. {quotedWord(a.text)} is {lead.toFixed(2)} points ahead of {quotedWord(b.text)}, so its share is
                  e<sup>{lead.toFixed(2)}</sup> = {Math.exp(lead) < 1000 ? Math.exp(lead).toFixed(1) : <ExpNumber score={lead} />} times as big.
                </p>
              )}
            </>
          )}
        </Sec>
        <Sec t="Why the first token often wins">
          <p>
            Before edits, shares add up to 100%, so a head cannot look at nothing. When nothing fits, it has to put its attention somewhere, and
            models learn to park it on the very first token, where it does little harm. This is called an <strong>attention sink</strong>.
          </p>
          {d && (
            <p>
              {firstHeads.length === 0 ? `In layer ${d.layer}, no head does this for the last token of your text.`
                : `In layer ${d.layer}, ${firstHeads.length} of ${d.heads.length} heads look hardest at the first token, ${quotedWord(j.flow.tokens[0].text)}: ${firstHeads.length === 1 ? "head" : "heads"} ${listHeads(firstHeads.map((h) => h.head))}.`}
            </p>
          )}
        </Sec>
        <StepTail
          partId="softmax" onOpen={onOpen} weights={weights} mixup={<p>{step.mixup}</p>}
          quiz={{ q: "Every score in a head goes up by 5. What happens to the shares?", options: [
            { t: "Nothing", ok: true, why: "Right. Only the gaps between scores count, and they did not change." },
            { t: "They all get bigger", why: "They cannot: softmax shares add up to 100% before edits. Only the gaps between scores count." },
          ] }}
          change={<><p>Raise the attention scale in Surgery and the leader takes even more; lower it and the shares even out.</p><div className="fi-links"><ToolLink tab="surgery">Tinker: Surgery</ToolLink></div></>}
        />
      </div>
    </>
  );
}
