import React from "react";
import { useApi } from "../../store";
import { stepById } from "../journey/steps";
import { PartLink, Say, Sec, StepTail, type AttnPageProps } from "./attnShared";
import { isPart } from "./moments";
import { cleanWord, quotedWord } from "./partShared";
import { repeats } from "./way";
import { Chips, Signs, WordBar, chipText, many, useText, type StationMap } from "./wayShared";

/** The tokens listed just before and after one number: they have nothing to do with it. */
function NextDoor({ id, vocab }: { id: number; vocab: number }) {
  const start = Math.max(0, Math.min(id - 2, vocab - 5));
  const { data } = useApi<{ tokens: { id: number; text: string }[] }>("/vocab", { start, limit: 5 });
  if (!data) return <p role="status">Loading the numbers next door…</p>;
  return (
    <div className="fw-forms">
      {data.tokens.map((t) => <div key={t.id} className={t.id === id ? "on" : ""}><span><span className="fw-chip small">{chipText(t.text)}</span></span><em>{t.id.toLocaleString()}</em></div>)}
    </div>
  );
}

export function IdsPage({ onOpen, weights, stations }: AttnPageProps & { stations: StationMap }) {
  const t = useText();
  const { j } = t;
  const step = stepById.ids;
  const tok = j.flow.tokens[j.tokIdx];
  const places = j.flow.tokens.filter((x) => x.id === tok.id).map((x) => x.i);
  const twice = repeats(j.flow.tokens);
  // The followed token first when it occurs more than once itself.
  const show = [...twice.filter((r) => r.id === tok.id), ...twice.filter((r) => r.id !== tok.id)].slice(0, 4);
  const list = j.flow.tokens.map((x) => x.id);
  const near = list.length > 80 ? null : list;
  const shownTexts = (t.mine.includes(j.tokIdx) ? t.mine : t.origins.map((_, i) => i)).map((i) => j.flow.tokens[i].text);

  return (
    <>
      <div className="fi-picture">
        <WordBar />
        <div className="fi-eq fw-eq" aria-label={`${cleanWord(tok.text)} is number ${tok.id}`}>
          <span className="fw-from">{quotedWord(tok.text)}<small>{isPart(tok.text) ? "one token" : "the token"}</small></span>
          <span className="fw-to"><u>→</u><span className="fw-num" data-testid="way-id">{tok.id.toLocaleString()}<small>its number, or ID</small></span></span>
        </div>
        <Chips places={t.mine} extra={j.turns ? ", with the markers" : ""} all={false} ids />
        <Signs texts={shownTexts} />
        <Say>Every token the model knows has a fixed number, like an entry in a dictionary of {j.vocab.toLocaleString()}. From here on the letters are gone, and only the numbers go in.</Say>
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open><p>{step.plain as React.ReactNode}</p></Sec>
        <Sec t="In your text">
          <p>
            {quotedWord(tok.text)} stands at place {tok.i} and has number {tok.id.toLocaleString()}. The place says where it is in your text, counting from 0; the number says which token it is.
            {places.length > 1 && <> The same token is also at {places.length > 2 ? "places" : "place"} {places.filter((p) => p !== tok.i).slice(0, 12).join(", ")}, with the same number.</>}
          </p>
          <p>{step.now?.(j)}</p>
        </Sec>
        <Sec t="The same token, the same number">
          {show.length ? (
            <>
              <p>These tokens occur more than once in your text. Their number is the same each time, only the place differs:</p>
              <div className="fw-twice">
                {show.map((r) => (
                  <div key={r.id}>
                    <span className={`fw-chip small${r.special ? " mark" : ""}`}>{chipText(r.text)}</span>
                    <b>{r.id.toLocaleString()}</b>
                    <span>at places {r.places.slice(0, 8).join(", ")}{r.places.length > 8 ? ` and ${r.places.length - 8} more` : ""}</span>
                  </div>
                ))}
              </div>
              {show.some((r) => r.text.includes("\n")) && <p>↵ is a line break.</p>}
            </>
          ) : <p>No token occurs twice in your text. If one did, it would have the same number each time.</p>}
          <p>The same number does not mean the same sense: “bank” has one number, by a river or in the city. Telling them apart is the work of the layers.</p>
        </Sec>
        <Sec t="Does the number mean anything?">
          <p>No. It only says where the token is listed. These are the tokens listed around number {tok.id.toLocaleString()}:</p>
          <NextDoor id={tok.id} vocab={j.vocab} />
          <p>A higher number is not more of anything, and neighbours in this list need not have anything in common. Meaning comes in the next part.</p>
        </Sec>
        <Sec t="What the model gets">
          <p>Your text, as it goes in: {many(list.length, "whole number")}, in order.</p>
          <p className="fw-list" data-testid="way-list">[{(near ?? [...list.slice(0, 30)]).map((x, i) => <React.Fragment key={i}>{i > 0 && ", "}<span className={i === tok.i ? "on" : ""}>{x}</span></React.Fragment>)}{!near && <>, … {many(list.length - 60, "more", "more")} …{list.slice(-30).map((x, i) => <React.Fragment key={i}>, <span className={list.length - 30 + i === tok.i ? "on" : ""}>{x}</span></React.Fragment>)}</>}]</p>
        </Sec>
        <Sec t="The exact maths"><p>{typeof step.maths === "function" ? step.maths(j) : step.maths}</p></Sec>
        <StepTail
          partId="ids" onOpen={onOpen} weights={weights}
          mixup={<p>The model does not calculate with these numbers. It never adds or compares them; each one is only used to look something up.</p>}
          quiz={{ q: `${quotedWord(tok.text)} is number ${tok.id.toLocaleString()}. What is token ${(tok.id + 1 < j.vocab ? tok.id + 1 : tok.id - 1).toLocaleString()} likely to be?`, options: [
            { t: "Anything at all", ok: true, why: "Right. The order in the dictionary says nothing about meaning." },
            { t: "A word with a similar meaning", why: "The number is only a place in a list. Similar meanings show up in the embedding table, one part further on." },
          ] }}
          change={<><p>Replace a token, and another number takes its place.</p><div className="fi-change">{stations.split?.()}</div><div className="fi-links"><PartLink to="embedding" onOpen={onOpen}>What the number is used for</PartLink></div></>}
        />
      </div>
    </>
  );
}
