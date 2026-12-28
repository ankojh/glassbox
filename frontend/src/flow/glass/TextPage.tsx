import React, { useState } from "react";
import { pct } from "../../lib/color";
import { QuizBox } from "../journey/Tutorials";
import { stepById } from "../journey/steps";
import { ToolLink, Say, Sec, type AttnPageProps } from "./attnShared";
import { SeeAlsoSection, ShapesSection, quotedWord, shapesForPart } from "./partShared";
import { childrenOf, type PartId } from "./parts";
import { LongKey, LongText, many, useText, type StationMap, type TextInfo } from "./wayShared";
import { windowAround } from "./way";

/** Your words, large, to pick the one to follow. */
function PickWords({ t }: { t: TextInfo }) {
  const { j, words } = t;
  const [all, setAll] = useState(false);
  const now = Math.max(0, words.findIndex((w) => w.pick !== null && j.tokIdx >= w.from && j.tokIdx <= w.to));
  const [a, b] = all ? [0, words.length] : windowAround(words.length, now, 60);
  if (!words.length) return <p className="fw-words">(nothing yet)</p>;
  return (
    <>
      <p className={`fw-words${b - a > 34 ? " many" : ""}`}>
        {a > 0 && "… "}
        {words.slice(a, b).map((w, k) => w.pick === null
          ? <React.Fragment key={k}>{w.text}</React.Fragment>
          : <button key={k} type="button" disabled={j.locked} aria-pressed={a + k === now && j.tokIdx >= w.from && j.tokIdx <= w.to} onClick={() => j.setTokIdx(w.pick!)}>{w.text}</button>)}
        {b < words.length && " …"}
      </p>
      {(b - a < words.length || all) && words.length > 60 && <button type="button" className="fi-pill-link fa-more" onClick={() => setAll(!all)}>{all ? "Show less" : "Show all your words"}</button>}
    </>
  );
}

const limitOf = (arch: Record<string, any> | undefined) => Number(arch?.effective_context_limit ?? arch?.max_position_embeddings ?? 0);

function Longest({ t }: { t: TextInfo }) {
  const max = limitOf(t.arch), share = max ? t.total / max : 0;
  const table = t.arch?.supports_rope === false;
  if (!max) return <p>This model does not state a longest text. In practice, the memory and time it takes set the limit.</p>;
  return (
    <>
      <div className="fw-meter" role="img" aria-label={`${t.total} of ${max} tokens in use`}>
        <span className="fa-track"><i style={{ width: `max(4px, ${Math.min(1, share) * 100}%)` }} /></span>
        <span><b>{t.total.toLocaleString()}</b> in use</span><span>room for <b>{max.toLocaleString()}</b> tokens</span>
      </div>
      <p>
        This is called the <strong>context length</strong> or context window. Your text and the reply have to fit into it together. You are using {share < 0.001 ? "less than 0.1%" : pct(share, 1)}.
        In English, four tokens are roughly three words, so {max.toLocaleString()} tokens are about {(Math.round((max * 0.75) / 100) * 100).toLocaleString()} words.
      </p>
      <p>
        <strong>What happens past it?</strong> {table
          ? `The model learned one list of numbers for each place, and there is none for place ${max.toLocaleString()}.`
          : "The model was never trained on places that far along, so it could not be trusted there."}{" "}
        This page refuses a longer text, and a reply stops when the room is used up. Chat apps often drop the oldest messages instead. The model then has no trace of them, which is why a long chat can seem to forget how it began.
      </p>
    </>
  );
}

export function TextPage({ onOpen, weights, stations }: AttnPageProps & { stations: StationMap }) {
  const t = useText();
  const { j, count } = t;
  const [whole, setWhole] = useState(false);
  const shapes = shapesForPart("text", j, t.arch, weights);
  const picked = quotedWord(j.flow.tokens[j.tokIdx].text);
  const added = t.total - count.you - count.text;
  const rows = [
    { name: j.turns ? "Your messages" : "Your text", n: count.you + count.text, hot: true },
    { name: "System message", n: count.system }, { name: "Written by the model", n: count.model },
    { name: "Markers, names, line breaks", n: count.frame },
  ].filter((r) => r.n > 0);
  const top = Math.max(...rows.map((r) => r.n));
  const last = j.turns?.[j.turns.length - 1];

  const tile = (id: PartId): { line: string; art: React.ReactNode } => {
    if (id === "prompt") return { line: many(t.wordCount, "word") + (t.system ? ", and a standing instruction" : ""), art: <span className="fw-art"><i className="hot" style={{ width: "72%" }} /><i className="hot" style={{ width: "46%" }} /></span> };
    if (id === "template") return j.turns
      ? { line: `${many(j.turns.length, "turn")}, each with its speaker`, art: <span className="fw-art">{j.turns.slice(-3).map((x, k) => <i key={k} className={x.closed ? "turn" : "turn open"} />)}</span> }
      : { line: j.flow.compose.template_used ? "This model’s own chat format" : "Switched off", art: <span className="fw-art"><i style={{ width: "72%" }} /></span> };
    return { line: !j.turns ? "Nothing is left open here" : last?.closed ? "The last turn is closed" : "Here the model carries on", art: <span className="fw-art"><i className="turn open" style={{ width: "100%" }} /></span> };
  };

  return (
    <>
      <div className="fi-picture">
        <div className="fw-part">
          <span className="fw-cap">You write</span>
          <PickWords t={t} />
        </div>
        <div className="fw-part">
          <span className="fw-cap">The model gets</span>
          <LongText t={t} whole={whole} onWhole={() => setWhole(true)} />
          <LongKey t={t} />
        </div>
        <Say>
          {added > 0
            ? <>Your words are wrapped into one longer text that also says who is speaking.</>
            : <>Nothing is added: the model gets your text just as it is.</>}{" "}
          Press one of your words to follow it from here on; now it is {picked}.
        </Say>
      </div>

      <div className="fi-grid fa-tiles fw-tiles">
        {childrenOf("text").map((child, n) => {
          const x = tile(child.id);
          return (
            <button key={child.id} type="button" className="fi-tile" data-part={child.id} onClick={() => onOpen(child.id)}>
              <b><span><i className="fa-n">{n + 1}</i>{child.name}</span></b>
              <small>{x.line}</small>
              {x.art}
            </button>
          );
        })}
      </div>

      <div className="fi-sections">
        <Sec t="What happens">
          <p>A model can do one thing: read a text and guess what comes next. So everything it should know has to be in that text: your question, the chat so far, and any instructions.</p>
          <p>The chat bubbles exist only on your screen. Before the model sees anything, they are joined into one text. The three parts above show how.</p>
        </Sec>
        <Sec t={j.turns ? `Why ${many(t.wordCount, "word")} become ${many(t.total, "token")}` : `How long is your text?`}>
          <p>The model counts in <strong>tokens</strong>: pieces of text, often a whole word, sometimes less. A full stop is a token too. Here is where the {t.total.toLocaleString()} come from:</p>
          <div className="fm-shares">
            {rows.map((r) => (
              <div key={r.name} className={r.hot ? "hot" : ""}>
                <b>{r.name}</b><span className="fa-track"><i style={{ width: `${(r.n / top) * 100}%` }} /></span><em>{r.n.toLocaleString()}</em>
              </div>
            ))}
          </div>
          {j.written > 0 && <p>{stepById.text.now?.(j)}</p>}
        </Sec>
        <Sec t="How long can a text be?"><Longest t={t} /></Sec>
        <Sec t="The exact maths"><p>{stepById.text.maths as React.ReactNode}</p></Sec>
        {shapes && <ShapesSection shapes={shapes} />}
        <Sec t="Common mix-up">
          <p>The model does not remember you or your earlier chats. If an app seems to, it has put notes about you into this text. Nothing you type changes the model’s learned numbers either.</p>
        </Sec>
        <Sec t="Quick check">
          <QuizBox quiz={{ q: "You ask about something you said yesterday, in another chat. What does the model know of it?", options: [
            { t: "Nothing, unless the app puts it into the text", ok: true, why: "Right. This text is all it gets." },
            { t: "Everything, it learned from yesterday’s chat", why: "Chatting changes nothing inside the model. It only learns during training." },
          ] }} />
        </Sec>
        <Sec t="Change it">
          <p>Change your words here. Everything after them is then out of date until you run it again.</p>
          <div className="fi-change">{stations.text?.()}</div>
          <div className="fi-links"><ToolLink tab="tokens">Explore: Tokens</ToolLink></div>
        </Sec>
        <SeeAlsoSection partId="text" onOpen={onOpen} />
      </div>
    </>
  );
}
