import React, { useState } from "react";
import { stepById } from "../journey/steps";
import { PartLink, Say, Sec, StepTail, type AttnPageProps } from "./attnShared";
import { ChangeButton, LongKey, LongText, Shortened, many, useText, type StationMap } from "./wayShared";

const WHO: Record<string, string> = { system: "standing instruction", user: "you", assistant: "the model" };
const MEANS: Record<string, string> = { "<|im_start|>": "a turn begins, and the speaker’s name follows", "<|im_end|>": "this turn is over" };
const SHORT = 260;

export function TemplatePage({ onOpen, weights, stations }: AttnPageProps & { stations: StationMap }) {
  const t = useText();
  const { j } = t;
  const step = stepById.wrap;
  const [exact, setExact] = useState(false);
  const [whole, setWhole] = useState(false);
  const turns = j.turns;
  // A long chat shows how it began and how it ends.
  const shown = turns && !whole && turns.length > 6 ? [...turns.slice(0, 2), ...turns.slice(-3)] : turns ?? [];
  const cut = turns && !whole && (shown.length < turns.length || turns.some((x) => x.content.length > SHORT));
  const markers = [...new Map(j.flow.tokens.filter((x) => x.special).map((x) => [x.id, x])).values()];
  const roles = turns ? [...new Set(turns.map((x) => x.role))] : [];

  return (
    <>
      <div className="fi-picture">
        {turns && (
          <div className="fi-seg-switch" role="group" aria-label="How to show the text">
            <button type="button" className={exact ? "" : "on"} aria-pressed={!exact} onClick={() => setExact(false)}>Turn by turn</button>
            <button type="button" className={exact ? "on" : ""} aria-pressed={exact} onClick={() => setExact(true)}>The exact text</button>
          </div>
        )}
        {turns && !exact ? (
          <div className="fw-turns">
            {shown.map((x, k) => (
              <React.Fragment key={x.from}>
                {turns.length > shown.length && k === 2 && <p className="fw-gap">{many(turns.length - shown.length, "turn")} between</p>}
                <div className={`fw-turn${x.closed ? "" : " open"} ${x.role}`} data-closed={x.closed}>
                  <span className="fw-mark"><code>&lt;|im_start|&gt;</code>{k === 0 && <small>opens a turn</small>}</span>
                  <span className="fw-role"><b>{x.role}</b>{WHO[x.role] && <small>{WHO[x.role]}</small>}</span>
                  <p>
                    {whole || x.content.length <= SHORT ? x.content : <Shortened text={x.content} />}
                    {!x.closed && <em>{x.content ? " … still writing" : "the reply goes here"}</em>}
                  </p>
                  {x.closed && <span className="fw-mark"><code>&lt;|im_end|&gt;</code>{k === 0 && <small>closes it</small>}</span>}
                </div>
              </React.Fragment>
            ))}
            {cut && <button type="button" className="fi-pill-link fa-more" onClick={() => setWhole(true)}>Show everything</button>}
          </div>
        ) : (
          <><LongText t={t} whole={whole} onWhole={() => setWhole(true)} /><LongKey t={t} /></>
        )}
        <Say>
          {turns ? <>A chat is one long text. <b>Markers</b> in it show where each turn begins and ends, and a name shows who is speaking.</>
            : j.flow.compose.template_used ? "This model uses a chat format of its own. This is the exact text it receives."
            : "The chat template is off, so there are no turns. The model simply continues your text, as if you had handed someone half a sentence."}
        </Say>
        {!turns && !j.flow.compose.template_used && <ChangeButton>Switch it on</ChangeButton>}
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open><p>{step.plain as React.ReactNode}</p></Sec>
        <Sec t="In your text">
          <p>{step.now?.(j)}</p>
          {turns && !turns[turns.length - 1].closed && <p>It has no end marker, on purpose. <PartLink to="openturn" onOpen={onOpen}>Why it stays open</PartLink></p>}
        </Sec>
        {markers.length > 0 && (
          <Sec t="The markers, one by one">
            <p>Each marker is a <strong>special token</strong>: one piece of text that is never cut up, with a number of its own.</p>
            <div className="fw-marks">
              {markers.map((m) => (
                <div key={m.id}>
                  <code>{m.text}</code>
                  <span>{MEANS[m.text] ?? "a special token of this model"}. Number {m.id}, used {many(j.flow.tokens.filter((x) => x.id === m.id).length, "time")} here.</span>
                </div>
              ))}
              {roles.map((r) => <div key={r}><code>{r}</code><span>the speaker’s name{WHO[r] ? `: ${WHO[r]}` : ""}. An ordinary word, cut into tokens like any other.</span></div>)}
            </div>
          </Sec>
        )}
        <Sec t="The exact maths"><p>{step.maths as React.ReactNode}</p></Sec>
        <StepTail
          partId="template" onOpen={onOpen} weights={weights} mixup={<p>{step.mixup}</p>} quiz={step.quiz}
          change={<><p>Switch the template off, and the model gets your bare text. It will carry the text on instead of answering you.</p><div className="fi-change">{stations.wrap?.()}</div></>}
        />
      </div>
    </>
  );
}
