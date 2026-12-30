import React from "react";
import { stepById } from "../journey/steps";
import { chance } from "../samplerPreview";
import { Say, Sec, StepTail, useAttention } from "./attnShared";
import { ownStopChance, afterSettings, endState, talkOf } from "./out";
import { Finished, WriteButtons, nameOf, spoken, type OutPageProps } from "./outShared";
import { childrenOf, type PartId } from "./parts";
import { many } from "./wayShared";
import { shorten } from "./way";

/** The text so far with the picked word at its end, not yet written for good. */
function Joining() {
  const { j } = useAttention();
  const { asked, said } = talkOf(j), c = j.preview.chosen, end = endState(j);
  const [, tail] = said.length > 240 ? shorten(said, 0, 220) : ["", said];
  const q = asked && asked.length > 160 ? `${shorten(asked, 130, 0)[0]} …` : asked;
  const closing = end !== null;
  return (
    <div className="fo-join">
      {q && <p className="asked"><small>You</small>{q}</p>}
      <p className="said" data-testid="joined-text">
        {asked !== null && <small>The model</small>}
        <span>{tail.length < said.length && "… "}{tail}</span>
        {c && end !== "closed" && <mark key={`${j.flow.tokens.length}:${c.id}`} className={closing ? "end" : ""}>{closing || /^\s*$/.test(c.text) ? nameOf(c.text) : c.text}</mark>}
      </p>
    </div>
  );
}

export function NextPage({ onOpen, weights, stations, acts }: OutPageProps) {
  const { j, arch } = useAttention();
  const step = stepById.append, c = j.preview.chosen, end = endState(j), T = j.flow.tokens.length;
  const room = Number(arch?.effective_context_limit ?? arch?.max_position_embeddings ?? 0);
  const line = (id: PartId) =>
    id === "loop" ? j.written ? `${many(j.written, "token")} written, one round each` : "One round for every token"
    : id === "cache" ? `1 token to work out next, not ${(T + 1).toLocaleString()}`
    : end === "closed" ? "The reply is finished" : j.ignoreEnd ? "The settings carry on past the end marker" : j.flow.end ? `${afterSettings(j) ?? chance(ownStopChance(j.flow))} chance that it ends now${afterSettings(j) ? ", after the settings" : ""}` : "What ends a reply";

  return (
    <>
      <div className="fi-picture">
        <Finished j={j} />
        <Joining />
        <WriteButtons acts={acts} j={j} />
        <Say>
          {end === "closed" ? <>Everything here is now part of the text. The model never goes back to change a token.</>
            : end === "about" ? <>The marker goes to the end of the text like any other token, but a chat app does not show it. It only tells the app to stop asking.</>
            : j.full !== null ? <>{c && <>It would be {spoken(c.text)}. </>}To go on, the text has to be shorter first.</>
            : c ? <>{spoken(c.text)} goes to the end of the text, and from then on the model reads it like any other token. It cannot take it back.</>
            : <>The picked token goes to the end of the text.</>}
        </Say>
      </div>

      <div className="fi-grid fa-tiles fo-stack">
        {childrenOf("next").map((child, n) => (
          <button key={child.id} type="button" className="fi-tile" data-part={child.id} onClick={() => onOpen(child.id)}>
            <b><span><i className="fa-n">{n + 1}</i>{child.name}</span></b>
            <small>{line(child.id)}</small>
          </button>
        ))}
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open><p>{step.plain as React.ReactNode}</p></Sec>
        <Sec t="In your text">
          <p>{step.now?.(j)}</p>
          <p>The text has {many(T, "token")} now{j.written ? <>, {j.written.toLocaleString()} of them written by the model</> : ""}, and {(T + 1).toLocaleString()} with the next one.{room > 0 && <> There is room for {room.toLocaleString()}.</>}</p>
        </Sec>
        <Sec t="The exact maths"><p>{step.maths as React.ReactNode}</p></Sec>
        <StepTail
          partId="next" onOpen={onOpen} weights={weights}
          mixup={<p>The model does not read a sentence over and improve it before you see it. What appears word by word on your screen is being written right then.</p>}
          quiz={{ q: "The model has just written a wrong word. Can it take it back?", options: [
            { t: "No, it can only go on from there", ok: true, why: "Right. It can write “sorry, I meant …”, but the wrong word stays in the text it reads." },
            { t: "Yes, it checks every token again at the end", why: "There is no such step. Each token is final as soon as it is picked." },
          ] }}
          change={<><p>Add tokens one at a time, or let it run.</p><div className="fi-change">{stations.append?.()}</div></>}
        />
      </div>
    </>
  );
}
