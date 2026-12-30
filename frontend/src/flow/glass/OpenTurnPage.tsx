import React from "react";
import { chance } from "../samplerPreview";
import { useJourney } from "../journey/data";
import { stepById } from "../journey/steps";
import { PartLink, Say, Sec, StepTail, type AttnPageProps } from "./attnShared";
import { ownStopChance, afterSettings, stopTokens } from "./out";
import { ChangeButton, many, type StationMap } from "./wayShared";

export function OpenTurnPage({ onOpen, weights, stations }: AttnPageProps & { stations: StationMap }) {
  const j = useJourney();
  const step = stepById.openturn;
  const end = j.flow.end, last = j.turns?.[j.turns.length - 1];
  const open = last ? !last.closed : false;
  const others = open ? stopTokens(j.flow).filter((e) => e.id !== end?.id) : [];
  const starts = j.flow.tokens.filter((t) => t.text === "<|im_start|>").length;
  const ends = j.flow.tokens.filter((t) => t.text === "<|im_end|>").length;
  const said = last?.content.trim() ?? "", after = afterSettings(j);

  return (
    <>
      <div className="fi-picture">
        {last ? (
          <>
            <div className="fw-open">
              <div className="done">
                <small>{last.role === "assistant" ? "We write this" : "Already written"}</small>
                <span><code>&lt;|im_start|&gt;</code> <b>{last.role}</b></span>
              </div>
              <div className={said ? "done" : "todo"}>
                <small>{open ? "The model writes this" : last.role === "assistant" ? "The model wrote this" : "The tokens of this turn"}</small>
                <span>{said ? <>{said.length > 200 ? `… ${said.slice(-200)}` : said}{open && <i className="fw-caret" />}</> : <><i className="fw-caret" /> the reply, token by token</>}</span>
              </div>
              <div className={open ? "todo" : "done"}>
                <small>{open ? "and ends with this" : "and ended it with this"}</small>
                <span><code>&lt;|im_end|&gt;</code></span>
              </div>
            </div>
            {end && open && (
              <p className="fw-odds"><b data-testid="end-chance">{chance(ownStopChance(j.flow))}</b><span>is the model’s own chance of ending its turn right now{j.written ? "" : ", before saying anything"}{after && <>; after the settings it is {after}</>}</span></p>
            )}
            <Say>
              {open
                ? <>We write “it is the assistant’s turn” and stop there, so the most natural thing to come next is a reply. The dashed parts are not written yet: the model adds them itself.</>
                : <>The last turn is closed. The end marker is like any other piece of text, and it is the sign to stop.</>}
            </Say>
          </>
        ) : (
          <>
            <Say>There is no open turn here, because {j.flow.compose.template_used ? "this model marks its turns in another way" : "the chat template is off"}. The model carries on from the end of your text.</Say>
            {!j.flow.compose.template_used && <ChangeButton>Switch the chat template on</ChangeButton>}
          </>
        )}
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open>{!last && <p>This is how a chat ends, when the chat template is on:</p>}<p>{step.plain as React.ReactNode}</p></Sec>
        <Sec t="In your text">
          <p>{step.now?.(j)}</p>
          {last && <p>{many(starts, "turn")} opened, {ends.toLocaleString()} closed.</p>}
          {end && <p>As the next piece of text, <code>{end.text}</code> is number {end.rank.toLocaleString()} on the model’s list of {j.vocab.toLocaleString()} candidates, with a chance of {chance(end.p)}{after && <> before the settings</>}.{others.length > 0 && <> The chance above also counts {others.map((e, i) => <React.Fragment key={e.id}>{i > 0 && ", "}<code>{e.text}</code></React.Fragment>)}, which ends a reply too.</>}</p>}
        </Sec>
        {last && (
          <Sec t="From the first token to the last">
            <ol className="fw-steps">
              <li className={open && !j.written ? "on" : ""}>We open the turn: <code>&lt;|im_start|&gt;assistant↵</code> (↵ is a line break).</li>
              <li className={open && j.written ? "on" : ""}>The model fills it, one token at a time.</li>
              <li className={open ? "" : "on"}>The model closes it with <code>&lt;|im_end|&gt;</code>.</li>
              <li>We stop asking, and it is your turn again.</li>
            </ol>
          </Sec>
        )}
        <Sec t="The exact maths"><p>{step.maths as React.ReactNode}</p></Sec>
        <StepTail
          partId="openturn" onOpen={onOpen} weights={weights} mixup={<p>{step.mixup}</p>} quiz={step.quiz}
          change={<>
            <p>Switch the chat template off, and there is no turn left to close. To make the end marker more or less likely, raise or ban it among the next tokens.</p>
            <div className="fi-change">{stations.wrap?.()}</div>
            <div className="fi-links"><PartLink to="probabilities" onOpen={onOpen}>Chances of the next token</PartLink></div>
          </>}
        />
      </div>
    </>
  );
}
