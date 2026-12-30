import React from "react";
import { useLab } from "../../store";
import { stepById } from "../journey/steps";
import { chance } from "../samplerPreview";
import { PartLink, Say, Sec, StepTail, ToolLink, useAttention } from "./attnShared";
import { PLAY_LIMIT, afterSettings, endState, ownStopChance, stopTokens } from "./out";
import { Finished, WriteButtons, type OutPageProps } from "./outShared";

export function StoppingPage({ onOpen, weights, acts, stations }: OutPageProps) {
  const { j, arch } = useAttention();
  const s = useLab((x) => x.state?.sampler) ?? {};
  const T = j.flow.tokens.length, room = Number(arch?.effective_context_limit ?? arch?.max_position_embeddings ?? 0);
  const phrases: string[] = (Array.isArray(s.stop_strings) ? s.stop_strings : []).filter(Boolean);
  const stops = stopTokens(j.flow), names = stops.map(t => t.text).join(" or ");
  const e = j.flow.end, end = endState(j), step = stepById.loop, after = afterSettings(j);
  // What ended the last run, as the server saw it. An end marker says so itself.
  const run = end === "closed" ? null : j.flow.run_end;
  const byYou = run?.reason === "stop string" || run?.reason === "stopped";

  return (
    <>
      <div className="fi-picture">
        <Finished j={j} />
        <div className="fo-stops">
          <div className={byYou ? "" : "hot"}>
            <small>The model ends it</small>
            <b data-testid="stop-chance">{end === "closed" ? "Done" : stops.length ? chance(ownStopChance(j.flow)) : "–"}</b>
            <p>{end === "closed" ? <>It has written <code>{j.last.text}</code>, a token that means “I am done”.</>
              : stops.length ? <>is the model’s own chance that it now picks an end marker, <code>{names}</code>: a token that means “I am done”.</> : <>This model has no end marker of its own.</>}</p>
            {end !== "closed" && after && <p data-testid="stop-after">After the settings it is <strong>{after}</strong>.{after === "0%" && " So it cannot be picked now."}</p>}
          </div>
          <div>
            <small>The text gets too long</small>
            <b>{T.toLocaleString()}{room > 0 && ` of ${room.toLocaleString()}`}</b>
            <p>{room > 0 ? <>tokens in use. When all are, the reply has to stop.</> : <>tokens in use. This model states no longest text.</>}</p>
          </div>
          <div className={byYou ? "hot" : ""} data-testid="stop-you">
            <small>You or the app stop it</small>
            <b>{run?.reason === "stop string" ? `“${run.phrase}”` : run?.reason === "stopped" ? "Stopped by you" : phrases.length ? `“${phrases[0]}”` : "Not set"}</b>
            <p>{run?.reason === "stop string" ? <>is your stop phrase. The model wrote it, so the last run ended.</> : run?.reason === "stopped" ? <>You pressed Stop, so the last run ended.</> : phrases.length ? <>{phrases.length === 1 ? "is your stop phrase." : `is one of your ${phrases.length} stop phrases.`} The reply ends as soon as the model writes it. The same words in your own text do not count.</> : <>A stop phrase ends the reply as soon as the model writes it.</>}</p>
          </div>
        </div>
        <Say>{s.ignore_eos ? "The settings ignore the end marker, so this reply goes on until the text is full, a limit is reached or you stop it."
          : end === "closed" ? "The end marker is a token like any other. Now that it is written, the loop has ended, and it is your turn again."
          : end === "about" ? "The next pick is the end marker. Once you add it, the reply is finished."
          : stops.length ? "No plan sets the length. In every round the end marker is one of the candidates, and the reply ends when it is picked."
          : "This reply goes on until the text is full, a limit is reached or you stop it."}</Say>
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open>
          <p>In training the model saw many finished replies, each closed by the end marker. So it learned when a reply feels complete, and the marker’s chance rises there.</p>
          <p>The marker only tells the app to stop asking. In a normal chat you never see it; here you can.</p>
        </Sec>
        <Sec t="In your text">
          <p>{step.now?.(j)}</p>
          {e && <p>That puts <code>{e.text}</code> at number {e.rank.toLocaleString()} of {j.vocab.toLocaleString()} candidates. Add a few tokens and look again: the number moves with every one.</p>}
          <WriteButtons acts={acts} j={j} />
        </Sec>
        <Sec t="Limits on length">
          <p>{room > 0 ? <>Your text and the reply must fit into {room.toLocaleString()} tokens together. After that a reply stops, finished or not.</> : <>In practice, memory and time set the limit.</>}</p>
          <p>Most apps also set a limit of their own. “Keep going” on this page pauses after {PLAY_LIMIT} tokens, and you can start it again. A reply that ends in the middle of a sentence has usually hit such a limit.</p>
        </Sec>
        <Sec t="The exact maths"><p>After each round: stop if the new token is an end marker (ID {stops.map((t) => t.id.toLocaleString()).join(" or ")}){s.ignore_eos && " (switched off in the settings)"}, if the new words contain a stop phrase, or if the limit is reached. If none of these is true, go round again.</p></Sec>
        <StepTail
          partId="stopping" onOpen={onOpen} weights={weights} quiz={step.quiz}
          mixup={<p>“Answer in 50 words” sets no counter. It is part of the text the model reads, and it makes endings of about that length more likely. That is why it often misses the mark.</p>}
          change={<>
            <p>Boost an end marker and the reply ends early. Ban one and the reply usually runs on{stops.length > 1 && ", unless the model picks the other"}. Stop phrases are set under Sampling.</p>
            <div className="fi-links">
              {e && <button type="button" className="fi-pill-link" onClick={() => { j.setWord(e.id); onOpen("probabilities"); }}>Follow the end marker ›</button>}
              <PartLink to="openturn" onOpen={onOpen}>Open turn</PartLink><ToolLink tab="sampling">Set a stop phrase</ToolLink>
            </div>
            <div className="fi-change">{stations.append?.()}</div>
          </>}
        />
      </div>
    </>
  );
}
