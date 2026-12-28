import React from "react";
import { useLab } from "../../store";
import { stepById } from "../journey/steps";
import { PartLink, Say, Sec, StepTail, type AttnPageProps } from "./attnShared";
import { joined, shorten } from "./way";
import { ChangeButton, many, useText, type StationMap } from "./wayShared";

const NAMES: Record<string, string> = { system: "Standing instruction", user: "You", assistant: "The model" };
const SHORT = 400;

/** One message, with a long one folded. */
function Message({ who, small, text, mine }: { who: string; small?: React.ReactNode; text: string; mine?: boolean }) {
  const [all, setAll] = React.useState(false);
  const cut = !all && text.length > SHORT;
  return (
    <div className={`fw-msg${mine ? " mine" : ""}`}>
      <span className="fw-cap">{who}{small && <small>{small}</small>}</span>
      <p>{text ? (cut ? `${shorten(text, SHORT, 0)[0]} …` : text) : "(empty)"}</p>
      {(cut || all) && <button type="button" className="fi-pill-link fa-more" onClick={() => setAll(!all)}>{all ? "Show less" : "Show all of it"}</button>}
    </div>
  );
}

export function PromptPage({ onOpen, weights, stations }: AttnPageProps & { stations: StationMap }) {
  const t = useText();
  const { j } = t;
  const compose = useLab((s) => s.state?.compose);
  const step = stepById.text;
  const raw = compose?.mode === "raw";
  const system = compose?.messages.find((m) => m.role === "system");
  // Some chat templates bring a system message of their own when none is given.
  const brought = !raw && !j.locked && !system && j.turns?.[0].role === "system" ? j.turns[0].content : null;
  const reply = j.written ? joined(j.flow.tokens.slice(-j.written)).replace(/<\|[^|]*\|>/g, "").trim() : "";
  const lastUser = compose?.messages.map((m) => m.role).lastIndexOf("user") ?? -1;

  return (
    <>
      <div className="fi-picture">
        <div className="fw-msgs">
          {brought !== null && <Message who="Standing instruction" small="added by the chat template" text={brought} />}
          {raw ? <Message who="You" text={compose.raw} mine /> : compose?.messages.map((m, i) => (
            <Message key={i} who={NAMES[m.role] ?? m.role} small={m.role === "system" ? "the system message" : undefined} text={m.content} mine={i === lastUser} />
          ))}
          {reply && <Message who="The model" small="written so far" text={reply} />}
        </div>
        <Say>This is called the <b>prompt</b>. The model’s one job is to guess what comes next, and this is all it has to go on.</Say>
        <ChangeButton>Change your words</ChangeButton>
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open><p>{step.plain as React.ReactNode}</p></Sec>
        <Sec t="In your text">
          <p>
            {raw ? "Your text" : "Your last message"} has {many(t.wordCount, "word")}{t.wordCount !== t.mine.length && <>, which become {many(t.mine.length, "token")}: pieces of text, often a whole word, and a full stop counts as well</>}.
          </p>
          <p>{step.now?.(j)}</p>
        </Sec>
        <Sec t="What is the system message?">
          <p>
            A standing instruction for the whole chat, such as “You are a helpful assistant.” It is <strong>ordinary text</strong>, not a switch or a setting.
            It works because the model was trained on many chats in which the replies followed the text in this place. That also means it can be ignored or argued away.
          </p>
          <p>
            {raw ? "The chat template is off, so there is no system message now."
              : system ? `Here you can read and change it yourself. Many apps keep theirs out of sight, though the model reads it like everything else.`
              : brought !== null ? "You gave none, so this model’s chat template added its own." : "There is none in this chat."}
          </p>
        </Sec>
        <Sec t="The exact maths"><p>{step.maths as React.ReactNode}</p></Sec>
        <StepTail
          partId="prompt" onOpen={onOpen} weights={weights}
          mixup={<p>A prompt is not a command that a program carries out. “Write a poem” works because, in the texts the model learned from, such words are followed by a poem.</p>}
          quiz={{ q: "How does the model treat the system message?", options: [
            { t: "As text at the start that it learned to follow", ok: true, why: "Right. It is read the same way as your own words." },
            { t: "As settings that switch it into another mode", why: "Nothing inside the model is switched. The words only change what is likely to come next." },
          ] }}
          change={<><p>Change your words, or the system message, and see what becomes of the answer.</p><div className="fi-change">{stations.text?.()}</div><div className="fi-links"><PartLink to="template" onOpen={onOpen}>Chat template, on or off</PartLink></div></>}
        />
      </div>
    </>
  );
}
