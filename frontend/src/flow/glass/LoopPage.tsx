import React from "react";
import { useLab } from "../../store";
import { stepById } from "../journey/steps";
import { PartLink, Say, Sec, StepTail, useAttention } from "./attnShared";
import { PLAY_LIMIT, endState } from "./out";
import { Finished, WriteButtons, nameOf, odds, spoken, type OutPageProps } from "./outShared";
import type { PartId } from "./parts";
import { many } from "./wayShared";

/** Six places on the ring, clockwise from the top. */
const RING: { to: PartId; name: string; at: number }[] = [
  { to: "text", name: "The text", at: -90 }, { to: "embedding", name: "Embedding", at: -30 }, { to: "layer", name: "Layers", at: 30 },
  { to: "unembedding", name: "Scores", at: 90 }, { to: "draw", name: "The draw", at: 150 }, { to: "next", name: "Next token", at: 210 },
];
const RX = 38, RY = 41;
const spot = (deg: number) => [50 + RX * Math.cos((deg * Math.PI) / 180), 50 + RY * Math.sin((deg * Math.PI) / 180)] as const;

export function LoopPage({ onOpen, weights, acts }: OutPageProps) {
  const { j } = useAttention();
  const genLog = useLab((s) => s.genLog);
  const step = stepById.loop, T = j.flow.tokens.length, c = j.preview.chosen, end = endState(j);
  const small: Partial<Record<PartId, string>> = {
    text: many(T, "token"), embedding: "tokens to lists", layer: `${j.nLayers} in a row`,
    unembedding: "every token", draw: j.preview.greedy ? "switched off" : "one point", next: "joins the text",
  };
  // What each round gave, as far as this visit has seen it.
  const seen = new Map(genLog.map((r: any) => [r.uid, r]));
  const rounds = j.flow.tokens.slice(-12).filter((t) => t.uid !== undefined && seen.has(t.uid)).map((t) => ({ t, p: Number(seen.get(t.uid)?.chosen_path?.[0]) }));

  return (
    <>
      <div className="fi-picture">
        <Finished j={j} />
        <div className="fo-ring">
          <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
            <ellipse cx="50" cy="50" rx={RX} ry={RY} vectorEffect="non-scaling-stroke" />
          </svg>
          {/* Arrow heads half way between the places, turned along the ring. */}
          {RING.map(({ at }) => { const [x, y] = spot(at + 30); return <i key={at} aria-hidden="true" style={{ left: `${x}%`, top: `${y}%`, rotate: `${at + 120}deg` }} />; })}
          {RING.map(({ to, name, at }) => {
            const [x, y] = spot(at);
            return <button key={to} type="button" data-part={to} className={to === "next" ? "hot" : ""} style={{ left: `${x}%`, top: `${y}%` }} onClick={() => onOpen(to)}><b>{name}</b><small>{small[to]}</small></button>;
          })}
          <div className="fo-hub" key={T}>
            <small>{end === "closed" ? "rounds made" : "this round gives"}</small>
            <b className={end === "about" || (end === null && c && nameOf(c.text).length > 8) ? "long" : ""}>{end === "closed" ? j.written.toLocaleString() : end === "about" ? "end marker" : c ? nameOf(c.text) : "…"}</b>
            {end !== "closed" && <small>round {(j.written + 1).toLocaleString()}</small>}
          </div>
        </div>
        <WriteButtons acts={acts} j={j} />
        <Say>{end === "closed" ? <>One trip through the whole model gave one token, again and again. The end marker breaks the ring, and now it is your turn.</> : <>One trip through the whole model gives one token. The token joins the text, and the trip starts again.</>}</Say>
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open>
          <p>{typeof step.plain === "function" ? step.plain(j) : step.plain}</p>
          <p>Feeding its own tokens back in is called <strong>autoregression</strong>. “Auto” means self: the model carries on from what it wrote itself.</p>
        </Sec>
        <Sec t="In your text">
          <p>{j.written ? <>The model has made {many(j.written, "round")} so far, one for each token it wrote.</> : <>No round is finished yet: {c ? spoken(c.text) : "the first token"} would be the first.</>}</p>
          {rounds.length > 0 && <>
            <p>The latest rounds, with the chance the model itself gave to each pick:</p>
            <ol className="fo-rounds">{rounds.map(({ t, p }) => <li key={t.uid}><b>{nameOf(t.text)}</b><small>{Number.isFinite(p) ? odds(p) : "–"}</small></li>)}</ol>
          </>}
          <p>“Keep going” pauses by itself after {PLAY_LIMIT} tokens, so that you stay in charge.</p>
        </Sec>
        <Sec t="Is there a plan for the whole sentence?">
          <p>None is stored anywhere you can point to. Between two rounds only the text is passed on (and saved work that could be made again from it).</p>
          <p>Yet replies hang together. Each token is chosen so that the text so far goes on well, and training on whole texts taught the model what usually follows. Researchers have found signs that models do prepare a little for tokens further on, but that happens inside a round and is worked out afresh in the next.</p>
        </Sec>
        <Sec t="The exact maths"><p><code>text ← text + pick(model(text))</code>, again and again. The learned numbers are the same in every round; only the text gets longer.</p><p>{step.maths as React.ReactNode}</p></Sec>
        <StepTail
          partId="loop" onOpen={onOpen} weights={weights}
          mixup={<p>A long reply is not one big answer that is shown slowly. Every token is a round of its own, which is why longer replies take longer.</p>}
          quiz={{ q: "A reply has 200 tokens. How many trips through the model did it take?", options: [
            { t: "200, one for each", ok: true, why: "Right: one token per round." },
            { t: "One, then it was typed out", why: "One trip gives one token. The next cannot start before this one is in the text." },
          ] }}
          change={<><p>Every round uses your sampling settings, so this is where a reply gets its character.</p><div className="fi-links"><PartLink to="sampling" onOpen={onOpen}>Sampling</PartLink><PartLink to="stopping" onOpen={onOpen}>What ends the loop</PartLink></div></>}
        />
      </div>
    </>
  );
}
