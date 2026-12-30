import React, { useEffect, useState } from "react";
import { cleanWord, quotedWord } from "./partShared";
import {
  AttnBar, LitWords, PartLink, Say, Sec, StepTail, ToolLink, Waiting,
  useAttention, wordPlaces, type AttnPageProps,
} from "./attnShared";

export type MaskRule = { causal: boolean; window: number | null; hidden: readonly number[] };
export type Blocked = "later" | "hidden" | "window" | "ahead" | null;
/**
 * Why token `row` may not look at token `col`, or null when it may: the same rule as in the model. The causal rule goes
 * by the order of the text; a sliding window goes by the place numbers (`at`), which an edit can change.
 */
export function whyBlocked(rule: MaskRule, row: number, col: number, at: (i: number) => number = (i) => i): Blocked {
  if (row === col) return null; // a token can always read itself
  if (col > row && rule.causal) return "later";
  if (rule.hidden.includes(col)) return "hidden";
  if (rule.window && at(col) < at(row) - (rule.window - 1)) return "window";
  if (rule.window && at(col) > at(row)) return col > row ? "later" : "ahead";
  return null;
}

export const REASON = {
  later: "its token comes later in the text",
  hidden: "you hid its token",
  window: "its token is further back than this model may look",
  ahead: "its place number is ahead of this one",
} as const;

export function MaskPage({ onOpen, weights }: AttnPageProps) {
  const { j, d, layerNum } = useAttention();
  const words = wordPlaces(j).slice(-8);
  const [pick, setPick] = useState<number | null>(null);
  useEffect(() => setPick(null), [j.flow]);
  // A word in the middle shows both sides of the rule: something to read and something it cannot see.
  const rule: MaskRule = d?.mask ?? { causal: true, window: null, hidden: [] };
  const at = (i: number) => d?.query.keys[i]?.position ?? i;
  const why = (r: number, c: number) => whyBlocked(rule, r, c, at);
  const text = (i: number) => j.flow.tokens[i].text;
  const mid = Math.max(0, Math.ceil(words.length / 2) - 1);
  const real = words.filter((i) => /\p{L}/u.test(text(i))).sort((a, b) => Math.abs(words.indexOf(a) - mid) - Math.abs(words.indexOf(b) - mid));
  const row = pick !== null && words.includes(pick) ? pick : real[0] ?? words[mid];
  const reasons = new Set(words.flatMap((r) => words.map((c) => why(r, c))));
  // Whether words may look ahead in this layer, whatever the reason.
  const off = !rule.causal && !rule.window;
  const T = j.flow.tokens.length;
  const seen = j.flow.tokens.filter((_, i) => why(T - 1, i) === null).length;

  return (
    <>
      <div className="fi-picture">
        <AttnBar head={false} />
        {d ? (
          <>
            {off && (
              <div className="fi-layer-notice" role="status"><p>The causal mask is switched off in layer {layerNum}. Tokens can look ahead.{rule.hidden.length > 0 && " Hidden tokens stay hidden from the others."}</p></div>
            )}
            <LitWords places={words} share={() => 0} asking={row} blocked={(i) => why(row, i) !== null} onPick={setPick} label="Your words. Pick one to see what it may look at." />
            <div className="fa-tri" style={{ ["--n" as string]: words.length }} role="table" aria-label="Who may look at whom: rows look, columns are looked at">
              <div role="row">
                <span role="columnheader" className="fa-tri-corner"><small>looks ↓ at →</small></span>
                {words.map((c) => <span key={c} role="columnheader" className="fa-tri-col">{cleanWord(text(c))}</span>)}
              </div>
              {words.map((r) => (
                <div role="row" key={r} className={r === row ? "on" : ""}>
                  <span role="rowheader"><button type="button" onClick={() => setPick(r)} aria-pressed={r === row}>{cleanWord(text(r))}</button></span>
                  {words.map((c) => {
                    const w = why(r, c);
                    return <span key={c} role="cell" className={w ? `no ${w}` : "yes"} title={`${cleanWord(text(r))} → ${cleanWord(text(c))}: ${w ? REASON[w] : "may look"}`}>{w ? "−∞" : <span className="sr-only">may look</span>}</span>;
                  })}
                </div>
              ))}
            </div>
            <Say>
              {words.every((c) => why(row, c) === null) ? <>{quotedWord(text(row))} may look at every token shown here.</>
                : [...words].some((c) => ["hidden", "window", "ahead"].includes(why(row, c) ?? "")) ? <>{quotedWord(text(row))} may not look at the faded tokens.</>
                : <>{quotedWord(text(row))} may read itself and what came before it, not the faded tokens after it.</>}
              {reasons.size > 1 && " −∞ (minus infinity) is the score a blocked token gets, so its share becomes 0%"}
              {reasons.has("hidden") || reasons.has("window") || reasons.has("ahead")
                ? `; striped squares are blocked because ${[reasons.has("hidden") && "you hid that token", reasons.has("window") && "it is too far back", reasons.has("ahead") && "its place number is ahead"].filter(Boolean).join(" or ")}.`
                : reasons.size > 1 && "."}
            </Say>
          </>
        ) : <Waiting what="the mask" />}
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open>
          {off ? (
            <p>
              The model learned by guessing each next token, with every later token blocked, so that it could not simply read the answer. That
              block is called the <strong>causal mask</strong>. You switched it off here.{rule.hidden.length > 0 && " The tokens you hid are still blocked for other tokens."}
            </p>
          ) : (
            <p>
              The model learns by guessing each next token. If a token could look ahead, it would simply read the answer. So every score
              for a later token is replaced before shares are worked out. This is the <strong>causal mask</strong>.
            </p>
          )}
        </Sec>
        {d && (
          <Sec t="In your text">
            <p>
              The last token, {quotedWord(j.last.text)}, has nothing after it, so it may look at {seen === T ? <>all <strong>{T}</strong> tokens</> : <><strong>{seen}</strong> of the <strong>{T}</strong> tokens</>}.
              {off ? "Earlier tokens may also see later tokens you have left visible." : "Every earlier token was held back in the same way when it was read."}
            </p>
            {rule.hidden.length > 0
              ? <p><strong>Hidden by you:</strong> {rule.hidden.slice(0, 6).map((i) => quotedWord(text(i))).join(", ")}{rule.hidden.length > 6 ? ` and ${rule.hidden.length - 6} more` : ""}. The same trick is used: every other token gets −∞ as {rule.hidden.length > 1 ? "their" : "its"} score.</p>
              : <p>You have not hidden any token. A token you hide is blocked with the same −∞.</p>}
            <p>
              {rule.window
                ? <><strong>Sliding window:</strong> in this layer a token sees only the last {rule.window.toLocaleString()} tokens, itself included. Anything further back is blocked too.</>
                : "This layer has no sliding window: a token may look back as far as the text goes. Some models let a token see only the most recent ones, to save work."}
            </p>
          </Sec>
        )}
        <Sec t="The exact maths">
          <p>
            {rule.causal && <>Row <code>i</code> cannot see column <code>j</code> when <code>j &gt; i</code>. </>}
            {rule.hidden.length > 0 && "Other tokens cannot see hidden tokens. "}
            A blocked score becomes <code>−∞</code>. Softmax gives it <code>e<sup>−∞</sup> = 0</code> before any edits to the shares.
          </p>
        </Sec>
        {reasons.size > 2 && (
          <Sec t="Why a square is blocked">
            <p>A square is blocked for one of these reasons:</p>
            <ul>{(Object.keys(REASON) as (keyof typeof REASON)[]).filter((r) => reasons.has(r)).map((r) => <li key={r}>{REASON[r]}</li>)}</ul>
          </Sec>
        )}
        <StepTail
          partId="mask" onOpen={onOpen} weights={weights}
          mixup={<p>The mask does not delete later tokens. The whole text is read in one go, and the triangle makes each token behave as if the later ones were not written yet.</p>}
          quiz={{ q: "Why can’t a token look at later tokens?", options: [
            { t: "It is learning to predict them, so looking ahead would give away the answer", ok: true, why: "Right. Blocking what comes later forces the model to predict from the past alone." },
            { t: "Later tokens have larger ID numbers", why: "IDs have nothing to do with it. Only the order in the text counts." },
          ] }}
          change={<>
            <p>Switch the mask off in Surgery (“causal mask”), or hide a token on the Tokenizer page, then come back here.</p>
            <div className="fi-links"><ToolLink tab="surgery">Tinker: switch the mask off in Surgery</ToolLink><PartLink to="tokenizer" onOpen={onOpen}>Hide a token</PartLink></div>
          </>}
        />
      </div>
    </>
  );
}
