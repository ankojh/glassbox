import React, { useMemo } from "react";
import { useJourney, type Journey, type OutData } from "../journey/data";
import { chance } from "../samplerPreview";
import { useDetail, type AttnPageProps } from "./attnShared";
import { isPart, percent } from "./moments";
import { candidateOf, candidates, endState, isLoose, lineOf, stagesOn, stopTokens, type Candidate } from "./out";
import type { PartId } from "./parts";
import { cleanWord, quotedWord } from "./partShared";
import { ChanceLine } from "./pictures";
import { many, type StationMap } from "./wayShared";

/* Pieces shared by the pages from the last layer to the next word. */

export { ChanceLine };

/** What a page may do besides showing: the same actions as the cards, with the same rules. */
export type FlowActs = {
  /** A setting is being saved, or something else is running. */
  busy: boolean;
  /** Use the model's own chances, and remember the reader's settings. */
  loosen: () => void;
  /** Back to the reader's settings. Null when they are in use already. */
  restore: (() => void) | null;
  /** Another seed, so another random point. */
  drawAgain: () => void;
  canAdd: boolean; playing: boolean;
  add: () => void; play: () => void; stop: () => void;
};
export type OutPageProps = AttnPageProps & { stations: StationMap; acts: FlowActs };

/** The final norm, the score of the followed word and the spread of all scores. */
export function useOut() {
  const j = useJourney();
  return useDetail<OutData>("/flow/out", j.word === null ? {} : { id: j.word });
}

/** The word being followed. A link can name one far down the list; until its numbers are here the favourite stands in. */
export function useFollowed(out: OutData | null = null): { c: Candidate; best: Candidate; own: boolean } {
  const j = useJourney();
  const best = candidateOf(j.flow, j.flow.top[0].id)!;
  const s = out?.score;
  const asked = j.word === null ? best : candidateOf(j.flow, j.word) ?? (s && s.id === j.word ? { id: s.id, text: s.text, p: s.p, logit: s.logit, rank: s.rank } : null);
  return { c: asked ?? best, best, own: asked === null || asked.id === best.id };
}

/** A chance next to a word: “83%”, or the exact small number when rounding would hide it. */
export const odds = (p: number) => (p > 0.99995 ? "100%" : p > 0 && p < 0.005 ? chance(p) : percent(p));
/** “a line break” says more than a bare sign in a sentence. */
export const spoken = (text: string, end?: string) => (end !== undefined && text === end ? "the end marker" : /^[ \t]*[\r\n]+[ \t]*$/.test(text) ? "a line break (↵)" : quotedWord(text));
/** A name for a row or a slice: no quotes, and never empty. */
export const nameOf = (text: string) => (isPart(text) ? "part of a character" : cleanWord(text) || "a space");

/** The candidate being followed, with the same buttons as the pickers further in. */
export function CandidateBar({ c }: { c: Candidate }) {
  const j = useJourney();
  const list = candidates(j.flow, [c.id, j.preview.chosen?.id]);
  const rows = list.some((x) => x.id === c.id) ? list : [...list, c];
  const at = rows.findIndex((x) => x.id === c.id);
  const why = j.locked ? "Rerun your change first, so these numbers match the rest of the page" : undefined;
  return (
    <div className="fi-layer-bar fa-bar" role="group" aria-label="Choose the candidate token to follow">
      <button type="button" className="fi-step-btn" disabled={j.locked || at <= 0} onClick={() => j.setWord(rows[at - 1].id)} aria-label="Previous candidate">‹</button>
      <div className={`fi-layer-picker-pill${j.locked ? " is-disabled" : ""}`}>
        <span className="fi-layer-picker-face" aria-hidden="true"><span className="fw-face">{quotedWord(c.text)}</span><span className="fi-caret">▾</span></span>
        <select className="fi-layer-select" aria-label="Candidate to follow" data-testid="out-word" value={c.id} disabled={j.locked} title={why} onChange={(e) => j.setWord(Number(e.target.value))}>
          {rows.map((x) => <option key={x.id} value={x.id}>{nameOf(x.text)} ({odds(x.p)}{stopTokens(j.flow).some((e) => e.id === x.id) ? ", an end marker" : ""})</option>)}
        </select>
      </div>
      <button type="button" className="fi-step-btn" disabled={j.locked || at >= rows.length - 1} onClick={() => j.setWord(rows[at + 1].id)} aria-label="Next candidate">›</button>
    </div>
  );
}

/** The two softmax steps, side by side in one switch, so neither is taken for the other. */
export function WhichSoftmax({ here, onOpen }: { here: "softmax" | "probabilities"; onOpen: (id: PartId) => void }) {
  return (
    <div className="fi-seg-switch" role="group" aria-label="Which of the two softmax steps">
      {([["softmax", "Inside attention"], ["probabilities", "For the next token"]] as const).map(([id, name]) => (
        <button key={id} type="button" className={here === id ? "on" : ""} aria-pressed={here === id} onClick={() => here !== id && onOpen(id)}>{name}</button>
      ))}
    </div>
  );
}
export function TwoSoftmaxes({ here, onOpen }: { here: "softmax" | "probabilities"; onOpen: (id: PartId) => void }) {
  const j = useJourney(), n = j.flow.tokens.length;
  const other = here === "softmax" ? "probabilities" : "softmax";
  return (
    <>
      <p>Softmax is one piece of arithmetic: it turns any list of scores into shares of 100%. This model uses it in two places, on two very different lists.</p>
      <div className="jr-scroll">
        <table className="jr-tbl fo-pair">
          <thead><tr><th /><th>Inside attention</th><th>For the next token</th></tr></thead>
          <tbody>
            <tr><th>Scores go in for</th><td>the {many(n, "token")} of your text</td><td>all {j.vocab.toLocaleString()} tokens the model knows</td></tr>
            <tr><th>The result says</th><td>how much to look at each token</td><td>how likely each token is to come next</td></tr>
            <tr><th>It runs</th><td>in every head of all {j.nLayers} layers</td><td>once, after the last layer</td></tr>
          </tbody>
        </table>
      </div>
      <div className="fi-links"><button type="button" className="fi-pill-link" onClick={() => onOpen(other)}>{other === "softmax" ? "Softmax inside attention" : "Softmax for the next token"} ›</button></div>
    </>
  );
}

/** Said while a slider moves or a setting is on its way, as on the sampler card. */
export function Unsaved({ j }: { j: Journey }) {
  if (!j.preview.approximate) return null;
  return <div className="fi-layer-notice" role="status"><p>This is an estimate. The exact numbers follow as soon as your settings are saved.</p></div>;
}
/** Shown on every page near the end once the reply is over. */
export function Finished({ j }: { j: Journey }) {
  const end = endState(j);
  if (end !== "closed") return j.full === null ? null : (
    <div className="fi-layer-notice" role="status" data-testid="text-full">
      <p>The text is full. This model has {j.full.toLocaleString()} places, one for each token, and all of them are taken. So nothing can be added.</p>
    </div>
  );
  return (
    <div className="fi-layer-notice" role="status" data-testid="reply-finished">
      <p>The reply is finished. The model added <code>{j.last.text}</code>, an end marker.</p>
    </div>
  );
}
/** The buttons that write the reply. */
export function WriteButtons({ acts, j }: { acts: FlowActs; j: Journey }) {
  const c = j.preview.chosen, end = endState(j);
  return (
    <div className="fo-go">
      <button type="button" className="fi-btn go" data-action="add-word" disabled={!acts.canAdd || !c} onClick={acts.add}>{end === "about" ? "Add the end marker" : "Add the token"}</button>
      {acts.playing
        ? <button type="button" className="fi-btn" data-action="stop-words" onClick={acts.stop}>Stop</button>
        : <button type="button" className="fi-btn" data-action="play-words" disabled={!acts.canAdd} onClick={acts.play}>Keep going</button>}
    </div>
  );
}

/** Let chance back in, draw again, or go back: the same buttons on Sampling and The draw. */
export function DrawButtons({ j, acts, again }: { j: Journey; acts: FlowActs; again?: boolean }) {
  const p = j.preview, one = p.alive === 1, loose = isLoose(j.cfg);
  const more = !loose && (again || one || p.greedy);
  if (!more && !again && !acts.restore) return null;
  return (
    <div className="fo-go">
      {more && <button type="button" className={`fi-btn${one || p.greedy ? " go" : ""}`} data-action="loosen" disabled={acts.busy} onClick={acts.loosen}>{p.greedy ? "Switch the draw on" : one ? "Loosen the settings" : "Use the model’s own chances"}</button>}
      {again && !p.greedy && !one && <button type="button" className="fi-btn go" data-action="draw-again" disabled={acts.busy} onClick={acts.drawAgain}>Draw again</button>}
      {acts.restore && <button type="button" className="fi-btn" data-action="restore" disabled={acts.busy} onClick={acts.restore}>Put my settings back</button>}
    </div>
  );
}

/** The steps that are on, and the line of chances after the last one. */
export function useLine(j: Journey) {
  return useMemo(() => {
    const stages = stagesOn(j.preview, j.cfg);
    return { stages, slices: stages.length ? lineOf(stages[stages.length - 1]) : [] };
  }, [j.preview, j.cfg]);
}
