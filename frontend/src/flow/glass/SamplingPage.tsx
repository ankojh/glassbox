import React from "react";
import { useLab } from "../../store";
import { stepById } from "../journey/steps";
import type { LocalSamplerCfg, SamplerStage } from "../samplerPreview";
import { PartLink, Say, Sec, StepTail, ToolLink, useAttention } from "./attnShared";
import { lineOf, lostIn, pathOf, standing } from "./out";
import { CandidateBar, ChanceLine, DrawButtons, Finished, Unsaved, odds, spoken, useFollowed, useLine, useOut, type OutPageProps } from "./outShared";
import { quotedWord } from "./partShared";
import { many } from "./wayShared";

const tidy = (v: number) => String(Number(v.toFixed(2)));
/** A step's name with its setting, what it does in a few words, and in one sentence. */
export function about(s: string, cfg: LocalSamplerCfg, all: Record<string, any>): { name: string; brief: string; does: string } {
  switch (s) {
    case "raw": return { name: "The model’s chances", brief: "what softmax gave", does: "Where it starts: what softmax gave, untouched." };
    case "bias": return { name: "Bans and boosts", brief: "your own changes", does: "Banned tokens are taken out, and boosted ones get points added to their score." };
    case "repetition": return { name: `Repetition penalty ${tidy(Number(all.repetition_penalty ?? 1))}`, brief: "holds back tokens already in the text", does: "Lowers the score of tokens that are already in the text." };
    case "frequency": return { name: "Frequency penalty", brief: "holds back tokens used often", does: "Takes points off tokens already in the text, more for every time they appear." };
    case "no_repeat_ngram": return { name: "No repeated phrases", brief: "bans repeats", does: `Bans any token that would repeat a run of ${all.no_repeat_ngram} tokens already in the text.` };
    case "temperature": return { name: `Temperature ${tidy(cfg.temperature)}`, brief: cfg.temperature < 1 ? "stretches the gaps, so the favourite gains" : "shrinks the gaps, so the others gain", does: cfg.temperature < 1
      ? "Divides every score by a number below 1. The gaps grow, so the favourite gains. A close second can gain too."
      : "Divides every score by a number above 1. The gaps shrink, so unlikely tokens get a better chance." };
    case "top_k": return { name: `Top-k ${cfg.top_k}`, brief: `keeps the best ${cfg.top_k.toLocaleString()} and ties`, does: `Keeps the ${cfg.top_k.toLocaleString()} best tokens, including all ties for last place.` };
    case "top_p": return { name: `Top-p ${tidy(cfg.top_p)}`, brief: `keeps the best that reach ${Math.round(cfg.top_p * 100)}% together`, does: `Goes down the list from the top until the chances add up to ${Math.round(cfg.top_p * 100)}%, and drops everything after that.` };
    case "min_p": return { name: `Min-p ${tidy(cfg.min_p)}`, brief: "drops tokens far behind the favourite", does: `Drops every token with less than ${Math.round(cfg.min_p * 100)}% of the favourite’s chance.` };
    case "typical": return { name: `Typical-p ${tidy(Number(all.typical_p ?? 1))}`, brief: "keeps tokens that surprise about as much as usual", does: "Keeps tokens that are about as surprising as the average here, and drops the rest." };
    case "xtc": return { name: "XTC", brief: "sometimes drops the most obvious tokens", does: "Now and then drops the most obvious tokens, so that less usual ones get a turn." };
    case "mirostat": return { name: "Mirostat", brief: "drops tokens that surprise too much", does: "Drops tokens that would be more surprising than a target it keeps adjusting." };
    case "fallback": return { name: "Safety net", brief: "puts one token back", does: "The steps before left no token at all, so one is put back." };
    default: return { name: s.replaceAll("_", " "), brief: "one more rule", does: "One more rule from the settings." };
  }
}
/** What the usual steps would do if they were on. */
const OFF = (cfg: LocalSamplerCfg, on: SamplerStage[]) => [
  cfg.temperature === 1 && ["Temperature", "is 1, which changes nothing. Below 1 favours the leaders, above 1 helps the others."],
  cfg.top_k === 0 && ["Top-k", "is off. It would keep a fixed number of the best tokens."],
  cfg.top_p >= 1 && ["Top-p", "is off. It would keep the best tokens that together reach a set chance."],
  cfg.min_p <= 0 && ["Min-p", "is off. It would drop tokens far behind the favourite."],
  !on.some((s) => s.stage === "repetition") && ["Repetition penalty", "is off. It would hold back tokens that are already in the text."],
  !on.some((s) => s.stage === "bias") && ["Bans and boosts", "are not set."],
].filter(Boolean) as [string, string][];

export function SamplingPage({ onOpen, weights, stations, acts }: OutPageProps) {
  const { j } = useAttention();
  const { data } = useOut();
  const { c } = useFollowed(data);
  const all = useLab((s) => s.state?.sampler) ?? {};
  const { stages } = useLine(j);
  const step = stepById.filter, p = j.preview, chosen = p.chosen;
  const path = pathOf(stages, c), last = stages[stages.length - 1], end = path.at[path.at.length - 1];
  const say = (x: ReturnType<typeof standing>) => (typeof x === "number" ? odds(x) : x === "removed" ? "out" : x === "uncertain" ? "…" : "tiny");
  const nameAt = (s: SamplerStage) => about(s.stage, j.cfg, all).name;

  return (
    <>
      <div className="fi-picture">
        <Finished j={j} />
        <CandidateBar c={c} />
        <Unsaved j={j} />
        <div className="fo-stages" role="table" aria-label={`The chances after every setting, and what is left for ${c.text}`}>
          <div role="row" className="head"><span role="columnheader">After each setting</span><span role="columnheader">{quotedWord(c.text)}</span></div>
          {stages.map((s, i) => (
            <div role="row" key={s.stage} className={i === stages.length - 1 ? "last" : ""}>
              <b role="rowheader">{nameAt(s)}<small>{about(s.stage, j.cfg, all).brief}</small><small className="num">{many(s.alive, "token")}{i === 0 ? "" : " left"}</small></b>
              <em role="cell">{say(path.at[i])}</em>
              <span role="cell">
                {s.uncertain
                  ? <small className="fo-pending">Exact chances appear once saved</small>
                  : <ChanceLine slices={lineOf(s)} hot={c.id} label={`${nameAt(s)}: ${s.top.slice(0, 4).map((r) => `${r.text.trim()} ${odds(r.p)}`).join(", ")}`} />}
              </span>
            </div>
          ))}
        </div>
        <p className="fo-cap">Every line is one full 100%. Orange is {spoken(c.text)}. The settings have starting values that you can change.</p>
        <Say>
          {p.greedy
            ? <>Greedy mode is on: there is no draw, and the token with the highest score is taken. That is {chosen ? spoken(chosen.text, j.flow.end?.text) : "the favourite"}.</>
            : p.alive === 1
              ? <>Normally several tokens are left, and a random point picks among them. Here the settings leave only {spoken(chosen?.text ?? "", j.flow.end?.text)}, so this time chance has nothing to decide.</>
            : path.out
              ? <>{spoken(c.text)} started with {odds(c.p)} and is out{path.by ? <>, dropped by {nameAt(path.by).toLowerCase()}</> : ""}. The tokens that are left take its share, and a random point picks among them.</>
              : <>A random point then picks among the tokens that are left. {typeof end === "number" ? odds(end) === odds(c.p) ? <>The settings leave {spoken(c.text)} at {odds(c.p)}.</> : <>The settings move {spoken(c.text)} from {odds(c.p)} to {odds(end)}.</> : end === "uncertain" ? <>Save the setting to see the exact full-vocabulary chances.</> : <>Its share is too small to see.</>}</>}
        </Say>
        <DrawButtons j={j} acts={acts} />
      </div>

      <div className="fi-grid cols-1 fa-tiles fo-one">
        <button type="button" className="fi-tile" data-part="draw" onClick={() => onOpen("draw")}>
          <b>The draw</b>
          <small>{p.greedy ? "Switched off: the favourite always wins" : p.alive === 1 ? "Only one token is left to draw from" : `A random point picks one of the ${p.alive.toLocaleString()} tokens left`}</small>
        </button>
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open>
          <p>{step.plain as React.ReactNode}</p>
          <p>Two names to know: in <strong>Top-k</strong>, k is how many tokens are kept. In <strong>Top-p</strong>, p is the chance that the kept tokens must reach together.</p>
        </Sec>
        <Sec t="In your text">
          <p>{step.now?.(j)} There were {stages[0]?.alive.toLocaleString()} at the start.</p>
        </Sec>
        <Sec t={`Step by step (${stages.length})`}>
          <ol className="fo-steps">
            {stages.map((s, i) => {
              const lost = lostIn(stages[i - 1], s), a = about(s.stage, j.cfg, all), was = stages[i - 1]?.top[0], now = s.top[0];
              return (
                <li key={s.stage}>
                  <b>{a.name}</b>
                  <p>{a.does}</p>
                  <p className="now">
                    {s.uncertain ? <>Exact chances for this step will appear once saved.</>
                      : i === 0 ? <>{many(s.alive, "token")}, led by {now ? <>{spoken(now.text)} with {odds(now.p)}</> : "none"}.</>
                      : <>
                        {lost.n > 0
                          ? <>Here it drops {many(lost.n, "token")}{lost.names.length > 0 && <>, {lost.n > Math.min(3, lost.names.length) ? "among them " : ""}{lost.names.slice(0, 3).map((t) => spoken(t)).join(", ")}</>}. </>
                          : <>Here it drops nothing. </>}
                        {was && now && (was.id !== now.id ? <>{spoken(now.text)} takes the lead from {spoken(was.text)}. </> : odds(was.p) !== odds(now.p) ? <>{spoken(now.text)} goes from {odds(was.p)} to {odds(now.p)}. </> : null)}
                        {many(s.alive, "token")} left.
                      </>}
                  </p>
                </li>
              );
            })}
          </ol>
          {!p.greedy && <>
            <p>Not in use now:</p>
            <ul className="fo-off">{OFF(j.cfg, stages).map(([n, t]) => <li key={n}><b>{n}</b> {t}</li>)}</ul>
          </>}
          <p>The steps run in this order, one after the other, so the order matters. You can change it under Sampling.</p>
        </Sec>
        <Sec t="The exact maths"><p>{step.maths as React.ReactNode}</p><p>After every step that drops tokens, the chances of the others are divided by their new total, so that they add up to 100% again.</p></Sec>
        <StepTail
          partId="sampling" onOpen={onOpen} weights={weights}
          mixup={<p>Temperature does not make a model more creative or smarter. It never changes the order of the tokens, only how far the favourite is ahead. The model itself stays exactly as it is.</p>}
          quiz={{ q: "You raise the temperature. What happens?", options: [
            { t: "Less likely tokens get a better chance", ok: true, why: "Right. The gaps between the scores shrink, so the chances move closer together." },
            { t: "The model thinks longer", why: "The model has finished by now. This only reshapes the chances it gave." },
          ] }}
          change={<>
            <p>Press “Change” and move a slider: the lines at the top follow at once.</p>
            <div className="fi-change">{stations.dice?.()}</div>
            <div className="fi-links"><PartLink to="probabilities" onOpen={onOpen}>Ban or boost a token</PartLink><ToolLink tab="sampling">All settings</ToolLink></div>
          </>}
        />
      </div>
      {last ? null : <Say>No sampler result yet.</Say>}
    </>
  );
}
