import React, { useEffect, useMemo, useState } from "react";
import { useLab } from "../../store";
import { stepById } from "../journey/steps";
import { chance, pickSlices } from "../samplerPreview";
import { Say, Sec, StepTail, ToolLink, useAttention } from "./attnShared";
import { lineOf, sliceAt, zoomOn } from "./out";
import { ChanceLine, DrawButtons, Finished, Unsaved, nameOf, odds, spoken, useFollowed, useLine, useOut, type OutPageProps } from "./outShared";
import { quotedWord } from "./partShared";

export function DrawPage({ onOpen, weights, stations, acts }: OutPageProps) {
  const { j } = useAttention();
  const { data } = useOut();
  const { c } = useFollowed(data);
  const seed = useLab((s) => s.state?.sampler?.seed);
  const { slices: plain } = useLine(j);
  const p = j.preview, chosen = p.chosen, u = p.greedy || p.approximate ? null : p.u;
  // The recorded stretch of the pick is exact even when it is far down the list.
  const slices = p.approximate || p.greedy ? plain : pickSlices(j.flow, p);
  const hit = chosen ? slices.find((s) => s.id === chosen.id) : undefined;
  const zoom = u !== null ? zoomOn(hit) : null, one = p.alive === 1;
  const top = [...slices].filter((s) => s.id !== undefined).sort((a, b) => b.p - a.p)[0];
  const mine = slices.find((s) => s.id === c.id), missed = u !== null && chosen && c.id !== chosen.id;
  const [own, setOwn] = useState<number | null>(null);
  useEffect(() => setOwn(null), [p]);
  // With a single word left, chance is only visible on the model's own line, before the settings.
  const before = useMemo(() => lineOf(j.flow), [j.flow]);
  // The settings did it only when the model itself still had more than one word in play.
  const cut = one && !p.approximate && before.length > 1 && before[0].p < 0.9995;
  const shown = cut ? before : slices, would = u !== null ? before.find((s) => u > s.start && u <= s.start + s.p) : undefined;
  const at = own ?? u ?? 0.5, there = sliceAt(shown, at);
  const step = stepById.dice;

  return (
    <>
      <div className="fi-picture">
        <Finished j={j} />
        <Unsaved j={j} />
        <div className="fo-draw">
          {u !== null && <div className="fo-tag" aria-hidden="true"><span key={u} style={u > 0.5 ? { right: `${(1 - u) * 100}%` } : { left: `${u * 100}%` }}>random point <b>{u.toFixed(3)}</b></span></div>}
          <ChanceLine tall slices={slices} hot={chosen?.id} also={missed ? c.id : undefined} point={u}
            label={`The line of chances. ${chosen ? `${p.greedy ? "Taken" : "Picked"}: ${nameOf(chosen.text)}, ${chance(chosen.p)} of the line${u !== null ? `, at the point ${u.toFixed(3)}` : ""}.` : ""}`} />
          {zoom && hit && (
            <>
              <svg className="fo-lift" viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true"><polygon points={`${zoom[0] * 100},0 ${zoom[1] * 100},0 100,10 0,10`} /></svg>
              <ChanceLine tall slices={slices} from={zoom[0]} to={zoom[1]} hot={chosen!.id} also={missed ? c.id : undefined} point={u} label={`The same line, enlarged around ${nameOf(chosen!.text)}`} />
              <p className="fo-cap">The same line, enlarged around the point</p>
            </>
          )}
        </div>
        {cut && u !== null && (
          <div className="fo-draw" data-testid="draw-before">
            <ChanceLine tall slices={before} hot={would?.id} point={u} label={`The model’s own chances, before the settings, with the same point at ${u.toFixed(3)}`} />
            <p className="fo-cap">The model’s own chances, before the settings. There the same point {would?.id === undefined ? "lands on one of the tokens not listed by name" : <>lands on <b>{quotedWord(would.text)}</b>, {chance(would.p)} of the line</>}.</p>
          </div>
        )}
        {chosen && (
          <p className="fw-odds" data-testid="draw-pick" aria-live="polite"><b>{nameOf(chosen.text)}</b><span>{p.greedy ? "is taken, with the highest chance of all" : p.approximate ? "is the most likely pick" : `is picked, with ${odds(chosen.p)} of the line`}</span></p>
        )}
        <Say>
          {p.greedy
            ? <>Greedy mode is on, so there is no random point: the favourite always wins. The same text then always gets the same reply.</>
            : one && !p.approximate
              ? <>Every token gets a stretch as wide as its chance, and a random point picks one. Here {cut ? "the settings leave only" : "there is in effect only"} {spoken(chosen?.text ?? "", j.flow.end?.text)}, so it wins wherever the point lands.{cut && u !== null && " The second line shows what chance could do without them."}</>
              : chosen && top && chosen.id !== top.id
                ? <>Every token gets a stretch as wide as its chance. The point missed {spoken(top.text)}, the favourite with {odds(top.p)}, and landed on a narrower one{top.p >= 0.4 ? ": a favourite wins often, not always." : ". With chances this close, almost any token can win."}</>
                : <>Every token gets a stretch as wide as its chance, and a random point picks one. Wide stretches are hit more often.</>}
        </Say>
        <DrawButtons j={j} acts={acts} again />
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open><p>{step.plain as React.ReactNode}{p.greedy && " Greedy mode skips all of that and takes the widest stretch."}</p></Sec>
        <Sec t="In your text">
          <p>{chosen && !p.greedy ? <>The pick is {spoken(chosen.text)}, which had a {chance(chosen.p)} chance.</> : step.now?.(j)}{u !== null && hit && <> The point is {u.toFixed(4)}, and {spoken(hit.text)} covers the line from {hit.start.toFixed(4)} to {(hit.start + hit.p).toFixed(4)}.</>}</p>
          {missed && <p>{spoken(c.text)}, the token you follow, {mine ? <>covers {chance(mine.p)} of the line, and the point missed it.</> : one ? <>is no longer on the line: the settings dropped it.</> : <>is not among the widest stretches, so it is not drawn by name.</>}</p>}
        </Sec>
        {!p.greedy && (cut || !one) && (
          <Sec t="Move the point yourself">
            <p>Slide the point along the line and see which token it would pick. This is only for trying: it changes nothing.{cut && " The line shows the model’s own chances, before the settings."}</p>
            <ChanceLine tall slices={shown} hot={there?.id} point={at} label={`The point at ${at.toFixed(3)} is on ${there ? nameOf(there.text) : "no token"}`} />
            <input type="range" className="fo-range" aria-label="Random point" min={0} max={0.999} step={0.001} value={at} onChange={(e) => setOwn(Number(e.target.value))} />
            <p aria-live="polite">At {at.toFixed(3)} it is {there?.id === undefined ? "one of the many tokens not listed by name" : <><b>{quotedWord(there.text)}</b>, with {chance(there.p)} of the line</>}.</p>
          </Sec>
        )}
        <Sec t="Chance, but repeatable">
          <p>The random point comes from a number generator that starts from a <strong>seed</strong>{seed != null ? <>, now {String(seed)}</> : ""}. The same text, settings and seed give the same points, and so the same reply. “Draw again” simply takes another seed.</p>
          <p>This is the only step where chance decides. Everything before it is arithmetic that comes out the same every time.</p>
        </Sec>
        <Sec t="Why not always take the favourite?">
          <p>You can: that is <strong>greedy mode</strong>. Replies are then steady, but often dull, and long ones tend to get stuck repeating themselves. A little chance keeps a text moving. Too much lets in tokens that make no sense.</p>
          <p>For facts, code or sums, people often choose greedy mode or a low temperature.</p>
        </Sec>
        <Sec t="The exact maths">
          <p>Sort the tokens by chance and add the chances up along the way. The pick is the first token where the running total reaches the random number <code>u</code>, between 0 and 1.</p>
          {u !== null && hit && <p>Here <code>{hit.start.toFixed(4)} &lt; {u.toFixed(4)} ≤ {(hit.start + hit.p).toFixed(4)}</code>, which is the stretch of {spoken(hit.text)}.</p>}
          <p>{step.maths as React.ReactNode}</p>
        </Sec>
        <StepTail
          partId="draw" onOpen={onOpen} weights={weights} quiz={step.quiz}
          mixup={<p>A surprising token is not always a mistake of the model. It may have rated the token low, and the point landed there anyway.</p>}
          change={<>
            <p>Switch to greedy mode, or change the settings that shape the line.</p>
            <div className="fi-change">{stations.dice?.()}</div>
            <div className="fi-links"><ToolLink tab="sampling">All settings, and the seed</ToolLink></div>
          </>}
        />
      </div>
    </>
  );
}
