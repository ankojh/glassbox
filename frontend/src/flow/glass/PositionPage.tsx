import React, { useEffect, useState } from "react";
import { stepById } from "../journey/steps";
import { cleanWord, quotedWord } from "./partShared";
import { Dial } from "../journey/visuals";
import { Asker, AttnBar, Say, Sec, StepTail, ToolLink, Waiting, topLook, useAttention, wordPlaces, type AttnPageProps, signed } from "./attnShared";

const TURN = Math.PI * 2;
const places = (n: number) => (n < 100 ? n.toFixed(1) : Math.round(n).toLocaleString());
const deg = (a: number) => (a * 180) / Math.PI;

/** One clock face. The hand starts at the top (place 0) and moves on by the same angle for every place. */
function Clock({ speed, at, other }: { speed: number; at: number; other?: number }) {
  const hand = (p: number) => { const a = (speed * p) % TURN; return [50 + Math.sin(a) * 34, 50 - Math.cos(a) * 34]; };
  const [x, y] = hand(at);
  const second = other === undefined ? null : hand(other);
  return (
    <svg viewBox="0 0 100 100" role="img" aria-label={`Turned ${deg((speed * at) % TURN).toFixed(speed * at < 0.01 ? 3 : 0)} degrees at place ${at}`}>
      <circle cx="50" cy="50" r="43" fill="none" stroke="var(--fi-line)" strokeWidth="2.4" />
      <line x1="50" y1="7" x2="50" y2="14" stroke="var(--fi-dim)" strokeWidth="2.4" />
      {second && <line x1="50" y1="50" x2={second[0]} y2={second[1]} stroke="var(--fi-spark)" strokeWidth="5" strokeLinecap="round" />}
      <line x1="50" y1="50" x2={x} y2={y} stroke="var(--fi-ink)" strokeWidth="5" strokeLinecap="round" />
      <circle cx="50" cy="50" r="4" fill="var(--fi-ink)" />
    </svg>
  );
}

export function PositionPage({ onOpen, weights }: AttnPageProps) {
  const { j, d, arch, layerNum } = useAttention();
  const step = stepById.position;
  const here = d?.rope.position ?? 0;
  const [at, setAt] = useState(here);
  const [shift, setShift] = useState(0);
  useEffect(() => { setAt(here); setShift(0); }, [here]);

  if (d && !d.rope.enabled) {
    const learned = arch?.supports_rope === false;
    return (
      <>
        <div className="fi-picture">
          <AttnBar />
          <Say>
            {learned
              ? "This model does not turn anything here. It marks each place much earlier: a learned list for “place 0”, “place 1” and so on is added to the token’s numbers at the start."
              : `Turning is switched off in layer ${layerNum} by one of your edits, so its queries and keys carry no sign of where a token sits.`}
          </Say>
        </div>
        <div className="fi-sections">
          <Sec t="What happens" open>
            <p>
              Matching alone cannot tell “dog bites man” from “man bites dog”: the same words give the same matches in any order. A
              model needs some mark of place. Many models turn queries and keys like clock hands (<strong>rotary position</strong>,
              RoPE){learned ? "; this one uses learned lists instead" : "; that is what is switched off here"}.
            </p>
          </Sec>
          <StepTail partId="position" noShapes onOpen={onOpen} weights={weights}
            change={learned ? undefined : <><p>Turn it back on in Surgery.</p><div className="fi-links"><ToolLink tab="surgery">Tinker: Surgery</ToolLink></div></>} />
        </div>
      </>
    );
  }

  const speeds = d?.rope.speeds ?? [], n = speeds.length;
  const pick = [...new Set([0, n / 8, n / 4, (3 * n) / 8, n / 2, n - 1].map(Math.floor))].filter((i) => i >= 0 && i < n);
  const keys = d?.query.keys ?? [];
  const shown = [...new Set([0, n / 8, n / 4].map(Math.floor))].map((i) => speeds[i]).filter((x) => x !== undefined);
  const words = wordPlaces(j).slice(-8).map((i) => keys[i]).filter(Boolean);
  const last = Math.max(here, 63);
  const there = keys.find((k) => k.position === at);
  const best = topLook(keys);
  // A dial of middling speed shows the fixed gap best: neither spinning round nor standing still.
  const mid = speeds[Math.floor(n / 8)] ?? 1;
  const gap = best && best.position !== here ? here - best.position : 5;
  const base = best && best.position !== here ? best.position : Math.max(0, here - 5);
  const pair = d?.rope.pairs?.[0];

  return (
    <>
      <div className="fi-picture">
        <AttnBar />
        {d && n > 0 ? (
          <>
            <div className="fa-turns" style={{ ["--n" as string]: words.length }} role="table" aria-label="How far each token is turned, on a fast, a medium and a slow dial">
              <div role="row">
                <span role="columnheader" className="fa-turn-name" />
                {words.map((k) => <span key={k.i} role="columnheader" className="fa-turn-word">{cleanWord(k.text)}<small className="num">{k.position}</small></span>)}
              </div>
              {shown.map((s, r) => (
                <div role="row" key={r}>
                  <span role="rowheader" className="fa-turn-name"><b>{["Fast", "Medium", "Slow"][r]}</b> round once every {places(TURN / s)} places</span>
                  {words.map((k) => <span key={k.i} role="cell"><Clock speed={s} at={k.position} /></span>)}
                </div>
              ))}
            </div>
            <Say>
              The number is the token’s place in the text, and each place turns the hands one step further. Fast hands tell neighbours
              apart, slow hands tell far places apart.
            </Say>
          </>
        ) : <Waiting what="the dials" />}
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open>
          <p>{step.plain as React.ReactNode} <strong>RoPE</strong> is short for <strong>rotary position embedding</strong>: “rotary” because the hands turn.</p>
        </Sec>
        {d && n > 0 && (
          <>
            <Sec t="In your text">
              <p>
                Asking is <Asker j={j} />, at place {here}. Counting starts at 0, so each of its {n} dials has moved on {here} steps.
              </p>
              {d.rope.pairs && (
                <>
                  <p>Real hands do not start at the top. Here are four pairs of numbers from this query in head {d.head}, before (dashed) and after (solid) turning:</p>
                  <div className="jr-dials">{d.rope.pairs.map((p) => <Dial key={p.pair} {...p} perToken={p.per_token} />)}</div>
                </>
              )}
            </Sec>
            <Sec t="Move a token along the text">
              <p>Six of the {n} dials, from the fastest to the slowest. Slide, and watch them turn. At place 0 nothing is turned.</p>
              <div className="fa-clocks">
                {pick.map((i) => (
                  <figure key={i}>
                    <Clock speed={speeds[i]} at={at} />
                    <figcaption>round once every <b className="num">{places(TURN / speeds[i])}</b> places</figcaption>
                  </figure>
                ))}
              </div>
              <label className="fa-slide">
                <span>
                  Place <b className="num">{at}</b>{" "}
                  {there ? <em>{quotedWord(there.text)}{at === here ? ", asking" : ""}</em> : <em>past the end of your text</em>}
                </span>
                <input type="range" min={0} max={last} step={1} value={at} aria-label="Place in the text" aria-valuetext={`Place ${at}${there ? `, ${cleanWord(there.text)}` : ""}`} onChange={(e) => setAt(Number(e.target.value))} />
              </label>
            </Sec>
            <Sec t="Same distance, same turn">
              <div className="fa-gap">
                <Clock speed={mid} at={base + shift + gap} other={base + shift} />
                <div>
                  <p>
                    <span className="fa-dot v" /> place {base + shift}{shift === 0 && best && best.position === base ? `, ${quotedWord(best.text)}` : ""}<br />
                    <span className="fa-dot" /> place {base + shift + gap}{shift === 0 ? `, ${quotedWord(j.last.text)}` : ""}
                  </p>
                  <p>They are <b>{gap} places</b> apart, and the hands are <b className="num">{(deg(mid * gap) % 360).toFixed(0)}°</b> apart. Move both and the gap stays.</p>
                  <input type="range" min={-base} max={60} value={shift} aria-label="Move both tokens along the text" onChange={(e) => setShift(Number(e.target.value))} />
                </div>
              </div>
              <p>A query meets a key as if both had been turned back together, so a match can depend on how far apart two tokens are, not on where the text happens to start.</p>
            </Sec>
            <Sec t="The exact maths">
              <p>{step.maths as React.ReactNode}</p>
              <p>
                This model takes the {d.dims.head_dim} numbers of a head as {n} pairs. Pair <code>i</code> turns by{" "}
                <code>place ÷ {(d.rope.theta ?? 0).toLocaleString()}<sup>2i/{d.dims.head_dim}</sup></code>
                {d.rope.scale && d.rope.scale !== 1 ? <> ÷ {d.rope.scale} (a stretch set for this model)</> : null}.
                The {(d.rope.theta ?? 0).toLocaleString()} is a fixed base value (called theta): the larger it is, the slower the slowest dials.
              </p>
              {pair && (
                <p>
                  Worked for the fastest pair: ({signed(pair.before[0], 2)}, {signed(pair.before[1], 2)}) turned by {here} × {pair.per_token.toPrecision(3)} = {pair.angle.toFixed(2)} radians
                  becomes ({signed(pair.after[0], 2)}, {signed(pair.after[1], 2)}).
                </p>
              )}
            </Sec>
          </>
        )}
        <StepTail
          partId="position" onOpen={onOpen} weights={weights}
          mixup={<p>Values are never turned. Only the query and the key, which are used for matching, carry the place; what gets copied does not.</p>}
          quiz={{ q: "Two tokens move 100 places further into a longer text, still side by side. What happens to the angle between them?", options: [
            { t: "It stays the same", ok: true, why: "Right. Both turn by the same extra amount, so only their distance counts." },
            { t: "It grows by 100 steps", why: "Each one turns further, but both by the same amount, so the angle between them does not change." },
          ] }}
          change={<><p>Switch the turning off, or change its base value, and see how much the model relied on word order.</p><div className="fi-links"><ToolLink tab="surgery">Tinker: Surgery</ToolLink></div></>}
        />
      </div>
    </>
  );
}
