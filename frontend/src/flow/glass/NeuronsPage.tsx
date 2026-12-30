import React, { useEffect, useMemo, useRef, useState } from "react";
import type { OpenMlp } from "../journey/data";
import { stepById } from "../journey/steps";
import { prepare, useTheme } from "./MapPage";
import { cleanWord, quotedWord } from "./partShared";
import { Say, Sec, StepTail, ToolLink, signed, useWidth, wordPlaces, type AttnPageProps } from "./attnShared";
import { EditedMlp, MlpBar, MlpWaiting, Pieces, distinct, place, useMlp, useNeurons, val } from "./mlpShared";

/** Every neuron as one dot, brighter the stronger it responds. Drawn on a canvas, so thousands stay quick. */
function Field({ m, act, at, onAt, onPick, width, off }: {
  m: OpenMlp; act: Float32Array; at: number; onAt: (n: number | null) => void; onPick: (n: number) => void; width: number; off: boolean;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const theme = useTheme();
  const cell = Math.max(5, Math.min(24, Math.floor(Math.sqrt((width * 300) / act.length))));
  const cols = Math.max(1, Math.floor(width / cell)), rows = Math.ceil(act.length / cols), pad = 3;
  const now = m.neuron.n;
  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const { g, spark, ink, edge } = prepare(cv, cols * cell + pad * 2, rows * cell + pad * 2);
    const r = cell * 0.4, dot = (i: number, radius: number) => { g.beginPath(); g.arc(pad + (i % cols) * cell + cell / 2, pad + Math.floor(i / cols) * cell + cell / 2, radius, 0, 7); };
    for (let i = 0; i < act.length; i++) {
      const s = m.peak ? Math.abs(act[i]) / m.peak : 0;
      if (s < 0.05) { g.globalAlpha = 0.6; g.fillStyle = edge; dot(i, r * 0.55); }
      else { g.globalAlpha = 0.25 + 0.75 * Math.sqrt(s); g.fillStyle = spark; dot(i, r * (0.7 + 0.45 * s)); }
      g.fill();
    }
    g.globalAlpha = 1; g.strokeStyle = ink;
    for (const i of new Set([now, at])) { g.lineWidth = i === now ? 2 : 1.2; dot(i, Math.max(r + 2, 5)); g.stroke(); }
  }, [act, m.peak, now, at, theme, cell, cols, rows]);

  const under = (e: React.PointerEvent | React.MouseEvent, reach: number) => {
    const b = ref.current!.getBoundingClientRect(), x = (e.clientX - b.left - pad) / cell, y = (e.clientY - b.top - pad) / cell;
    let best: number | null = null;
    // A finger covers several dots, so it takes the strongest one under it.
    for (let r = Math.floor(y - reach); r <= Math.floor(y + reach); r++) for (let c = Math.floor(x - reach); c <= Math.floor(x + reach); c++) {
      const i = r * cols + c;
      if (r < 0 || c < 0 || c >= cols || i >= act.length) continue;
      if (best === null || Math.abs(act[i]) > Math.abs(act[best])) best = i;
    }
    return best;
  };
  const touch = useRef(false);
  const onKey = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); if (!off) onPick(at); return; }
    const by = ({ ArrowUp: -cols, ArrowDown: cols, ArrowLeft: -1, ArrowRight: 1 } as Record<string, number>)[e.key];
    if (!by) return;
    e.preventDefault();
    const to = at + by;
    if (to >= 0 && to < act.length) onAt(to);
  };
  return (
    <canvas
      ref={ref} className="fa-canvas fm-field" tabIndex={0} role="application" aria-roledescription="field of neurons" aria-describedby="fm-read"
      aria-label={`${m.width} neurons, ${m.busy} clearly respond. Use the arrow keys to move and Enter to follow one.`}
      onPointerMove={(e) => { if (e.pointerType === "mouse") onAt(under(e, 0)); }} onPointerLeave={() => onAt(null)} onBlur={() => onAt(null)}
      onPointerDown={(e) => { touch.current = e.pointerType !== "mouse"; }} onKeyDown={onKey}
      onClick={(e) => { const n = under(e, touch.current ? 1.4 : 0); if (n !== null && !off) onPick(n); }}
    />
  );
}

export function NeuronsPage({ onOpen, weights }: AttnPageProps) {
  const { j, m, layerNum } = useMlp();
  const data = useNeurons(m);
  const [box, width] = useWidth<HTMLDivElement>();
  const [over, setOver] = useState<number | null>(null);
  const [typed, setTyped] = useState("");
  const step = stepById.neurons;
  const nr = m?.neuron;
  useEffect(() => setOver(null), [m]);
  const act = data?.act;
  // Its rank is only needed for the one neuron being pointed at.
  const seen = useMemo(() => {
    if (!act || !nr) return null;
    const n = over ?? nr.n, mine = Math.abs(act[n]);
    let rank = 1;
    for (let i = 0; i < act.length; i++) if (Math.abs(act[i]) > mine) rank++;
    return { n, v: act[n], rank };
  }, [act, over, nr]);
  const words = seen && m && nr ? (seen.n === nr.n ? nr.towards : m.top.find((t) => t.n === seen.n)?.words) : undefined;
  const quiet = seen && m ? Math.abs(seen.v) < 0.05 * m.peak : false;

  const last = j.flow.tokens.length - 1;
  const over_text = nr?.over_text ?? [];
  const lead = over_text.reduce((b, v, i) => (Math.abs(v) > Math.abs(over_text[b]) ? i : b), 0);
  const places = [...new Set([lead, ...wordPlaces(j).slice(-12), last])].sort((a, b) => a - b);
  const most = Math.abs(over_text[lead] ?? 0) || 1;
  const topPeak = m?.peak || 1;

  return (
    <>
      <div className="fi-picture">
        <MlpBar />
        {m && <EditedMlp m={m} />}
        <div ref={box} className="fm-field-box">
          {m && act && seen && width > 0 && <Field m={m} act={act} at={seen.n} onAt={setOver} onPick={j.setNeuron} width={width - 6} off={j.locked} />}
        </div>
        {m && nr && seen ? (
          <>
            <p id="fm-read" className="fa-read fm-read" role="status">
              Neuron {seen.n}: <b>{val(seen.v)}</b>, {quiet ? "as good as quiet" : place(seen.rank)}
              <small>{words && distinct(words).length ? <>On its own it would push the next token towards <Pieces words={words} />.</> : "Press it to follow it and see what it pushes for."}</small>
            </p>
            <Say>Each dot is one neuron; the brighter, the more strongly it responds to the last token. Press one to follow it, and expect odd word pieces: few neurons have one clear meaning.</Say>
          </>
        ) : <MlpWaiting />}
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open>
          <p>
            A neuron’s result says how strongly its pattern showed up in this one token, and which way it will push. Results near zero change
            almost nothing. Every token lights up its own set.
          </p>
        </Sec>
        {m && nr && (
          <Sec t="The strongest in your text">
            <div className="fm-top" role="group" aria-label="The strongest neurons. Pick one to follow it.">
              {m.top.map((t) => (
                <button key={t.n} type="button" disabled={j.locked} aria-pressed={t.n === nr.n} onClick={() => j.setNeuron(t.n)}>
                  <b>{t.n}</b>
                  <span className="fa-track"><i style={{ width: `${(Math.abs(t.act) / topPeak) * 100}%` }} /></span>
                  <em>{val(t.act)}</em>
                  <small>towards <Pieces words={t.words} /></small>
                </button>
              ))}
            </div>
            <p>
              These {m.top.length} are only the top of the list: {m.busy.toLocaleString()} of {m.width.toLocaleString()} neurons clearly respond. We count a neuron from 5% of the
              strongest result, here {val(m.peak * 0.05)}, whether above or below zero. Below zero it pushes the opposite way, and the tokens shown already take that into account.
            </p>
            <form className="fm-any" onSubmit={(e) => { e.preventDefault(); const n = Number(typed); if (typed.trim() && Number.isInteger(n) && n >= 0 && n < m.width) j.setNeuron(n); }}>
              <label>Any neuron, 0 to {(m.width - 1).toLocaleString()} <input inputMode="numeric" value={typed} disabled={j.locked} onChange={(e) => setTyped(e.target.value.replace(/\D/g, ""))} /></label>
              <button type="submit" className="fi-pill-link" disabled={j.locked || typed === "" || Number(typed) >= m.width}>Follow</button>
            </form>
          </Sec>
        )}
        {m && nr && (
          <Sec t={`What neuron ${nr.n} pushes for`}>
            <p>
              Here it pushes towards <Pieces words={nr.towards} max={6} />{distinct(nr.away).length > 0 && <>, and away from <Pieces words={nr.away} max={6} /></>}.
            </p>
            <p>
              Odd tokens are normal. This list asks what the neuron would do if it fed the final choice of a token directly, but in between {j.nLayers - 1 - j.slot > 0 ? `sit ${j.nLayers - 1 - j.slot} more layers` : "sits the final norm"} that read it in
              their own way. A neuron rarely has one clean meaning; most answer to several unrelated things. Take the tokens as a hint, not as its job.
            </p>
          </Sec>
        )}
        {m && nr && over_text.length > 1 && (
          <Sec t={`Neuron ${nr.n} on each token`}>
            <p>The same neuron, with the same learned numbers, checks every token separately. It responds most to {quotedWord(j.flow.tokens[lead].text)}, with {signed(over_text[lead], 2)}.</p>
            <div className="fm-top words" role="list" aria-label={`Result of neuron ${nr.n} on your words`}>
              {places.map((i) => (
                <div key={i} role="listitem" className={i === last ? "on" : ""}>
                  <b>{cleanWord(j.flow.tokens[i].text)}</b>
                  <span className="fa-track"><i style={{ width: `${(Math.abs(over_text[i]) / most) * 100}%` }} /></span>
                  <em>{signed(over_text[i], 2)}</em>
                </div>
              ))}
            </div>
            <p>
              Marked is the last token, the one these pages follow{cleanWord(j.last.text) === "↵" && "; ↵ stands for a line break"}. Bars show the strength; a minus sign means it pushes the opposite way.
              {lead !== last && !wordPlaces(j).includes(lead) && ` ${quotedWord(j.flow.tokens[lead].text)} is listed because it is the strongest, although it is not one of your words.`}
            </p>
          </Sec>
        )}
        <Sec t="The exact maths">
          <p>
            A neuron’s result is <code>{m?.kind === "plain" ? "curve(h)" : "opened × content"}</code>. It counts as responding from 5% of the strongest one:
          </p>
          <p><code>|result| ≥ 0.05 × max |result|{m && <> = 0.05 × {m.peak.toFixed(2)} = {val(m.peak * 0.05)}</>}</code></p>
          <p>The 5% is our own line, not part of the model.</p>
          <p>The tokens come from <code>W<sub>U</sub> · (W<sub>down</sub>[:, n] ⊙ gain)</code>: the list this neuron writes, scored against every token the model knows. <code>W<sub>U</sub></code> is the output table and gain belongs to the final norm.</p>
        </Sec>
        <StepTail
          partId="neurons" onOpen={onOpen} weights={weights}
          mixup={<p>These neurons are not brain cells, and none of them stays lit. Each result is a number, worked out afresh for every token.{typeof step.mixup === "string" && ` ${step.mixup}`}</p>}
          quiz={{ q: "A neuron pushes towards “sea”. Is it the sea neuron?", options: [
            { t: "Not necessarily", ok: true, why: "Right. It may answer to several unrelated things, and other neurons push towards the sea as well." },
            { t: "Yes, that is its job", why: "Most neurons do not have one clean job. The tokens are a hint about what it does here." },
          ] }}
          change={<><p>Turn single neurons up, down or off, or compare them over all tokens in Explore.</p><div className="fi-links"><ToolLink tab="mlp">Explore: MLP</ToolLink><ToolLink tab="surgery">Tinker: Surgery</ToolLink></div></>}
        />
      </div>
    </>
  );
}
