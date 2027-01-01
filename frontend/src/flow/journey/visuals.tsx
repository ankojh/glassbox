import React from "react";
import { Turn, useJourney } from "./data";
import { Note } from "./parts";

const n0 = (x: number) => Math.round(x).toLocaleString();

const ROLE_WHO: Record<string, string> = {
  system: "background instructions", user: "you", assistant: "the model",
};

export function TurnsVisual({ turns: given }: { turns?: Turn[] | null }) {
  const j = useJourney();
  const turns = given === undefined ? j.turns : given;
  if (!turns) {
    return (
      <div className="jr-stack">
        <p className="jr-quote">{j.flow.compose.rendered}</p>
        <Note>{j.flow.compose.template_used
          ? "This model uses a different chat format, shown exactly as the model receives it."
          : "The chat format is off, so there are no turns. The model simply continues your text."}</Note>
      </div>
    );
  }
  return (
    <div className="jr-stack">
      {turns.map((t, i) => (
        <div key={i} className={`jr-turn${t.closed ? "" : " open"}`} data-closed={t.closed}>
          <span className="jr-mark">&lt;|im_start|&gt;</span>
          <span><b>{t.role}</b> <small>{ROLE_WHO[t.role] ?? ""}</small></span>
          <span className="jr-turn-text">{t.content}
            {!t.closed && <em>{t.content ? " … still writing" : "the reply goes here, one token at a time"}</em>}
          </span>
          {t.closed
            ? <span className="jr-mark">&lt;|im_end|&gt;</span>
            : <span className="jr-mark missing">no &lt;|im_end|&gt; yet: the model writes it when it is done</span>}
        </div>
      ))}
    </div>
  );
}

export function Dial({ before, after, angle, perToken }: { before: number[]; after: number[]; angle: number; perToken: number }) {
  const r = Math.hypot(before[0], before[1]) || 1;
  const pt = (v: number[]) => [50 + (v[0] / r) * 36, 50 - (v[1] / r) * 36];
  const [ax, ay] = pt(before), [bx, by] = pt(after);
  const deg = (angle * 180) / Math.PI;
  return (
    <figure className="jr-dial">
      <svg viewBox="0 0 100 100" role="img" aria-label={`Turned ${deg.toFixed(1)} degrees`}>
        <circle cx="50" cy="50" r="38" />
        <line className="was" x1="50" y1="50" x2={ax} y2={ay} />
        <line className="now" x1="50" y1="50" x2={bx} y2={by} /><circle className="tip" cx={bx} cy={by} r="4" />
      </svg>
      <figcaption><b className="num">{deg < 0.1 ? deg.toFixed(3) : n0(deg)}°</b><small className="num">{(perToken * 180 / Math.PI).toPrecision(2)}° per place</small></figcaption>
    </figure>
  );
}
