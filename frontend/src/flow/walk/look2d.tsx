/**
 * The flat pictures of chapter 4. One question runs through all of them: which earlier token does the last one look at most?
 * A share says where a head looks, not what helped, so no text here may promise more than that.
 * `Path` is the small map that every step carries, with the current part lit and the answers found so far.
 * The cards give the question, the label and the offer the same look on every step that uses them.
 */
import type { ReactNode } from "react";
import { isBreak } from "../glass/partShared";
import { percent } from "../glass/moments";
import { BidiStrip, TokenTile } from "./kit";
import type { Row, Walk } from "./data";
import type { StepId } from "./plan";

const num = (n: number, places = 2) => {
  const x = +n.toFixed(places);
  return (x === 0 && n !== 0 ? n.toPrecision(2) : String(x)).replace(/^-/, "−");
};
/** Narrow places show a token without its quotes, so more of the word fits. */
const bare = (name: string) => name.replace(/^“|”$/g, "");
const pct = (w: number) => (w === 1 ? "100%" : percent(w));

// ---------------------------------------------------------------- the path of one search
const PARTS = ["Ask", "Label", "Score", "Share", "Take", "Add"] as const;
type Part = typeof PARTS[number];
const LIT: Partial<Record<StepId, readonly Part[]>> = {
  query: ["Ask"], key: ["Label"], value: ["Take"], tables: ["Ask", "Label", "Take"], position: ["Ask", "Label"],
  score: ["Score"], reach: ["Score"], scores: ["Score"], mask: ["Score"], shares: ["Share"], take: ["Take"],
  heads: ["Ask", "Label", "Score", "Share", "Take"], join: ["Add"], add: ["Add"],
};
const ORDER: StepId[] = ["query", "key", "value", "tables", "position", "score", "reach", "scores", "mask", "shares", "take", "heads", "join", "add"];

export function pathQuestion(W: Walk) {
  const who = W.last ?? W.me;
  if (W.T === 1) return `What can ${who} look at?`;
  return `Which ${W.best && W.best.i < W.pos ? "earlier " : ""}token does ${who} look at most?`;
}

export function Path({ W, at }: { W: Walk; at: StepId }) {
  const now = ORDER.indexOf(at), lit = LIT[at] ?? [];
  const opens = W.steps.find((s) => s.ch === "look")?.id === at;
  const from = (step: StepId) => now >= ORDER.indexOf(step);
  const lastTok = W.j.flow.tokens[W.pos];
  const isNl = isBreak(lastTok.text);
  const who = W.last ?? W.me;
  const found: Partial<Record<Part, string>> = W.best ? {
    ...(from("query") && { Ask: bare(W.me) }),
    ...(from("key") && { Label: bare(W.bestName) }),
    ...(from("scores") && { Score: W.best.allowed ? num(W.best.score) : "blocked" }),
    ...(from("shares") && { Share: pct(W.best.w) }),
  } : {};
  return <div className="wq-path">
    <p>{W.T === 1
      ? <>What can {who}{isNl && <> <TokenTile text={lastTok.text} chat={W.has?.chat} /></>} look at?</>
      : <>Which {W.best && W.best.i < W.pos ? "earlier " : ""}token does {who}{isNl && <> <TokenTile text={lastTok.text} chat={W.has?.chat} /></>} look at most?</>}</p>
    {opens && isNl && <p className="w-note"><TokenTile text={lastTok.text} chat={W.has?.chat} /> {W.has?.chat ? "is a line break, where the reply starts." : "is a line break."}</p>}
    <ol aria-label="The parts of one search">
      {PARTS.map((part) => <li key={part} className={lit.includes(part) ? "is-now" : found[part] ? "is-done" : ""}>
        <b>{part}{lit.includes(part) && <span className="w-sr"> (this step)</span>}</b>
        {now >= 0 && <small><bdi>{found[part] ?? ""}</bdi></small>}
      </li>)}
    </ol>
  </div>;
}

// ---------------------------------------------------------------- question, label and offer as cards
const CARDS = {
  q: { name: "Question", term: "query", says: "“What would help me next?”", color: "var(--fi-ink)" },
  k: { name: "Label", term: "key", says: "“This is what I can help with.”", color: "var(--fi-blue)" },
  v: { name: "Offer", term: "value", says: "“This is what you take from me.”", color: "var(--fi-spark)" },
} as const;

export function Card({ kind, owner, values }: { kind: keyof typeof CARDS; owner: string; values: number[] }) {
  const { name, term, says, color } = CARDS[kind];
  return <div className={`wq-card is-${kind}`}>
    <p className="wq-card-head"><b>{name}</b> <span>{kind === "q" ? "from" : kind === "k" ? "on" : "inside"} <bdi>{owner}</bdi></span></p>
    <p className="wq-says">{says}</p>
    <BidiStrip label={`${name} (${term}) of ${owner}: ${values.length} numbers`} values={values} color={color} />
  </div>;
}

export const OurWords = () => <p className="w-note wq-ours">The words are our reading. The model wrote only the numbers, drawn here as bars.</p>;

/** Each token of the picture with a small label on it. Pressing one looks at that label. */
export function Labelled({ W }: { W: Walk }) {
  return <div className="wq-tokens" role="group" aria-label="Tokens and their labels">
    {W.rows.map(({ i, name, label }) => <button key={i} type="button" aria-pressed={i === W.sel} aria-label={`Label on ${name}, token ${i + 1}`} onClick={() => W.setSel(i)}>
      <bdi>{label}</bdi>
    </button>)}
  </div>;
}

/** Notes of one token, through a learned table, into something new. */
export function Made({ from, via, children }: { from: ReactNode; via: string; children: ReactNode }) {
  return <div className="wq-made">{from}<p className="wq-via"><span aria-hidden="true">↓</span> {via}</p>{children}</div>;
}

export function ListRow({ name, note, values, color, scale, op }: {
  name: ReactNode; note?: ReactNode; values: number[]; color?: string; scale?: number; op?: string;
}) {
  return <div className="wq-list">
    {op !== undefined && <i aria-hidden="true">{op}</i>}
    <span><b>{name}</b>{note && <small>{note}</small>}</span>
    <BidiStrip label={typeof name === "string" ? name : "List of numbers"} values={values} color={color} scale={scale} />
  </div>;
}

// ---------------------------------------------------------------- one pair of numbers as a clock hand
function Dial({ turn, tone, ghost }: { turn: number; tone: string; ghost?: { turn: number; tone: string } }) {
  const tip = (t: number, r: number) => [60 + Math.sin(t) * r, 60 - Math.cos(t) * r];
  const hand = (t: number, color: string, faint = false) => {
    const [x, y] = tip(t, 41);
    return <g opacity={faint ? .45 : 1}><line x1="60" y1="60" x2={x} y2={y} stroke={color} strokeWidth="5" strokeLinecap="round" strokeDasharray={faint ? "1 8" : undefined} /></g>;
  };
  return <svg viewBox="0 0 120 120" aria-hidden="true">
    <circle cx="60" cy="60" r="54" fill="var(--fi-tile)" stroke="var(--fi-line)" strokeWidth="2" />
    {Array.from({ length: 12 }, (_, n) => { const a = n * Math.PI / 6, [x1, y1] = tip(a, 48), [x2, y2] = tip(a, 52); return <line key={n} x1={x1} y1={y1} x2={x2} y2={y2} stroke="var(--fi-mute)" strokeWidth="1.5" />; })}
    {ghost && hand(ghost.turn, ghost.tone, true)}
    {hand(turn, tone)}
    <circle cx="60" cy="60" r="4.5" fill={tone} />
  </svg>;
}

export function Clocks({ W, speed, shift }: { W: Walk; speed: number; shift: number }) {
  const keys = W.ins!.query.keys, at = (i: number) => keys[i].position + shift;
  const own = W.sel === W.pos, turns = (i: number) => at(i) * speed;
  return <div className="wq-clocks">
    {!own && <figure><Dial turn={turns(W.sel)} tone="var(--fi-blue)" />
      <figcaption><b className="wl-key">Label on <bdi>{W.name(W.sel)}</bdi></b><small>token {W.sel + 1}, place {at(W.sel)}</small></figcaption></figure>}
    <figure><Dial turn={turns(W.pos)} tone="var(--fi-ink)" ghost={own ? undefined : { turn: turns(W.sel), tone: "var(--fi-blue)" }} />
      <figcaption><b>{own ? "Question and label" : "Question"} from <bdi>{W.me}</bdi></b><small>token {W.pos + 1}, place {at(W.pos)}</small></figcaption></figure>
  </div>;
}

// ---------------------------------------------------------------- how far each label reaches along the question
export function Heights({ W, size, reach }: { W: Walk; size: number; reach: (i: number) => number }) {
  const sorted = [...W.rows].sort((a, b) => reach(b.i) - reach(a.i));
  const must = [W.sel, W.best?.i], rest = sorted.filter((r) => !must.includes(r.i));
  const picked = [...sorted.filter((r) => must.includes(r.i)), rest[0], rest[rest.length - 1], rest[1]].filter((r, n, all): r is Row => !!r && all.indexOf(r) === n).slice(0, 4);
  // A token chosen from the list may stand outside the shown rows.
  const shown = picked.some((r) => r.i === W.sel) ? picked : [{ i: W.sel, name: W.name(W.sel), label: W.name(W.sel), asks: false }, ...picked].slice(0, 4);
  shown.sort((a, b) => reach(b.i) - reach(a.i));
  const values = shown.map((r) => reach(r.i)), top = Math.max(size, ...values, 1e-9), low = Math.min(0, ...values), span = top - low;
  const column = (key: string | number, name: ReactNode, value: number, cls: string) => {
    const length = Math.abs(value) / span * 100, zero = -low / span * 100;
    return <li key={key} className={cls}>
      <span className="wq-column" aria-hidden="true"><i className={value < 0 ? "is-down" : ""} style={{ height: `${length}%`, bottom: `${value < 0 ? zero - length : zero}%` }} /><em style={{ bottom: `${zero}%` }} /></span>
      <b>{num(value)}</b><small><bdi>{name}</bdi></small>
    </li>;
  };
  return <ul className="wq-heights" aria-label="Length of the question, and how far each label reaches along it">
    {column("q", "Question", size, "is-q")}
    {shown.map((r) => column(r.i, W.rows.some((o) => o.i !== r.i && o.label === r.label) ? `${bare(r.name)} #${r.i + 1}` : bare(r.name), reach(r.i), r.i === W.sel ? "is-on" : ""))}
  </ul>;
}
