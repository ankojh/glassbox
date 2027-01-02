/**
 * Shared pictures: Sentence lights or marks pieces, Rows compares one or two
 * quantities, WordPicker reaches every token. Strip, Machine and Addition show
 * lists being changed. Controls: Switch, Slider, Waiting. Colours: --fi-ink,
 * --fi-blue, --fi-spark and --fi-spark-ink (orange text).
 */
import type { ReactNode } from "react";
import { BidiStrip } from "../glass/partShared";
import type { Walk } from "./data";
export { BidiStrip };

type Marks = {
  selected?: number; marked?: readonly number[]; onPick?: (i: number) => void;
};

export function Sentence({ W, selected, marked, onPick, light, showMe = false }: Marks & {
  W: Walk; light?: (i: number) => number; showMe?: boolean;
}) {
  const { pieces, pos } = W;
  const words = showMe && !pieces.some((p) => p.i === pos)
    ? [...pieces, { i: pos, label: W.name(pos), joined: false, startsRow: true, hidden: false }] : pieces;
  return <div className="w-sentence">
    {words.map(({ i, label, joined, startsRow, hidden }) => {
      const picked = selected === i || marked?.includes(i);
      const heat = light ? Math.max(0, Math.min(1, light(i))) * 100 : 0;
      const style = light ? {
        color: heat > 5 ? "var(--fi-ink)" : "var(--fi-dim)",
        background: `radial-gradient(closest-side, color-mix(in srgb, var(--fi-spark) ${heat}% , transparent), transparent)`,
      } : undefined;
      const className = [!joined && "gap", startsRow && "separate", hidden && "off", picked && "picked"].filter(Boolean).join(" ");
      return onPick ? <button key={i} className={className} style={style} aria-pressed={!!picked} onClick={() => onPick(i)}>{label}</button>
        : <span key={i} className={className} style={style}>{label}</span>;
    })}
  </div>;
}

export function WordPicker({ W, selected = W.sel, onPick = W.setSel, label = "Choose a token", skip }: {
  W: Walk; selected?: number; onPick?: (i: number) => void; label?: string; skip?: number;
}) {
  return <label className="w-word-picker">{label}
    <select value={selected} onChange={(e) => onPick(+e.target.value)}>
      {W.j.flow.tokens.filter((t) => t.i !== skip).map((t) => <option key={t.i} value={t.i}>{t.i + 1} · {W.name(t.i)}</option>)}
    </select>
  </label>;
}

type Series = {
  label: string; value: (i: number) => number | null;
  format?: (v: number) => string; color?: string; scale?: number;
  /** Only supply an aggregate if combining these values makes sense. */
  other?: (omitted: number[]) => number | null;
};

export function Rows({ W, first, second, selected, marked, onPick }: Marks & {
  W: Walk; first: Series; second?: Series;
}) {
  const shown = new Set(W.rows.map((r) => r.i));
  const omitted = W.j.flow.tokens.map((t) => t.i).filter((i) => !shown.has(i));
  const series = (second ? [first, second] : [first]).map((s) => {
    const values = W.rows.map((r) => s.value(r.i));
    if (omitted.length) values.push(s.other?.(omitted) ?? null);
    const max = s.scale ?? Math.max(1e-12, ...values.map((v) => Math.abs(v ?? 0)));
    return { ...s, values, max, signed: values.some((v) => v !== null && v < 0) };
  });
  const cells = (n: number, label: string) => <>
    <span>{label}</span>
    {series.map((s, k) => {
      const v = s.values[n], w = Math.min(1, Math.abs(v ?? 0) / s.max) * (s.signed ? 50 : 100);
      return <span key={k} className="w-meter">
        <span className={s.signed ? "signed" : ""}><i style={{
          width: w + "%", marginLeft: (s.signed ? 50 - ((v ?? 0) < 0 ? w : 0) : 0) + "%",
          backgroundColor: s.color,
        }} /></span>
        <b>{v == null ? "—" : s.format ? s.format(v) : +v.toFixed(2)}</b>
      </span>;
    })}
  </>;
  return <div className={`w-rows${second ? " two" : ""}`}>
    <div className="w-row w-note"><span>Token</span>{series.map((s, i) => <span key={i}>{s.label}</span>)}</div>
    {W.rows.map(({ i, label }, n) => {
      const className = "w-row" + (i === selected ? " selected" : "") + (marked?.includes(i) ? " marked" : "");
      return onPick ? <button key={i} className={className} aria-pressed={i === selected} onClick={() => onPick(i)}>{cells(n, label)}</button>
        : <div key={i} className={className}>{cells(n, label)}</div>;
    })}
    {!!omitted.length && <div className="w-row w-other">{cells(W.rows.length, `Other tokens (${omitted.length})`)}</div>}
    {onPick && !!omitted.length && <WordPicker W={W} selected={selected} onPick={onPick} />}
  </div>;
}

type StripProps = { label: string; values: number[]; color?: string; scale?: number; caption?: ReactNode };
export function Strip({ caption, ...props }: StripProps) {
  return <div className="w-strip"><span>{props.label}</span><BidiStrip {...props} />{caption}</div>;
}

export function Machine({ input, table, output }: { input: StripProps; table: ReactNode; output: StripProps }) {
  return <div className="w-machine">
    <Strip {...input} /><span aria-hidden="true">→</span><div>{table}</div><span aria-hidden="true">→</span><Strip {...output} />
  </div>;
}

export function Addition({ before, update, after }: { before: StripProps; update: StripProps; after: StripProps }) {
  const scale = Math.max(1e-9, ...[before, update, after].flatMap((s) => s.values.map(Math.abs)));
  return <div className="w-machine w-add">
    <Strip scale={scale} {...before} />+<Strip scale={scale} color="var(--fi-spark)" {...update} />=<Strip scale={scale} {...after} />
  </div>;
}

export function Switch<T extends string>({ label, value, options, onChange }: {
  label: string; value: T; options: readonly { value: T; label: string }[]; onChange: (v: T) => void;
}) {
  return <div className="w-switch" role="group" aria-label={label}>
    {options.map((o) => <button key={o.value} aria-pressed={value === o.value} onClick={() => onChange(o.value)}>{o.label}</button>)}
  </div>;
}

export function Slider({ label, value, min = 0, max, step = 1, onChange, format = String }: {
  label: string; value: number; min?: number; max: number; step?: number;
  onChange: (v: number) => void; format?: (v: number) => string;
}) {
  return <label className="w-slider">{label}<b>{format(value)}</b>
    <input type="range" aria-label={label} min={min} max={max} step={step} value={value}
      aria-valuetext={format(value)} onChange={(e) => onChange(e.target.valueAsNumber)} />
  </label>;
}

export function Waiting({ forWhat }: { forWhat: string }) {
  return <p className="w-note" role="status">Waiting for {forWhat}…</p>;
}

/** Small inline tile for the token sign (e.g. ↵) shown next to "the last token" inside pictures. */
export function TokenTile({ text, chat = false }: { text: string; chat?: boolean }) {
  const isNl = /^[ \t]*[\r\n]+[ \t]*$/.test(text);
  const label = isNl ? (chat ? "a line break, where the reply starts" : "a line break") : text;
  return <kbd className="w-tok-tile" title={label}>{isNl ? "↵" : text}</kbd>;
}

/** One-line note explaining the ↵ line-break sign once per chapter when the last token is a break. */
export function BreakNote({ W }: { W: Pick<Walk, "lastIsBreak" | "has"> }) {
  if (!W.lastIsBreak) return null;
  return <p className="w-note">
    <TokenTile text="\n" chat={W.has.chat} />{" "}
    {W.has.chat ? "is a line break, where the reply starts." : "is a line break."}
  </p>;
}
