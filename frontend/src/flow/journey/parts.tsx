import React from "react";
import { layerName } from "../layerOrder";
import { css, vis } from "../../lib/color";
import { tokenCaption } from "../narratorScript";
import { KeyRow, useJourney } from "./data";

/** Tokens made only of spaces or invisible characters would otherwise look like an empty box. */
export function visible(text: string) {
  if (/^ +$/.test(text)) return text.length > 4 ? `· ×${text.length}` : "·".repeat(text.length);
  const v = vis(text);
  return /^[\p{C}\p{Z}]*$/u.test(v)
    ? [...v].slice(0, 2).map((c) => `U+${c.codePointAt(0)!.toString(16).toUpperCase().padStart(4, "0")}`).join(" ")
    : v;
}
/** A token as it appears everywhere on the page; · marks a leading space, ↵ a line break. */
export const Tok = ({ text, on }: { text: string; on?: boolean }) => (
  <span className={`chip-tok${on ? " jr-on" : ""}`}>{visible(text)}</span>
);
/** Quoted token for prose sentences: omit the leading/trailing · space marker, keep it on chips. */
export const quote = (text: string) => {
  if (/^ +$/.test(text)) return text.length === 1 ? "a space" : `${text.length} spaces`;
  const bare = text.replace(/^ +| +$/g, "");
  if (bare.length > 0) return `“${vis(bare)}”`;
  return `“${tokenCaption(text)}”`;
};
/** The same token can occur many times in a text, so say which one is meant. */
export const quoteAt = (t: { text: string; i: number }) => `${quote(t.text)} at place ${t.i}`;

/** A row of numbers as coloured cells: blue is negative, orange positive. */
export function Strip({ values, scale, label }: { values: number[]; scale?: number; label: string }) {
  const max = scale ?? Math.max(...values.map(Math.abs), 1e-9);
  return (
    <div className="jr-strip" role="img" aria-label={label}>
      {values.map((v, i) => (
        <i key={i} title={v.toFixed(3)} style={{ background: css("div", 0.5 + Math.max(-1, Math.min(1, v / max)) / 2) }} />
      ))}
    </div>
  );
}

/** One labelled bar. `v` is the bar's share of the full track, 0 to 1. */
export function Bar({ label, v, value, on, off, onClick, title }: {
  label: React.ReactNode; v: number; value: React.ReactNode; on?: boolean; off?: boolean; onClick?: () => void; title?: string;
}) {
  const inner = (
    <>
      <span className="jr-bar-label">{label}</span>
      <span className="jr-track"><i style={{ width: `${Math.max(0, Math.min(1, v)) * 100}%` }} /></span>
      <span className="jr-bar-value num">{value}</span>
    </>
  );
  const cls = `jr-bar${on ? " on" : ""}${off ? " off" : ""}`;
  return onClick
    ? <button type="button" className={cls} title={title} onClick={onClick}>{inner}</button>
    : <div className={cls} title={title}>{inner}</div>;
}

/** Rows worth showing for one query: the strongest matches plus the token itself, in reading order. */
export function shownKeys(keys: KeyRow[], pos: number, n = 7) {
  const top = [...keys].sort((a, b) => b.w - a.w).slice(0, n);
  const own = keys[pos];
  const rows = top.some((k) => k.i === pos) || !own ? top : [...top.slice(0, n - 1), own];
  rows.sort((a, b) => a.i - b.i);
  return { rows, hidden: keys.length - rows.length, restW: Math.max(0, 1 - rows.reduce((s, k) => s + k.w, 0)) };
}

export function LayerPicker({ withHead = false }: { withHead?: boolean }) {
  const j = useJourney();
  const why = j.locked ? "Rerun your change first, so these numbers match the rest of the page" : undefined;
  return (
    <div className="row jr-pickers">
      <label>
        Layer{" "}
        <select className="input" value={j.slot} disabled={j.locked} title={why} onChange={(e) => j.setSlot(Number(e.target.value))}>
          {j.flow.layers.slice(1).map((_, i) => (
            <option key={i} value={i}>{layerName(j.flow.layers, i)}{i === 0 ? " (first)" : i === j.nLayers - 1 ? " (last)" : ""}</option>
          ))}
        </select>
      </label>
      {withHead && j.inside && (
        <label>
          Head{" "}
          <select className="input" value={j.head !== null && j.inside.heads.some((h) => h.head === j.head) ? j.head : j.inside.head} disabled={j.locked} title={why} onChange={(e) => j.setHead(Number(e.target.value))}>
            {j.inside.heads.map((h) => <option key={h.head} value={h.head}>{h.head}</option>)}
          </select>
        </label>
      )}
    </div>
  );
}

export function TokenPick({ label = "Token at place" }: { label?: string }) {
  const j = useJourney();
  return (
    <label className="jr-pickers">
      {label}{" "}
      <select className="input" value={j.tokIdx} disabled={j.locked} onChange={(e) => j.setTokIdx(Number(e.target.value))}>
        {j.flow.tokens.map((t, i) => <option key={i} value={i}>{i} · {tokenCaption(t.text)}</option>)}
      </select>
    </label>
  );
}

export const Note = ({ children }: { children: React.ReactNode }) => <p className="jr-note">{children}</p>;
