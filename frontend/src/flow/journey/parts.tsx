import React from "react";
import { layerName } from "../layerOrder";
import { vis } from "../../lib/color";
import { tokenCaption } from "../narratorScript";
import { useJourney } from "./data";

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

export const Note = ({ children }: { children: React.ReactNode }) => <p className="jr-note">{children}</p>;
