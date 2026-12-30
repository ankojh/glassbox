import React, { memo, useEffect, useLayoutEffect, useRef, useState } from "react";
import { findCell, moveCell, type Cell, type Extent } from "./cellMoves";

export type CellHead = {
  /** What the line is about, such as its token number. The reader stays with it when new data moves it. */
  key: React.Key;
  text: React.ReactNode;
  /** What the heading is, for a screen reader. */
  label: string;
  title?: string;
  selected?: boolean;
  /** Left out when the heading selects nothing. */
  onPick?: () => void;
};
/** `label` is read out and shown under the grid. `title` is what a mouse shows. */
export type CellFace = { label: string; title: string; text?: string; background: string; border?: string; color?: string; selected?: boolean; testId?: string };

const address = (r: number, c: number) => `${r},${c}`;

function Head({ head, r, c, active }: { head: CellHead; r: number; c: number; active: boolean }) {
  const role = r < 0 ? "columnheader" : "rowheader";
  if (!head.onPick) return <span role={role} aria-label={head.label} className={`cell-head${head.selected ? " on" : ""}`}>{head.text}</span>;
  return (
    <span role={role} aria-selected={!!head.selected} className="cell-head-box">
      <button type="button" className={`cell-head${head.selected ? " on" : ""}`} data-cell={address(r, c)} tabIndex={active ? 0 : -1}
        aria-label={head.label} title={head.title} onClick={head.onPick}>{head.text}</button>
    </span>
  );
}

/** One line of cells. Moving through the grid only redraws the lines left and entered. */
const Line = memo(function Line({ r, cols, head, active, cell, onPick }: {
  r: number; cols: number; head: CellHead; active: number | null; cell: (r: number, c: number) => CellFace; onPick: (r: number, c: number) => void;
}) {
  return (
    <div role="row" aria-rowindex={r + 2} className="cell-line">
      <Head head={head} r={r} c={-1} active={active === -1} />
      {Array.from({ length: cols }, (_, c) => {
        const face = cell(r, c);
        return (
          <button key={c} type="button" role="gridcell" className={`cell${face.selected ? " on" : ""}`} data-cell={address(r, c)} data-testid={face.testId}
            tabIndex={active === c ? 0 : -1} aria-colindex={c + 2} aria-selected={!!face.selected} aria-label={face.label} title={face.title}
            style={{ background: face.background, border: face.selected ? undefined : face.border, color: face.color }}
            onClick={() => onPick(r, c)}>{face.text}</button>
        );
      })}
    </div>
  );
});

/**
 * A heatmap of buttons that takes one stop in the Tab order. Inside it the arrow keys, Home, End, Page Up and Page Down
 * move, and Enter or Space does what a click does. Tab comes back to where the reader was, or to the selected cell.
 */
export function CellGrid({ label, rowHeads, colHeads, cell, onPick, selected, cellWidth, cellHeight, headWidth, maxHeight, testId }: {
  label: string;
  rowHeads: CellHead[];
  colHeads: CellHead[];
  cell: (r: number, c: number) => CellFace;
  onPick: (r: number, c: number) => void;
  /** Where the selection is. A row or column below 0 means it is not in this grid. */
  selected: Cell | null;
  cellWidth: number;
  cellHeight: number;
  headWidth: number;
  maxHeight: number;
  testId: string;
}) {
  const grid = useRef<HTMLDivElement>(null);
  const inside = selected && selected.r >= 0 && selected.c >= 0 ? selected : null;
  const placeAt = (to: Cell) => ({ ...to, row: rowHeads[to.r]?.key, col: colHeads[to.c]?.key });
  const [place, setPlace] = useState(() => placeAt(inside ?? { r: 0, c: 0 }));
  const rows = rowHeads.length, cols = colHeads.length;
  const size: Extent = { rows, cols, rowHeads: !!rowHeads[0]?.onPick, colHeads: !!colHeads[0]?.onPick };
  const at = findCell(place, place, rowHeads.map((h) => h.key), colHeads.map((h) => h.key), size);
  const focusCell = (to: Cell, still = false) => grid.current?.querySelector<HTMLElement>(`[data-cell="${address(to.r, to.c)}"]`)?.focus({ preventScroll: still });

  // A cell selected elsewhere becomes the way in, unless the reader is moving through the grid right now.
  const chosen = inside ? `${rowHeads[inside.r]?.key},${colHeads[inside.c]?.key}` : "";
  useEffect(() => {
    if (inside && !grid.current?.contains(document.activeElement)) setPlace(placeAt(inside));
  }, [chosen]);

  // New data can move, replace or remove the focused cell. The focus goes along with it, or to the nearest one that is
  // left, unless the reader has moved on to something else.
  const focused = useRef(false);
  const removed = useRef(0);
  useLayoutEffect(() => {
    const now = document.activeElement;
    const lost = !now || now === document.body, moved = grid.current?.contains(now) && (now as HTMLElement).dataset.cell !== address(at.r, at.c);
    // After a click the page stays where it is.
    if (focused.current && (lost || moved)) focusCell(at, moved && !now!.matches(":focus-visible"));
    const here = placeAt(at);
    if (rows && cols && (here.r !== place.r || here.c !== place.c || here.row !== place.row || here.col !== place.col)) setPlace(here);
  });
  useEffect(() => () => window.clearTimeout(removed.current), []);

  if (!rows || !cols) return <span className="faint">There are no cells to show.</span>;
  const line = (r: number) => (at.r === r ? at.c : null);
  return (
    <>
      <div className="scroll-x cell-scroll" style={{ maxHeight }}>
        <div
          ref={grid} role="grid" aria-label={label} aria-rowcount={rows + 1} aria-colcount={cols + 1} data-testid={testId}
          className="cell-grid" style={{ gridTemplateColumns: `${headWidth}px repeat(${cols}, ${cellWidth}px)`, "--cell-h": `${cellHeight}px` } as React.CSSProperties}
          onFocus={(e) => {
            window.clearTimeout(removed.current);
            const [r, c] = ((e.target as HTMLElement).dataset.cell ?? "").split(",").map(Number);
            if (!Number.isInteger(r) || !Number.isInteger(c)) return;
            focused.current = true;
            setPlace((p) => (p.r === r && p.c === c && p.row === rowHeads[r]?.key && p.col === colHeads[c]?.key ? p : placeAt({ r, c })));
          }}
          onBlur={() => {
            // The browser also reports this when a cell is removed. Wait until that change is on the page.
            removed.current = window.setTimeout(() => { focused.current = false; }, 0);
          }}
          onKeyDown={(e) => {
            if (e.altKey || e.shiftKey) return;
            const from = ((e.target as HTMLElement).dataset.cell ?? "").split(",").map(Number);
            if (from.length !== 2) return;
            const to = moveCell({ r: from[0], c: from[1] }, e.key, e.ctrlKey || e.metaKey, size);
            if (!to) return;
            e.preventDefault();
            focusCell(to);
          }}
        >
          <div role="row" aria-rowindex={1} className="cell-line">
            <span role="presentation" />
            {colHeads.map((h, c) => <Head key={h.key} head={h} r={-1} c={c} active={at.r === -1 && at.c === c} />)}
          </div>
          {rowHeads.map((h, r) => <Line key={r} r={r} cols={cols} head={h} active={line(r)} cell={cell} onPick={onPick} />)}
        </div>
      </div>
      {/* The words a mouse shows on hover. The focused cell already says them to a screen reader. */}
      <div className="cell-readout small mono" aria-hidden="true">
        {at.r < 0 ? colHeads[at.c].label : at.c < 0 ? rowHeads[at.r].label : cell(at.r, at.c).label}
      </div>
    </>
  );
}
