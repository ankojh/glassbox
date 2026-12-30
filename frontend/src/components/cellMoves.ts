import type React from "react";

/** A place in a grid. Row -1 is the line of column headings, column -1 the line of row headings. */
export type Cell = { r: number; c: number };
/** How many cells there are, and which headings can be selected. */
export type Extent = { rows: number; cols: number; rowHeads: boolean; colHeads: boolean };

const between = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

/** A token as words for a screen reader, which would skip a blank one. */
export function tokenName(text: unknown): string {
  const t = String(text ?? "");
  return t.trim() || (t.includes("\n") ? "line break" : t ? "space" : "");
}

/** The nearest place that exists. Used when a grid gets smaller while the reader is in it. */
export function nearestCell(at: Cell, { rows, cols, rowHeads, colHeads }: Extent): Cell {
  const r = between(at.r, colHeads ? -1 : 0, rows - 1), c = between(at.c, rowHeads ? -1 : 0, cols - 1);
  return r < 0 && c < 0 ? { r: 0, c } : { r, c };
}

/** Where a remembered place is now. It goes by the headings, because new data can put the same row or column elsewhere. */
export function findCell(at: Cell, was: { row?: React.Key; col?: React.Key }, rowKeys: React.Key[], colKeys: React.Key[], size: Extent): Cell {
  const index = (i: number, key: React.Key | undefined, keys: React.Key[]) => {
    const now = i < 0 || key === undefined || keys[i] === key ? i : keys.indexOf(key);
    return now < 0 && i >= 0 ? i : now;
  };
  return nearestCell({ r: index(at.r, was.row, rowKeys), c: index(at.c, was.col, colKeys) }, size);
}

/** Where a key leads from a cell, or null when the grid has no use for the key. At an edge it stays where it is. */
export function moveCell(at: Cell, key: string, ctrl: boolean, size: Extent): Cell | null {
  const { r, c } = at;
  if (ctrl) {
    if (key === "Home") return nearestCell({ r: 0, c: 0 }, size);
    if (key === "End") return nearestCell({ r: size.rows - 1, c: size.cols - 1 }, size);
    return null;
  }
  switch (key) {
    case "ArrowUp": return r === 0 && c < 0 ? at : nearestCell({ r: r - 1, c }, size);
    case "ArrowDown": return nearestCell({ r: r + 1, c }, size);
    case "ArrowLeft": return c === 0 && r < 0 ? at : nearestCell({ r, c: c - 1 }, size);
    case "ArrowRight": return nearestCell({ r, c: c + 1 }, size);
    case "Home": return nearestCell({ r, c: r < 0 ? 0 : -1 }, size);
    case "End": return nearestCell({ r, c: size.cols - 1 }, size);
    case "PageUp": return r < 0 ? at : nearestCell({ r: Math.max(0, r - 10), c }, size);
    case "PageDown": return nearestCell({ r: r + 10, c }, size);
    default: return null;
  }
}

/** Where a key leads in chips that wrap over several lines, or null when it leads nowhere. Up and down go to the nearest chip on the next line. */
export function moveChip(at: number, key: string, ctrl: boolean, boxes: readonly { left: number; top: number; width: number }[]): number | null {
  if (!ctrl && (key === "ArrowUp" || key === "ArrowDown")) {
    const down = key === "ArrowDown", here = boxes[at], middle = (b: { left: number; width: number }) => b.left + b.width / 2;
    const beyond = boxes.filter((b) => (down ? b.top > here.top + 1 : b.top < here.top - 1)).map((b) => b.top);
    const line = down ? Math.min(...beyond) : Math.max(...beyond);
    let best = at, off = Infinity;
    boxes.forEach((b, i) => {
      const d = Math.abs(middle(b) - middle(here));
      if (Math.abs(b.top - line) <= 1 && d < off) { best = i; off = d; }
    });
    return best;
  }
  if (key === "PageUp" || key === "PageDown") return null;
  return moveCell({ r: 0, c: at }, key, ctrl, { rows: 1, cols: boxes.length, rowHeads: false, colHeads: false })?.c ?? null;
}
