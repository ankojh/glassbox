/* The order in which layers run. A layer can be left out, moved, or run more than once. */

type Rows = readonly { layer: number }[];

/** How often the layer in this place already ran before it: 0 nearly always. `rows` is `flow.layers`, with the embedding first. */
export const timeOf = (rows: Rows, slot: number) => rows.slice(1, slot + 1).filter((l) => l.layer === rows[slot + 1]?.layer).length;

/** The row of a layer in `flow.layers`, counting its earlier runs. When it runs fewer times, its last run. -1 when it does not run. */
export function rowOf(rows: Rows, layer: number, time = 0): number {
  const at = rows.flatMap((l, i) => (l.layer === layer ? [i] : []));
  return at.length ? at[Math.min(time, at.length - 1)] : -1;
}

const NTH = ["", "second", "third", "fourth", "fifth", "sixth"];
/** “13”, or “0, second time” when that layer already ran before this place. */
export function layerName(rows: Rows, slot: number): string {
  const n = rows[slot + 1]?.layer ?? slot, time = timeOf(rows, slot);
  return time ? `${n}, ${NTH[time] ?? `${time + 1}th`} time` : String(n);
}

/**
 * Puts a layer back where it was in `before`, every time it ran there, into the order there is now.
 * Other changes made in between are kept.
 */
export function putBack(now: readonly number[], before: readonly number[], layer: number): number[] {
  const out = now.filter((l) => l !== layer);
  const nth = (list: readonly number[], end: number) => list.slice(0, end).filter((l) => l === list[end]).length;
  before.forEach((l, i) => {
    if (l !== layer) return;
    // Behind the nearest earlier neighbour that still runs.
    let at = 0;
    for (let k = i - 1; k >= 0; k--) {
      const want = nth(before, k), found = out.flatMap((x, n) => (x === before[k] ? [n] : []))[want];
      if (found !== undefined) { at = found + 1; break; }
    }
    out.splice(at, 0, layer);
  });
  return out;
}

export function followSlot(rows: Rows, layer: number, time: number, slot: number) {
  const row = rowOf(rows, layer, time);
  if (row > 0 && timeOf(rows, row - 1) === time) return row - 1;
  return Math.max(0, Math.min(slot, rows.length - 2));
}
