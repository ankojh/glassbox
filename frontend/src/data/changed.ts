import { useEffect } from "react";
import { create } from "zustand";

/**
 * Counts the changes to the things training keeps on the server: texts, batch plans, jobs, snapshots and adapters.
 * Each part of the Training page has its own lists of them, and reads those again after a change in another part.
 */
const useTrainingData = create<{ count: number }>(() => ({ count: 0 }));

export const trainingDataChanged = () => useTrainingData.setState((s) => ({ count: s.count + 1 }));

/** Call `read` now, and again after every change. `read` must stay the same function between renders. */
export function useTrainingLists(read: () => unknown) {
  const count = useTrainingData((s) => s.count);
  useEffect(() => { void read(); }, [count, read]);
}

type Listed = { name?: string; split_ready?: boolean; split_stale?: boolean; split_counts?: Record<string, number> | null };
export const splitReady = (d: Listed): boolean => !!d.split_ready && !d.split_stale;

/** The text that is split but cannot be trained on yet, and what to do about it. Null when there is none, or another one is ready. */
export function splitTrouble(datasets: readonly Listed[]): string | null {
  if (datasets.some(splitReady)) return null;
  const d = datasets.find((x) => x.split_counts && Object.keys(x.split_counts).length > 0);
  if (!d) return null;
  return d.split_stale ? `“${d.name}” changed after it was split. Split it again.`
    : `“${d.name}” is split, but nearly the same rows ended up on both sides. Set “Split grouping” to exact + near-duplicates and split it again.`;
}
