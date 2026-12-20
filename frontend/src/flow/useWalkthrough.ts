import { useCallback, useState } from "react";
import type { FlowData, SamplerPreview } from "./samplerPreview";

export const STEP_NAMES = [
  "Your text",
  "Wrapped",
  "Cut into pieces",
  "Pieces become numbers",
  "Look up its row",
  "Into the layers",
  "Looking back",
  "The guess forms",
  "Every word gets a score",
  "Reshaping the odds",
  "The random pick",
  "Added and remembered",
];
export type WalkSnapshot = {
  flow: FlowData;
  preview: SamplerPreview;
  sequence: number[];
};

export function walkthroughSequence(flow: FlowData, preview: SamplerPreview) {
  const route = Array.from({ length: 12 }, (_, i) => i + 1);
  return route.filter(
    (step) => (step !== 2 || flow.compose.template_used) && (step !== 11 || !preview.greedy),
  );
}

export function visibleSamplerStages(preview: SamplerPreview) {
  return preview.stages.filter((stage, i, stages) => {
    if (i === 0) return true;
    const previous = stages[i - 1];
    return (
      stage.alive !== previous.alive ||
      stage.top.some(
        (row, j) =>
          row.id !== previous.top[j]?.id || Math.abs(row.p - (previous.top[j]?.p ?? 0)) > 0.00001,
      )
    );
  });
}

export function useWalkthrough() {
  const [snapshot, setSnapshot] = useState<WalkSnapshot | null>(null);
  const [index, setIndex] = useState(0);
  const step = snapshot?.sequence[index] ?? 0;
  const cancel = useCallback(() => {
    setSnapshot(null);
    setIndex(0);
  }, []);
  const start = useCallback((flow: FlowData, preview: SamplerPreview) => {
    setSnapshot({ flow, preview, sequence: walkthroughSequence(flow, preview) });
    setIndex(0);
  }, []);
  const last = index + 1 === snapshot?.sequence.length;
  return {
    snapshot,
    step,
    index,
    start,
    cancel,
    last,
    next: () => (last ? cancel() : setIndex(index + 1)),
    back: () => setIndex(Math.max(0, index - 1)),
  };
}
