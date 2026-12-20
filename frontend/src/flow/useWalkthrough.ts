import type { FlightOrigin } from "./flight";
import { useCallback, useEffect, useRef, useState } from "react";
import type { FlowData, SamplerPreview } from "./samplerPreview";

export const STEP_STATIONS = [1, 2, 3, 3, 4, 5, 5, 5, 6, 7, 7, 8];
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
  origin?: FlightOrigin;
  flow: FlowData;
  preview: SamplerPreview;
  replay: boolean;
  sequence: number[];
};

/** Both directions use this same route, including the abbreviated generation replay. */
export function walkthroughSequence(flow: FlowData, preview: SamplerPreview, replay: boolean) {
  const route = replay ? [12, 6, 7, 8, 9, 10, 11] : Array.from({ length: 12 }, (_, i) => i + 1);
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

export function layerStops(flow: FlowData) {
  return flow.layers.map((_, i) => {
    const nearChange = [i - 1, i, i + 1].some(
      (j) =>
        j > 0 && j < flow.layers.length && flow.layers[j].guess.id !== flow.layers[j - 1].guess.id,
    );
    return nearChange ? 330 : 110;
  });
}

export function stepDuration(step: number, flow: FlowData, preview: SamplerPreview) {
  if (step === 8) return layerStops(flow).reduce((a, b) => a + b, 0) + 800;
  if (step === 10) return Math.max(0, visibleSamplerStages(preview).length - 1) * 1800 + 850;
  return [1300, 1000, 2300, 1800, 3100, 2300, 3500, 0, 1800, 0, 2700, 2400][step - 1];
}

export function useWalkthrough(reduced: boolean, speed: number) {
  const [snapshot, setSnapshot] = useState<WalkSnapshot | null>(null);
  const [index, setIndex] = useState(-1);
  const [playing, setPlaying] = useState(false);
  const [settled, setSettled] = useState(false);
  const [epoch, setEpoch] = useState(0);
  const timer = useRef(0);
  const motionTimer = useRef(0);
  const step = snapshot?.sequence[index] ?? 0;
  const scale = snapshot?.replay ? 0.6 : 1;

  const cancel = useCallback(() => {
    clearTimeout(timer.current);
    clearTimeout(motionTimer.current);
    setPlaying(false);
    setSettled(false);
    setIndex(-1);
    setSnapshot(null);
    setEpoch((n) => n + 1);
  }, []);

  const start = useCallback(
    (flow: FlowData, preview: SamplerPreview, replay = false, origin?: FlightOrigin) => {
      clearTimeout(timer.current);
      clearTimeout(motionTimer.current);
      setSnapshot({
        flow,
        preview,
        replay,
        origin,
        sequence: walkthroughSequence(flow, preview, replay),
      });
      setIndex(0);
      setSettled(false);
      setPlaying(true);
      setEpoch((n) => n + 1);
    },
    [],
  );

  const next = useCallback(() => {
    clearTimeout(timer.current);
    clearTimeout(motionTimer.current);
    setSettled(false);
    if (snapshot && index + 1 >= snapshot.sequence.length) {
      setIndex(-1);
      setPlaying(false);
    } else {
      setIndex((i) => i + 1);
    }
    setEpoch((n) => n + 1);
  }, [snapshot, index]);

  const back = useCallback(() => {
    if (index <= 0) return;
    clearTimeout(timer.current);
    clearTimeout(motionTimer.current);
    setPlaying(false);
    setSettled(false);
    setIndex((i) => i - 1);
    setEpoch((n) => n + 1);
  }, [index]);

  const pause = useCallback(() => {
    clearTimeout(timer.current);
    clearTimeout(motionTimer.current);
    setPlaying(false);
    setSettled(true);
  }, []);

  // Manual Next/Back also play a motion. Remember when that motion has finished,
  // so a later Play only holds the visible end state instead of replaying its wait.
  useEffect(() => {
    if (!snapshot || !step) return;
    const duration = reduced
      ? 0
      : stepDuration(step, snapshot.flow, snapshot.preview) * scale * speed;
    motionTimer.current = window.setTimeout(() => setSettled(true), duration);
    return () => clearTimeout(motionTimer.current);
  }, [snapshot, step, epoch, reduced, scale, speed]);

  useEffect(() => {
    if (!playing || !snapshot || !step) return;
    const motion =
      settled || reduced ? 0 : stepDuration(step, snapshot.flow, snapshot.preview) * scale;
    timer.current = window.setTimeout(next, (motion + 1500) * speed);
    return () => clearTimeout(timer.current);
  }, [playing, snapshot, step, settled, reduced, scale, speed, epoch, next]);

  useEffect(
    () => () => {
      clearTimeout(timer.current);
      clearTimeout(motionTimer.current);
    },
    [],
  );
  return {
    snapshot,
    step,
    index,
    playing,
    settled,
    epoch,
    scale,
    start,
    cancel,
    next,
    back,
    pause,
    play: () => setPlaying(true),
  };
}
