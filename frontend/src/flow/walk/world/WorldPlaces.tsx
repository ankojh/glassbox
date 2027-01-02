import React, { useEffect, useMemo, useRef, useState } from "react";
import type { Journey } from "../../journey/data";
import type { PartId } from "../../glass/parts";
import { answerOf } from "../../glass/moments";
import type { Walk } from "../data";
import type { ChapterId } from "../plan";
import { World } from "./World";
import { buildWorldData, buildWorldDataCore, createWorldCache, type WorldData } from "./worldData";
import "./worldPlaces.css";

const BANDS_KEY = "glassbox.flow.chapterBands";
const CHAPTER_POSE: Record<ChapterId, number> = {
  job: 0,
  numbers: 2,
  problem: 3,
  look: 5,
  think: 7,
  layers: 8,
  choose: 9,
  again: 11,
};
const CHAPTER_ORDER: readonly ChapterId[] = ["job", "numbers", "problem", "look", "think", "layers", "choose", "again"];

export function chapterBandsEnabled(): boolean {
  try {
    return localStorage.getItem(BANDS_KEY) !== "off";
  } catch {
    return true;
  }
}

export function setChapterBandsEnabled(on: boolean) {
  try {
    localStorage.setItem(BANDS_KEY, on ? "on" : "off");
  } catch { /* ignore */ }
}

/**
 * Quiet, optional low 3D band for the first step of each chapter in the full walk.
 * Flies gently from the previous chapter's pose to this chapter's pose.
 * Skipped on `every-layer` and `append` (which host their own dedicated World).
 */
export function ChapterBand({ W }: { W: Walk }) {
  const [on, setOn] = useState(chapterBandsEnabled);
  const [ready, setReady] = useState(false);
  const cacheRef = useRef(createWorldCache());
  const chIdx = CHAPTER_ORDER.indexOf(W.step.ch);
  const prevCh = chIdx > 0 ? CHAPTER_ORDER[chIdx - 1] : W.step.ch;
  const fromPose = CHAPTER_POSE[prevCh];
  const toPose = CHAPTER_POSE[W.step.ch];
  const [pose, setPose] = useState(fromPose);

  useEffect(() => {
    setPose(fromPose);
    const id = window.requestAnimationFrame(() => setPose(toPose));
    return () => window.cancelAnimationFrame(id);
  }, [W.step.ch, fromPose, toPose]);

  // Defer WebGL mount until after first paint so step open time stays fast.
  useEffect(() => {
    if (!on || typeof window === "undefined") return;
    const id = window.requestAnimationFrame(() => setReady(true));
    return () => window.cancelAnimationFrame(id);
  }, [on]);

  const data = useMemo(() => (ready && on ? buildWorldData(W, cacheRef.current) : null), [ready, on, W]);
  if (typeof window === "undefined") return null;

  const toggle = () => {
    const next = !on;
    setOn(next);
    setChapterBandsEnabled(next);
  };

  return (
    <div className={`wp-band${on ? "" : " is-off"}`} data-chapter-band={W.step.ch}>
      {on && data && (
        <World
          data={data}
          pose={pose}
          className="ww-band"
          fallback={<span className="wp-band-empty" aria-hidden="true" />}
        />
      )}
      <button type="button" className="w-quiet wp-band-toggle" onClick={toggle} aria-pressed={!on}>
        {on ? "Hide 3D overview" : "Show 3D overview"}
      </button>
    </div>
  );
}

/** Build `WorldData` directly from `Journey` using the shared `buildWorldDataCore`. */
export function buildJourneyWorldData(j: Journey, maxTokens = 10): WorldData {
  const flow = j.flow;
  const layers = Math.max(0, flow.layers.length - 1);
  const slot = layers > 0 ? Math.max(0, Math.min(layers - 1, j.slot)) : 0;
  const hasAttention = Boolean(flow.looks && flow.looks.heads > 0);
  const startIdx = Math.max(0, flow.tokens.length - maxTokens);
  const rows = flow.tokens.slice(startIdx).map((t) => ({ i: t.i, label: t.text || "·", asks: t.i === flow.pos }));
  const ans = answerOf(j);
  return buildWorldDataCore({
    flow,
    slot,
    hasAttention,
    rows,
    picked: ans ? { id: ans.id, text: ans.text, p: ans.p } : null,
    dim: j.dim,
    vocab: j.vocab,
  });
}

const MAP_PARTS: { id: PartId; label: string; pose: number; mobileOnly?: boolean }[] = [
  { id: "text", label: "Text", pose: 0 },
  { id: "embedding", label: "Token lists", pose: 2 },
  { id: "layer", label: "Layer", pose: 4 },
  { id: "attention", label: "Attention", pose: 5 },
  { id: "mlp", label: "MLP", pose: 7 },
  { id: "probabilities", label: "Chances", pose: 9 },
  { id: "sampling", label: "How a token is picked", pose: 10, mobileOnly: true },
  { id: "stopping", label: "How it stops", pose: 11, mobileOnly: true },
];

/** Moving 3D model overview at the top of `#flow/transformer` with one keyboard-accessible row of buttons. */
export function MapWorld({ j, onOpen }: { j: Journey; onOpen: (id: PartId) => void }) {
  const data = useMemo(() => buildJourneyWorldData(j), [j]);
  const [hoverPose, setHoverPose] = useState<number | null>(null);
  const hasAttn = data.hasAttention;
  const pose = hoverPose ?? (hasAttn ? 4 : 0);
  return (
    <div className="wp-map-world" data-map-world="1">
      <World data={data} pose={pose} mode="map" className="ww-map" fallback={null} />
      <nav className="wp-map-jumps" aria-label="Open a part of the model">
        {MAP_PARTS.filter((p) => hasAttn || !["layer", "attention", "mlp"].includes(p.id)).map((p) => (
          <button
            key={p.id}
            type="button"
            className={`wp-map-btn${p.mobileOnly ? " wp-map-btn-mobile" : ""}`}
            onMouseEnter={() => setHoverPose(p.pose)}
            onMouseLeave={() => setHoverPose(null)}
            onFocus={() => setHoverPose(p.pose)}
            onBlur={() => setHoverPose(null)}
            onClick={() => onOpen(p.id)}
          >
            {p.label}
          </button>
        ))}
      </nav>
    </div>
  );
}

/** Close-up 3D floor slice on `#flow/layer-N`; stepping layers glides tokens visibly by one floor. */
export function LayerWorld({ j }: { j: Journey }) {
  const data = useMemo(() => buildJourneyWorldData(j), [j.flow, j.dim, j.vocab]);
  if (!data.hasAttention || data.layers < 1) return null;
  return (
    <div className="wp-layer-world" data-layer-world={j.slot}>
      <World data={data} pose={4} layer={j.slot} mode="layer" className="ww-layer" fallback={null} />
    </div>
  );
}
