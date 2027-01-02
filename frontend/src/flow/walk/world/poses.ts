export type PoseValues = {
  /** Which layer slot the tokens stand on (-1 = before any layer). */
  row: number;
  split: number;
  lists: number;
  own: number;
  others: number;
  floors: number;
  arcs: number;
  /** 0 = embedding, 1 = pre-attn, 2 = mid (after attn), 3 = post-mlp, 4 = final norm input. */
  add: number;
  neurons: number;
  chances: number;
  pick: number;
  joined: number;
  slot: number;
  guess: number;
  follow: number;
};

export type Pose = PoseValues & {
  cam: [number, number, number];
  look: [number, number, number];
};

export type PoseKey = keyof PoseValues;

export const REST: PoseValues = {
  row: -1,
  split: 1,
  lists: 0,
  own: 0,
  others: 1,
  floors: 0,
  arcs: 0,
  add: 0,
  neurons: 0,
  chances: 0,
  pick: 0,
  joined: 0,
  slot: 0,
  guess: 0,
  follow: 1,
};

export const POSE_KEYS = Object.keys(REST) as PoseKey[];

export type PoseSpec = {
  index: number;
  /** Optional layer slot override (e.g., opened layer or top layer). */
  layer?: number;
};

/**
 * The twelve canonical poses of the moving world, matching the order of the sketch.
 * `row` in poses 4–7 uses the opened layer slot; poses 8–10 use the top layer slot.
 */
export function buildPose(
  index: number,
  opts: { layers: number; focusSlot: number; layer?: number; hasAttention?: boolean },
): Pose {
  const n = Math.max(1, opts.layers);
  const top = Math.max(0, n - 1);
  const focus = Math.max(0, Math.min(top, opts.layer ?? opts.focusSlot));
  const towerH = Math.min(16, Math.max(1.5, (n - 1) * gapFor(n)));
  const towerCamZ = Math.max(14, Math.min(34, 11.5 + towerH * 1.18));
  const towerCamY = Math.max(6.5, towerH * 0.72 + 4.8);
  const towerLookY = 1.4 + towerH * 0.46;
  const climbCamZ = Math.max(11, Math.min(22, 8.6 + towerH * 0.45));
  const climbLookY = -Math.min(4.8, Math.max(1.0, towerH * 0.22));
  const showLayers = opts.hasAttention === false ? 0 : 1;

  const list: Pose[] = [
    // 0: One job — empty slot at the end
    { ...REST, split: 0, slot: 1, cam: [0.35, 1.75, 9.4], look: [0.45, 0.1, 0] },
    // 1: Cut into tokens
    { ...REST, cam: [0, 2.35, 8.6], look: [0, 0.05, 0] },
    // 2: Lists of numbers behind each token (slim round pins)
    { ...REST, lists: 1, own: 1, cam: [-3.8, 5.0, 8.0], look: [0.1, -0.1, -2.0] },
    // 3: Last token alone — camera turned so the pin row runs across the frame
    { ...REST, own: 1, others: 0.16, guess: 1, cam: [9.4, 2.25, 2.0], look: [3.3, 0.15, -2.1] },
    // 4: Climb through all layers — wide architectural 3/4 view showing floor surfaces
    { ...REST, row: focus * showLayers, floors: showLayers, guess: 1, follow: 0, cam: [17.5, towerCamY, towerCamZ], look: [0, towerLookY, 0] },
    // 5: Look back (attention arcs)
    { ...REST, row: focus * showLayers, floors: 0.34 * showLayers, arcs: showLayers, cam: [0.45, 2.6, 9.2], look: [0.25, 0.85, 0] },
    // 6: Add what was found — broadside diagonal so individual pins are countable
    { ...REST, row: focus * showLayers, floors: 0.28 * showLayers, own: 1, others: 0.22, add: 1, cam: [9.6, 2.3, 1.8], look: [3.3, 0.12, -2.15] },
    // 7: Think alone (MLP neurons) — broadside view showing both pins and cloud
    { ...REST, row: focus * showLayers, floors: 0.26 * showLayers, own: 1, others: 0.14, add: 2, neurons: showLayers, cam: [9.8, 2.75, 4.1], look: [3.5, 1.25, -1.75] },
    // 8: Same two moves, every layer — closer, stronger upper floors (bottom may extend below frame)
    { ...REST, row: top * showLayers, floors: showLayers, guess: 1, follow: 1, cam: [8.4, 2.9, climbCamZ], look: [0.2, climbLookY, 0] },
    // 9: Final list compared — oblique angle revealing individual pins beside all 5 candidate bars
    { ...REST, row: top * showLayers, floors: 0.3 * showLayers, own: 1, others: 0.12, add: 3, chances: 1, cam: [8.4, 2.55, 8.9], look: [5.4, 0.85, -1.1] },
    // 10: One token is picked
    { ...REST, row: top * showLayers, floors: 0.28 * showLayers, others: 0.12, chances: 1, pick: 1, cam: [6.4, 2.0, 8.2], look: [5.6, 1.15, 0] },
    // 11: Joins text and starts again — extra right room so the joined token never touches the edge
    { ...REST, row: -1, floors: 0.42 * showLayers, joined: 1, pick: 1, cam: [2.2, 2.45, 10.8], look: [1.15, 0.45, 0] },
  ];

  const clamped = Math.max(0, Math.min(list.length - 1, Math.round(index)));
  const pose = list[clamped];
  if (opts.layer !== undefined && clamped >= 4 && clamped <= 10) {
    return { ...pose, row: Math.max(-1, Math.min(top, opts.layer)) };
  }
  return pose;
}

/** Vertical gap between floors, kept balanced so a 30-layer tower stays wide and readable. */
export function gapFor(layers: number): number {
  if (layers <= 1) return 1.0;
  return Math.max(0.28, Math.min(0.62, 16 / Math.max(1, layers - 1)));
}

export function poseLabel(
  index: number,
  info: { layers: number; focusSlot: number; focusLabel: string; topLabel: string; shown: number; total: number; topText?: string; lastText?: string },
): string {
  const count = info.shown < info.total ? `Showing ${info.shown} of ${info.total} tokens. ` : "";
  const last = info.lastText || "the last token";
  const top = info.topText ? `“${info.topText}”` : "the top candidate";
  const labels = [
    `3D view: ${count}Your tokens lined up with an empty place for the next token.`,
    `3D view: ${count}Your text split into token tiles.`,
    `3D view: ${count}Each token with its list of numbers shown as fine bars behind it.`,
    `3D view: ${last} alone with its list of numbers, guessing before any layer.`,
    `3D view: The tokens inside a stack of ${info.layers} layers, stopped at layer ${info.focusLabel}.`,
    `3D view: Attention arcs at layer ${info.focusLabel} showing which tokens ${last} looks back at.`,
    `3D view: The last token's list of numbers updated after attention at layer ${info.focusLabel}.`,
    `3D view: Neurons responding to ${last}'s list at layer ${info.focusLabel}.`,
    `3D view: Rising through all ${info.layers} layers to layer ${info.topLabel}.`,
    `3D view: The finished list compared with candidates, led by ${top}.`,
    `3D view: ${top} lifted above the candidate bars as the picked next token.`,
    `3D view: ${top} joining your text after ${last}.`,
  ];
  return labels[Math.max(0, Math.min(labels.length - 1, index))];
}
