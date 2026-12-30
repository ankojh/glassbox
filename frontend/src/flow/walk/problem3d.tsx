import { Fragment, useMemo, useState } from "react";
import { Line } from "@react-three/drei";
import { decode } from "../../api";
import { cleanWord } from "../glass/partShared";
import { chipText } from "../glass/wayShared";
import type { Walk } from "./data";
import { boundedTokenCols, fmtSigned, groupVector, sharedAbsScale } from "./math";
import {
  Arrow,
  Boxes,
  Dot,
  Scene,
  Tag,
  useColors,
  type Box,
  type LegendItem,
  type ListRow,
  type V3,
} from "./scene";

const MAX_ALONE_COLS = 7;
const MAX_NEEDED_COLS = 10;
const ALONE_DIMS = 12;

const shortTag = (text: string, i: number, max = 12) => {
  const cleaned = cleanWord(text).trim();
  const base = cleaned || chipText(text);
  return base.length > max ? `#${i + 1}` : base;
};

/**
 * Isolated base/placed embedding lanes showing why the asking piece cannot read earlier pieces yet.
 * One-piece prompts render only the single asking lane with no divider or imaginary neighbours.
 */
export function AlonePicture3D({ W }: { W: Walk }) {
  const c = useColors();
  const { flow } = W.j;
  const [inspectIdx, setInspectIdx] = useState<number | null>(null);
  const decoded = useMemo(
    () => decode(flow.embeddings.placed ?? flow.embeddings.strips),
    [flow.embeddings.placed, flow.embeddings.strips],
  );
  const hasPlaced = Boolean(flow.embeddings.placed);

  const earlierVisible = useMemo(() => W.pieces.filter((p) => p.i !== W.pos), [W.pieces, W.pos]);
  const { cols, omitted } = useMemo(() => {
    if (!W.has.several) return { cols: [W.pos], omitted: 0 };
    const recentEarlier = earlierVisible.slice(-(MAX_ALONE_COLS - 1)).map((p) => p.i);
    const pinned = [W.pos, ...recentEarlier];
    return boundedTokenCols(
      W.T,
      pinned,
      (i) => (i === W.pos ? 100 : earlierVisible.some((p) => p.i === i) ? 10 + i / Math.max(1, W.T) : i / Math.max(1, W.T)),
      MAX_ALONE_COLS,
    );
  }, [W.has.several, W.pos, W.T, earlierVisible]);

  const seriesData = useMemo(() => {
    if (!decoded) return null;
    const width = decoded.shape[1] || 1;
    const grouped = cols.map((i) => {
      const start = i * width;
      const slice = decoded.data.subarray(start, start + width);
      return groupVector(slice, ALONE_DIMS);
    });
    const scale = sharedAbsScale(grouped.map((g) => g.values));
    const nDims = grouped[0]?.values.length ?? 0;
    return { grouped, scale, nDims };
  }, [decoded, cols]);

  if (!seriesData || !seriesData.nDims) return null;

  const { grouped, scale, nDims } = seriesData;
  const activeToken = inspectIdx !== null && cols.includes(inspectIdx) ? inspectIdx : W.pos;
  const askCol = cols.indexOf(W.pos);
  const single = cols.length === 1;
  const stepX = single ? 1.4 : Math.min(1.28, 7.6 / Math.max(1, cols.length - 1));
  const gapExtra = single ? 0 : 0.72;
  const xAt = (k: number) => {
    const base = (k - (cols.length - 1) / 2) * stepX;
    if (single || askCol < 0) return base;
    return k === askCol ? base + gapExtra * 0.55 : base - gapExtra * 0.45;
  };
  const stepZ = Math.min(0.28, 2.8 / Math.max(1, nDims - 1));
  const zAt = (d: number) => (d - (nDims - 1) / 2) * stepZ;
  const depthSpan = Math.max(1.2, (nDims - 1) * stepZ + 0.55);
  const maxH = 1.45;
  const dividerX = !single && askCol > 0 ? (xAt(askCol - 1) + xAt(askCol)) / 2 : null;

  const plates: Box[] = [];
  const bars: Box[] = [];
  const barTokens: number[] = [];

  cols.forEach((tokI, k) => {
    const isAsk = tokI === W.pos;
    const isInspect = tokI === activeToken && !isAsk;
    const x = xAt(k);
    plates.push({
      at: [x, -0.02, 0],
      size: [0.68, 0.04, depthSpan],
      color: isAsk ? c.rowOn : isInspect ? c.blue : c.rowOff,
    });
    grouped[k].values.forEach((v, d) => {
      if (!Number.isFinite(v) || v === 0) return;
      const h = (v / scale) * maxH;
      if (h === 0) return;
      const barColor = isAsk
        ? v > 0
          ? c.spark
          : c.sparkDeep
        : isInspect
          ? v > 0
            ? c.blue
            : c.minus
          : v > 0
            ? c.calm
            : c.minus;
      bars.push({
        at: [x, 0, zAt(d)],
        size: [0.34, h, Math.max(0.1, stepZ * 0.72)],
        color: barColor,
      });
      barTokens.push(tokI);
    });
  });

  const legend: LegendItem[] = [
    { color: c.spark, label: `Newest token (${W.me}), above zero` },
    { color: c.sparkDeep, label: "Newest token, below zero" },
    ...(!single
      ? [
          { color: c.calm, label: "Separate earlier tokens (unread)" },
          { color: c.zero, label: "No link across wall", shape: "line" as const },
        ]
      : [{ color: c.zero, label: "Zero plane", shape: "line" as const }]),
  ];

  const list: ListRow[] = cols.map((tokI, k) => {
    const norm = flow.embeddings.norms[tokI];
    const isAsk = tokI === W.pos;
    return {
      name: `#${tokI + 1} ${W.name(tokI)}${isAsk ? " · asking" : ""}`,
      value: norm !== undefined ? `length ${fmtSigned(norm, 3)}` : grouped[k].values.slice(0, 3).map((v) => fmtSigned(v, 2)).join(", "),
      on: tokI === activeToken,
      detail: isAsk ? "All it knows so far" : "Out of reach (separate lane)",
    };
  });

  const approxDims = Math.max(1, Math.round(W.dim / nDims));
  const sceneLabel = single
    ? `Isolated starting notes for the single token ${W.me}. No earlier tokens exist.`
    : `Isolated starting notes for ${cols.length} tokens. ${W.me} sits alone on its own lane with no links to earlier tokens.`;

  return (
    <div className="wp-scene-wrap">
      <div className="wp-scene-badges">
        <span className="wp-badge own">Newest token: #{W.pos + 1} {W.me}</span>
        <span className="wp-badge">
          {single ? "1 token · no earlier tokens" : "Measured starting notes · no links yet"}
        </span>
      </div>
      <Scene
        label={sceneLabel}
        from={single ? [4.6, 3.2, 6.6] : [3.8, 3.9, 10.6]}
        look={[0, 0.15, 0]}
        legend={legend}
        listHead={["Token", "Note length (L2 norm)"]}
        list={list}
        onSelectRow={(idx) => {
          const tokI = cols[idx];
          if (tokI !== undefined) setInspectIdx(tokI);
        }}
        hint={single ? "Drag or use arrows to turn" : "Click a lane or drag to turn"}
        note={
          <>
            Across (X): tokens in text order{omitted > 0 ? ` (${cols.length} of ${W.T} shown)` : ""}.{" "}
            Depth (Z): {nDims} averaged groups from {W.dim.toLocaleString()} numbers (≈{approxDims} per bar).{" "}
            {bars.length === 0
              ? "Height (Y): all displayed averages are zero."
              : `Height (Y): signed value on one shared scale (−${fmtSigned(scale, 2)} to +${fmtSigned(scale, 2)}).`}{" "}
            {hasPlaced ? "Includes learned place." : "Base dictionary lookup only."}
          </>
        }
      >
        <Boxes
          items={plates}
          opacity={0.55}
          onClickIndex={(inst) => {
            const tokI = cols[inst];
            if (tokI !== undefined) setInspectIdx(tokI);
          }}
        />
        <Boxes
          items={bars}
          onClickIndex={(inst) => {
            const tokI = barTokens[inst];
            if (tokI !== undefined) setInspectIdx(tokI);
          }}
        />
        {cols.map((tokI, k) => {
          const isAsk = tokI === W.pos;
          const x = xAt(k);
          return (
            <Fragment key={tokI}>
              <Line
                points={[
                  [x - 0.3, 0, -depthSpan / 2],
                  [x - 0.3, 0, depthSpan / 2],
                ]}
                color={c.zero}
                lineWidth={1}
                transparent
                opacity={0.5}
              />
              <Tag at={[x, -0.35, depthSpan / 2 + 0.18]} tone={isAsk ? "hot" : tokI === activeToken ? "own" : "dim"}>
                {isAsk ? `${shortTag(flow.tokens[tokI].text, tokI)} · alone` : shortTag(flow.tokens[tokI].text, tokI)}
              </Tag>
            </Fragment>
          );
        })}
        {dividerX !== null && (
          <>
            <mesh position={[dividerX, 0.25, 0]}>
              <planeGeometry args={[0.04, depthSpan + 0.4]} />
              <meshBasicMaterial color={c.zero} transparent opacity={0.45} side={2} />
            </mesh>
            <Line
              points={[
                [dividerX, -0.05, -depthSpan / 2 - 0.25],
                [dividerX, 1.55, -depthSpan / 2 - 0.25],
              ]}
              color={c.zero}
              lineWidth={1.6}
              dashed
              dashSize={0.14}
              gapSize={0.1}
            />
            <Line
              points={[
                [dividerX, 1.55, -depthSpan / 2 - 0.25],
                [dividerX, 1.55, depthSpan / 2 + 0.25],
              ]}
              color={c.zero}
              lineWidth={1.6}
              dashed
              dashSize={0.14}
              gapSize={0.1}
            />
            <Line
              points={[
                [dividerX, 1.55, depthSpan / 2 + 0.25],
                [dividerX, -0.05, depthSpan / 2 + 0.25],
              ]}
              color={c.zero}
              lineWidth={1.6}
              dashed
              dashSize={0.14}
              gapSize={0.1}
            />
            <Tag at={[dividerX, 1.82, 0]} tone="dim">No links yet</Tag>
          </>
        )}
        {askCol >= 0 && (
          <Tag at={[xAt(askCol), maxH + 0.42, 0]} tone="hot">
            All it knows
          </Tag>
        )}
      </Scene>
    </div>
  );
}

const arcPoints = (a: V3, b: V3, peakY: number, zOff = 0): V3[] =>
  Array.from({ length: 24 }, (_, n) => {
    const t = n / 23;
    const arch = Math.sin(Math.PI * t);
    return [
      a[0] + (b[0] - a[0]) * t,
      a[1] + (b[1] - a[1]) * t + arch * peakY,
      a[2] + (b[2] - a[2]) * t + arch * zOff,
    ];
  });

/**
 * Separates the reader's hypothetical clue picks (dashed blue arcs) from measured model attention.
 * Unpicked pieces stay completely disconnected. One-piece prompts have zero arcs.
 */
export function NeededPicture3D({ W }: { W: Walk }) {
  const c = useColors();
  const { flow } = W.j;
  const pickSet = useMemo(() => new Set(W.picks.filter((i) => i !== W.pos && i >= 0 && i < W.T)), [W.picks, W.pos, W.T]);
  const earlierVisible = useMemo(() => W.pieces.filter((p) => p.i !== W.pos), [W.pieces, W.pos]);

  const { cols, omitted, omittedPicks } = useMemo(() => {
    const pickedSorted = [...pickSet].sort((a, b) => b - a);
    if (!W.has.several) return { cols: [W.pos], omitted: 0, omittedPicks: 0 };
    const { cols, omitted } = boundedTokenCols(
      W.T,
      [W.pos, ...pickedSorted.slice(0, MAX_NEEDED_COLS - 1)],
      (i) => (pickSet.has(i) ? 50 : earlierVisible.some((p) => p.i === i) ? 10 + i / Math.max(1, W.T) : i / Math.max(1, W.T)),
      MAX_NEEDED_COLS,
    );
    const colSet = new Set(cols);
    const omittedPicks = [...pickSet].filter((i) => !colSet.has(i)).length;
    return { cols, omitted, omittedPicks };
  }, [W.has.several, W.pos, W.T, pickSet, earlierVisible]);

  const single = cols.length === 1;
  const span = Math.min(8.2, Math.max(3.6, cols.length * 0.92));
  const stepX = cols.length > 1 ? span / (cols.length - 1) : 1;
  const xAt = (k: number) => (cols.length > 1 ? -span / 2 + k * stepX : 0);
  const askCol = cols.indexOf(W.pos);
  const askX = askCol >= 0 ? xAt(askCol) : 0;

  const plates: Box[] = [];
  const cards: Box[] = [];
  const cardTokens: number[] = [];
  cols.forEach((tokI, k) => {
    const isAsk = tokI === W.pos;
    const isPicked = pickSet.has(tokI);
    const x = xAt(k);
    plates.push({
      at: [x, -0.03, 0],
      size: [Math.min(0.76, stepX * 0.72), 0.06, 1.45],
      color: isAsk ? c.rowOn : isPicked ? c.blue : c.rowOff,
    });
    // Structural note stack showing separate unmerged notes per piece
    for (let row = 0; row < 3; row++) {
      cards.push({
        at: [x, 0.06 + row * 0.14, (row - 1) * 0.08],
        size: [Math.min(0.56, stepX * 0.56), 0.09, 0.85],
        color: isAsk ? c.blue : isPicked ? c.blue : c.calm,
      });
      cardTokens.push(tokI);
    }
  });

  const shownPicks = cols.filter((i) => pickSet.has(i));
  const legend: LegendItem[] = [
    { color: c.blue, label: `Your picked clue (dashed · not measured)`, shape: "line" },
    { color: c.calm, label: "Separate unread notes" },
  ];

  const list: ListRow[] = cols.map((tokI) => {
    const isAsk = tokI === W.pos;
    const isPicked = pickSet.has(tokI);
    return {
      name: `#${tokI + 1} ${W.name(tokI)}${isAsk ? " · asking" : ""}`,
      value: isAsk ? "Needs clues" : isPicked ? "Your pick (not measured)" : "Not picked (separate)",
      on: isPicked || isAsk,
      detail: isAsk ? undefined : isPicked ? "Click to remove pick" : "Click to mark as clue",
    };
  });

  return (
    <div className="wp-scene-wrap wp-needed-3d">
      <div className="wp-scene-badges">
        <span className="wp-badge struct">A diagram of your picks</span>
        <span className="wp-badge">Not measured attention</span>
      </div>
      <Scene
        label={`Separate notes for ${cols.length} tokens with ${pickSet.size} reader-chosen clue ${pickSet.size === 1 ? "bridge" : "bridges"}. Dashed lines are guesses, not measured attention.`}
        from={[1.6, 3.3, single ? 6.4 : 10.1]}
        look={[0, 0.72, 0]}
        legend={legend}
        listHead={["Token", "Status"]}
        list={list}
        onSelectRow={(idx) => {
          const tokI = cols[idx];
          if (tokI !== undefined && tokI !== W.pos) W.togglePick(tokI);
        }}
        hint={single ? "Drag or use arrows to turn" : "Click a token to pick a clue, or drag to turn"}
        note={
          <>
            Structural view: each stack represents one token’s separate notes (not measured magnitudes).{" "}
            {shownPicks.length > 0
              ? `Dashed blue lines show your ${pickSet.size} ${pickSet.size === 1 ? "pick" : "picks"}. You’ll compare these with measured orange attention on the next steps.`
              : "Tap tokens below (or in 3D) to draw dashed guesses of which clues help."}
            {omitted > 0 && ` Showing ${cols.length} of ${W.T} tokens${omittedPicks > 0 ? ` (${omittedPicks} picked outside view)` : ""}.`}
          </>
        }
      >
        <Boxes items={plates} opacity={0.45} />
        <Boxes
          items={cards}
          onClickIndex={(inst) => {
            const tokI = cardTokens[inst];
            if (tokI !== undefined && tokI !== W.pos) W.togglePick(tokI);
          }}
        />
        {cols.map((tokI, k) => {
          const isAsk = tokI === W.pos;
          const isPicked = pickSet.has(tokI);
          const x = xAt(k);
          const dist = Math.abs(askX - x);
          return (
            <Fragment key={tokI}>
              <Dot
                at={[x, 0.56, 0]}
                r={isAsk ? 0.13 : isPicked ? 0.12 : 0.08}
                color={isAsk || isPicked ? c.blue : c.calm}
                onClick={!isAsk ? () => W.togglePick(tokI) : undefined}
              />
              {isPicked && !isAsk && (
                <Line
                  points={arcPoints([askX, 0.62, 0], [x, 0.62, 0], 0.9 + dist * 0.24, 0.22)}
                  color={c.blue}
                  lineWidth={2.4}
                  dashed
                  dashSize={0.18}
                  gapSize={0.11}
                />
              )}
              <Tag
                at={[x, -0.34 - (k % 2) * 0.36, 0.78]}
                tone={isAsk ? "own" : isPicked ? "big" : "dim"}
              >
                {isAsk ? `${shortTag(flow.tokens[tokI].text, tokI)} · asks` : shortTag(flow.tokens[tokI].text, tokI)}
              </Tag>
            </Fragment>
          );
        })}
        {shownPicks.length > 0 && (
          <Tag at={[(askX + xAt(cols.indexOf(shownPicks[0]))) / 2, 2.25, 0.25]} tone="own">
            Your picks (guess)
          </Tag>
        )}
      </Scene>
    </div>
  );
}

export type LayerOp = {
  name: string;
  term: string;
  why: string;
  kind: "norm1" | "attn" | "add1" | "norm2" | "mlp" | "add2";
  crosses?: boolean;
};

/**
 * Exploded 3D diagram of one transformer layer showing:
 * - Back rail (Z < 0): preserved main residual stream running straight through Add 1 and Add 2
 * - Middle branch (Z > 0): layer operations ([Norm 1], Look back/Attention, [Norm 2], Think/MLP)
 * - Front lane (Z >> 0, multi-token only): earlier pieces crossing in exclusively at Attention
 * Disabled norms disappear completely from both geometry and list view.
 * Solid measured bars use exact proportional height (including 0 when length is 0) above a separate baseline pad.
 * Translucent blocks (norms, other pieces) use fixed structural height.
 */
export function LayerPlan3D({
  W,
  ops,
  selected,
  onSelect,
}: {
  W: Walk;
  ops: LayerOp[];
  selected: string;
  onSelect: (term: string) => void;
}) {
  const c = useColors();
  const stream = W.ins?.stream ?? null;
  const { flow } = W.j;

  // Earlier pieces feeding Attention: zero on one-piece prompts (no imaginary connections!)
  const sampleEarlier = useMemo(() => {
    if (!W.has.several) return [];
    const vis = W.pieces.filter((p) => p.i !== W.pos);
    const pool = vis.length ? vis : flow.tokens.slice(0, W.pos).map((t) => ({ i: t.i, label: cleanWord(t.text) }));
    return pool.slice(-3);
  }, [W.has.several, W.pieces, W.pos, flow.tokens]);

  const zMain = -1.65;
  const zBranch = 0.25;
  const zPeers = 2.05;
  const maxBarH = 1.35;

  // Lay out X cleanly across whichever operations are enabled (disabled norms take zero space).
  const firstHalf = ops.filter((o) => o.kind === "norm1" || o.kind === "attn");
  const secondHalf = ops.filter((o) => o.kind === "norm2" || o.kind === "mlp");
  const add1 = ops.find((o) => o.kind === "add1");
  const add2 = ops.find((o) => o.kind === "add2");

  const peakNorm = stream
    ? Math.max(stream.pre.norm, stream.attn.norm, stream.mid.norm, stream.mlp.norm, stream.post.norm, 0)
    : 1;

  const nodes = useMemo(() => {
    type Placed = {
      id: string;
      term?: string;
      label: string;
      x: number;
      z: number;
      h: number;
      structural: boolean;
      kind: "in" | "mid" | "out" | "norm1" | "attn" | "add1" | "norm2" | "mlp" | "add2";
      normVal: number | null;
      angleDeg?: number | null;
      role: string;
      detail: string;
    };
    const normH = (v: number | null | undefined, fallback: number) => {
      if (!stream || typeof v !== "number" || !Number.isFinite(v)) return fallback;
      if (peakNorm <= 0 || v <= 0) return 0;
      return (v / peakNorm) * maxBarH;
    };

    const seq: Placed[] = [];
    let cursor = 0;
    const push = (item: Omit<Placed, "x">, gap = 1.35) => {
      cursor += gap;
      seq.push({ ...item, x: cursor });
    };

    seq.push({
      id: "in",
      label: "Notes in",
      x: 0,
      z: zMain,
      h: normH(stream?.pre.norm, 0.7),
      structural: !stream,
      kind: "in",
      normVal: stream?.pre.norm ?? null,
      role: stream ? "Incoming notes" : "Preserved stream",
      detail: stream ? "Main line · exact proportional height (L2 length)" : "Main line · structural height",
    });

    for (const op of firstHalf) {
      if (op.kind === "norm1") {
        push({
          id: op.term,
          term: op.term,
          label: "Level 1 (Norm)",
          z: zBranch,
          h: 0.42,
          structural: true,
          kind: "norm1",
          normVal: W.ins?.norm1.after ?? null,
          role: "Structural block · local copy",
          detail: "Fixed structural height (not scaled to size)",
        }, 1.2);
      } else {
        push({
          id: op.term,
          term: op.term,
          label: "Attention",
          z: zBranch,
          h: normH(stream?.attn.norm, 0.92),
          structural: !stream,
          kind: "attn",
          normVal: stream?.attn.norm ?? null,
          angleDeg: stream?.attn.angle_deg ?? null,
          role: W.has.several ? "Cross-token update" : "Self-only update",
          detail: stream
            ? `${W.has.several ? "Reads other tokens" : "Reads itself only"} · exact proportional height (L2 length)`
            : W.has.several ? "Cross-token branch · structural height" : "Self-only branch · structural height",
        }, 1.45);
      }
    }

    if (add1) {
      push({
        id: add1.term,
        term: add1.term,
        label: "+ Add 1 (Mid notes)",
        z: zMain,
        h: normH(stream?.mid.norm, 0.78),
        structural: !stream,
        kind: "add1",
        normVal: stream?.mid.norm ?? null,
        role: "Notes after Add 1",
        detail: stream ? "Main line · exact proportional height (L2 length)" : "Main line · structural height",
      }, 1.35);
    }

    for (const op of secondHalf) {
      if (op.kind === "norm2") {
        push({
          id: op.term,
          term: op.term,
          label: "Level 2 (Norm)",
          z: zBranch,
          h: 0.42,
          structural: true,
          kind: "norm2",
          normVal: W.ins?.mlp.norm.after ?? null,
          role: "Structural block · local copy",
          detail: "Fixed structural height (not scaled to size)",
        }, 1.25);
      } else {
        push({
          id: op.term,
          term: op.term,
          label: "MLP",
          z: zBranch,
          h: normH(stream?.mlp.norm, 0.92),
          structural: !stream,
          kind: "mlp",
          normVal: stream?.mlp.norm ?? null,
          angleDeg: stream?.mlp.angle_deg ?? null,
          role: "Local-only update",
          detail: stream ? "Stays local · exact proportional height (L2 length)" : "Branch (stays local) · structural height",
        }, 1.45);
      }
    }

    if (add2) {
      push({
        id: add2.term,
        term: add2.term,
        label: "+ Add 2 (Out notes)",
        z: zMain,
        h: normH(stream?.post.norm, 0.85),
        structural: !stream,
        kind: "add2",
        normVal: stream?.post.norm ?? null,
        role: "Notes after Add 2",
        detail: stream ? "Main line · exact proportional height (L2 length)" : "Main line · structural height",
      }, 1.35);
    }

    push({
      id: "out",
      label: "Notes out",
      z: zMain,
      h: normH(stream?.post.norm, 0.85),
      structural: !stream,
      kind: "out",
      normVal: stream?.post.norm ?? null,
      role: "Sent to next layer",
      detail: stream ? "Main line · exact proportional height (L2 length)" : "Main line · structural height",
    }, 1.15);

    const midX = cursor / 2;
    return seq.map((n) => ({ ...n, x: n.x - midX }));
  }, [firstHalf, secondHalf, add1, add2, stream, peakNorm, W.ins, W.has.several]);

  const byKind = (k: string) => nodes.find((n) => n.kind === k);
  const inNode = byKind("in")!;
  const outNode = byKind("out")!;
  const norm1Node = byKind("norm1");
  const attnNode = byKind("attn")!;
  const add1Node = byKind("add1")!;
  const norm2Node = byKind("norm2");
  const mlpNode = byKind("mlp")!;
  const add2Node = byKind("add2")!;

  const lanePlates: Box[] = [
    // Back lane: preserved residual stream
    {
      at: [0, -0.04, zMain],
      size: [outNode.x - inNode.x + 1.2, 0.05, 1.05],
      color: c.rowOff,
    },
    // Middle lane: active branch operations
    {
      at: [0, -0.04, zBranch],
      size: [outNode.x - inNode.x + 0.5, 0.04, 0.96],
      color: c.pale,
    },
  ];
  if (sampleEarlier.length > 0) {
    lanePlates.push({
      at: [attnNode.x, -0.04, zPeers],
      size: [Math.max(2.6, sampleEarlier.length * 1.15), 0.04, 0.82],
      color: c.rowOn,
    });
  }

  // Separate baseline pads (below y = 0, so zero-height measured bars stay clearly visible and clickable)
  const basePads: Box[] = [];
  const basePadTerms: (string | undefined)[] = [];
  const measuredBoxes: Box[] = [];
  const measuredTerms: (string | undefined)[] = [];
  const structBoxes: Box[] = [];
  const structTerms: (string | undefined)[] = [];
  const peerBoxes: Box[] = [];

  for (const n of nodes) {
    const isSel = n.term === selected;
    const isAdd = n.kind === "add1" || n.kind === "add2";
    const isMain = n.z === zMain;
    const w = n.kind === "attn" || n.kind === "mlp" ? 1.08 : isAdd ? 0.62 : n.kind.startsWith("norm") ? 0.72 : 0.64;
    const d = isMain ? 0.58 : 0.66;
    const color = isSel
      ? c.spark
      : n.kind === "attn"
        ? c.sparkDeep
        : n.kind === "mlp"
          ? c.blue
          : isMain
            ? c.blue
            : c.calm;

    if (n.structural) {
      structBoxes.push({ at: [n.x, 0, n.z], size: [w, n.h, d], color });
      structTerms.push(n.term);
    } else {
      // Thin flush marker pad strictly underneath y = 0 (never inflates measured bar height above 0)
      basePads.push({ at: [n.x, -0.025, n.z], size: [w + 0.04, 0.025, d + 0.04], color: isSel ? c.spark : c.zero });
      basePadTerms.push(n.term);
      // Only add a bar box when height > 0; zero-valued bars sit cleanly on the baseline with a flat marker.
      if (n.h > 0) {
        measuredBoxes.push({ at: [n.x, 0, n.z], size: [w, n.h, d], color });
        measuredTerms.push(n.term);
      }
    }
  }

  const peerPositions: { i: number; x: number; label: string }[] = sampleEarlier.map((p, idx) => ({
    i: p.i,
    x: attnNode.x + (idx - (sampleEarlier.length - 1) / 2) * 0.96,
    label: shortTag(flow.tokens[p.i]?.text ?? p.label, p.i, 9),
  }));
  for (const p of peerPositions) {
    peerBoxes.push({
      at: [p.x, 0, zPeers],
      size: [0.56, 0.42, 0.46],
      color: c.calm,
    });
  }

  const isAttnSel = selected === "Attention";
  const isMlpSel = selected === "MLP";
  const isAdd1Sel = selected === "First addition";
  const isAdd2Sel = selected === "Second addition";

  const hasStructBlocks = structBoxes.length > 0 || peerBoxes.length > 0;
  const legend: LegendItem[] = [
    {
      color: c.blue,
      label: stream ? "The notes, and what the MLP adds" : "Preserved notes (rail) & local MLP (structural)",
      shape: "bar",
    },
    {
      color: c.spark,
      label: stream
        ? W.has.several ? "What attention adds, or the step you chose" : "What attention adds from itself, or the step you chose"
        : W.has.several ? "Attention / selected (structural)" : "Attention self / selected (structural)",
      shape: "bar",
    },
    ...(hasStructBlocks && stream
      ? [{ color: c.calm, label: "Levelling and other tokens (height has no meaning)", shape: "bar" as const }]
      : []),
    ...(W.has.several
      ? [{ color: c.spark, label: "Other tokens come in", shape: "line" as const }]
      : []),
    { color: c.blue, label: "The two additions", shape: "dot" },
  ];

  const list: ListRow[] = nodes.map((n) => {
    const angleText =
      n.angleDeg != null
        ? ` · ${fmtSigned(n.angleDeg, 1)}° from ${n.kind === "attn" ? "incoming" : "mid"} notes`
        : "";
    const val = n.normVal !== null
      ? n.structural
        ? `${n.role} · after-norm L2 ${fmtSigned(n.normVal, 3)}`
        : `${n.role} · L2 ${fmtSigned(n.normVal, 3)}${angleText}`
      : n.role;
    return {
      name: n.label,
      value: val,
      on: n.term === selected,
      detail: n.detail,
    };
  });

  const firstBranchStart = norm1Node ?? attnNode;
  const secondBranchStart = norm2Node ?? mlpNode;
  const hasZeroBar = Boolean(stream && nodes.some((n) => !n.structural && n.h === 0));

  return (
    <div className="wp-scene-wrap wp-plan-3d">
      <div className="wp-scene-badges">
        <span className="wp-badge struct">A diagram of one layer</span>
        <span className="wp-badge own">
          {stream ? `Height of solid blocks: measured size, 0 to ${fmtSigned(peakNorm, 2)}` : `Layer ${W.layer} blueprint`}
        </span>
      </div>
      <Scene
        label={`Exploded 3D diagram of one layer showing two residual additions, ${W.has.several ? "attention reading earlier tokens" : "attention reading only itself"}, and MLP staying local.`}
        from={[2.2, 5.2, 10.2]}
        look={[0, 0.35, 0.15]}
        fov={35}
        legend={legend}
        listHead={["Step", "Role · L2 length"]}
        list={list}
        onSelectRow={(idx) => {
          const term = nodes[idx]?.term;
          if (term) onSelect(term);
        }}
        hint="Click any block or marker, or drag to turn"
        note={
          <>
            Depth separates <b>kept notes</b> (back line) from <b>work steps</b> (middle)
            {W.has.several
              ? <> and <b>other tokens</b> (front, entering only at Attention).</>
              : <> — with 1 token there are no other tokens to cross over.</>}{" "}
            {stream ? (
              <>
                Solid bar height is exactly proportional to list size (0 to {fmtSigned(peakNorm, 2)}
                {hasZeroBar ? "; zero values rest flat on their baseline marker" : ""}).{" "}
                {hasStructBlocks && <>Faded blocks (norms{peerBoxes.length > 0 ? ", other tokens" : ""}) are fixed-height stand-ins.</>}
              </>
            ) : (
              "All blocks use fixed structural height while layer measurements load."
            )}
            {!norm1Node && !norm2Node && " Norms are disabled and omitted."}
          </>
        }
      >
        <Boxes items={lanePlates} opacity={0.42} />
        {basePads.length > 0 && (
          <Boxes
            items={basePads}
            opacity={0.7}
            onClickIndex={(inst) => {
              const term = basePadTerms[inst];
              if (term) onSelect(term);
            }}
          />
        )}
        {measuredBoxes.length > 0 && (
          <Boxes
            items={measuredBoxes}
            onClickIndex={(inst) => {
              const term = measuredTerms[inst];
              if (term) onSelect(term);
            }}
          />
        )}
        {structBoxes.length > 0 && (
          <Boxes
            items={structBoxes}
            opacity={0.58}
            onClickIndex={(inst) => {
              const term = structTerms[inst];
              if (term) onSelect(term);
            }}
          />
        )}
        {peerBoxes.length > 0 && <Boxes items={peerBoxes} opacity={0.52} />}

        {/* Clickable baseline dot markers for zero-height measured bars */}
        {nodes.map((n) =>
          !n.structural && n.h === 0 ? (
            <Dot
              key={`zero-${n.id}`}
              at={[n.x, 0.04, n.z]}
              r={n.term === selected ? 0.14 : 0.1}
              color={n.term === selected ? c.spark : c.zero}
              onClick={n.term ? () => onSelect(n.term!) : undefined}
            />
          ) : null,
        )}

        {/* Continuous straight residual rail (never overwritten!) */}
        <Arrow from={[inNode.x + 0.34, 0.22, zMain]} to={[add1Node.x - 0.32, 0.22, zMain]} color={c.blue} width={3.6} head={0.18} />
        <Arrow from={[add1Node.x + 0.32, 0.22, zMain]} to={[add2Node.x - 0.32, 0.22, zMain]} color={c.blue} width={3.6} head={0.18} />
        <Arrow from={[add2Node.x + 0.32, 0.22, zMain]} to={[outNode.x - 0.34, 0.22, zMain]} color={c.blue} width={3.6} head={0.18} />

        {/* Residual addition junction spheres */}
        <Dot
          at={[add1Node.x, add1Node.h + 0.14, zMain]}
          r={isAdd1Sel ? 0.22 : 0.16}
          color={isAdd1Sel ? c.spark : c.blue}
          onClick={() => onSelect("First addition")}
        />
        <Dot
          at={[add2Node.x, add2Node.h + 0.14, zMain]}
          r={isAdd2Sel ? 0.22 : 0.16}
          color={isAdd2Sel ? c.spark : c.blue}
          onClick={() => onSelect("Second addition")}
        />

        {/* Branch 1: fork from main stream -> [Norm 1] -> Attention -> + Add 1 */}
        <Arrow from={[inNode.x + 0.12, 0.22, zMain + 0.3]} to={[firstBranchStart.x - 0.25, 0.22, zBranch - 0.34]} color={c.calm} width={2.2} head={0.15} />
        {norm1Node && (
          <Arrow from={[norm1Node.x + 0.38, 0.22, zBranch]} to={[attnNode.x - 0.56, 0.22, zBranch]} color={selected === "First norm" ? c.spark : c.calm} width={2.2} head={0.15} />
        )}
        <Arrow from={[attnNode.x + 0.45, 0.26, zBranch - 0.34]} to={[add1Node.x - 0.16, 0.28, zMain + 0.3]} color={isAttnSel || isAdd1Sel ? c.spark : c.sparkDeep} width={3} head={0.18} />

        {/* Branch 2: fork from Mid (Add 1) -> [Norm 2] -> MLP -> + Add 2 */}
        <Arrow from={[add1Node.x + 0.12, 0.22, zMain + 0.3]} to={[secondBranchStart.x - 0.25, 0.22, zBranch - 0.34]} color={c.calm} width={2.2} head={0.15} />
        {norm2Node && (
          <Arrow from={[norm2Node.x + 0.38, 0.22, zBranch]} to={[mlpNode.x - 0.56, 0.22, zBranch]} color={selected === "Second norm" ? c.spark : c.calm} width={2.2} head={0.15} />
        )}
        <Arrow from={[mlpNode.x + 0.45, 0.26, zBranch - 0.34]} to={[add2Node.x - 0.16, 0.28, zMain + 0.3]} color={isMlpSel || isAdd2Sel ? c.spark : c.blue} width={3} head={0.18} />

        {/* Cross-piece arrows into Attention ONLY when W.has.several */}
        {peerPositions.map((p) => (
          <Fragment key={p.i}>
            <Line
              points={arcPoints([p.x, 0.44, zPeers - 0.2], [attnNode.x + (p.x - attnNode.x) * 0.22, 0.58, zBranch + 0.32], 0.42)}
              color={isAttnSel ? c.spark : c.sparkDeep}
              lineWidth={isAttnSel ? 3 : 2}
            />
            <Dot at={[p.x, 0.44, zPeers]} r={0.09} color={c.spark} />
            <Tag at={[p.x, -0.26, zPeers + 0.28]} tone="dim">{p.label}</Tag>
          </Fragment>
        ))}

        {/* Self-only loop on Attention when single piece */}
        {!W.has.several && (
          <Line
            points={Array.from({ length: 21 }, (_, idx) => {
              const a = (idx / 20) * Math.PI * 1.65 - 0.4;
              return [attnNode.x + Math.cos(a) * 0.42, attnNode.h + 0.36 + Math.sin(a) * 0.26, zBranch + 0.18] as V3;
            })}
            color={c.spark}
            lineWidth={2.4}
          />
        )}

        {/* Local-only marker on MLP */}
        <Line
          points={[
            [mlpNode.x, mlpNode.h + 0.05, zBranch],
            [mlpNode.x, mlpNode.h + 0.48, zBranch],
          ]}
          color={isMlpSel ? c.spark : c.blue}
          lineWidth={2}
          dashed
          dashSize={0.09}
          gapSize={0.07}
        />

        {/* Clear lane & operation tags */}
        <Tag at={[inNode.x - 0.3, inNode.h + 0.36, zMain]} tone="own">Preserved notes</Tag>
        <Tag at={[outNode.x + 0.2, outNode.h + 0.36, zMain]} tone="dim">Notes out</Tag>
        <Tag at={[add1Node.x, add1Node.h + 0.54, zMain]} tone={isAdd1Sel ? "hot" : "big"}>+ Add 1</Tag>
        <Tag at={[add2Node.x, add2Node.h + 0.54, zMain]} tone={isAdd2Sel ? "hot" : "big"}>+ Add 2</Tag>
        {norm1Node && (
          <Tag at={[norm1Node.x, norm1Node.h + 0.38, zBranch]} tone={selected === "First norm" ? "hot" : "dim"}>
            Level 1
          </Tag>
        )}
        <Tag at={[attnNode.x, attnNode.h + 0.58, zBranch]} tone={isAttnSel ? "hot" : "big"}>
          {W.has.several ? "Attention · crosses" : "Attention · self"}
        </Tag>
        {norm2Node && (
          <Tag at={[norm2Node.x, norm2Node.h + 0.38, zBranch]} tone={selected === "Second norm" ? "hot" : "dim"}>
            Level 2
          </Tag>
        )}
        <Tag at={[mlpNode.x, mlpNode.h + 0.62, zBranch]} tone={isMlpSel ? "hot" : "own"}>
          MLP · local
        </Tag>
        {peerPositions.length > 0 && (
          <Tag at={[attnNode.x, 0.72, zPeers + 0.45]} tone="hot">Other tokens</Tag>
        )}
      </Scene>
    </div>
  );
}
