import { useMemo } from "react";
import { vis } from "../lib/color";

export type AttendItem = { i: number; text: string; w: number; known?: boolean };

const SVG_W = 680;
const SVG_H = 148;
const BASE_Y = 100;
const PAD_X = 60;

export function AttentionBeams({
  attends,
  lastPos,
  lastText,
}: {
  attends: AttendItem[];
  lastPos: number;
  lastText: string;
}) {
  const { nodes, arcs } = useMemo(() => {
    // Take top-5 targets and ensure lastPos (the query token) is included on the right.
    const byIdx = new Map<number, AttendItem>();
    for (const a of [...attends]
      .filter((a) => a.i !== lastPos)
      .sort((a, b) => b.w - a.w)
      .slice(0, 5)) {
      byIdx.set(a.i, a);
    }
    if (!byIdx.has(lastPos)) {
      byIdx.set(
        lastPos,
        attends.find((a) => a.i === lastPos) ?? { i: lastPos, text: lastText, w: 0, known: false },
      );
    }
    const sorted = Array.from(byIdx.values()).sort((a, b) => a.i - b.i);
    const n = sorted.length;
    const span = SVG_W - PAD_X * 2;
    const nodes = sorted.map((item, k) => ({
      ...item,
      x: n === 1 ? SVG_W / 2 : PAD_X + (k / (n - 1)) * span,
    }));

    const srcNode = nodes.find((nd) => nd.i === lastPos) ?? nodes[nodes.length - 1];
    const targets = nodes.filter((nd) => nd.i !== srcNode.i && nd.w > 0);
    // Show the strongest targets first.
    targets.sort((a, b) => b.w - a.w);

    const maxDist = Math.max(...targets.map((t) => Math.abs(srcNode.x - t.x)), 1);

    // Max arc peak <= 70% of SVG height (0.70 * 148 = 103.6px), capped at 88px so
    // base(100) - peak(88) = 12px margin above top edge even with 10px stroke.
    const maxPeak = Math.min(SVG_H * 0.7, BASE_Y - 12);

    const arcs = targets.map((tgt, rank) => {
      const dist = Math.abs(srcNode.x - tgt.x);
      const peak = Math.min(maxPeak, 24 + (dist / maxDist) * (maxPeak - 24));
      const cy = BASE_Y - peak / 0.75;
      const d = `M${srcNode.x.toFixed(1)},${BASE_Y} C${srcNode.x.toFixed(1)},${cy.toFixed(1)} ${tgt.x.toFixed(1)},${cy.toFixed(1)} ${tgt.x.toFixed(1)},${BASE_Y}`;
      const sw = 1.6 + Math.min(1, tgt.w) * 10;
      const op = 0.3 + Math.min(1, tgt.w) * 0.65;
      return {
        key: `${tgt.i}-${rank}`,
        d,
        sw,
        op,
        tgt,
      };
    });

    return { nodes, arcs };
  }, [attends, lastPos, lastText]);

  return (
    <svg
      className="beams"
      viewBox={`0 0 ${SVG_W} ${SVG_H}`}
      role="img"
      aria-label={`Attention from “${vis(lastText)}” to earlier tokens`}
    >
      {arcs.map((a) => (
        <path
          key={a.key}
          className="beam"
          d={a.d}
          style={
            {
              strokeWidth: a.sw.toFixed(1),
              strokeOpacity: a.op.toFixed(2),
            } as React.CSSProperties
          }
        >
          <title>{`${vis(a.tgt.text)}: ${Math.round(a.tgt.w * 100)}%`}</title>
        </path>
      ))}
      {nodes.map((nd) => {
        const label = vis(nd.text);
        const short = label.length > 11 ? `${label.slice(0, 10)}…` : label;
        const pctLabel = nd.known === false ? "" : `${Math.round(nd.w * 100)}%`;
        return (
          <g key={nd.i}>
            <title>{`#${nd.i} ${label}${nd.known === false ? " (weight not included in top five)" : ` (${pctLabel})`}`}</title>
            <text x={nd.x} y={122} textAnchor="middle">
              {short}
            </text>
            <text data-weight-for={nd.i} className="w" x={nd.x} y={140} textAnchor="middle">
              {pctLabel}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
