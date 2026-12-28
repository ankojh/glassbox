import { useMemo } from "react";
import { vis } from "../lib/color";

export type AttendItem = { i: number; text: string; w: number; known?: boolean };

const SVG_W = 680;
const SVG_H = 156;
const BASE_Y = 104;
const PAD_X = 64;

/** Human-readable token label for beam diagrams: omit leading/trailing space dot. */
function beamLabel(text: string): string {
  if (/^ +$/.test(text)) return text.length === 1 ? "space" : `${text.length} spaces`;
  const bare = text.replace(/^ +| +$/g, "");
  return vis(bare.length > 0 ? bare : text);
}

export function AttentionBeams({
  attends,
  lastPos,
  lastText,
}: {
  attends: AttendItem[];
  lastPos: number;
  lastText: string;
}) {
  const { nodes, arcs, mobileTargets } = useMemo(() => {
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

    // Max arc peak <= 70% of SVG height, capped so top arc keeps >= 12px clearance.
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

    const mobileTargets = nodes.filter((nd) => nd.w > 0 && nd.known !== false).sort((a, b) => b.w - a.w);
    return { nodes, arcs, mobileTargets };
  }, [attends, lastPos, lastText]);

  const maxMobileW = Math.max(...mobileTargets.map((t) => t.w), 1e-6);

  return (
    <div className="beams-wrap">
      <svg
        className="beams"
        viewBox={`0 0 ${SVG_W} ${SVG_H}`}
        role="img"
        aria-label={`Attention from “${beamLabel(lastText)}” to earlier tokens`}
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
            <title>{`${beamLabel(a.tgt.text)}: ${Math.round(a.tgt.w * 100)}%`}</title>
          </path>
        ))}
        {nodes.map((nd) => {
          const label = beamLabel(nd.text);
          const short = label.length > 12 ? `${label.slice(0, 11)}…` : label;
          const pctLabel = nd.known === false ? "" : `${Math.round(nd.w * 100)}%`;
          return (
            <g key={nd.i}>
              <title>{`#${nd.i} ${label}${nd.known === false ? " (weight not included in top five)" : ` (${pctLabel})`}`}</title>
              <text x={nd.x} y={126} textAnchor="middle">
                {short}
              </text>
              <text data-weight-for={nd.i} className="w" x={nd.x} y={146} textAnchor="middle">
                {pctLabel}
              </text>
            </g>
          );
        })}
      </svg>

      {/* Readable compact bar list on narrow mobile screens where a 680px arc SVG would shrink labels below 12px */}
      <div className="beams-list" role="list" aria-label={`Top tokens attended by “${beamLabel(lastText)}”`}>
        {mobileTargets.map((tgt) => {
          const tokText = `${beamLabel(tgt.text)}${tgt.i === lastPos ? " (itself)" : ""}`;
          return (
            <div key={tgt.i} className="beams-list-row" role="listitem">
              <span className="beams-list-tok" title={`#${tgt.i} ${tokText}`}>
                {tokText}
              </span>
              <span className="beams-list-track" aria-hidden="true">
                <i style={{ width: `${Math.max(3, (tgt.w / maxMobileW) * 100)}%` }} />
              </span>
              <span className="beams-list-pct num">{Math.round(tgt.w * 100)}%</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
