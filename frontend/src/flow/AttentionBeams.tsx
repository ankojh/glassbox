import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import { vis } from "../lib/color";
import { useReducedMotion } from "../lib/motion";

export type AttendItem = { i: number; text: string; w: number; known?: boolean };

const SVG_W = 680;
const SVG_H = 148;
const BASE_Y = 100;
const PAD_X = 60;

/** Approximate cubic Bezier arc length via 24-segment chord sum. */
function cubicLength(
  x0: number,
  y0: number,
  cx1: number,
  cy1: number,
  cx2: number,
  cy2: number,
  x3: number,
  y3: number,
): number {
  const N = 24;
  let len = 0;
  let px = x0;
  let py = y0;
  for (let s = 1; s <= N; s++) {
    const t = s / N;
    const u = 1 - t;
    const nx = u * u * u * x0 + 3 * u * u * t * cx1 + 3 * u * t * t * cx2 + t * t * t * x3;
    const ny = u * u * u * y0 + 3 * u * u * t * cy1 + 3 * u * t * t * cy2 + t * t * t * y3;
    len += Math.hypot(nx - px, ny - py);
    px = nx;
    py = ny;
  }
  return Math.ceil(len);
}

export function AttentionBeams({
  attends,
  lastPos,
  lastText,
  layerKey,
  isTimelineActive,
  teaching = false,
  teachingScale = 1,
}: {
  attends: AttendItem[];
  lastPos: number;
  lastText: string;
  layerKey: number;
  isTimelineActive: boolean;
  teaching?: boolean;
  teachingScale?: number;
}) {
  const reduced = useReducedMotion();
  const svgRef = useRef<SVGSVGElement>(null);
  const prevLayerRef = useRef<number>(layerKey);

  // Trigger a clean one-shot draw when switching layers interactively (not during timeline),
  // then strip the animation class so document.getAnimations() stays empty at rest.
  useEffect(() => {
    const changed = prevLayerRef.current !== layerKey;
    prevLayerRef.current = layerKey;
    if (!changed || isTimelineActive || reduced) return;
    const svg = svgRef.current;
    if (!svg) return;
    svg.classList.remove("beams-enter");
    void svg.getBoundingClientRect();
    svg.classList.add("beams-enter");
    const timer = window.setTimeout(() => {
      svg.classList.remove("beams-enter");
    }, 1300);
    return () => {
      window.clearTimeout(timer);
      svg.classList.remove("beams-enter");
    };
  }, [layerKey, isTimelineActive, reduced]);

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
    // Strongest first for 120ms stagger order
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
      const len = cubicLength(srcNode.x, BASE_Y, srcNode.x, cy, tgt.x, cy, tgt.x, BASE_Y);
      const sw = 1.6 + Math.min(1, tgt.w) * 10;
      const op = 0.3 + Math.min(1, tgt.w) * 0.65;
      return {
        key: `${tgt.i}-${rank}`,
        rank,
        d,
        len,
        sw,
        op,
        tgt,
      };
    });

    return { nodes, arcs };
  }, [attends, lastPos, lastText]);

  useLayoutEffect(() => {
    if (!teaching || reduced || !svgRef.current) return;
    const svg = svgRef.current,
      animations: Animation[] = [],
      dots: SVGCircleElement[] = [];
    svg.querySelectorAll<SVGPathElement>(".beam").forEach((path, rank) => {
      const len = path.getTotalLength();
      const draw = path.animate([{ strokeDashoffset: len }, { strokeDashoffset: 0 }], {
        duration: 400 * teachingScale,
        delay: rank * 400 * teachingScale,
        fill: "backwards",
      });
      animations.push(draw);
      draw.onfinish = () => draw.cancel();
      const arc = arcs[rank];
      const label = svg.querySelector(`[data-weight-for="${arc.tgt.i}"]`);
      if (label) {
        const reveal = label.animate([{ opacity: 0 }, { opacity: 1 }], {
          duration: 400 * teachingScale,
          delay: rank * 400 * teachingScale,
          fill: "backwards",
        });
        animations.push(reveal);
        reveal.onfinish = () => reveal.cancel();
      }

      const count = Math.max(1, Math.ceil(arc.tgt.w * 6));
      for (let j = 0; j < count; j++) {
        const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        dot.setAttribute("r", "3");
        dot.setAttribute("fill", "var(--accent)");
        dot.classList.add("information-dot");
        svg.append(dot);
        dots.push(dot);
        const frames = Array.from({ length: 25 }, (_, k) => {
          const pt = path.getPointAtLength(len * (1 - k / 24));
          return {
            transform: `translate(${pt.x}px,${pt.y}px)`,
            opacity: k === 0 || k === 24 ? 0 : 1,
          };
        });
        const a = dot.animate(frames, {
          duration: 900 * teachingScale,
          delay: (arcs.length * 400 + rank * 100 + j * 100) * teachingScale,
        });
        animations.push(a);
        a.onfinish = () => {
          a.cancel();
          dot.remove();
        };
      }
    });
    return () => {
      animations.forEach((a) => a.cancel());
      dots.forEach((d) => d.remove());
    };
  }, [teaching, teachingScale, reduced, arcs]);

  return (
    <svg
      ref={svgRef}
      className="beams"
      viewBox={`0 0 ${SVG_W} ${SVG_H}`}
      role="img"
      aria-label={`Attention from “${vis(lastText)}” to earlier tokens`}
    >
      {arcs.map((a) => (
        <path
          key={a.key}
          className="beam anim"
          d={a.d}
          strokeDasharray={a.len}
          style={
            {
              "--i": a.rank,
              "--len": a.len,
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
          <g
            key={nd.i}
            style={teaching ? { opacity: nd.i === lastPos ? 1 : 0.4 + 0.6 * nd.w } : undefined}
          >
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
