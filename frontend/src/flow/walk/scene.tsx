import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Line, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { useLab } from "../../store";
import { boxPlacement, cameraBackoff, fmtSigned, groupVector, sharedAbsScale } from "./math";

/* The pictures in three dimensions. Every length, height and place in them is a real value; the text beside each says which. */

const PALETTE = {
  light: {
    ink: "#1d1d1f",
    mute: "#636368",
    blue: "#0a6cdb",
    spark: "#db791d",
    sparkDeep: "#a95308",
    calm: "#9aa9c4",
    pale: "#dfe6f3",
    minus: "#6b8ec8",
    glass: "#8fa9dd",
    zero: "#768299",
    rowOn: "#ffe5bd",
    rowOff: "#e9eef7",
    light: 1.5,
  },
  dark: {
    ink: "#f5f5f7",
    mute: "#a1a1a6",
    blue: "#3f9bff",
    spark: "#f0a94a",
    sparkDeep: "#c97b1e",
    calm: "#5d6f94",
    pale: "#2a3347",
    minus: "#5f86c9",
    glass: "#6f8fd0",
    zero: "#7f8da8",
    rowOn: "#4e3920",
    rowOff: "#1c2434",
    light: 1.15,
  },
};
export type Colors = typeof PALETTE.light;
export const useColors = (): Colors => PALETTE[useLab((s) => s.theme)] ?? PALETTE.light;
const calm = () =>
  typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
export type V3 = [number, number, number];

export type LegendItem = { color: string; label: string; shape?: "bar" | "dot" | "line" | "hollow" };

let colorProbe: HTMLSpanElement | null = null;
let colorCtx: CanvasRenderingContext2D | null = null;
/**
 * Resolve CSS custom properties (`var(--...)`), `light-dark(...)`, or `color-mix(...)`
 * into a concrete `#rrggbb` / `rgb(...)` string that Three.js `THREE.Color` can parse.
 */
function resolveColor(input: string, contextEl?: Element | null, fallback = "#0a6cdb"): string {
  const raw = input.trim();
  if (!raw) return fallback;
  if (!/var\(|light-dark\(|color-mix\(|oklch\(|oklab\(|color\(/i.test(raw)) return raw;
  if (typeof document === "undefined") return fallback;
  try {
    if (!colorProbe) {
      colorProbe = document.createElement("span");
      colorProbe.style.cssText = "position:fixed;width:0;height:0;overflow:hidden;visibility:hidden;pointer-events:none;";
    }
    const host = contextEl ?? document.querySelector(".w-root") ?? document.documentElement;
    if (colorProbe.parentElement !== host) host.appendChild(colorProbe);
    colorProbe.style.color = "";
    colorProbe.style.color = raw;
    const computed = getComputedStyle(colorProbe).color;
    if (/^rgb\(\s*\d+,\s*\d+,\s*\d+\s*\)$/i.test(computed)) return computed;
    if (!colorCtx) {
      const cv = document.createElement("canvas");
      cv.width = 1;
      cv.height = 1;
      colorCtx = cv.getContext("2d", { willReadFrequently: true });
    }
    if (colorCtx && computed) {
      colorCtx.clearRect(0, 0, 1, 1);
      colorCtx.fillStyle = computed;
      colorCtx.fillRect(0, 0, 1, 1);
      const [r, g, b] = colorCtx.getImageData(0, 0, 1, 1).data;
      return `rgb(${r}, ${g}, ${b})`;
    }
    return computed || fallback;
  } catch {
    return fallback;
  }
}

let webgl: boolean | null = null;
function has3D() {
  if (typeof document !== "undefined" && document.documentElement.dataset.forceNo3d === "1") return false;
  if (webgl !== null) return webgl;
  try {
    const gl = document.createElement("canvas").getContext("webgl2");
    gl?.getExtension("WEBGL_lose_context")?.loseContext();
    webgl = !!gl;
  } catch {
    webgl = false;
  }
  return webgl;
}

class Guard extends React.Component<{ onFail: () => void; children: React.ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  componentDidCatch() {
    this.props.onFail();
  }
  render() {
    return this.state.failed ? null : this.props.children;
  }
}

export type ListRow = { name: string; value: string; on?: boolean; detail?: string };
type OrbitStep = { seq: number; dAz: number; dEl: number };

/**
 * A 3D picture the reader can turn. It never takes over scrolling, supports keyboard orbit
 * and Reset view even after resizing, and keeps one main view visible at a time (3D or list).
 */
export function Scene({
  label,
  list,
  listHead,
  from,
  look = [0, 0, 0],
  fov = 34,
  hint = "Drag or use arrows to turn",
  legend,
  note,
  onSelectRow,
  children,
}: {
  label: string;
  list: ListRow[];
  listHead: [string, string];
  from: V3;
  look?: V3;
  fov?: number;
  hint?: string;
  legend?: LegendItem[];
  note?: React.ReactNode;
  /** Optional click/Enter action when inspecting rows in the accessible list fallback. */
  onSelectRow?: (index: number) => void;
  children: React.ReactNode;
}) {
  const [ok, setOk] = useState(has3D);
  const [asList, setAsList] = useState(false);
  const [resetSeq, setResetSeq] = useState(0);
  const [orbitStep, setOrbitStep] = useState<OrbitStep>({ seq: 0, dAz: 0, dEl: 0 });
  const [status, setStatus] = useState("");
  const flat = !ok || asList;

  const doReset = useCallback(() => {
    setResetSeq((n) => n + 1);
    setStatus("View reset to starting angle.");
  }, []);

  const nudge = useCallback((dAz: number, dEl: number, dir: string) => {
    setOrbitStep((s) => ({ seq: s.seq + 1, dAz, dEl }));
    setStatus(`Turned view ${dir}.`);
  }, []);

  const onCanvasKey = useCallback(
    (e: React.KeyboardEvent) => {
      if (flat) return;
      if (e.altKey || e.metaKey || e.ctrlKey) return;
      if (e.key === "ArrowLeft") { e.preventDefault(); nudge(0.24, 0, "left"); }
      else if (e.key === "ArrowRight") { e.preventDefault(); nudge(-0.24, 0, "right"); }
      else if (e.key === "ArrowUp") { e.preventDefault(); nudge(0, -0.18, "up"); }
      else if (e.key === "ArrowDown") { e.preventDefault(); nudge(0, 0.18, "down"); }
      else if (e.key === "r" || e.key === "R" || e.key === "Home") { e.preventDefault(); doReset(); }
    },
    [flat, nudge, doReset],
  );

  return (
    <div className="w-scene" data-3d={flat ? "list" : "on"}>
      {flat ? (
        <div className="w-scene-list" tabIndex={0} role="region" aria-label={`${label} (table view)`}>
          <table>
            <thead>
              <tr>
                <th scope="col">{listHead[0]}</th>
                <th scope="col">{listHead[1]}</th>
              </tr>
            </thead>
            <tbody>
              {list.map((r, n) => (
                <tr key={n} className={r.on ? "on" : undefined}>
                  <th scope="row">
                    {onSelectRow ? (
                      <button
                        type="button"
                        className="w-list-pick"
                        aria-pressed={!!r.on}
                        onClick={() => onSelectRow(n)}
                      >
                        {r.name}
                      </button>
                    ) : (
                      r.name
                    )}
                    {r.detail && <small className="w-list-detail">{r.detail}</small>}
                  </th>
                  <td>{r.value}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <Guard onFail={() => { setOk(false); setStatus("3D view unavailable. Showing table."); }}>
          <div
            className="w-canvas"
            role="group"
            tabIndex={0}
            aria-label={`${label}. Drag or press arrow keys to turn, R to reset view, or switch to the list.`}
            onKeyDown={onCanvasKey}
          >
            <Canvas
              dpr={[1, 2]}
              frameloop="demand"
              camera={{ position: from, fov, near: 0.1, far: 400 }}
              gl={{ antialias: true, alpha: true }}
              onCreated={({ gl }) =>
                gl.domElement.addEventListener("webglcontextlost", (e) => {
                  e.preventDefault();
                  if (gl.domElement.isConnected) {
                    setOk(false);
                    setStatus("3D graphics context was lost. Showing table.");
                  }
                })
              }
            >
              <Lights />
              <Turn from={from} look={look} resetSeq={resetSeq} orbitStep={orbitStep} />
              <Labels>{children}</Labels>
            </Canvas>
          </div>
        </Guard>
      )}
      <div className="w-scene-foot">
        <span className="w-scene-hint">{!flat ? hint : !ok ? "Showing the list (3D unavailable)" : "Table view of the same values"}</span>
        <div className="w-scene-actions">
          {!flat && (
            <>
              <div className="w-view-pad" role="group" aria-label="Turn 3D view">
                <button type="button" className="w-quiet" aria-label="Turn left" onClick={() => nudge(0.24, 0, "left")}>←</button>
                <button type="button" className="w-quiet" aria-label="Turn right" onClick={() => nudge(-0.24, 0, "right")}>→</button>
                <button type="button" className="w-quiet" aria-label="Tilt up" onClick={() => nudge(0, -0.18, "up")}>↑</button>
                <button type="button" className="w-quiet" aria-label="Tilt down" onClick={() => nudge(0, 0.18, "down")}>↓</button>
              </div>
              <button type="button" className="w-quiet w-reset-view" onClick={doReset}>Reset view</button>
            </>
          )}
          {ok && (
            <button
              type="button"
              className="w-quiet"
              aria-pressed={asList}
              onClick={() => {
                setAsList((prev) => {
                  const next = !prev;
                  setStatus(next ? "Showing values as a table." : "Showing values in 3D.");
                  return next;
                });
              }}
            >
              {asList ? "Show in 3D" : "Show as a list"}
            </button>
          )}
        </div>
      </div>
      {legend && legend.length > 0 && (
        <ul className="w-legend" aria-label="Encoding key">
          {legend.map((item, i) => (
            <li key={i}>
              <i
                className={item.shape ? `sh-${item.shape}` : "sh-bar"}
                style={item.shape === "hollow" ? { borderColor: item.color } : { background: item.color }}
                aria-hidden="true"
              />
              <span>{item.label}</span>
            </li>
          ))}
        </ul>
      )}
      {note && <p className="w-note w-scene-note">{note}</p>}
      <span className="w-sr" aria-live="polite">{status}</span>
    </div>
  );
}

function Lights() {
  const c = useColors();
  return (
    <>
      <ambientLight intensity={c.light} />
      <directionalLight position={[6, 12, 9]} intensity={1.7} />
      <directionalLight position={[-8, 4, -6]} intensity={0.5} />
    </>
  );
}

/** Turning by hand, keyboard steps, resize-aware fitting, and instant/gliding reset. */
function Turn({ from, look, resetSeq, orbitStep }: { from: V3; look: V3; resetSeq: number; orbitStep: OrbitStep }) {
  const { camera, invalidate, size } = useThree();
  const controls = useRef<any>(null);
  const goal = useRef<{ from: THREE.Vector3; look: THREE.Vector3; t: number } | null>(null);
  const first = useRef(true);
  const lastReset = useRef(resetSeq);
  const lastStep = useRef(orbitStep.seq);
  const key = [...from, ...look].join();
  const back = cameraBackoff(size.width, size.height);

  useLayoutEffect(() => {
    const to = new THREE.Vector3(...look);
    const eye = new THREE.Vector3(...from).sub(to).multiplyScalar(back).add(to);
    const forced = lastReset.current !== resetSeq;
    lastReset.current = resetSeq;
    if (first.current || forced || calm()) {
      first.current = false;
      goal.current = null;
      camera.position.copy(eye);
      camera.lookAt(to);
      if (controls.current) {
        controls.current.target.copy(to);
        controls.current.update();
      }
    } else {
      goal.current = { from: eye, look: to, t: 0 };
    }
    invalidate();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, back, resetSeq, camera, invalidate]);

  useLayoutEffect(() => {
    if (lastStep.current === orbitStep.seq) return;
    lastStep.current = orbitStep.seq;
    const c = controls.current;
    if (!c) return;
    goal.current = null;
    const offset = camera.position.clone().sub(c.target);
    const sph = new THREE.Spherical().setFromVector3(offset);
    sph.theta += orbitStep.dAz;
    sph.phi = THREE.MathUtils.clamp(sph.phi + orbitStep.dEl, 0.35, 1.75);
    offset.setFromSpherical(sph);
    camera.position.copy(c.target).add(offset);
    camera.lookAt(c.target);
    c.update();
    invalidate();
  }, [orbitStep, camera, invalidate]);

  useFrame((_, dt) => {
    const g = goal.current, c = controls.current;
    if (!g || !c) return;
    g.t += Math.min(dt, 0.05);
    const k = g.t >= 0.3 ? 1 : 1 - Math.exp(-Math.min(dt, 0.05) * 16);
    camera.position.lerp(g.from, k);
    c.target.lerp(g.look, k);
    c.update();
    if (k === 1) {
      goal.current = null;
    } else {
      invalidate();
    }
  });

  return (
    <OrbitControls
      ref={controls}
      enableDamping={false}
      enableZoom={false}
      enablePan={false}
      rotateSpeed={0.7}
      minPolarAngle={0.35}
      maxPolarAngle={1.75}
      makeDefault
      onStart={() => {
        goal.current = null;
      }}
    />
  );
}

/** 0 to 1 after a change of `when`, over a third of a second. Instant with reduced motion. */
function useRise(when: string) {
  const invalidate = useThree((s) => s.invalidate);
  const at = useRef(1), seen = useRef(when);
  if (seen.current !== when) {
    seen.current = when;
    at.current = calm() ? 1 : 0;
  }
  useEffect(() => invalidate(), [when, invalidate]);
  return {
    at,
    step: (dt: number) => {
      if (at.current < 1) {
        at.current = Math.min(1, at.current + Math.min(dt, 0.05) / 0.34);
        invalidate();
        return true;
      }
      return false;
    },
  };
}
const ease = (t: number) => 1 - (1 - t) ** 3;

export type Box = { at: V3; size: V3; color: string };
/** Many boxes in one go (instanced). They grow from their foot when the picture changes. */
export function Boxes({
  items,
  grow,
  opacity = 1,
  onClickIndex,
}: {
  items: Box[];
  grow?: string;
  opacity?: number;
  onClickIndex?: (index: number) => void;
}) {
  const theme = useLab((s) => s.theme);
  const ref = useRef<THREE.InstancedMesh>(null);
  const rise = useRise(grow ?? "");
  const { gl, invalidate } = useThree();
  const place = useCallback(
    (k: number) => {
      const mesh = ref.current;
      if (!mesh) return;
      const m = new THREE.Matrix4();
      items.forEach((b, n) => {
        const p = boxPlacement(b.at, b.size, k);
        m.makeScale(p.scale[0], p.scale[1], p.scale[2]);
        m.setPosition(p.pos[0], p.pos[1], p.pos[2]);
        mesh.setMatrixAt(n, m);
      });
      mesh.instanceMatrix.needsUpdate = true;
      mesh.computeBoundingSphere();
    },
    [items],
  );
  useLayoutEffect(() => {
    const mesh = ref.current;
    if (!mesh || items.length === 0) return;
    const color = new THREE.Color();
    const cache = new Map<string, string>();
    const host = gl.domElement.parentElement;
    items.forEach((b, n) => {
      let resolved = cache.get(b.color);
      if (!resolved) {
        resolved = resolveColor(b.color, host, PALETTE[theme]?.blue ?? "#0a6cdb");
        cache.set(b.color, resolved);
      }
      color.set(resolved);
      mesh.setColorAt(n, color);
    });
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    place(grow === undefined ? 1 : ease(rise.at.current));
    invalidate();
  }, [items, grow, theme, gl, place, invalidate, rise]);
  useFrame((_, dt) => {
    if (grow !== undefined && rise.step(dt)) place(ease(rise.at.current));
  });
  if (items.length === 0) return null;
  return (
    <instancedMesh
      key={items.length}
      ref={ref}
      args={[undefined, undefined, items.length]}
      onClick={
        onClickIndex
          ? (e) => {
              e.stopPropagation();
              if (e.delta < 5 && e.instanceId !== undefined && e.instanceId < items.length) {
                onClickIndex(e.instanceId);
              }
            }
          : undefined
      }
    >
      <boxGeometry />
      <meshStandardMaterial roughness={0.42} metalness={0.05} transparent={opacity < 1} opacity={opacity} />
    </instancedMesh>
  );
}

// Least-squares monotone solver (Pool Adjacent Violators) that keeps grouped labels
// strictly in their projected top-to-bottom order without overlapping or clipping.
function solveMonotoneY(idealTop: number[], heights: number[], gap: number, padY: number, viewH: number): number[] {
  const n = idealTop.length;
  if (n === 0) return [];
  const offsets: number[] = [0];
  for (let i = 1; i < n; i++) offsets.push(offsets[i - 1] + heights[i - 1] + gap);
  const totalH = offsets[n - 1] + heights[n - 1];
  const avail = viewH - padY * 2;
  if (totalH > avail) {
    const out: number[] = [];
    let prevBottom = -1;
    for (let i = 0; i < n; i++) {
      const y = THREE.MathUtils.clamp(idealTop[i], 0, Math.max(0, viewH - heights[i]));
      const next = prevBottom < 0 ? y : Math.max(y, prevBottom);
      out.push(Math.round(Math.min(next, Math.max(0, viewH - heights[i]))));
      prevBottom = out[i] + heights[i];
    }
    return out;
  }
  const blocks: { sum: number; count: number; start: number }[] = [];
  for (let i = 0; i < n; i++) {
    blocks.push({ sum: idealTop[i] - offsets[i], count: 1, start: i });
    while (blocks.length >= 2) {
      const b = blocks[blocks.length - 1];
      const a = blocks[blocks.length - 2];
      if (a.sum / a.count <= b.sum / b.count) break;
      a.sum += b.sum;
      a.count += b.count;
      blocks.pop();
    }
  }
  const maxU = viewH - padY - totalH;
  const out = new Array<number>(n);
  for (const b of blocks) {
    const u = THREE.MathUtils.clamp(b.sum / b.count, padY, maxU);
    for (let i = b.start; i < b.start + b.count; i++) {
      out[i] = Math.round(u + offsets[i]);
    }
  }
  return out;
}

const SVG_NS = "http://www.w3.org/2000/svg";
type LeaderEls = { halo: SVGLineElement; line: SVGLineElement; dot: SVGCircleElement };
// One pass lays out every label after the camera moves. Keep names inside
// the picture, preserve projected row order for grouped tags, draw optional
// leader lines to row-end anchors, and give highlighted words priority otherwise.
type Label = {
  node: HTMLSpanElement;
  at: THREE.Vector3;
  anchor: THREE.Vector3 | null;
  center: boolean;
  priority: number;
  order: number;
  group: string;
  leader: boolean;
  leaderColor: string;
};
const Tags = React.createContext<{ tags: Set<Label>; svg: SVGSVGElement | null; nextOrder: () => number } | null>(null);
function Labels({ children }: { children: React.ReactNode }) {
  const { gl } = useThree();
  const tags = useMemo(() => new Set<Label>(), []);
  const point = useMemo(() => new THREE.Vector3(), []);
  const anchorPt = useMemo(() => new THREE.Vector3(), []);
  const orderRef = useRef(0);
  const leadersRef = useRef<Map<Label, LeaderEls>>(new Map());
  const [svg, setSvg] = useState<SVGSVGElement | null>(null);

  useLayoutEffect(() => {
    const host = gl.domElement.parentElement;
    if (!host) return;
    const el = document.createElementNS(SVG_NS, "svg");
    el.setAttribute("class", "w-tag-leaders");
    el.setAttribute("aria-hidden", "true");
    el.style.display = "none";
    host.appendChild(el);
    setSvg(el);
    const map = leadersRef.current;
    return () => {
      map.clear();
      el.remove();
      setSvg(null);
    };
  }, [gl]);

  const ctx = useMemo(() => ({ tags, svg, nextOrder: () => orderRef.current++ }), [tags, svg]);

  useFrame(({ camera, size }) => {
    if (size.width <= 0 || size.height <= 0) return;
    camera.updateMatrixWorld();
    const placed: { x: number; y: number; w: number; h: number }[] = [];
    const leaderMap = leadersRef.current;
    const liveLeaders = new Set<Label>();
    const hasLeaderTags = [...tags].some((t) => t.leader);
    if (svg) {
      if (hasLeaderTags) {
        svg.style.display = "block";
        svg.setAttribute("viewBox", `0 0 ${size.width} ${size.height}`);
        svg.setAttribute("width", String(size.width));
        svg.setAttribute("height", String(size.height));
      } else {
        svg.style.display = "none";
      }
    }

    const hideLeader = (tag: Label) => {
      const els = leaderMap.get(tag);
      if (els) {
        els.halo.style.display = "none";
        els.line.style.display = "none";
        els.dot.style.display = "none";
      }
    };

    const drawLeader = (tag: Label, spot: { x: number; y: number }, w: number, h: number, ax: number, ay: number) => {
      if (!svg || !tag.leader) return;
      liveLeaders.add(tag);
      let els = leaderMap.get(tag);
      if (!els) {
        const halo = document.createElementNS(SVG_NS, "line");
        halo.setAttribute("class", "w-leader-halo");
        const line = document.createElementNS(SVG_NS, "line");
        line.setAttribute("class", "w-leader-line");
        const dot = document.createElementNS(SVG_NS, "circle");
        dot.setAttribute("class", "w-leader-dot");
        dot.setAttribute("r", "3.2");
        svg.appendChild(halo);
        svg.appendChild(line);
        svg.appendChild(dot);
        els = { halo, line, dot };
        leaderMap.set(tag, els);
      }
      const x1 = ax >= spot.x + w ? spot.x + w : ax <= spot.x ? spot.x : THREE.MathUtils.clamp(ax, spot.x, spot.x + w);
      const y1 = ax >= spot.x + w || ax <= spot.x ? spot.y + h / 2 : ay < spot.y + h / 2 ? spot.y : spot.y + h;
      const sx1 = x1.toFixed(1);
      const sy1 = y1.toFixed(1);
      const sax = ax.toFixed(1);
      const say = ay.toFixed(1);
      for (const l of [els.halo, els.line]) {
        l.setAttribute("x1", sx1);
        l.setAttribute("y1", sy1);
        l.setAttribute("x2", sax);
        l.setAttribute("y2", say);
        l.style.display = "";
      }
      els.line.style.stroke = tag.leaderColor;
      els.dot.setAttribute("cx", sax);
      els.dot.setAttribute("cy", say);
      els.dot.style.fill = tag.leaderColor;
      els.dot.style.display = "";
    };

    const grouped = new Map<string, Label[]>();
    const loose: Label[] = [];
    for (const tag of tags) {
      if (tag.group) {
        const list = grouped.get(tag.group);
        if (list) list.push(tag);
        else grouped.set(tag.group, [tag]);
      } else {
        loose.push(tag);
      }
    }

    // 1. Place grouped tags first so rows preserve their exact projected top-to-bottom order.
    const padX = 4;
    const padY = 4;
    for (const members of grouped.values()) {
      const visible: { tag: Label; lx: number; ax: number; ay: number; w: number; h: number }[] = [];
      for (const tag of members) {
        point.copy(tag.at).project(camera);
        anchorPt.copy(tag.anchor ?? tag.at).project(camera);
        if (point.z < -1 || point.z > 1 || anchorPt.z < -1 || anchorPt.z > 1) {
          tag.node.style.visibility = "hidden";
          hideLeader(tag);
          continue;
        }
        const rect = tag.node.getBoundingClientRect();
        const w = Math.ceil(rect.width) || tag.node.offsetWidth;
        const h = Math.ceil(rect.height) || tag.node.offsetHeight;
        visible.push({
          tag,
          lx: ((point.x + 1) * size.width) / 2,
          ax: ((anchorPt.x + 1) * size.width) / 2,
          ay: ((1 - anchorPt.y) * size.height) / 2,
          w,
          h,
        });
      }
      visible.sort((a, b) => a.ay - b.ay || a.tag.order - b.tag.order);
      const ys = solveMonotoneY(
        visible.map((v) => v.ay - v.h / 2),
        visible.map((v) => v.h),
        4,
        padY,
        size.height,
      );
      visible.forEach((v, idx) => {
        const desiredLeft =
          v.lx <= v.ax
            ? Math.min(v.ax - 12, v.lx + v.w / 2) - v.w
            : Math.max(v.ax + 12, v.lx - v.w / 2);
        const x = Math.round(THREE.MathUtils.clamp(desiredLeft, padX, Math.max(padX, size.width - padX - v.w)));
        const y = ys[idx];
        const spot = { x, y };
        v.tag.node.style.visibility = "visible";
        v.tag.node.style.transform = `translate(${x}px,${y}px)`;
        placed.push({ ...spot, w: v.w, h: v.h });
        drawLeader(v.tag, spot, v.w, v.h, v.ax, v.ay);
      });
    }

    // 2. Place remaining tags using priority-ordered collision avoidance (unchanged for non-signed scenes).
    const sorted = loose.sort((a, b) => b.priority - a.priority || a.order - b.order);
    for (const tag of sorted) {
      const { node, at, center } = tag;
      point.copy(at).project(camera);
      if (point.z < -1 || point.z > 1) {
        node.style.visibility = "hidden";
        hideLeader(tag);
        continue;
      }
      const rect = node.getBoundingClientRect();
      const w = Math.ceil(rect.width) || node.offsetWidth;
      const h = Math.ceil(rect.height) || node.offsetHeight;
      const left = ((point.x + 1) * size.width) / 2 - (center ? w / 2 : 0);
      const top = ((1 - point.y) * size.height) / 2 - (center ? h / 2 : 0);
      const x = Math.round(THREE.MathUtils.clamp(left, 0, Math.max(0, size.width - w)));
      const start = Math.round(THREE.MathUtils.clamp(top, 0, Math.max(0, size.height - h)));
      const rows = start > size.height / 2 ? [0, 1, 2, -1, 3, -2, -3] : [0, -1, -2, 1, -3, 2, 3];
      const step = Math.min(w / 2 + 6, 44);
      let spot: { x: number; y: number } | null = null;
      for (const side of [0, -step, step]) {
        const px = Math.round(x + side);
        if (px < 0 || px + w > size.width) continue;
        const row = rows.find((n) => {
          const y = start + n * (h + 2);
          return (
            y >= 0 &&
            y + h <= size.height &&
            !placed.some((p) => px < p.x + p.w + 2 && px + w + 2 > p.x && y < p.y + p.h + 1 && y + h + 1 > p.y)
          );
        });
        if (row === undefined) continue;
        spot = { x: px, y: start + row * (h + 2) };
        break;
      }
      node.style.visibility = spot ? "visible" : "hidden";
      if (!spot) {
        hideLeader(tag);
        continue;
      }
      placed.push({ ...spot, w, h });
      node.style.transform = `translate(${spot.x}px,${spot.y}px)`;
      if (tag.leader) {
        anchorPt.copy(tag.anchor ?? tag.at).project(camera);
        if (anchorPt.z >= -1 && anchorPt.z <= 1) {
          drawLeader(tag, spot, w, h, ((anchorPt.x + 1) * size.width) / 2, ((1 - anchorPt.y) * size.height) / 2);
        } else {
          hideLeader(tag);
        }
      }
    }

    for (const [tag, els] of leaderMap) {
      if (!liveLeaders.has(tag)) {
        els.halo.remove();
        els.line.remove();
        els.dot.remove();
        leaderMap.delete(tag);
      }
    }
  });
  return <Tags.Provider value={ctx}>{children}</Tags.Provider>;
}

export function Tag({
  at,
  children,
  tone = "",
  center = true,
  swatch,
  anchor,
  group = "",
  leader = false,
  leaderColor,
}: {
  at: V3;
  children: React.ReactNode;
  tone?: string;
  center?: boolean;
  swatch?: string;
  anchor?: V3;
  group?: string;
  leader?: boolean;
  leaderColor?: string;
}) {
  const ctx = React.useContext(Tags);
  const { gl, invalidate } = useThree();
  const text = React.Children.toArray(children).join("");
  const [x, y, z] = at;
  const ax = anchor?.[0];
  const ay = anchor?.[1];
  const az = anchor?.[2];
  const lineCol = leaderColor ?? swatch ?? "var(--fi-mute)";
  useLayoutEffect(() => {
    if (!ctx) return;
    const node = document.createElement("span");
    const cls = ["w-tag", tone, swatch ? "has-swatch" : ""].filter(Boolean).join(" ");
    node.className = cls;
    if (swatch) {
      const chip = document.createElement("i");
      chip.className = "w-tag-swatch";
      chip.style.background = swatch;
      chip.setAttribute("aria-hidden", "true");
      node.appendChild(chip);
      const labelEl = document.createElement("span");
      labelEl.textContent = text;
      node.appendChild(labelEl);
    } else {
      node.textContent = text;
    }
    gl.domElement.parentElement?.appendChild(node);
    const priority = tone === "hot" || tone === "big" ? 3 : tone === "own" ? 2 : tone === "dim" ? 0 : 1;
    const tag: Label = {
      node,
      at: new THREE.Vector3(x, y, z),
      anchor: ax !== undefined && ay !== undefined && az !== undefined ? new THREE.Vector3(ax, ay, az) : null,
      center,
      priority,
      order: ctx.nextOrder(),
      group,
      leader,
      leaderColor: lineCol,
    };
    ctx.tags.add(tag);
    invalidate();
    return () => {
      ctx.tags.delete(tag);
      node.remove();
      invalidate();
    };
  }, [ctx, gl, invalidate, text, x, y, z, ax, ay, az, tone, center, swatch, group, leader, lineCol]);
  return null;
}

export function Arrow({
  from,
  to,
  color,
  width = 3,
  head = 0.18,
  dashed,
}: {
  from: V3;
  to: V3;
  color: string;
  width?: number;
  head?: number;
  dashed?: boolean;
}) {
  const theme = useLab((s) => s.theme);
  const { gl } = useThree();
  const resolvedColor = useMemo(
    () => resolveColor(color, gl.domElement.parentElement, PALETTE[theme]?.blue ?? "#0a6cdb"),
    [color, gl, theme],
  );
  const { turn, tip, long } = useMemo(() => {
    const a = new THREE.Vector3(...from), b = new THREE.Vector3(...to), d = b.clone().sub(a), long = d.length();
    const dir = long > 1e-6 ? d.divideScalar(long) : new THREE.Vector3(0, 1, 0);
    return {
      turn: new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir),
      tip: b.sub(dir.clone().multiplyScalar(Math.min(head, long) / 2)),
      long,
    };
  }, [from, to, head]);
  if (long < 1e-4) return null;
  const size = Math.min(head, long);
  return (
    <>
      <Line points={[from, to]} color={resolvedColor} lineWidth={width} dashed={dashed} dashSize={0.12} gapSize={0.09} />
      <mesh position={tip} quaternion={turn}>
        <coneGeometry args={[size * 0.42, size, 18]} />
        <meshStandardMaterial color={resolvedColor} roughness={0.5} />
      </mesh>
    </>
  );
}

export const Dot = ({ at, r, color, onClick }: { at: V3; r: number; color: string; onClick?: () => void }) => {
  const theme = useLab((s) => s.theme);
  const { gl } = useThree();
  const resolvedColor = useMemo(
    () => resolveColor(color, gl.domElement.parentElement, PALETTE[theme]?.blue ?? "#0a6cdb"),
    [color, gl, theme],
  );
  return (
    <mesh
      position={at}
      onClick={
        onClick
          ? (e) => {
              e.stopPropagation();
              if (e.delta < 5) onClick();
            }
          : undefined
      }
    >
      <sphereGeometry args={[r, 24, 18]} />
      <meshStandardMaterial color={resolvedColor} roughness={0.35} />
    </mesh>
  );
};

export type SignedSeriesRow = {
  label: string;
  values: number[];
  /** Optional override color for positive bars (negative uses calm blue/minus unless overridden). */
  color?: string;
  negColor?: string;
};

/**
 * Reusable aligned 3D comparison of signed series at matching indices on one shared scale,
 * with a visible zero plane, instanced bars, keyboard/pointer column inspection, and exact text list.
 */
export function SignedSeries3D({
  label,
  rows,
  unit = "value",
  maxCols = 32,
  selected,
  onSelect,
  indexLabel,
  note,
  from = [3.2, 4.4, 10.6],
}: {
  label: string;
  rows: SignedSeriesRow[];
  unit?: string;
  maxCols?: number;
  selected?: number;
  onSelect?: (colIndex: number) => void;
  indexLabel?: (colIndex: number, range: [number, number]) => string;
  note?: React.ReactNode;
  from?: V3;
}) {
  const c = useColors();
  const [localSel, setLocalSel] = useState(0);

  const grouped = useMemo(() => rows.map((r) => groupVector(r.values, maxCols)), [rows, maxCols]);
  const cols = useMemo(() => Math.max(0, ...grouped.map((g) => g.values.length)), [grouped]);
  const isGrouped = grouped.some((g) => g.grouped);
  const scale = useMemo(() => sharedAbsScale(grouped.map((g) => g.values)), [grouped]);
  const hasNonZero = useMemo(
    () => grouped.some((g) => g.values.some((v) => Number.isFinite(v) && Math.abs(v) > 1e-12)),
    [grouped],
  );
  const activeCol = Math.min(Math.max(0, selected ?? localSel), Math.max(0, cols - 1));
  const pick = useCallback(
    (col: number) => {
      const clamped = Math.min(Math.max(0, col), Math.max(0, cols - 1));
      setLocalSel(clamped);
      onSelect?.(clamped);
    },
    [cols, onSelect],
  );

  const rowGap = 1.55;
  const colSpan = Math.min(8.4, Math.max(4.4, cols * 0.44));
  const stepX = cols > 0 ? colSpan / cols : 1;
  const xAt = (col: number) => (col - (cols - 1) / 2) * stepX;
  const zAt = (r: number) => (r - (rows.length - 1) / 2) * rowGap;
  const maxBarH = 1.85;
  const hasCustomColors = rows.some((r) => r.color !== undefined || r.negColor !== undefined);
  const depthSpan = Math.max(1.1, (rows.length - 1) * rowGap + 1.1);

  const { boxes, strips, boxCols } = useMemo(() => {
    const items: Box[] = [];
    const plates: Box[] = [];
    const colMap: number[] = [];
    rows.forEach((row, r) => {
      const z = zAt(r);
      plates.push({
        at: [0, -0.015, z],
        size: [colSpan + 0.35, 0.03, 0.92],
        color: c.rowOff,
      });
      const vals = grouped[r].values;
      vals.forEach((v, k) => {
        if (!hasNonZero || !Number.isFinite(v) || v === 0) return;
        const h = (v / scale) * maxBarH;
        if (Math.abs(h) === 0) return;
        const on = k === activeCol;
        const color = on
          ? c.spark
          : v >= 0
            ? row.color ?? c.blue
            : row.negColor ?? c.minus;
        items.push({
          at: [xAt(k), 0, z],
          size: [Math.max(0.08, stepX * 0.72), h, on ? 0.58 : 0.44],
          color,
        });
        colMap.push(k);
      });
    });
    return { boxes: items, strips: plates, boxCols: colMap };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rows, grouped, scale, hasNonZero, activeCol, c, colSpan, stepX]);

  if (!rows.length || cols === 0) return null;

  const refGroup = grouped.reduce((best, g) => (g.values.length > best.values.length ? g : best), grouped[0]);
  const rangeOf = (col: number): [number, number] => refGroup.ranges[col] ?? [col, col + 1];
  const colName = (col: number) => {
    const r = rangeOf(col);
    if (indexLabel) return indexLabel(col, r);
    return r[1] - r[0] > 1 ? `#${r[0] + 1}–${r[1]}` : `#${r[0] + 1}`;
  };

  const fmtCell = (ri: number, k: number) => {
    const vals = grouped[ri]?.values;
    if (!vals || k >= vals.length) return "—";
    return fmtSigned(vals[k], 3);
  };

  const list: ListRow[] = Array.from({ length: cols }, (_, k) => ({
    name: colName(k),
    value: rows.map((r, ri) => `${r.label}: ${fmtCell(ri, k)}`).join(" · "),
    on: k === activeCol,
  }));

  const legend: LegendItem[] = hasCustomColors
    ? [
        ...rows.map((r) => ({ color: r.color ?? c.blue, label: r.label })),
        { color: c.spark, label: `Selected (${colName(activeCol)})` },
        { color: c.zero, label: `Zero plane (${unit})`, shape: "line" as const },
      ]
    : [
        { color: c.blue, label: `Positive (${unit})` },
        { color: c.minus, label: `Negative (${unit})` },
        { color: c.spark, label: `Selected (${colName(activeCol)})` },
        { color: c.zero, label: "Zero plane (shared scale)", shape: "line" },
      ];

  const handleBoxClick = (instIdx: number) => {
    const col = boxCols[instIdx];
    if (col !== undefined) pick(col);
  };

  const groupedNotes = grouped
    .filter((g) => g.grouped)
    .map((g) => `groups of ${g.groupSize} from ${g.sourceLength}`);
  const uniqueGrouped = [...new Set(groupedNotes)];
  const totalOmitted = grouped.reduce((s, g) => s + g.omittedCount, 0);

  const metaNote = (
    <>
      {hasNonZero
        ? `Shared scale: −${fmtSigned(scale, 3)} to +${fmtSigned(scale, 3)} ${unit}.`
        : `All values are 0 ${unit} (shared zero plane).`}
      {isGrouped && ` Averaged in ${uniqueGrouped.join(", ")} entries.`}
      {totalOmitted > 0 && ` ${totalOmitted} omitted.`}
      {note && <> {note}</>}
    </>
  );

  return (
    <div className="w-signed3d">
      <Scene
        label={label}
        from={from}
        look={[0, 0.25, 0]}
        listHead={[isGrouped ? "Group" : "Index", `${rows.map((r) => r.label).join(" · ")} (${unit})`]}
        list={list}
        legend={legend}
        note={metaNote}
        onSelectRow={pick}
        hint="Click a bar or drag to turn"
      >
        <Boxes items={strips} opacity={0.45} />
        <Boxes
          items={[
            {
              at: [xAt(activeCol), -0.025, 0],
              size: [Math.max(0.14, stepX * 0.92), 0.02, depthSpan],
              color: c.rowOn,
            },
          ]}
          opacity={0.78}
        />
        <mesh
          position={[0, 0, 0]}
          rotation={[-Math.PI / 2, 0, 0]}
          renderOrder={-1}
          onClick={(e) => {
            if (e.delta >= 5) return;
            e.stopPropagation();
            const col = Math.round(e.point.x / stepX + (cols - 1) / 2);
            if (col >= 0 && col < cols) pick(col);
          }}
        >
          <planeGeometry args={[colSpan + 0.55, depthSpan]} />
          <meshBasicMaterial color={c.zero} transparent opacity={0.12} depthWrite={false} side={THREE.DoubleSide} />
        </mesh>
        <Boxes items={boxes} onClickIndex={handleBoxClick} />
        <Line
          points={[
            [-colSpan / 2 - 0.25, 0, zAt(0) - 0.55],
            [colSpan / 2 + 0.25, 0, zAt(0) - 0.55],
          ]}
          color={c.zero}
          lineWidth={1.6}
        />
        <Line
          points={[
            [-colSpan / 2 - 0.25, 0, zAt(rows.length - 1) + 0.55],
            [colSpan / 2 + 0.25, 0, zAt(rows.length - 1) + 0.55],
          ]}
          color={c.zero}
          lineWidth={1.6}
        />
        {rows.map((r, ri) => {
          const swatch = hasCustomColors ? r.color ?? c.blue : undefined;
          const markerColor = swatch ?? c.zero;
          return (
            <Tag
              key={r.label}
              at={[-colSpan / 2 - 0.72, 0.1, zAt(ri)]}
              anchor={[-colSpan / 2 - 0.19, 0.04, zAt(ri)]}
              swatch={swatch}
              leaderColor={markerColor}
              leader
              group="signed-rows"
            >
              {r.label}
            </Tag>
          );
        })}
        <Tag at={[xAt(activeCol), maxBarH + 0.32, zAt(rows.length - 1)]} tone="hot">
          {colName(activeCol)}
        </Tag>
        <Tag at={[colSpan / 2 + 0.65, 0, zAt(0)]} tone="dim">0</Tag>
      </Scene>
      {cols > 1 && (
        <div className="w-signed-inspect" role="group" aria-label={`Inspect ${isGrouped ? "group" : "entry"}`}>
          <button
            type="button"
            className="w-quiet"
            disabled={activeCol <= 0}
            aria-label="Previous entry"
            onClick={() => pick(activeCol - 1)}
          >
            ‹
          </button>
          <span aria-live="polite">
            <b>{colName(activeCol)}</b>:{" "}
            {rows.map((r, ri) => `${r.label} ${fmtCell(ri, activeCol)}`).join(" · ")}
          </span>
          <button
            type="button"
            className="w-quiet"
            disabled={activeCol >= cols - 1}
            aria-label="Next entry"
            onClick={() => pick(activeCol + 1)}
          >
            ›
          </button>
        </div>
      )}
    </div>
  );
}
