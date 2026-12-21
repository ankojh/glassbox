import React, { useCallback, useLayoutEffect, useMemo, useRef } from "react";
import { ThreeEvent, useThree } from "@react-three/fiber";
import * as THREE from "three";
import { Viewport } from "./viewport/Viewport";
import type { SceneContext, ViewportColumn, ViewportItem } from "./viewport/types";
import type { ViewportScope } from "../store";
import { viewportScopeKey } from "../store";
import { useViewportSelection } from "./viewport/selection";
import { additiveFromEvent, isClickGesture, pickHit } from "./viewport/picking";
import type { Attention3DCell, Attention3DResponse } from "../attention/api";

type Props = {
  data: Attention3DResponse;
  scope?: ViewportScope | null;
  currentRevision?: number;
  theme: "light" | "dark";
  selectedId: string | null;
  onSelectCell?: (id: string, additive?: boolean) => void;
  onClearSelection?: () => void;
  showDelta?: boolean;
  lockHead?: boolean;
  height?: number;
};

const COLUMNS: ViewportColumn[] = [
  { key: "stack", label: "stack", width: "74px" },
  { key: "slot_id", label: "slot_id", width: "86px" },
  { key: "layer", label: "L", width: "44px", align: "right" },
  { key: "head", label: "head/kv", width: "60px", align: "right" },
  { key: "query", label: "query (row)", width: "minmax(86px, 1.2fr)" },
  { key: "q_uid", label: "q uid", width: "50px", align: "right" },
  { key: "q_axis", label: "q label", width: "62px" },
  { key: "key", label: "key (col)", width: "minmax(86px, 1.2fr)" },
  { key: "k_uid", label: "k uid", width: "50px", align: "right" },
  { key: "k_axis", label: "k label", width: "62px" },
  { key: "state", label: "state", width: "92px" },
  { key: "value", label: "value", width: "84px", align: "right" },
  { key: "exact", label: "exact repr", width: "112px", align: "right" },
  { key: "sign", label: "sign", width: "56px" },
  { key: "mass", label: "mass", width: "78px", align: "right" },
  { key: "topn", label: "top-N", width: "64px", align: "right" },
  { key: "delta", label: "Δ compare", width: "86px", align: "right" },
];

function fmtNum(v: any, digits = 6): string {
  if (v === null || v === undefined) return "—";
  if (typeof v !== "number") return String(v);
  if (!Number.isFinite(v)) return v > 0 ? "∞" : v < 0 ? "−∞" : "NaN";
  if (Object.is(v, -0)) return "0";
  const av = Math.abs(v);
  if (av !== 0 && (av < 1e-4 || av >= 1e6)) return `${v > 0 ? "" : "−"}${Math.abs(v).toExponential(Math.max(1, digits - 1))}`;
  const s = String(Number(v.toPrecision(digits)));
  return v < 0 ? `−${s.replace("-", "")}` : s;
}

function shortText(t: any, n = 16): string {
  const s = String(t ?? "").replace(/\n/g, "\\n").replace(/\t/g, "\\t");
  return s.length > n ? `${s.slice(0, n)}…` : s;
}

function signOf(v: any): "positive" | "negative" | "zero" | null {
  if (typeof v !== "number" || !Number.isFinite(v)) return null;
  if (v > 0) return "positive";
  if (v < 0) return "negative";
  return "zero";
}

function stateText(cell: Attention3DCell, deltaMode: boolean): string {
  if (!cell.computed) return `uncomputed · ${cell.missing_reason ?? "missing"}`;
  if (cell.masked) return `masked gap${cell.mask_reasons?.length ? ` · ${cell.mask_reasons.join("+")}` : ""}`;
  if (cell.is_zero) return `real zero${cell.in_top_n ? "" : " · outside top-N"}`;
  if (deltaMode) return cell.delta != null ? `computed${cell.in_top_n ? "" : " · outside top-N"}` : "compare unavailable";
  return `computed${cell.derived ? " (derived)" : ""}${cell.in_top_n ? "" : " · outside top-N"}`;
}

type CellExtra = {
  cell: Attention3DCell;
  kind: "value" | "masked" | "uncomputed" | "nodisplay";
  x: number;
  y0: number;
  z: number;
  displayValue: number | null;
  displaySign: "positive" | "negative" | "zero" | null;
  height: number;
  barCenterY: number;
  width: number;
  depth: number;
  signedSurface: boolean;
  surface: string;
  filtered: boolean;
  masked: boolean;
  uncomputed: boolean;
  isZero: boolean;
  deltaMode: boolean;
  visible3d: boolean;
};

type EdgeExtra = {
  id: string;
  start: [number, number, number];
  end: [number, number, number];
  thickness: number;
  magnitude: number;
  sign: "positive" | "negative" | "zero" | null;
  surface: string;
  deltaMode: boolean;
  label: string;
};

function cellColor(extra: CellExtra, theme: "light" | "dark", selected: boolean, primary: boolean, isolatedOut: boolean): THREE.Color {
  const c = new THREE.Color();
  const neutral = new THREE.Color(theme === "dark" ? "#64748b" : "#94a3b8");
  if (extra.kind === "masked") {
    c.set(primary ? "#f07a1a" : selected ? "#f0b45a" : theme === "dark" ? "#8b6cf0" : "#7c3aed");
    if (isolatedOut) c.lerp(neutral, 0.8);
    return c;
  }
  if (extra.uncomputed) {
    c.set(theme === "dark" ? "#334155" : "#cbd5e1");
    return c;
  }
  if (extra.surface === "mask" && !extra.deltaMode) {
    c.set(theme === "dark" ? "#2f9e75" : "#2f855a");
  } else if (extra.isZero) {
    c.set(theme === "dark" ? "#94a3b8" : "#64748b");
  } else if (extra.displaySign === "negative") {
    c.set(theme === "dark" ? "#60a5fa" : "#1d4ed8");
  } else if (extra.surface === "probability" && !extra.deltaMode) {
    c.set(theme === "dark" ? "#f59e0b" : "#c2410c");
  } else {
    c.set(theme === "dark" ? "#f59e0b" : "#c2410c");
  }
  if (extra.filtered) c.lerp(new THREE.Color(theme === "dark" ? "#1f2937" : "#e5e7eb"), 0.68);
  if (isolatedOut) c.lerp(new THREE.Color(theme === "dark" ? "#1f2937" : "#e5e7eb"), 0.74);
  if (selected || primary) c.offsetHSL(0, 0.06, theme === "dark" ? 0.16 : -0.1);
  return c;
}

function ValueInstances({
  ctx,
  theme,
}: {
  ctx: SceneContext;
  theme: "light" | "dark";
}) {
  const ref = useRef<THREE.InstancedMesh>(null);
  const invalidate = useThree((s) => s.invalidate);
  const entries = useMemo(() => {
    const out: { id: string; extra: CellExtra }[] = [];
    for (const it of ctx.items) {
      const ex = it.extra as CellExtra | undefined;
      if (!ex) continue;
      if (ex.kind === "value" && ex.visible3d) out.push({ id: it.id, extra: ex });
    }
    return out;
  }, [ctx.items]);
  const count = Math.max(1, entries.length);
  useLayoutEffect(() => {
    const m = ref.current;
    if (!m) return;
    const o = new THREE.Object3D();
    const hasSel = ctx.selectedIds.size > 24 || ctx.selectedIds.size > 0;
    for (let i = 0; i < entries.length; i++) {
      const { id, extra } = entries[i];
      const selected = ctx.selectedIds.has(id);
      const primary = ctx.primaryId === id;
      const isolatedOut = ctx.isolate && hasSel && !selected && !primary;
      const h = extra.filtered ? Math.max(0.025, extra.height * 0.24) : extra.height;
      const centerY = extra.displaySign === "negative" ? extra.y0 - h / 2 : extra.y0 + h / 2;
      o.position.set(extra.x, centerY, extra.z);
      o.scale.set(extra.width, Math.max(0.0001, h), extra.depth);
      o.updateMatrix();
      m.setMatrixAt(i, o.matrix);
      m.setColorAt(i, cellColor(extra, theme, selected, primary, isolatedOut));
    }
    m.instanceMatrix.needsUpdate = true;
    if (m.instanceColor) m.instanceColor.needsUpdate = true;
    if (m.boundingSphere) m.boundingSphere = null as any;
    try { (m as any).computeBoundingSphere?.(); } catch {}
    invalidate();
  }, [entries, ctx.selectedIds, ctx.primaryId, ctx.isolate, theme, invalidate]);

  if (entries.length === 0) return null;

  const hitId = (e: ThreeEvent<MouseEvent> | ThreeEvent<PointerEvent>): string | null => {
    const hit = pickHit(e, ctx.clip, ref.current, "instances");
    if (!hit || hit.instanceId === undefined) return null;
    const row = entries[hit.instanceId];
    if (!row) return null;
    if (ctx.isolate && ctx.selectedIds.size > 0 && !ctx.selectedIds.has(row.id) && ctx.primaryId !== row.id) return null;
    return row.id;
  };

  return (
    <instancedMesh
      key={`attn-values-${count}`}
      ref={ref}
      args={[undefined as any, undefined as any, count]}
      frustumCulled={false}
      renderOrder={3}
      onClick={(e) => {
        e.stopPropagation();
        if (!isClickGesture(e)) return;
        const id = hitId(e);
        if (id) ctx.onPick(id, additiveFromEvent(e));
      }}
      onDoubleClick={(e) => {
        e.stopPropagation();
        const id = hitId(e);
        if (id) ctx.onFocusPick(id);
      }}
      onPointerMove={(e) => {
        e.stopPropagation();
        ctx.onHover(hitId(e));
      }}
      onPointerOut={() => ctx.onHover(null)}
    >
      <boxGeometry args={[1, 1, 1]} />
      <meshLambertMaterial transparent opacity={0.93} />
    </instancedMesh>
  );
}

function MaskedInstances({
  ctx,
  theme,
}: {
  ctx: SceneContext;
  theme: "light" | "dark";
}) {
  const ref = useRef<THREE.InstancedMesh>(null);
  const invalidate = useThree((s) => s.invalidate);
  const entries = useMemo(() => {
    const out: { id: string; extra: CellExtra }[] = [];
    for (const it of ctx.items) {
      const ex = it.extra as CellExtra | undefined;
      if (!ex) continue;
      if (ex.kind === "masked" && ex.visible3d) out.push({ id: it.id, extra: ex });
    }
    return out;
  }, [ctx.items]);
  const count = Math.max(1, entries.length);
  useLayoutEffect(() => {
    const m = ref.current;
    if (!m) return;
    const o = new THREE.Object3D();
    for (let i = 0; i < entries.length; i++) {
      const { id, extra } = entries[i];
      const selected = ctx.selectedIds.has(id);
      const primary = ctx.primaryId === id;
      o.position.set(extra.x, extra.y0 + 0.02, extra.z);
      o.scale.set(extra.width * 0.95, 0.025, extra.depth * 0.95);
      o.updateMatrix();
      m.setMatrixAt(i, o.matrix);
      m.setColorAt(i, cellColor(extra, theme, selected, primary, false));
    }
    m.instanceMatrix.needsUpdate = true;
    if (m.instanceColor) m.instanceColor.needsUpdate = true;
    if (m.boundingSphere) m.boundingSphere = null as any;
    try { (m as any).computeBoundingSphere?.(); } catch {}
    invalidate();
  }, [entries, ctx.selectedIds, ctx.primaryId, theme, invalidate]);

  if (entries.length === 0) return null;

  const hitId = (e: ThreeEvent<MouseEvent> | ThreeEvent<PointerEvent>): string | null => {
    // masked gaps are flat tiles; pick against the plane using intersections
    const hit = pickHit(e, ctx.clip, ref.current, "instances");
    if (!hit || hit.instanceId === undefined) return null;
    return entries[hit.instanceId]?.id ?? null;
  };

  return (
    <instancedMesh
      key={`attn-masked-${count}`}
      ref={ref}
      args={[undefined as any, undefined as any, count]}
      frustumCulled={false}
      renderOrder={2}
      onClick={(e) => {
        e.stopPropagation();
        if (!isClickGesture(e)) return;
        const id = hitId(e);
        if (id) ctx.onPick(id, additiveFromEvent(e));
      }}
      onDoubleClick={(e) => {
        e.stopPropagation();
        const id = hitId(e);
        if (id) ctx.onFocusPick(id);
      }}
      onPointerMove={(e) => {
        e.stopPropagation();
        ctx.onHover(hitId(e));
      }}
      onPointerOut={() => ctx.onHover(null)}
    >
      <boxGeometry args={[1, 1, 1]} />
      <meshBasicMaterial transparent opacity={0.42} wireframe depthWrite={false} />
    </instancedMesh>
  );
}

function EdgeInstances({
  ctx,
  edgeExtras,
  theme,
}: {
  ctx: SceneContext;
  edgeExtras: EdgeExtra[];
  theme: "light" | "dark";
}) {
  const ref = useRef<THREE.InstancedMesh>(null);
  const invalidate = useThree((s) => s.invalidate);
  const entries = useMemo(() => edgeExtras, [edgeExtras]);
  const count = Math.max(1, entries.length);
  useLayoutEffect(() => {
    const m = ref.current;
    if (!m) return;
    const o = new THREE.Object3D();
    const yAxis = new THREE.Vector3(0, 1, 0);
    const a = new THREE.Vector3();
    const b = new THREE.Vector3();
    const dir = new THREE.Vector3();
    const mid = new THREE.Vector3();
    for (let i = 0; i < entries.length; i++) {
      const ed = entries[i];
      a.set(ed.start[0], ed.start[1], ed.start[2]);
      b.set(ed.end[0], ed.end[1], ed.end[2]);
      dir.copy(b).sub(a);
      const len = Math.max(0.01, dir.length());
      mid.copy(a).add(b).multiplyScalar(0.5);
      o.position.copy(mid);
      o.quaternion.setFromUnitVectors(yAxis, dir.normalize());
      const selected = ctx.primaryId === ed.id || ctx.selectedIds.has(ed.id);
      const th = selected ? Math.max(0.11, ed.thickness * 2.0) : ed.thickness;
      o.scale.set(th, len, th);
      o.updateMatrix();
      m.setMatrixAt(i, o.matrix);
      const c = new THREE.Color();
      if (selected) c.set("#f07a1a");
      else if (ed.deltaMode && ed.sign === "negative") c.set(theme === "dark" ? "#60a5fa" : "#1d4ed8");
      else if (ed.deltaMode) c.set(theme === "dark" ? "#f59e0b" : "#c2410c");
      else if (ed.surface === "contribution" && ed.sign === "negative") c.set(theme === "dark" ? "#60a5fa" : "#1d4ed8");
      else if (ed.surface === "mask") c.set(theme === "dark" ? "#34d399" : "#2f855a");
      else c.set(theme === "dark" ? "#fbbf24" : "#d97706");
      m.setColorAt(i, c);
    }
    m.instanceMatrix.needsUpdate = true;
    if (m.instanceColor) m.instanceColor.needsUpdate = true;
    if (m.boundingSphere) m.boundingSphere = null as any;
    try { (m as any).computeBoundingSphere?.(); } catch {}
    invalidate();
  }, [entries, ctx.selectedIds, ctx.primaryId, theme, invalidate]);

  if (entries.length === 0) return null;
  const hitId = (e: ThreeEvent<MouseEvent> | ThreeEvent<PointerEvent>): string | null => {
    const hit = pickHit(e, ctx.clip, ref.current, "instances");
    if (!hit || hit.instanceId === undefined) return null;
    return entries[hit.instanceId]?.id ?? null;
  };
  return (
    <instancedMesh
      key={`attn-edges-${count}`}
      ref={ref}
      args={[undefined as any, undefined as any, count]}
      frustumCulled={false}
      renderOrder={5}
      onClick={(e) => {
        e.stopPropagation();
        if (!isClickGesture(e)) return;
        const id = hitId(e);
        if (id) ctx.onPick(id, additiveFromEvent(e));
      }}
      onDoubleClick={(e) => {
        e.stopPropagation();
        const id = hitId(e);
        if (id) ctx.onFocusPick(id);
      }}
      onPointerMove={(e) => {
        e.stopPropagation();
        ctx.onHover(hitId(e));
      }}
      onPointerOut={() => ctx.onHover(null)}
    >
      <boxGeometry args={[1, 1, 1]} />
      <meshBasicMaterial transparent opacity={0.9} depthWrite={false} />
    </instancedMesh>
  );
}

function AttentionScene({
  ctx,
  theme,
  edges,
  showDelta,
  data,
  layout,
}: {
  ctx: SceneContext;
  theme: "light" | "dark";
  edges: EdgeExtra[];
  showDelta: boolean;
  data: Attention3DResponse;
  layout: {
    T: number;
    S: number;
    sx: number;
    sz: number;
    sy: number;
    xOf: (q: number) => number;
    yOf: (s: number) => number;
    zOf: (k: number) => number;
    yEdge: number;
    zAxisLine: number;
    xAxisLine: number;
    yMin: number;
    yMax: number;
    zMin: number;
    zMax: number;
  };
}) {
  const xq = layout.xOf(data.spec.query_index);
  const planeHeight = Math.max(2.6, layout.yMax - layout.yMin + 2.4);
  const planeWidth = Math.max(2.2, layout.zMax - layout.zMin + layout.sx * 1.1);
  const planeMidZ = (layout.zMax + layout.zMin) / 2 - layout.sx * 0.25;
  const planeMidY = (layout.yMax + layout.yMin) / 2 + 0.35;
  const bounds = Math.max(layout.T * layout.sx, layout.S * layout.sy, layout.T * layout.sz, 5);
  return (
    <>
      <ambientLight intensity={0.82} />
      <directionalLight position={[8, 16, 10]} intensity={1.15} />
      <directionalLight position={[-8, -10, -6]} intensity={0.35} />
      <gridHelper
        args={[Math.max(6, bounds * 2.1), 12, theme === "dark" ? "#3a4354" : "#c7ccd4", theme === "dark" ? "#262b36" : "#e3e6eb"]}
      />
      <mesh position={[xq, planeMidY, planeMidZ]} rotation={[0, Math.PI / 2, 0]} renderOrder={1}>
        <planeGeometry args={[planeWidth, planeHeight]} />
        <meshBasicMaterial color="#2d55c8" transparent opacity={0.085} side={THREE.DoubleSide} depthWrite={false} />
      </mesh>
      {edges.map((ed) => {
        // small endpoint markers for edge fan readability
        return (
          <group key={`edge-marks-${ed.id}`}>
            <mesh position={ed.end}>
              <sphereGeometry args={[0.035, 8, 8]} />
              <meshBasicMaterial color={theme === "dark" ? "#cbd5e1" : "#64748b"} />
            </mesh>
          </group>
        );
      })}
      <mesh position={[xq, layout.yEdge, layout.zAxisLine]}>
        <sphereGeometry args={[0.085, 10, 10]} />
        <meshBasicMaterial color="#f07a1a" />
      </mesh>
      <MaskedInstances ctx={ctx} theme={theme} />
      <ValueInstances ctx={ctx} theme={theme} />
      <EdgeInstances ctx={ctx} edgeExtras={edges} theme={theme} />
    </>
  );
}

export function AttentionGraph3D(props: Props) {
  const {
    data, scope, currentRevision, theme, selectedId, onSelectCell, onClearSelection,
    showDelta = false, lockHead = false, height = 400,
  } = props;
  const tokens = data.axes.query ?? [];
  const stack = data.axes.stack ?? [];
  const T = Math.max(1, tokens.length);
  const S = Math.max(1, stack.length);
  const deltaMode = !!(showDelta && data.compare);
  const surface = data.spec.surface;
  const signedSurface = deltaMode ? true : surface === "score" || surface === "contribution";

  const layout = useMemo(() => {
    const sx = Math.min(1.25, 7.2 / Math.max(T, 1));
    const sz = Math.min(1.25, 7.2 / Math.max(T, 1));
    const sy = S > 1 ? Math.min(1.45, 6.2 / S) : 1.15;
    const xOf = (q: number) => (q - (T - 1) / 2) * sx;
    const yOf = (s: number) => (s - (S - 1) / 2) * sy;
    const zOf = (k: number) => (k - (T - 1) / 2) * sz;
    const margin = Math.max(0.55, Math.min(1.05, sx * 0.72));
    const yMin = yOf(0);
    const yMax = yOf(S - 1);
    const zMin = zOf(0);
    const zMax = zOf(T - 1);
    const yEdge = yMax + (S > 1 ? 1.35 : 1.75);
    const zAxisLine = zMin - margin;
    const xAxisLine = xOf(0) - margin;
    return { T, S, sx, sz, sy, xOf, yOf, zOf, yEdge, zAxisLine, xAxisLine, yMin, yMax, zMin, zMax };
  }, [T, S]);

  const maxAbs = useMemo(() => {
    let mx = 0;
    const cmp = data.compare?.scale;
    if (deltaMode && cmp) {
      const a = Number(cmp.active?.max_abs);
      const f = Number(cmp.full?.max_abs);
      mx = (Number.isFinite(a) && cmp.active?.count > 0 ? a : 0) || (Number.isFinite(f) ? f : 0) || 0;
      if (mx > 0) return mx;
    }
    const sc = data.scale || {};
    const active = Number(sc.active?.max_abs);
    const full = Number(sc.full?.max_abs);
    mx = (Number.isFinite(active) && sc.active?.count > 0 ? active : 0) || (Number.isFinite(full) ? full : 0) || 0;
    if (mx <= 0) {
      for (const c of data.cells || []) {
        if (!c.computed || c.masked) continue;
        const v = deltaMode ? c.delta : c.value;
        if (typeof v === "number" && Number.isFinite(v)) mx = Math.max(mx, Math.abs(v));
      }
    }
    return mx;
  }, [data, deltaMode]);

  const items = useMemo<ViewportItem[]>(() => {
    const out: ViewportItem[] = [];
    const activeHead = data.spec.active_head;
    const headsOnly = lockHead && data.spec.stack === "heads";
    for (const cell of data.cells || []) {
      if (headsOnly && cell.head !== activeHead) continue;
      const x = layout.xOf(cell.query_index);
      const y0 = layout.yOf(cell.stack_index);
      const z = layout.zOf(cell.key_index);
      const width = layout.sx * 0.62;
      const depth = layout.sz * 0.62;
      const masked = !!cell.masked && cell.computed;
      const uncomputed = !cell.computed;
      let displayValue: number | null = null;
      let displaySign = null as CellExtra["displaySign"];
      let displayable = false;
      if (cell.computed && !masked) {
        const v = deltaMode ? cell.delta : cell.value;
        if (typeof v === "number" && Number.isFinite(v)) {
          displayValue = v;
          displaySign = signOf(v);
          displayable = true;
        }
      }
      let heightValue = 0;
      let kind: CellExtra["kind"] = uncomputed ? "uncomputed" : masked ? "masked" : "nodisplay";
      if (displayable && displayValue !== null) {
        kind = "value";
        const filterOut = !!cell.filtered_out && !cell.in_top_n;
        if (surface === "mask" && !deltaMode) {
          heightValue = displayValue > 0 ? 0.16 : 0.03;
        } else if (displayValue === 0) {
          heightValue = 0.035;
        } else {
          const mag = maxAbs > 0 ? Math.min(1, Math.abs(displayValue) / Math.max(maxAbs, 1e-9)) : 0;
          heightValue = 0.07 + mag * 1.12;
          if (filterOut) heightValue = Math.max(0.03, heightValue * 0.25);
        }
      }
      const barCenterY = displaySign === "negative" ? y0 - heightValue / 2 : y0 + heightValue / 2;
      const worldY = kind === "value" ? barCenterY : y0 + 0.01;
      const valueText = kind === "masked" || uncomputed || !displayable ? "—" : fmtNum(displayValue, 6);
      const exactText = kind === "masked" || uncomputed || !displayable
        ? "—"
        : (deltaMode ? cell.delta_exact : cell.exact) ?? fmtNum(displayValue, 8);
      const state = stateText(cell, deltaMode);
      const signText = displaySign === "negative" ? "− negative" : displaySign === "positive" ? "+ positive" : displaySign === "zero" ? "0 zero" : "—";
      const massText = cell.masked || !cell.computed || cell.post_hook_mass == null ? "—" : fmtNum(cell.post_hook_mass, 5);
      const topnText = cell.masked || !cell.computed || cell.top_n_rank == null ? "—" : `#${cell.top_n_rank} ${cell.in_top_n ? "kept" : "out"}`;
      const deltaText = data.compare
        ? cell.delta === null || cell.delta === undefined ? "—" : `${cell.delta > 0 ? "+" : cell.delta < 0 ? "−" : ""}${fmtNum(cell.delta, 5)}`
        : "—";
      const stackLabel = stack[cell.stack_index]?.short_label ?? cell.stack_key;
      const layerLabel = `L${cell.source_layer}${cell.occurrence > 0 ? `#${cell.occurrence + 1}` : ""}`;
      const stackShort = cell.stack_kind === "head" ? `h${cell.head}` : cell.slot_id;
      const extra: CellExtra = {
        cell, kind, x, y0, z,
        displayValue, displaySign,
        height: heightValue, barCenterY,
        width, depth, signedSurface, surface,
        filtered: !!cell.filtered_out && !cell.in_top_n,
        masked, uncomputed,
        isZero: !!cell.is_zero || (displayable && displayValue === 0),
        deltaMode,
        visible3d: true,
      };
      const reasonsTxt = cell.mask_reasons?.length ? ` reasons ${cell.mask_reasons.join(",")}` : "";
      const label = `stack ${stackLabel} · slot ${cell.slot} ${cell.slot_id} → ${layerLabel} · head ${cell.head} (kv ${cell.kv_head}) · query #${cell.query_index} ${shortText(cell.query_text)} uid ${cell.query_uid} [${cell.query_axis_label ?? ""}] → key #${cell.key_index} ${shortText(cell.key_text)} uid ${cell.key_uid} [${cell.key_axis_label ?? ""}] · ${surface} ${cell.masked ? "masked gap" : uncomputed ? `uncomputed (${cell.missing_reason ?? "missing"})` : isZeroText(cell, deltaMode)}${reasonsTxt}`;
      out.push({
        id: cell.id,
        world: [x, worldY, z],
        label,
        value: displayable ? displayValue : null,
        extra,
        cells: [
          stackShort,
          cell.slot_id,
          layerLabel,
          `${cell.head}/kv${cell.kv_head}`,
          `${shortText(cell.query_text)}\n#${cell.query_index} · ${cell.query_axis_label ?? ""}`.trim(),
          cell.query_uid,
          cell.query_axis_label ?? "",
          `${shortText(cell.key_text)}\n#${cell.key_index} · ${cell.key_axis_label ?? ""}`.trim(),
          cell.key_uid,
          cell.key_axis_label ?? "",
          state,
          valueText,
          exactText,
          signText,
          massText,
          topnText,
          deltaText,
        ],
        searchText: `${cell.id} surface ${surface} stack ${stackLabel} slot ${cell.slot} ${cell.slot_id} layer ${layerLabel} head ${cell.head} kv ${cell.kv_head} query ${cell.query_index} ${cell.query_text} uid ${cell.query_uid} ${cell.query_axis_label ?? ""} key ${cell.key_index} ${cell.key_text} uid ${cell.key_uid} ${cell.key_axis_label ?? ""} state ${state} value ${valueText} exact ${exactText} sign ${signText} mass ${massText} topn ${topnText} delta ${deltaText}${reasonsTxt}`,
      });
    }
    return out;
  }, [data, deltaMode, lockHead, layout, maxAbs, surface]);

  const itemsById = useMemo(() => new Map(items.map((it) => [it.id, it])), [items]);
  const scopeKey = viewportScopeKey(scope, currentRevision);
  const externalPrimaryId = selectedId && itemsById.has(selectedId) ? selectedId : null;

  const selection = useViewportSelection({
    scopeKey,
    items,
    externalPrimaryId,
    onPrimaryChange: (id, meta) => {
      if (!id) onClearSelection?.();
      else onSelectCell?.(id, !!meta.additive);
    },
  });

  const edgeExtras = useMemo<EdgeExtra[]>(() => {
    const out: EdgeExtra[] = [];
    for (const ed of data.edges || []) {
      const id = String(ed.id);
      if (!itemsById.has(id)) continue;
      const v = deltaMode
        ? (typeof ed.delta === "number" ? ed.delta : null)
        : (typeof ed.value === "number" ? ed.value : null);
      const mass = typeof ed.post_hook_mass === "number" ? ed.post_hook_mass : 0;
      const denom = maxAbs > 0 ? Math.max(maxAbs, 1e-9) : 1;
      const mag = v != null && Number.isFinite(v)
        ? Math.min(1, Math.abs(v) / denom)
        : Math.min(1, Math.abs(mass));
      const thickness = 0.032 + 0.055 * (deltaMode || surface === "probability" ? Math.max(mag, Math.min(1, Math.abs(mass) * 1.5)) : mag);
      const sxq = layout.xOf(Number(ed.query_index ?? data.spec.query_index));
      const zKey = layout.zOf(Number(ed.key_index));
      out.push({
        id,
        start: [sxq, layout.yEdge, layout.zAxisLine],
        end: [layout.xAxisLine, layout.yEdge, zKey],
        thickness,
        magnitude: mag,
        sign: signOf(v),
        surface,
        deltaMode,
        label: `edge ${id} query #${ed.query_index} uid ${ed.query_uid} → key #${ed.key_index} uid ${ed.key_uid}`,
      });
    }
    return out;
  }, [data, deltaMode, itemsById, layout, maxAbs, surface]);

  const defaultCamera = useMemo<{ position: [number, number, number]; target: [number, number, number]; fov: number }>(() => {
    const span = Math.max(layout.T * layout.sx, layout.S * layout.sy, layout.T * layout.sz, 4);
    return { position: [span * 0.95, span * 1.0 + 1.4, span * 1.3], target: [0, 0.2, 0], fov: 42 };
  }, [layout]);

  const renderScene = useCallback(
    (ctx: SceneContext) => (
      <AttentionScene
        ctx={ctx}
        theme={theme === "dark" ? "dark" : "light"}
        edges={edgeExtras}
        showDelta={deltaMode}
        data={data}
        layout={layout}
      />
    ),
    [theme, edgeExtras, deltaMode, data, layout],
  );

  const derivedLabels = useMemo(() => {
    const out: string[] = [];
    const active = data.scale?.active as any;
    const full = data.scale?.full as any;
    const sc = deltaMode ? data.compare?.scale : null;
    const mx = deltaMode ? sc?.max_abs ?? maxAbs : maxAbs;
    out.push(`surface ${surface}${deltaMode ? ` · delta B−A vs slot ${data.compare?.slot} ${data.compare?.slot_id}` : ""} · signed ${signedSurface ? "yes (negative ↓ below layer plane, blue; positive ↑ orange)" : "no (nonnegative above layer plane)"}`);
    out.push(`active scale max |value| ${fmtNum(mx, 4)} · ${deltaMode ? "delta in-top-N finite pairs" : `active in-top-N cells ${active?.count ?? 0} · full computed non-masked cells ${full?.count ?? 0}`} · zero baseline 0`);
    out.push("masked gaps are wireframe tiles (value null, never real zero) · real zeros are flat neutral tiles · uncomputed cells are absent/transparent (no run-ahead)");
    out.push(`edges for selected query #${data.spec.query_index} (uid ${data.selection.query_uid}) · ${data.edges?.length ?? 0} sparse edge(s) including drilldown extra · top-N budget ${data.spec.top_n} (effective ${data.spec.top_n === 0 ? "all" : data.stats?.top_n_effective ?? "?"})`);
    const cov = (data as any).coverage;
    if (cov) {
      out.push(`coverage: queries [${cov.query_start}, ${cov.query_end}) / ${cov.query_total} · keys [${cov.key_start}, ${cov.key_end}) / ${cov.key_total} · ${cov.windowed ? (cov.automatic ? "automatic selected-row window" : cov.explicit ? "explicit query/key range" : "windowed") : "full grid"} · ${cov.grid?.window_cells ?? 0} cells (hard limit ${cov.grid?.max_cells ?? ""}${cov.grid?.full_cells != null ? `, full grid ${cov.grid.full_cells}` : ""})${cov.grid?.full_cells > cov.grid?.max_cells ? "" : ""}`);
      if (cov.windowed) out.push("mass accounting for the selected row still covers all context keys; cells/edges lists only the displayed window");
      if (!cov.selected_query_in_window || !cov.selected_key_in_window) out.push("selected query/key is outside the displayed window; selected edge math is still computed from the full captured matrices");
    }
    const prov = (data as any).provenance;
    if (prov) out.push(`provenance: ${prov}${prov === "intervention_forecast" ? " (explicit isolated forecast; recorded parent baseline kept separate)" : " (bounded recorded pass replay from checkpoint snapshot)"}`);
    return out;
  }, [data, deltaMode, maxAbs, signedSurface, surface]);

  const legend = (
    <div className="vp-legend attn3d-legend">
      <span><span className="swatch" style={{ background: "#1d4ed8" }} /> negative (−) ↓ below layer plane</span>
      <span><span className="swatch" style={{ background: "#c2410c" }} /> positive (+) ↑ above layer plane</span>
      <span><span className="swatch" style={{ background: "#64748b" }} /> real zero (computed 0.0)</span>
      <span><span className="swatch attn3d-legend-masked" /> masked gap (no weight; null)</span>
      <span><span className="swatch attn3d-legend-uncomputed" /> uncomputed absent (no run-ahead)</span>
      <span><span className="swatch" style={{ background: "#f07a1a" }} /> selected edge / row plane</span>
    </div>
  );

  const activeStack = stack[data.spec.active_stack_index];
  const hud = (
    <div className="attn3d-hud">
      <span className="pill accent">query #{data.spec.query_index} · uid {data.selection.query_uid}</span>
      <span className="pill">key #{data.spec.key_index} · uid {data.selection.key_uid}</span>
      <span className="pill">{activeStack ? activeStack.label : data.spec.active_stack_key}</span>
    </div>
  );

  return (
    <Viewport
      viewKey="attention-graph"
      sceneKind="attention3d"
      title="Attention graph 3D viewport"
      items={items}
      columns={COLUMNS}
      selectedIds={selection.selectedIds}
      primaryId={selection.primaryId}
      onSelect={(id, additive, source) => selection.select(id, additive, source)}
      onClearSelection={() => selection.clear("clear")}
      renderScene={renderScene}
      theme={theme === "dark" ? "dark" : "light"}
      defaultCamera={defaultCamera}
      height={height}
      axisLabels={[
        `query token (${data.spec.axis_mode === "uid" ? "uid" : "absolute position"})`,
        data.spec.stack === "heads" ? "stacked query heads (kv group)" : "stacked execution slots (slot_id)",
        `key token (${data.spec.axis_mode === "uid" ? "uid" : "absolute position"})`,
      ]}
      legend={legend}
      hud={hud}
      scope={scope}
      currentRevision={currentRevision}
      scopeNotice={selection.scopeNotice}
      derivedLabels={derivedLabels}
      tableLabel={`Attention graph cells · query rows × key columns × stacked ${data.spec.stack} (${surface} surface; Python values bound to scope; masked gaps and uncomputed cells explicit)`}
      searchPlaceholder="filter rows (token, uid, label, slot_id, layer, status, value…)"
    />
  );
}

function isZeroText(cell: Attention3DCell, deltaMode: boolean): string {
  if (cell.is_zero) return "real zero";
  if (deltaMode) return cell.delta == null ? "compare missing" : "computed";
  return cell.derived ? "computed derived" : "computed";
}

export default AttentionGraph3D;
