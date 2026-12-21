import React, { useCallback, useLayoutEffect, useMemo, useRef } from "react";
import { ThreeEvent, useThree } from "@react-three/fiber";
import * as THREE from "three";
import { Viewport } from "./viewport/Viewport";
import type { SceneContext, ViewportColumn, ViewportItem } from "./viewport/types";
import type { ViewportScope } from "../store";
import { additiveFromEvent, isClickGesture, pickHit } from "./viewport/picking";
import type { MemoryHole } from "../memory/api";
import { MEMORY_SPACING, type memoryTransform } from "../memory/items";

type Props = {
  viewKey: string;
  sceneKind: string;
  title: string;
  mode: "cache" | "params";
  items: ViewportItem[];
  holes: MemoryHole[];
  scope?: ViewportScope | null;
  currentRevision?: number;
  theme: "light" | "dark";
  selectedIds: string[];
  primaryId: string | null;
  onSelect: (id: string, additive: boolean) => void;
  onClearSelection: () => void;
  height?: number;
  axisLabels: [string, string, string];
  legend?: React.ReactNode;
  hud?: React.ReactNode;
  derivedLabels?: string[];
  tableLabel: string;
  searchPlaceholder?: string;
  overlay?: React.ReactNode;
  transform: ReturnType<typeof memoryTransform>;
};

type Extra = { kind: "cache" | "params"; block: Record<string, any> };

function blockColor(
  b: Record<string, any>, kind: "cache" | "params", theme: "light" | "dark",
  valueT: number, primary: boolean, selected: boolean,
): THREE.Color {
  if (primary) return new THREE.Color("#f07a1a");
  if (selected) return new THREE.Color(theme === "dark" ? "#fdba74" : "#ea580c");
  if (b.highlight === "write") return new THREE.Color(theme === "dark" ? "#f87171" : "#dc2626");
  if (b.highlight === "read") return new THREE.Color(theme === "dark" ? "#4ade80" : "#16a34a");
  if (kind === "cache") {
    const st = String(b.status ?? "clean");
    if (st === "stale") return new THREE.Color(theme === "dark" ? "#f0b45a" : "#c27c0e");
    if (st === "ghost") return new THREE.Color(theme === "dark" ? "#b69cff" : "#7c3aed");
    if (st === "masked") return new THREE.Color(theme === "dark" ? "#4b5563" : "#9ca3af");
    if (st === "edited") return new THREE.Color(theme === "dark" ? "#60a5fa" : "#2563eb");
    if (st === "copied") return new THREE.Color(theme === "dark" ? "#38bdf8" : "#0284c7");
  } else {
    if (b.recent_write) return new THREE.Color(theme === "dark" ? "#fb923c" : "#ea580c");
    if (b.status === "branch_override") return new THREE.Color(theme === "dark" ? "#f472b6" : "#be185d");
    if (b.modified) return new THREE.Color(theme === "dark" ? "#facc15" : "#ca8a04");
  }
  const stops = theme === "dark"
    ? ["#1f3463", "#3561d0", "#86a6ff", "#e3ebff"]
    : ["#c9d7f7", "#6f93e6", "#2d55c8", "#14286b"];
  const t = Math.max(0, Math.min(1, valueT));
  const x = t * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const c1 = new THREE.Color(stops[i]);
  const c2 = new THREE.Color(stops[i + 1]);
  return c1.lerp(c2, x - i);
}

function MemoryScene({
  ctx, mode, theme, transform, holes,
}: {
  ctx: SceneContext;
  mode: "cache" | "params";
  theme: "light" | "dark";
  transform: ReturnType<typeof memoryTransform>;
  holes: MemoryHole[];
}) {
  const ref = useRef<THREE.InstancedMesh>(null);
  const holeRef = useRef<THREE.InstancedMesh>(null);
  const invalidate = useThree((s) => s.invalidate);
  const entries = useMemo(() => {
    const out: { id: string; extra: Extra }[] = [];
    for (const it of ctx.items) {
      const ex = it.extra as Extra | undefined;
      if (ex) out.push({ id: it.id, extra: ex });
    }
    return out;
  }, [ctx.items]);
  const maxBytes = useMemo(() => Math.max(1, ...entries.map((e) => Number(e.extra.block.bytes ?? 1))), [entries]);
  const maxValue = useMemo(() => Math.max(1e-12, ...entries.map((e) => (typeof e.extra.block.value === "number" && Number.isFinite(e.extra.block.value) ? Math.abs(e.extra.block.value) : 0))), [entries]);
  const count = Math.max(1, entries.length);
  const visibleHoles = useMemo(() => holes.filter((h) => h.visible && Array.isArray(h.coord)), [holes]);

  useLayoutEffect(() => {
    const m = ref.current;
    if (!m) return;
    const o = new THREE.Object3D();
    const hasSel = ctx.selectedIds.size > 0;
    const spacing = transform.spacing || MEMORY_SPACING;
    const baseEdge = 1.05;
    for (let i = 0; i < entries.length; i++) {
      const { id, extra } = entries[i];
      const item = ctx.byId.get(id);
      const w = item?.world ?? [0, 0, 0];
      const b = extra.block;
      const isolatedOut = ctx.isolate && hasSel && !ctx.selectedIds.has(id);
      const selected = ctx.selectedIds.has(id);
      const primary = ctx.primaryId === id;
      const bytes = Number(b.bytes ?? 1);
      const byteT = Math.max(0, Math.min(1, Math.cbrt(Math.max(bytes, 1) / maxBytes)));
      const edge = baseEdge * Math.max(0.45, byteT) * (isolatedOut ? 0 : 1);
      o.position.set(w[0], w[1], w[2]);
      o.scale.set(edge, edge, edge);
      o.updateMatrix();
      m.setMatrixAt(i, o.matrix);
      const valRaw = typeof b.value === "number" && Number.isFinite(b.value) ? Math.abs(b.value) : 0;
      const vt = Math.max(0, Math.min(1, Math.sqrt(valRaw / maxValue)));
      const c = blockColor(b, mode, theme, vt, primary, selected);
      if (isolatedOut) c.multiplyScalar(0.35);
      m.setColorAt(i, c);
    }
    // park any unused instances (when entries < count)
    for (let i = entries.length; i < count; i++) {
      o.position.set(0, -10000, 0);
      o.scale.set(0, 0, 0);
      o.updateMatrix();
      m.setMatrixAt(i, o.matrix);
    }
    m.instanceMatrix.needsUpdate = true;
    if (m.instanceColor) m.instanceColor.needsUpdate = true;
    if (m.boundingSphere) m.boundingSphere = null as any;
    try { (m as any).computeBoundingSphere?.(); } catch {}
    invalidate();
  }, [entries, ctx.byId, ctx.selectedIds, ctx.primaryId, ctx.isolate, theme, mode, maxBytes, maxValue, transform, count, invalidate]);

  useLayoutEffect(() => {
    const m = holeRef.current;
    if (!m) return;
    const o = new THREE.Object3D();
    const spacing = transform.spacing || MEMORY_SPACING;
    for (let i = 0; i < visibleHoles.length; i++) {
      const h = visibleHoles[i];
      const c = h.coord as number[];
      const sp = (Array.isArray(h.span) ? h.span : [1, 1, 1]) as number[];
      o.position.set(
        (Number(c[0]) - transform.center[0]) * spacing,
        (Number(c[1]) - transform.center[1]) * spacing,
        (Number(c[2]) - transform.center[2]) * spacing,
      );
      o.scale.set(
        Math.max(0.25, Number(sp[0] ?? 1) * spacing * 0.92),
        Math.max(0.25, Number(sp[1] ?? 1) * spacing * 0.92),
        Math.max(0.25, Number(sp[2] ?? 1) * spacing * 0.92),
      );
      o.updateMatrix();
      m.setMatrixAt(i, o.matrix);
    }
    m.instanceMatrix.needsUpdate = true;
    if (m.boundingSphere) m.boundingSphere = null as any;
    try { (m as any).computeBoundingSphere?.(); } catch {}
    invalidate();
  }, [visibleHoles, transform, theme, invalidate]);

  const hitId = (e: ThreeEvent<MouseEvent> | ThreeEvent<PointerEvent>): string | null => {
    const hit = pickHit(e, ctx.clip, ref.current, "instances");
    if (!hit || hit.instanceId === undefined) return null;
    const row = entries[hit.instanceId];
    if (!row) return null;
    if (ctx.isolate && ctx.selectedIds.size > 0 && !ctx.selectedIds.has(row.id)) return null;
    return row.id;
  };
  const onClick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    if (!isClickGesture(e)) return;
    const id = hitId(e);
    if (id) ctx.onPick(id, additiveFromEvent(e));
  };
  const onDoubleClick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    const id = hitId(e);
    if (id) ctx.onFocusPick(id);
  };
  const onPointerMove = (e: ThreeEvent<PointerEvent>) => {
    e.stopPropagation();
    ctx.onHover(hitId(e));
  };

  return (
    <>
      <ambientLight intensity={0.86} />
      <directionalLight position={[5, 10, 8]} intensity={1.05} />
      <gridHelper
        args={[Math.max(6, transform.span * transform.spacing * 1.6), 12, theme === "dark" ? "#3a4354" : "#c7ccd4", theme === "dark" ? "#262b36" : "#e3e6eb"]}
        position={[0, Math.min(-0.4, -transform.span * 0.25), 0]}
      />
      {entries.length > 0 && (
        <instancedMesh
          key={`mem-blocks-${count}`}
          ref={ref}
          args={[undefined as any, undefined as any, count]}
          frustumCulled={false}
          onClick={onClick}
          onDoubleClick={onDoubleClick}
          onPointerMove={onPointerMove}
          onPointerOut={() => ctx.onHover(null)}
        >
          <boxGeometry args={[1, 1, 1]} />
          <meshLambertMaterial />
        </instancedMesh>
      )}
      {visibleHoles.length > 0 && (
        <instancedMesh
          key={`mem-holes-${visibleHoles.length}`}
          ref={holeRef}
          args={[undefined as any, undefined as any, visibleHoles.length]}
          frustumCulled={false}
        >
          <boxGeometry args={[1, 1, 1]} />
          <meshBasicMaterial color={theme === "dark" ? "#94a3b8" : "#64748b"} wireframe transparent opacity={0.62} depthWrite={false} />
        </instancedMesh>
      )}
    </>
  );
}

export function Memory3D(props: Props) {
  const {
    viewKey, sceneKind, title, mode, items, holes, scope, currentRevision, theme,
    selectedIds, primaryId, onSelect, onClearSelection, height = 360,
    axisLabels, legend, hud, derivedLabels = [], tableLabel, searchPlaceholder, overlay, transform,
  } = props;
  const columns = useMemo<ViewportColumn[]>(() => (
    mode === "cache"
      ? [
          { key: "which", label: "K/V", width: "42px" },
          { key: "slot", label: "slot · addr", width: "86px" },
          { key: "uid", label: "uid", width: "58px", align: "right" },
          { key: "token", label: "token", width: "minmax(72px, 1.1fr)" },
          { key: "pos", label: "pos", width: "44px", align: "right" },
          { key: "layer", label: "layer slot", width: "120px" },
          { key: "head", label: "KV h", width: "44px", align: "right" },
          { key: "state", label: "state", width: "74px" },
          { key: "dtype", label: "dtype", width: "62px" },
          { key: "bytes", label: "bytes (exact)", width: "88px", align: "right" },
          { key: "norm", label: "norm (derived)", width: "92px", align: "right" },
          { key: "hl", label: "event", width: "56px" },
        ]
      : [
          { key: "tensor", label: "tensor / allocation", width: "minmax(150px, 1.4fr)" },
          { key: "aliases", label: "tied aliases", width: "minmax(90px, 1fr)" },
          { key: "rows", label: "rows", width: "78px" },
          { key: "cols", label: "cols", width: "78px" },
          { key: "elems", label: "elements", width: "96px", align: "right" },
          { key: "dtype", label: "dtype", width: "60px" },
          { key: "bytes", label: "bytes (exact)", width: "86px", align: "right" },
          { key: "norm", label: "L2 (derived)", width: "92px", align: "right" },
          { key: "state", label: "status", width: "102px" },
          { key: "hl", label: "event", width: "76px" },
        ]
  ), [mode]);

  const defaultCamera = useMemo(() => ({
    position: [Math.max(3.5, transform.span * 0.82), Math.max(3.5, transform.span * 0.64), Math.max(4.5, transform.span * 1.12)] as [number, number, number],
    target: [0, 0, 0] as [number, number, number],
    fov: 44,
  }), [transform.span]);

  const renderScene = useCallback(
    (ctx: SceneContext) => (
      <MemoryScene ctx={ctx} mode={mode} theme={theme === "dark" ? "dark" : "light"} transform={transform} holes={holes} />
    ),
    [mode, theme, transform, holes],
  );

  return (
    <Viewport
      viewKey={viewKey}
      sceneKind={sceneKind}
      title={title}
      items={items}
      columns={columns}
      selectedIds={selectedIds}
      primaryId={primaryId}
      onSelect={(id, additive) => onSelect(id, additive)}
      onClearSelection={onClearSelection}
      renderScene={renderScene}
      theme={theme === "dark" ? "dark" : "light"}
      defaultCamera={defaultCamera}
      height={height}
      axisLabels={axisLabels}
      legend={legend}
      hud={hud}
      scope={scope}
      currentRevision={currentRevision}
      derivedLabels={derivedLabels}
      tableLabel={tableLabel}
      searchPlaceholder={searchPlaceholder}
      overlay={overlay}
    />
  );
}

export default Memory3D;
