import { useCallback, useEffect, useMemo, useRef } from "react";
import { ThreeEvent } from "@react-three/fiber";
import { Html, Line } from "@react-three/drei";
import * as THREE from "three";
import type { ViewportScope } from "../store";
import { viewportScopeKey } from "../store";
import { fmt, gradientCss } from "../lib/color";
import { Viewport } from "./viewport/Viewport";
import type { SceneContext, ViewportColumn, ViewportItem } from "./viewport/types";
import { useViewportSelection } from "./viewport/selection";
import { additiveFromEvent, isClickGesture, pickHit } from "./viewport/picking";

export type Pt = { x: number; y: number; z: number; label: string; color: [number, number, number]; size?: number; id?: number };

const MAX_CLOUD_POINTS = 3000;

type Props = {
  points: Pt[];
  labels?: { x: number; y: number; z: number; text: string; strong?: boolean }[];
  lines?: { pts: [number, number, number][]; color: string; width?: number }[];
  onPick?: (i: number) => void;
  onPickId?: (id: number | null) => void;
  theme: string;
  scale?: number;
  scope?: ViewportScope | null;
  currentRevision?: number;
  tokenIds?: number[];
  texts?: string[];
  contextIds?: number[];
  norms?: Float32Array | null;
  labelsInfo?: { display?: string; coords?: string; sample?: string } | null;
  height?: number;
  hud?: React.ReactNode;
};

const COLUMNS: ViewportColumn[] = [
  { key: "id", label: "token id", width: "72px", align: "right" },
  { key: "text", label: "token", width: "minmax(84px, 1.3fr)" },
  { key: "ctx", label: "context", width: "62px" },
  { key: "x", label: "x (PCA)", width: "64px", align: "right" },
  { key: "y", label: "y (PCA)", width: "64px", align: "right" },
  { key: "z", label: "z (PCA)", width: "64px", align: "right" },
  { key: "norm", label: "emb norm", width: "76px", align: "right", title: "Python-derived L2 norm of the embedding row" },
];

type CloudEntry = {
  id: string;
  origIndex: number;
  tokenId: number;
  text: string;
  inCtx: boolean;
  norm: number | null;
  world: [number, number, number];
  pt: Pt;
};

function budgetIndices(points: Pt[], tokenIds: number[], contextIds: number[] | undefined, maxPoints: number): number[] {
  const n = points.length;
  if (n <= maxPoints) return Array.from({ length: n }, (_, i) => i);
  const ctxSet = new Set(contextIds ?? []);
  const keep = new Set<number>();
  // Always keep context points first so highlighted tokens are never dropped.
  for (let i = 0; i < n && keep.size < maxPoints; i++) {
    if (ctxSet.has(tokenIds[i])) keep.add(i);
  }
  const remaining = maxPoints - keep.size;
  if (remaining > 0) {
    const pool: number[] = [];
    for (let i = 0; i < n; i++) if (!keep.has(i)) pool.push(i);
    const step = pool.length / remaining;
    for (let j = 0; j < remaining; j++) keep.add(pool[Math.min(pool.length - 1, Math.floor(j * step))]);
  }
  return Array.from(keep).sort((a, b) => a - b);
}

function CloudScene({
  ctx, entries, labels, lines, scale, theme,
}: {
  ctx: SceneContext;
  entries: CloudEntry[];
  labels: { x: number; y: number; z: number; text: string; strong?: boolean }[];
  lines: { pts: [number, number, number][]; color: string; width?: number }[];
  scale: number;
  theme: "light" | "dark";
}) {
  const pointsRef = useRef<THREE.Points>(null);
  const isolateActive = ctx.isolate && ctx.selectedIds.size > 0;

  const { geo, itemIds, origIndices } = useMemo(() => {
    const visible = isolateActive ? entries.filter((e) => ctx.selectedIds.has(e.id)) : entries;
    const pos = new Float32Array(visible.length * 3);
    const col = new Float32Array(visible.length * 3);
    const ids: string[] = new Array(visible.length);
    const orig: number[] = new Array(visible.length);
    for (let i = 0; i < visible.length; i++) {
      const e = visible[i];
      pos[i * 3] = e.world[0];
      pos[i * 3 + 1] = e.world[1];
      pos[i * 3 + 2] = e.world[2];
      col[i * 3] = e.pt.color[0];
      col[i * 3 + 1] = e.pt.color[1];
      col[i * 3 + 2] = e.pt.color[2];
      ids[i] = e.id;
      orig[i] = e.origIndex;
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    g.userData.itemIds = ids;
    g.userData.origIndices = orig;
    g.computeBoundingSphere();
    return { geo: g, itemIds: ids, origIndices: orig };
  }, [entries, isolateActive, ctx.selectedIds]);

  useEffect(() => () => geo.dispose(), [geo]);

  const selectedEntries = useMemo(
    () => entries.filter((e) => ctx.selectedIds.has(e.id)),
    [entries, ctx.selectedIds],
  );
  const selGeo = useMemo(() => {
    const pos = new Float32Array(selectedEntries.length * 3);
    selectedEntries.forEach((e, i) => {
      pos[i * 3] = e.world[0];
      pos[i * 3 + 1] = e.world[1];
      pos[i * 3 + 2] = e.world[2];
    });
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.computeBoundingSphere();
    return g;
  }, [selectedEntries]);
  useEffect(() => () => selGeo.dispose(), [selGeo]);

  const hitId = (e: ThreeEvent<MouseEvent> | ThreeEvent<PointerEvent>): string | null => {
    const hit = pickHit(e, ctx.clip, pointsRef.current, "points");
    if (!hit || hit.index === undefined) return null;
    const local = hit.index;
    const g = hit.object?.geometry ?? geo;
    const ids = (g?.userData?.itemIds ?? itemIds) as string[];
    return ids[local] ?? null;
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

  const labelStyle = (strong?: boolean): React.CSSProperties => ({
    fontFamily: "var(--mono)", fontSize: strong ? 12 : 10.5, whiteSpace: "pre", pointerEvents: "none",
    color: theme === "dark" ? "#eee" : "#111",
    background: theme === "dark" ? "rgba(20,20,20,.75)" : "rgba(255,255,255,.8)",
    padding: "0 3px", borderRadius: 3, fontWeight: strong ? 600 : 400, transform: "translate(6px,-50%)",
  });

  return (
    <>
      {lines.map((l, i) => (
        <Line
          key={i}
          points={l.pts.map((p) => p.map((v) => v * scale) as [number, number, number])}
          color={l.color}
          lineWidth={l.width ?? 1.5}
        />
      ))}
      <points
        ref={pointsRef}
        geometry={geo}
        onPointerMove={onPointerMove}
        onPointerOut={() => ctx.onHover(null)}
        onClick={onClick}
        onDoubleClick={onDoubleClick}
      >
        <pointsMaterial size={0.09} vertexColors sizeAttenuation />
      </points>
      {selectedEntries.length > 0 && (
        <points geometry={selGeo} renderOrder={20}>
          <pointsMaterial size={0.17} color="#f07a1a" sizeAttenuation depthTest={false} transparent opacity={0.95} />
        </points>
      )}
      {ctx.portal.current && labels.slice(0, 100).map((l, i) => (
        <Html portal={ctx.portal as React.RefObject<HTMLElement>} key={i} position={[l.x * scale, l.y * scale, l.z * scale]} zIndexRange={[10, 0]}>
          <div style={labelStyle(l.strong)}>{l.text}</div>
        </Html>
      ))}
    </>
  );
}

export default function PointCloud3D(props: Props) {
  const {
    points, labels = [], lines = [], onPick, onPickId, theme, scale = 1, scope, currentRevision,
    tokenIds, texts, contextIds, norms, labelsInfo, height = 340, hud,
  } = props;

  const ids = useMemo<number[]>(() => {
    if (tokenIds && tokenIds.length >= points.length) return tokenIds.slice(0, points.length);
    return points.map((p, i) => p.id ?? i);
  }, [points, tokenIds]);
  const ctxSet = useMemo(() => new Set(contextIds ?? []), [contextIds]);
  const keptIndices = useMemo(() => budgetIndices(points, ids, contextIds, MAX_CLOUD_POINTS), [points, ids, contextIds]);
  const truncated = keptIndices.length < points.length;

  const entries = useMemo<CloudEntry[]>(() => {
    return keptIndices.map((origIndex) => {
      const pt = points[origIndex];
      const tokenId = ids[origIndex];
      const text = texts && texts.length > origIndex ? texts[origIndex] : pt.label;
      const world: [number, number, number] = [pt.x * scale, pt.y * scale, pt.z * scale];
      const normVal = norms && origIndex < norms.length ? norms[origIndex] : null;
      return {
        id: `cloud|${tokenId}`,
        origIndex,
        tokenId,
        text,
        inCtx: ctxSet.has(tokenId),
        norm: normVal !== null && Number.isFinite(normVal) ? normVal : null,
        world,
        pt,
      };
    });
  }, [keptIndices, points, ids, texts, scale, norms, ctxSet]);

  const items = useMemo<ViewportItem[]>(() => entries.map((e) => {
    const text = e.text.replace(/\n/g, "\\n");
    return {
      id: e.id,
      world: e.world,
      label: e.pt.label,
      value: e.norm,
      cells: [
        e.tokenId,
        text.length > 22 ? `${text.slice(0, 22)}…` : text,
        e.inCtx ? "yes" : "",
        fmt(e.world[0], 3),
        fmt(e.world[1], 3),
        fmt(e.world[2], 3),
        e.norm !== null ? fmt(e.norm, 3) : "—",
      ],
      searchText: `${e.id} token ${e.tokenId} ${e.text} ${e.pt.label} ${e.inCtx ? "context" : ""}`,
      extra: { tokenId: e.tokenId, origIndex: e.origIndex, inCtx: e.inCtx, norm: e.norm },
    };
  }), [entries]);

  const byId = useMemo(() => new Map(items.map((it) => [it.id, it])), [items]);
  const scopeKey = viewportScopeKey(scope, currentRevision);

  const selection = useViewportSelection({
    scopeKey,
    items,
    onPrimaryChange: (id) => {
      if (!id) {
        onPickId?.(null);
        return;
      }
      const it = byId.get(id);
      if (it) {
        onPick?.(it.extra.origIndex);
        onPickId?.(it.extra.tokenId);
      }
    },
  });

  const defaultCamera = useMemo(
    () => ({ position: [0, 0, 6.5] as [number, number, number], target: [0, 0, 0] as [number, number, number], fov: 50 }),
    [],
  );
  const derivedLabels = useMemo(() => {
    const out = [labelsInfo?.coords, labelsInfo?.sample].filter(Boolean) as string[];
    if (truncated) out.push(`Sampled point budget: showing ${entries.length} of ${points.length} points (context tokens kept first).`);
    return out;
  }, [labelsInfo, truncated, entries.length, points.length]);
  const renderScene = useCallback(
    (ctx: SceneContext) => (
      <CloudScene
        ctx={ctx}
        entries={entries}
        labels={labels}
        lines={lines}
        scale={scale}
        theme={theme === "dark" ? "dark" : "light"}
      />
    ),
    [entries, labels, lines, scale, theme],
  );

  const legend = (
    <div className="vp-legend">
      <span><span className="dot" style={{ background: "#f0801a" }} /> tokens in your context</span>
      <span><span className="ramp" style={{ background: gradientCss("seq") }} /> embedding norm</span>
      <span>hover for names · drag to orbit · orange halo = selected</span>
    </div>
  );

  return (
    <Viewport
      viewKey="embeddings-cloud"
      sceneKind="cloud"
      title="Embedding space 3D viewport"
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
      axisLabels={["PCA axis 1 (derived)", "PCA axis 2 (derived)", "PCA axis 3 (derived)"]}
      legend={legend}
      hud={hud ?? (truncated ? `${entries.length} / ${points.length} points` : undefined)}
      scope={scope}
      currentRevision={currentRevision}
      scopeNotice={selection.scopeNotice}
      derivedLabels={derivedLabels}
      tableLabel="Embedding points (PCA-derived coordinates and embedding norms)"
      searchPlaceholder="filter rows (token, id, context…)"
    />
  );
}
