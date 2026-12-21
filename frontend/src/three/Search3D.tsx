import React, { useCallback, useLayoutEffect, useMemo, useRef } from "react";
import { ThreeEvent, useThree } from "@react-three/fiber";
import * as THREE from "three";
import { Viewport } from "./viewport/Viewport";
import type { SceneContext, ViewportColumn, ViewportItem } from "./viewport/types";
import type { ViewportScope } from "../store";
import { additiveFromEvent, isClickGesture } from "./viewport/picking";

type AnyObj = Record<string, any>;

function num(v: any, digits = 5): string {
  if (v === null || v === undefined) return "—";
  if (typeof v !== "number") return String(v);
  if (!Number.isFinite(v)) return v > 0 ? "∞" : v < 0 ? "−∞" : "NaN";
  if (Object.is(v, -0)) return "0";
  const av = Math.abs(v);
  if (av !== 0 && (av < 1e-4 || av >= 1e6)) return `${v > 0 ? "" : "−"}${Math.abs(v).toExponential(Math.max(1, digits - 1))}`;
  const s = String(Number(v.toPrecision(digits)));
  return v < 0 ? `−${s.replace("-", "")}` : s;
}

function short(t: any, n = 18): string {
  const s = String(t ?? "").replace(/\n/g, "\\n").replace(/\t/g, "\\t");
  return s.length > n ? `${s.slice(0, n)}…` : s;
}

export type SearchTransform = {
  center: [number, number, number];
  spacing: number;
  span: number;
};

export function searchTransform(nodes: AnyObj[]): SearchTransform {
  const mn = [Infinity, Infinity, Infinity];
  const mx = [-Infinity, -Infinity, -Infinity];
  let any = false;
  for (const n of nodes) {
    const c = n.coord;
    if (!Array.isArray(c) || c.length !== 3) continue;
    for (let k = 0; k < 3; k++) {
      const v = Number(c[k]);
      if (!Number.isFinite(v)) continue;
      any = true;
      if (v < mn[k]) mn[k] = v;
      if (v > mx[k]) mx[k] = v;
    }
  }
  if (!any) return { center: [0, 0, 0], spacing: 1, span: 3 };
  const center: [number, number, number] = [(mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, (mn[2] + mx[2]) / 2];
  const span = Math.max(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2], 1);
  const spacing = Math.max(0.16, Math.min(1.15, 6.2 / Math.max(span, 1)));
  return { center, spacing, span };
}

function worldOf(node: AnyObj, transform: SearchTransform): [number, number, number] {
  const c = Array.isArray(node.coord) ? node.coord : [0, 0, 0];
  return [
    (Number(c[0]) - transform.center[0]) * transform.spacing,
    (Number(c[1]) - transform.center[1]) * transform.spacing,
    (Number(c[2]) - transform.center[2]) * transform.spacing,
  ];
}

function statusTone(node: AnyObj): "root" | "active" | "stopped" | "pruned" {
  if (node.status === "root" || node.id === "n0") return "root";
  if (node.pruned || !node.retained) return "pruned";
  if (node.stopped) return "stopped";
  return "active";
}

function searchColor(node: AnyObj, theme: "light" | "dark", primary: boolean, selected: boolean): THREE.Color {
  if (primary) return new THREE.Color("#f07a1a");
  if (selected) return new THREE.Color(theme === "dark" ? "#fdba74" : "#ea580c");
  const tone = statusTone(node);
  if (tone === "root") return new THREE.Color(theme === "dark" ? "#34d399" : "#059669");
  if (tone === "stopped") return new THREE.Color(theme === "dark" ? "#c084fc" : "#7c3aed");
  if (tone === "pruned") return new THREE.Color(theme === "dark" ? "#64748b" : "#94a3b8");
  return new THREE.Color(theme === "dark" ? "#22d3ee" : "#0e7490");
}

function SearchNodeMesh({
  item,
  ctx,
  theme,
  transform,
}: {
  item: ViewportItem;
  ctx: SceneContext;
  theme: "light" | "dark";
  transform: SearchTransform;
}) {
  const node = item.extra?.node as AnyObj | undefined;
  if (!node) return null;
  if (ctx.isolate && ctx.selectedIds.size > 0 && !ctx.selectedIds.has(item.id)) return null;
  const clipped = ctx.clip.enabled && ctx.clip.isClipped(item.world);
  if (clipped) return null;
  const selected = ctx.selectedIds.has(item.id);
  const primary = ctx.primaryId === item.id;
  const tone = statusTone(node);
  const base = Math.max(0.12, transform.spacing * 0.42);
  const size = base * (primary ? 1.6 : selected ? 1.3 : 1) * (tone === "pruned" ? 0.72 : 1);
  const color = searchColor(node, theme, primary, selected);
  const onPick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    if (!isClickGesture(e)) return;
    ctx.onPick(item.id, additiveFromEvent(e));
  };
  const onHover = (e: ThreeEvent<PointerEvent>) => {
    e.stopPropagation();
    ctx.onHover(item.id);
  };
  const common = {
    position: item.world as [number, number, number],
    onClick: onPick,
    onDoubleClick: (e: ThreeEvent<MouseEvent>) => { e.stopPropagation(); ctx.onFocusPick(item.id); },
    onPointerMove: onHover,
    onPointerOut: () => ctx.onHover(null),
    userData: { searchNodeId: item.id },
  };
  if (tone === "root") {
    return (
      <mesh {...common}>
        <sphereGeometry args={[size * 0.9, 16, 14]} />
        <meshLambertMaterial color={color} />
      </mesh>
    );
  }
  if (tone === "stopped") {
    return (
      <mesh {...common}>
        <coneGeometry args={[size * 0.85, size * 1.7, 14]} />
        <meshLambertMaterial color={color} />
      </mesh>
    );
  }
  if (tone === "pruned") {
    return (
      <mesh {...common}>
        <octahedronGeometry args={[size * 0.8, 0]} />
        <meshLambertMaterial color={color} transparent opacity={0.62} />
      </mesh>
    );
  }
  return (
    <mesh {...common}>
      <boxGeometry args={[size, size, size]} />
      <meshLambertMaterial color={color} />
    </mesh>
  );
}

function SearchEdgeLines({
  edges,
  ctx,
  selectedIds,
  primaryId,
}: {
  edges: AnyObj[];
  ctx: SceneContext;
  selectedIds: string[];
  primaryId: string | null;
}) {
  const invalidate = useThree((s) => s.invalidate);
  const baseRef = useRef<THREE.LineSegments>(null);
  const hotRef = useRef<THREE.LineSegments>(null);
  const hotSet = useMemo(() => {
    const s = new Set<string>();
    for (const e of edges) {
      if (selectedIds.includes(e.source) || selectedIds.includes(e.target) || e.source === primaryId || e.target === primaryId) s.add(String(e.id));
    }
    return s;
  }, [edges, selectedIds, primaryId]);
  const geoData = useMemo(() => {
    const base: number[] = [];
    const hot: number[] = [];
    for (const e of edges) {
      const a = ctx.byId.get(String(e.source));
      const b = ctx.byId.get(String(e.target));
      if (!a || !b) continue;
      const target = hotSet.has(String(e.id)) ? hot : base;
      target.push(a.world[0], a.world[1], a.world[2], b.world[0], b.world[1], b.world[2]);
    }
    return { base: new Float32Array(base), hot: new Float32Array(hot) };
  }, [edges, ctx.byId, hotSet]);
  useLayoutEffect(() => {
    const base = baseRef.current;
    if (base) {
      base.geometry.dispose();
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(geoData.base, 3));
      base.geometry = g;
    }
    const hot = hotRef.current;
    if (hot) {
      hot.geometry.dispose();
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(geoData.hot, 3));
      hot.geometry = g;
    }
    invalidate();
  }, [geoData, invalidate]);
  const dim = ctx.isolate && ctx.selectedIds.size > 0;
  return (
    <>
      <lineSegments ref={baseRef} frustumCulled={false}>
        <lineBasicMaterial color={ctx.theme === "dark" ? "#475569" : "#94a3b8"} transparent opacity={dim ? 0.18 : 0.55} />
      </lineSegments>
      <lineSegments ref={hotRef} frustumCulled={false}>
        <lineBasicMaterial color="#f07a1a" transparent opacity={0.95} />
      </lineSegments>
    </>
  );
}

function SearchScene({
  ctx,
  theme,
  transform,
  edges,
}: {
  ctx: SceneContext;
  theme: "light" | "dark";
  transform: SearchTransform;
  edges: AnyObj[];
}) {
  return (
    <>
      <ambientLight intensity={0.88} />
      <directionalLight position={[5, 9, 8]} intensity={1.05} />
      <gridHelper args={[Math.max(6, transform.span * transform.spacing * 1.5), 12, theme === "dark" ? "#3a4354" : "#c7ccd4", theme === "dark" ? "#262b36" : "#e3e6eb"]} position={[0, -3.2, 0]} />
      <SearchEdgeLines edges={edges} ctx={ctx} selectedIds={Array.from(ctx.selectedIds)} primaryId={ctx.primaryId} />
      {ctx.items.map((it) => (
        <SearchNodeMesh key={it.id} item={it} ctx={ctx} theme={theme} transform={transform} />
      ))}
    </>
  );
}

const COLUMNS: ViewportColumn[] = [
  { key: "rank", label: "rank", width: "42px", align: "right", title: "final rank for current frontier/stopped candidates; otherwise table order" },
  { key: "node", label: "node / edge", width: "94px" },
  { key: "token", label: "token", width: "96px" },
  { key: "depth", label: "depth", width: "42px", align: "right" },
  { key: "logprob", label: "logprob", width: "76px", align: "right" },
  { key: "cum", label: "cumulative", width: "82px", align: "right" },
  { key: "norm", label: "length norm", width: "82px", align: "right" },
  { key: "stopped", label: "stopped / frozen", width: "104px" },
  { key: "seed", label: "seed", width: "48px", align: "right" },
  { key: "pruning", label: "pruning reason", width: "96px" },
  { key: "prefix", label: "prefix / shared", width: "114px" },
];

export function Search3D(props: {
  nodes: AnyObj[];
  edges: AnyObj[];
  scope?: ViewportScope | null;
  currentRevision?: number;
  theme: "light" | "dark";
  selectedIds: string[];
  primaryId: string | null;
  onSelect: (id: string, additive: boolean) => void;
  onClearSelection: () => void;
  height?: number;
  axisLabels?: [string, string, string];
  legend?: React.ReactNode;
  hud?: React.ReactNode;
  derivedLabels?: string[];
  overlay?: React.ReactNode;
  sceneKind?: string;
  viewKey?: string;
  tableLabel?: string;
}) {
  const {
    nodes, edges, scope, currentRevision, theme, selectedIds, primaryId, onSelect, onClearSelection,
    height = 380,
    axisLabels = ["depth", "sibling lane", "length-normalized score"],
    legend, hud, derivedLabels = [], overlay,
    sceneKind = "search-tree", viewKey = "search-tree",
    tableLabel = "Ranked search nodes (equivalent to the 3D tree: exact edge logprob, cumulative and length-normalized scores, stopped/seed/pruning/prefix)",
  } = props;
  const transform = useMemo(() => searchTransform(nodes), [nodes]);
  const items = useMemo<ViewportItem[]>(() => {
    return nodes.map((n) => {
      const world = worldOf(n, transform);
      const rankTxt = n.final_rank != null ? `#${n.final_rank}` : (n.candidate_rank != null ? `c${n.candidate_rank}` : "—");
      const tokTxt = n.depth === 0 ? "∅ prompt" : short(n.token_text ?? n.label ?? "", 16);
      const stopTxt = n.stopped ? `yes · ${String(n.stop_reason ?? "frozen")}` : (n.pruned ? "no (pruned)" : "no");
      const pruningTxt = n.pruning_reason ? String(n.pruning_reason) : (n.pruned ? "pruned" : "retained");
      const prefixTxt = n.depth === 0 ? `${String(n.prefix_id ?? "")} root` : `${String(n.prefix_id ?? "")}${n.shared_prefix ? ` · shared×${(n.shared_prefix_with?.length ?? 0) + 1}` : ""}`;
      return {
        id: String(n.id),
        world,
        label: `${String(n.id)} · ${String(n.edge_id)} · depth ${n.depth} · token ${tokTxt} · logprob ${num(n.logprob, 5)} · cum ${num(n.cumulative_score, 5)} · norm ${num(n.normalized_score, 5)} · ${n.stopped ? `frozen(${n.stop_reason})` : (n.pruned ? `pruned(${n.pruning_reason})` : String(n.status))}${n.retained && !n.pruned ? " · can fork" : ""}`,
        value: typeof n.normalized_score === "number" ? n.normalized_score : null,
        extra: { node: n },
        cells: [
          rankTxt,
          `${String(n.id)} / ${String(n.edge_id)}`,
          tokTxt,
          String(n.depth),
          num(n.logprob, 5),
          num(n.cumulative_score, 5),
          num(n.normalized_score, 5),
          stopTxt,
          String(n.seed ?? "—"),
          pruningTxt,
          prefixTxt,
        ],
        searchText: `${n.id} ${n.edge_id} ${n.parent_id ?? ""} ${n.status} ${n.token_id ?? ""} ${n.token_text ?? ""} ${n.text ?? ""} ${n.depth ?? ""} ${n.logprob ?? ""} ${n.cumulative_score ?? ""} ${n.normalized_score ?? ""} ${n.stop_reason ?? ""} ${n.seed ?? ""} ${n.pruning_reason ?? ""} ${n.prefix_id ?? ""} ${n.parent_prefix_id ?? ""} ${n.shared_prefix ? "shared" : ""} ${n.retained ? "retained" : "pruned"}`,
      };
    });
  }, [nodes, transform]);

  const defaultCamera = useMemo(() => ({
    position: [Math.max(4.0, transform.span * transform.spacing * 0.9), Math.max(3.4, transform.span * transform.spacing * 0.55), Math.max(5.0, transform.span * transform.spacing * 1.05)] as [number, number, number],
    target: [0, 0, 0] as [number, number, number],
    fov: 44,
  }), [transform]);

  const renderScene = useCallback(
    (ctx: SceneContext) => (
      <SearchScene ctx={ctx} theme={theme} transform={transform} edges={edges} />
    ),
    [theme, transform, edges],
  );

  return (
    <Viewport
      viewKey={viewKey}
      sceneKind={sceneKind}
      title="Branch search tree"
      items={items}
      columns={COLUMNS}
      selectedIds={selectedIds}
      primaryId={primaryId}
      onSelect={(id, additive) => onSelect(id, additive)}
      onClearSelection={onClearSelection}
      renderScene={renderScene}
      theme={theme}
      defaultCamera={defaultCamera}
      height={height}
      axisLabels={axisLabels}
      legend={legend}
      hud={hud}
      scope={scope}
      currentRevision={currentRevision}
      derivedLabels={derivedLabels}
      tableLabel={tableLabel}
      searchPlaceholder="filter nodes (id, token, status, seed, pruning, prefix…)"
      overlay={overlay}
    />
  );
}

export default Search3D;
