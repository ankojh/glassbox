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

function short(t: any, n = 14): string {
  const s = String(t ?? "").replace(/\n/g, "\\n").replace(/\t/g, "\\t");
  return s.length > n ? `${s.slice(0, n)}…` : s;
}

export type CircuitTransform = {
  center: [number, number, number];
  spacing: number;
  span: number;
};

export function circuitTransform(nodes: AnyObj[]): CircuitTransform {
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

function worldOf(node: AnyObj, transform: CircuitTransform): [number, number, number] {
  const c = Array.isArray(node.coord) ? node.coord : [0, 0, 0];
  return [
    (Number(c[0]) - transform.center[0]) * transform.spacing,
    (Number(c[1]) - transform.center[1]) * transform.spacing,
    (Number(c[2]) - transform.center[2]) * transform.spacing,
  ];
}

function evidenceShort(ev: any): string {
  if (ev === "measured_intervention") return "measured intervention";
  if (ev === "local_gradient") return "local gradient";
  if (ev === "direct_attribution") return "direct attribution";
  if (ev === "input_context") return "input context";
  if (ev === "score_definition") return "score definition";
  return String(ev ?? "—");
}

function valueColor(v: any, maxAbs: number, theme: "light" | "dark", evidence: string, primary: boolean, selected: boolean): THREE.Color {
  if (primary) return new THREE.Color("#f07a1a");
  if (selected) return new THREE.Color(theme === "dark" ? "#fdba74" : "#ea580c");
  if (evidence === "input_context") return new THREE.Color(theme === "dark" ? "#94a3b8" : "#64748b");
  if (evidence === "score_definition") return new THREE.Color(theme === "dark" ? "#34d399" : "#059669");
  if (typeof v !== "number" || !Number.isFinite(v)) return new THREE.Color(theme === "dark" ? "#64748b" : "#94a3b8");
  const t = Math.max(0, Math.min(1, Math.abs(v) / Math.max(maxAbs, 1e-12)));
  const cold = new THREE.Color(theme === "dark" ? "#60a5fa" : "#2563eb");
  const warm = new THREE.Color(theme === "dark" ? "#f87171" : "#dc2626");
  const neutral = new THREE.Color(theme === "dark" ? "#334155" : "#cbd5e1");
  return neutral.lerp(v >= 0 ? warm : cold, Math.sqrt(t));
}

function NodeMesh({
  item,
  ctx,
  theme,
  transform,
  maxAbs,
}: {
  item: ViewportItem;
  ctx: SceneContext;
  theme: "light" | "dark";
  transform: CircuitTransform;
  maxAbs: number;
}) {
  const node = item.extra?.node as AnyObj | undefined;
  if (!node) return null;
  const isolatedOut = ctx.isolate && ctx.selectedIds.size > 0 && !ctx.selectedIds.has(item.id);
  if (isolatedOut) return null;
  const selected = ctx.selectedIds.has(item.id);
  const primary = ctx.primaryId === item.id;
  const size = Math.max(0.11, transform.spacing * 0.44) * (primary ? 1.5 : selected ? 1.25 : 1);
  const color = valueColor(node.value, maxAbs, theme, String(node.evidence ?? ""), primary, selected);
  const clipped = ctx.clip.enabled && ctx.clip.isClipped(item.world);
  if (clipped) return null;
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
    userData: { circuitNodeId: item.id },
  };
  if (node.evidence === "local_gradient") {
    return (
      <mesh {...common}>
        <sphereGeometry args={[size * 0.62, 14, 12]} />
        <meshLambertMaterial color={color} />
      </mesh>
    );
  }
  if (node.evidence === "direct_attribution") {
    return (
      <mesh {...common}>
        <octahedronGeometry args={[size * 0.72, 0]} />
        <meshLambertMaterial color={color} />
      </mesh>
    );
  }
  if (node.evidence === "score_definition") {
    return (
      <mesh {...common}>
        <coneGeometry args={[size * 0.7, size * 1.5, 14]} />
        <meshLambertMaterial color={color} />
      </mesh>
    );
  }
  if (node.evidence === "input_context") {
    return (
      <mesh {...common}>
        <sphereGeometry args={[size * 0.5, 12, 10]} />
        <meshLambertMaterial color={color} />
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

function EdgeLines({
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
      if (selectedIds.includes(e.source) || selectedIds.includes(e.target) || e.source === primaryId || e.target === primaryId) s.add(e.id);
    }
    return s;
  }, [edges, selectedIds, primaryId]);
  const geoData = useMemo(() => {
    const base: number[] = [];
    const hot: number[] = [];
    for (const e of edges) {
      const a = ctx.byId.get(e.source);
      const b = ctx.byId.get(e.target);
      if (!a || !b) continue;
      const target = hotSet.has(e.id) ? hot : base;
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

function CircuitScene({
  ctx,
  theme,
  transform,
  maxAbs,
  edges,
}: {
  ctx: SceneContext;
  theme: "light" | "dark";
  transform: CircuitTransform;
  maxAbs: number;
  edges: AnyObj[];
}) {
  const items = ctx.items;
  return (
    <>
      <ambientLight intensity={0.88} />
      <directionalLight position={[5, 9, 8]} intensity={1.05} />
      <gridHelper args={[Math.max(6, transform.span * transform.spacing * 1.5), 12, theme === "dark" ? "#3a4354" : "#c7ccd4", theme === "dark" ? "#262b36" : "#e3e6eb"]} position={[0, -3.2, 0]} />
      <EdgeLines edges={edges} ctx={ctx} selectedIds={Array.from(ctx.selectedIds)} primaryId={ctx.primaryId} />
      {items.map((it) => (
        <NodeMesh key={it.id} item={it} ctx={ctx} theme={theme} transform={transform} maxAbs={maxAbs} />
      ))}
    </>
  );
}

const COLUMNS: ViewportColumn[] = [
  { key: "node", label: "node", width: "minmax(120px, 1.35fr)" },
  { key: "role", label: "evidence / role", width: "128px" },
  { key: "slot", label: "slot → layer", width: "118px" },
  { key: "token", label: "token / positions", width: "120px" },
  { key: "head", label: "head / ch", width: "64px" },
  { key: "value", label: "value", width: "86px", align: "right" },
  { key: "delta", label: "delta / recovery", width: "118px", align: "right" },
  { key: "conf", label: "CI · n", width: "92px", align: "right" },
  { key: "parents", label: "parents", width: "160px" },
];

export function Circuits3D(props: {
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
  axisLabels: [string, string, string];
  legend?: React.ReactNode;
  hud?: React.ReactNode;
  derivedLabels?: string[];
  overlay?: React.ReactNode;
}) {
  const {
    nodes, edges, scope, currentRevision, theme, selectedIds, primaryId, onSelect, onClearSelection,
    height = 380, axisLabels, legend, hud, derivedLabels = [], overlay,
  } = props;
  const transform = useMemo(() => circuitTransform(nodes), [nodes]);
  const maxAbs = useMemo(() => {
    let m = 1e-12;
    for (const n of nodes) {
      if (n.kind !== "tested_node") continue;
      if (typeof n.value === "number" && Number.isFinite(n.value)) m = Math.max(m, Math.abs(n.value));
    }
    return m;
  }, [nodes]);
  const items = useMemo<ViewportItem[]>(() => {
    return nodes.map((n) => {
      const world = worldOf(n, transform);
      const posTxt = Array.isArray(n.positions) && n.positions.length
        ? (n.positions.length > 4 ? `pos [${n.positions.slice(0, 4).join(",")}…]` : `pos [${n.positions.join(",")}]`)
        : (n.position != null ? `pos ${n.position}` : "—");
      const tokTxt = n.token != null ? `${n.token}` : (n.positions != null ? posTxt : "—");
      const slotTxt = n.slot != null ? `${n.slot} × ${n.slot_id ?? "?"} → L${n.source_layer ?? "?"}` : "—";
      const headTxt = n.head != null ? `h${n.head}` : (n.channel != null ? `c${n.channel}` : (n.step != null ? `step ${n.step}` : "—"));
      const recTxt = n.recovery != null ? `rec ${num(n.recovery, 4)}` : (n.normalized != null ? `norm ${num(n.normalized, 4)}` : "—");
      const ci = n.confidence?.ci95;
      const confTxt = n.confidence ? `${ci ? `[${num(ci[0], 3)}, ${num(ci[1], 3)}]` : "no CI"} · n${n.confidence.n ?? "?"}` : "—";
      const parents = Array.isArray(n.parents) && n.parents.length ? n.parents.join(" ← ") : "—";
      return {
        id: String(n.id),
        world,
        label: `${String(n.label ?? n.id)} · ${evidenceShort(n.evidence)}${n.value != null ? ` · value ${num(n.value, 5)}` : ""}`,
        value: typeof n.value === "number" ? n.value : null,
        extra: { node: n },
        cells: [
          String(n.id),
          `${evidenceShort(n.evidence)}${n.hook ? ` · ${n.hook}` : ""}${n.part ? ` · ${n.part}` : ""}`,
          slotTxt,
          tokTxt,
          headTxt,
          num(n.value, 5),
          n.delta != null || n.recovery != null ? `${n.delta != null ? `Δ ${num(n.delta, 4)}` : ""}${n.recovery != null ? ` ${recTxt}` : ""}`.trim() : "—",
          confTxt,
          parents,
        ],
        searchText: `${n.id} ${n.kind ?? ""} ${n.label ?? ""} ${n.evidence ?? ""} ${n.slot ?? ""} ${n.slot_id ?? ""} ${n.source_layer ?? ""} ${n.token ?? ""} ${n.source_token ?? ""} ${n.hook ?? ""} ${n.head ?? ""} ${n.channel ?? ""} ${n.value ?? ""} ${n.delta ?? ""} ${n.recovery ?? ""} ${n.normalized ?? ""}`,
      };
    });
  }, [nodes, transform]);

  const defaultCamera = useMemo(() => ({
    position: [Math.max(3.8, transform.span * transform.spacing * 0.85), Math.max(3.4, transform.span * transform.spacing * 0.58), Math.max(4.8, transform.span * transform.spacing * 1.05)] as [number, number, number],
    target: [0, 0, 0] as [number, number, number],
    fov: 44,
  }), [transform]);

  const renderScene = useCallback(
    (ctx: SceneContext) => (
      <CircuitScene ctx={ctx} theme={theme} transform={transform} maxAbs={maxAbs} edges={edges} />
    ),
    [theme, transform, maxAbs, edges],
  );

  return (
    <Viewport
      viewKey="circuits-subgraph"
      sceneKind="circuits"
      title="Tested nodes 3D subgraph"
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
      tableLabel="Tested nodes (same exact numbers as heatmap/cells; cube=measured intervention, sphere=local gradient, octahedron=direct attribution)"
      searchPlaceholder="filter nodes (id, evidence, token, layer, value…)"
      overlay={overlay}
    />
  );
}

export default Circuits3D;
