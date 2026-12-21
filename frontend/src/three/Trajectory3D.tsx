import { useCallback, useLayoutEffect, useMemo, useRef } from "react";
import { ThreeEvent, useThree } from "@react-three/fiber";
import { Html, Line } from "@react-three/drei";
import * as THREE from "three";
import type { ViewportScope } from "../store";
import { viewportScopeKey } from "../store";
import { fmt, getRamp, gradientCss, vis } from "../lib/color";
import { Viewport } from "./viewport/Viewport";
import type { SceneContext, ViewportColumn, ViewportItem } from "./viewport/types";
import { useViewportSelection } from "./viewport/selection";
import { normalizePlan, slotLayerText } from "./viewport/plan";
import { additiveFromEvent, isClickGesture, pickHit } from "./viewport/picking";

const MAX_TRAJECTORY_POINTS = 720;

type Props = {
  coords: Float32Array;
  /** Number of stages including the embedding row (coords shape [L, T, 3]). */
  L: number;
  T: number;
  tokens: string[];
  sel: number | null;
  onPick: (t: number) => void;
  onClearSelection?: () => void;
  theme: string;
  scope?: ViewportScope | null;
  currentRevision?: number;
  tokenUids?: number[];
  labels?: { display?: string; coords?: string; sample?: string } | null;
  hud?: React.ReactNode;
  height?: number;
};

const COLUMNS: ViewportColumn[] = [
  { key: "token", label: "token", width: "minmax(88px, 1.3fr)" },
  { key: "pos", label: "#", width: "36px", align: "right" },
  { key: "stage", label: "stage", width: "58px" },
  { key: "slot_id", label: "slot id", width: "96px", title: "stable graph_plan slot id (embedding has none)" },
  { key: "source", label: "source", width: "62px" },
  { key: "x", label: "x (PCA)", width: "64px", align: "right" },
  { key: "y", label: "y (PCA)", width: "64px", align: "right" },
  { key: "z", label: "z (PCA)", width: "64px", align: "right" },
];

type TrajPoint = {
  id: string;
  world: [number, number, number];
  token: number;
  stage: number;
  selectedToken: boolean;
  primary: boolean;
};

function sampleStages(L: number, count: number): number[] {
  if (count >= L) return Array.from({ length: L }, (_, i) => i);
  if (count <= 1) return [L - 1];
  const out: number[] = [];
  for (let i = 0; i < count; i++) out.push(Math.round((i * (L - 1)) / (count - 1)));
  return Array.from(new Set(out));
}

function TrajectoryScene({
  ctx, paths, idsByTS, L, T, tokens, theme,
}: {
  ctx: SceneContext;
  paths: [number, number, number][][];
  idsByTS: string[][];
  L: number;
  T: number;
  tokens: string[];
  theme: "light" | "dark";
}) {
  const ref = useRef<THREE.InstancedMesh>(null);
  const invalidate = useThree((s) => s.invalidate);
  const dim = theme === "dark" ? "#555" : "#c4c4bd";

  const { renderedPoints, selectedTokens, visibleTokens } = useMemo(() => {
    const selectedTokens = new Set<number>();
    const primaryItem = ctx.primaryId ? ctx.byId.get(ctx.primaryId) : null;
    const primaryToken = primaryItem?.extra?.token as number | undefined;
    const primaryStage = primaryItem?.extra?.stage as number | undefined;
    for (let t = 0; t < T; t++) {
      for (let k = 0; k < L; k++) {
        if (ctx.selectedIds.has(idsByTS[t][k])) {
          selectedTokens.add(t);
          break;
        }
      }
    }
    const isolate = ctx.isolate && ctx.selectedIds.size > 0;
    const visibleTokens = new Set<number>();
    if (isolate) {
      selectedTokens.forEach((t) => visibleTokens.add(t));
    } else {
      for (let t = 0; t < T; t++) visibleTokens.add(t);
    }
    const selectedOrder = Array.from(selectedTokens).sort((a, b) => {
      if (a === primaryToken) return -1;
      if (b === primaryToken) return 1;
      return a - b;
    });
    let budget = MAX_TRAJECTORY_POINTS;
    const points: TrajPoint[] = [];
    const push = (t: number, k: number) => {
      if (budget <= 0) return;
      const id = idsByTS[t][k];
      points.push({
        id,
        world: paths[t][k],
        token: t,
        stage: k,
        selectedToken: selectedTokens.has(t),
        primary: id === ctx.primaryId,
      });
      budget--;
    };
    for (const t of selectedOrder) {
      for (let k = 0; k < L; k++) push(t, k);
    }
    const others: number[] = [];
    for (const t of visibleTokens) if (!selectedTokens.has(t)) others.push(t);
    if (others.length && budget > 0) {
      const perToken = Math.max(1, Math.floor(budget / others.length));
      const stages = sampleStages(L, Math.min(L, perToken));
      for (const t of others) for (const k of stages) push(t, k);
    }
    return { renderedPoints: points, selectedTokens, visibleTokens };
  }, [ctx.selectedIds, ctx.primaryId, ctx.byId, ctx.isolate, idsByTS, paths, L, T]);

  useLayoutEffect(() => {
    const m = ref.current;
    if (!m) return;
    const ramp = getRamp("seq");
    const o = new THREE.Object3D();
    const c = new THREE.Color();
    m.count = renderedPoints.length;
    for (let i = 0; i < renderedPoints.length; i++) {
      const p = renderedPoints[i];
      const r = p.primary ? 0.11 : p.selectedToken ? 0.07 : 0.042;
      o.position.set(p.world[0], p.world[1], p.world[2]);
      o.scale.set(r, r, r);
      o.updateMatrix();
      m.setMatrixAt(i, o.matrix);
      if (p.primary) {
        c.set("#f07a1a");
      } else if (p.selectedToken) {
        c.set("#f07a1a");
      } else {
        const rgb = ramp(0.2 + (0.8 * p.stage) / Math.max(1, L - 1));
        c.setRGB(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, THREE.SRGBColorSpace);
      }
      m.setColorAt(i, c);
    }
    m.instanceMatrix.needsUpdate = true;
    if (m.instanceColor) m.instanceColor.needsUpdate = true;
    if (m.boundingSphere) m.boundingSphere = null as any;
    try { (m as any).computeBoundingSphere?.(); } catch {}
    invalidate();
  }, [renderedPoints, L, theme, invalidate]);

  const hitId = (e: ThreeEvent<MouseEvent> | ThreeEvent<PointerEvent>): string | null => {
    const hit = pickHit(e, ctx.clip, ref.current, "instances");
    if (!hit || hit.instanceId === undefined) return null;
    const p = renderedPoints[hit.instanceId];
    return p ? p.id : null;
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

  const labelStyle: React.CSSProperties = {
    fontFamily: "var(--mono)", fontSize: 11, whiteSpace: "pre", pointerEvents: "none",
    padding: "0 3px", borderRadius: 3,
    color: theme === "dark" ? "#eee" : "#111",
    background: theme === "dark" ? "rgba(20,20,20,.75)" : "rgba(255,255,255,.85)",
  };

  return (
    <>
      {Array.from(visibleTokens).map((t) => {
        const on = selectedTokens.has(t);
        return (
          <group key={t}>
            <Line
              points={paths[t]}
              color={on ? "#f07a1a" : dim}
              lineWidth={on ? 3 : 1}
              transparent
              opacity={on ? 1 : 0.6}
            />
            {(on || T <= 24) && ctx.portal.current && (
              <Html portal={ctx.portal as React.RefObject<HTMLElement>} position={paths[t][paths[t].length - 1]}>
                <div style={{ ...labelStyle, fontWeight: on ? 600 : 400 }}>{vis(tokens[t] ?? `#${t}`)}</div>
              </Html>
            )}
            {on && ctx.portal.current && (
              <Html portal={ctx.portal as React.RefObject<HTMLElement>} position={paths[t][0]}>
                <div style={labelStyle}>embedding</div>
              </Html>
            )}
          </group>
        );
      })}
      <instancedMesh
        ref={ref}
        args={[undefined as any, undefined as any, MAX_TRAJECTORY_POINTS]}
        frustumCulled={false}
        onClick={onClick}
        onDoubleClick={onDoubleClick}
        onPointerMove={onPointerMove}
        onPointerOut={() => ctx.onHover(null)}
      >
        <sphereGeometry args={[1, 8, 8]} />
        <meshBasicMaterial />
      </instancedMesh>
    </>
  );
}

export default function Trajectory3D(props: Props) {
  const {
    coords, L, T, tokens, sel, onPick, onClearSelection, theme, scope, currentRevision,
    tokenUids, labels, hud, height = 330,
  } = props;
  const stages = Math.max(0, L);
  const plan = useMemo(() => normalizePlan(scope, Math.max(0, stages - 1)), [scope, stages]);
  const uids = useMemo(() => {
    if (tokenUids && tokenUids.length >= T) return tokenUids.slice(0, T);
    const fromScope = scope?.token_uids;
    if (fromScope && fromScope.length >= T) return fromScope.slice(0, T);
    return Array.from({ length: T }, (_, i) => i);
  }, [tokenUids, scope, T]);

  const built = useMemo(() => {
    let mx = 1e-9;
    for (const v of coords) mx = Math.max(mx, Math.abs(v));
    const scale = 4 / mx;
    const paths: [number, number, number][][] = [];
    for (let t = 0; t < T; t++) {
      const p: [number, number, number][] = [];
      for (let k = 0; k < stages; k++) {
        const idx = (k * T + t) * 3;
        p.push([coords[idx] * scale, coords[idx + 1] * scale, coords[idx + 2] * scale]);
      }
      paths.push(p);
    }
    const items: ViewportItem[] = [];
    const idsByTS: string[][] = Array.from({ length: T }, () => []);
    for (let t = 0; t < T; t++) {
      const text = tokens[t] ?? `#${t}`;
      for (let k = 0; k < stages; k++) {
        const slot = k > 0 ? plan[k - 1] : null;
        const stageKey = k === 0 ? "embed" : slot?.slot_id ?? `slot-${k - 1}`;
        const id = `traj|${uids[t]}|${stageKey}`;
        idsByTS[t][k] = id;
        const world = paths[t][k];
        const slotId = k === 0 ? "—" : slot!.slot_id;
        const source = k === 0 ? "embedding" : slotLayerText(slot!);
        const stageLabel = k === 0 ? "embedding" : `slot ${k - 1}`;
        const label = `token #${t} ${text} · ${k === 0 ? "embedding" : `slot ${k - 1} ${slotId} → ${source}`}`;
        items.push({
          id,
          world,
          label,
          value: null,
          cells: [
            `#${t} ${text.replace(/\n/g, "\\n").slice(0, 14)}`,
            t,
            stageLabel,
            slotId,
            source,
            fmt(world[0], 3),
            fmt(world[1], 3),
            fmt(world[2], 3),
          ],
          searchText: `${id} token ${t} pos ${t} ${text} stage ${k} embedding ${stageLabel} ${slotId} layer ${slot?.source ?? ""} ${source}`,
          extra: { token: t, stage: k, stageKey, uid: uids[t], slot: k > 0 ? k - 1 : null, source: slot?.source ?? null },
        });
      }
    }
    return { items, paths, idsByTS, byId: new Map(items.map((it) => [it.id, it])) };
  }, [coords, stages, T, tokens, plan, uids]);

  const scopeKey = viewportScopeKey(scope, currentRevision);
  const chosenStageRef = useRef<number>(Math.max(0, stages - 1));
  if (chosenStageRef.current >= stages) chosenStageRef.current = Math.max(0, stages - 1);

  const externalPrimaryId = useMemo(() => {
    if (sel === null || sel < 0 || sel >= T || stages === 0) return null;
    const stage = Math.min(Math.max(0, chosenStageRef.current), stages - 1);
    const id = built.idsByTS[sel]?.[stage];
    return id && built.byId.has(id) ? id : null;
  }, [sel, T, stages, built]);

  const selection = useViewportSelection({
    scopeKey,
    items: built.items,
    externalPrimaryId,
    onPrimaryChange: (id) => {
      if (!id) {
        onClearSelection?.();
        return;
      }
      const it = built.byId.get(id);
      if (it) {
        chosenStageRef.current = it.extra.stage;
        onPick(it.extra.token);
      }
    },
  });

  const defaultCamera = useMemo(
    () => ({ position: [0, 1.5, 7] as [number, number, number], target: [0, 0, 0] as [number, number, number], fov: 50 }),
    [],
  );
  const totalPoints = stages * T;
  const derivedLabels = useMemo(() => {
    const out = [labels?.coords, labels?.sample].filter(Boolean) as string[];
    if (totalPoints > MAX_TRAJECTORY_POINTS) {
      out.push(`Sampled display: at most ${MAX_TRAJECTORY_POINTS} layer-token spheres are drawn; unselected paths sample layers and the selected token shows its full path.`);
    } else {
      out.push("Progressive detail: the selected token shows all layers with labels and larger markers.");
    }
    return out;
  }, [labels, totalPoints]);
  const renderScene = useCallback(
    (ctx: SceneContext) => (
      <TrajectoryScene
        ctx={ctx}
        paths={built.paths}
        idsByTS={built.idsByTS}
        L={stages}
        T={T}
        tokens={tokens}
        theme={theme === "dark" ? "dark" : "light"}
      />
    ),
    [built, stages, T, tokens, theme],
  );

  const legend = (
    <div className="vp-legend">
      <span><span className="ramp" style={{ background: gradientCss("seq") }} /> embedding → last layer</span>
      <span><span className="swatch" style={{ background: "#f07a1a" }} /> selected token / point</span>
      <span>path points sampled above {MAX_TRAJECTORY_POINTS} total; selected path full detail</span>
    </div>
  );

  return (
    <Viewport
      viewKey="residual-trajectory"
      sceneKind="trajectory"
      title="Token residual trajectories 3D viewport"
      items={built.items}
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
      hud={hud}
      scope={scope}
      currentRevision={currentRevision}
      scopeNotice={selection.scopeNotice}
      derivedLabels={derivedLabels}
      tableLabel="Trajectory points (PCA-derived coordinates; exact table bound to scope)"
      searchPlaceholder="filter rows (token, slot id, layer…)"
    />
  );
}
