import { useCallback, useLayoutEffect, useMemo, useRef } from "react";
import { ThreeEvent, useThree } from "@react-three/fiber";
import * as THREE from "three";
import type { ViewportScope } from "../store";
import { viewportScopeKey } from "../store";
import { fmt, getRamp, gradientCss } from "../lib/color";
import { Viewport } from "./viewport/Viewport";
import type { SceneContext, ViewportColumn, ViewportItem } from "./viewport/types";
import { useViewportSelection } from "./viewport/selection";
import { normalizePlan, slotLayerText } from "./viewport/plan";
import { additiveFromEvent, isClickGesture, pickHit } from "./viewport/picking";

type Props = {
  values: Float32Array;
  L: number;
  T: number;
  selPos: number | null;
  selLayer: number;
  onPick: (layer: number, pos: number) => void;
  onClearSelection?: () => void;
  theme: string;
  scope?: ViewportScope | null;
  currentRevision?: number;
  tokenUids?: number[];
  tokenTexts?: string[];
  metricLabel?: string;
  labels?: { display?: string; values?: string; height?: string } | null;
  hud?: React.ReactNode;
  height?: number;
};

const COLUMNS: ViewportColumn[] = [
  { key: "token", label: "token", width: "minmax(92px, 1.4fr)" },
  { key: "pos", label: "#", width: "40px", align: "right", title: "token position" },
  { key: "slot", label: "slot", width: "44px", align: "right", title: "execution slot" },
  { key: "slot_id", label: "slot id (graph_plan)", width: "104px" },
  { key: "source", label: "source layer", width: "88px" },
  { key: "value", label: "norm (derived)", width: "104px", align: "right" },
];

function shortText(t: string, n = 14): string {
  const s = t.replace(/\n/g, "\\n");
  return s.length > n ? `${s.slice(0, n)}…` : s;
}

function SkylineScene({
  ctx, values, L, T, sx, maxVal, minVal, theme, slotIds, uids,
}: {
  ctx: SceneContext;
  values: Float32Array;
  L: number;
  T: number;
  sx: number;
  maxVal: number;
  minVal: number;
  theme: "light" | "dark";
  slotIds: string[];
  uids: number[];
}) {
  const ref = useRef<THREE.InstancedMesh>(null);
  const invalidate = useThree((s) => s.invalidate);
  const primaryExtra = ctx.primaryId ? ctx.byId.get(ctx.primaryId)?.extra : null;

  useLayoutEffect(() => {
    const m = ref.current;
    if (!m) return;
    const ramp = getRamp("seq");
    const o = new THREE.Object3D();
    const c = new THREE.Color();
    const hasSel = ctx.selectedIds.size > 0;
    for (let l = 0; l < L; l++) {
      for (let t = 0; t < T; t++) {
        const i = l * T + t;
        const id = `sky|${slotIds[l]}|${uids[t]}`;
        const hidden = ctx.isolate && hasSel && !ctx.selectedIds.has(id);
        const v = Math.max(0, Math.log(Math.max(values[i], minVal) / minVal) / Math.log(maxVal / minVal || 2));
        const h = 0.05 + v * 6;
        o.position.set((t - T / 2) * sx, h / 2, (l - L / 2) * 0.9);
        o.scale.set(hidden ? 0 : sx * 0.82, hidden ? 0 : h, hidden ? 0 : 0.7);
        o.updateMatrix();
        m.setMatrixAt(i, o.matrix);
        const rgb = ramp(0.12 + 0.88 * v);
        c.setRGB(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, THREE.SRGBColorSpace);
        const selected = ctx.selectedIds.has(id);
        const rowCol = !!primaryExtra && (primaryExtra.pos === t || primaryExtra.slot === l);
        if (selected) c.offsetHSL(0, 0, theme === "dark" ? 0.2 : -0.2);
        else if (rowCol) c.offsetHSL(0, 0, theme === "dark" ? 0.12 : -0.12);
        m.setColorAt(i, c);
      }
    }
    m.instanceMatrix.needsUpdate = true;
    if (m.instanceColor) m.instanceColor.needsUpdate = true;
    if (m.boundingSphere) m.boundingSphere = null as any;
    try { (m as any).computeBoundingSphere?.(); } catch {}
    invalidate();
  }, [values, L, T, sx, maxVal, minVal, theme, ctx.selectedIds, ctx.primaryId, ctx.isolate, primaryExtra, slotIds, uids, invalidate]);

  const hitId = (e: ThreeEvent<MouseEvent> | ThreeEvent<PointerEvent>): string | null => {
    const hit = pickHit(e, ctx.clip, ref.current, "instances");
    if (!hit || hit.instanceId === undefined) return null;
    const idx = hit.instanceId;
    if (idx < 0 || idx >= L * T) return null;
    const l = Math.floor(idx / T);
    const t = idx % T;
    const id = `sky|${slotIds[l]}|${uids[t]}`;
    if (ctx.isolate && ctx.selectedIds.size > 0 && !ctx.selectedIds.has(id)) return null;
    return id;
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
      <ambientLight intensity={0.75} />
      <directionalLight position={[10, 25, 10]} intensity={1.2} />
      <instancedMesh
        ref={ref}
        args={[undefined as any, undefined as any, Math.max(1, L * T)]}
        frustumCulled={false}
        onClick={onClick}
        onDoubleClick={onDoubleClick}
        onPointerMove={onPointerMove}
        onPointerOut={() => ctx.onHover(null)}
      >
        <boxGeometry args={[1, 1, 1]} />
        <meshLambertMaterial />
      </instancedMesh>
      <gridHelper
        args={[Math.max(T * sx, L) + 6, 12, theme === "dark" ? "#333" : "#ccc", theme === "dark" ? "#262626" : "#e4e4e0"]}
      />
    </>
  );
}

export default function Skyline3D(props: Props) {
  const {
    values, L, T, selPos, selLayer, onPick, onClearSelection, theme, scope, currentRevision,
    tokenUids, tokenTexts, metricLabel, labels, hud, height = 330,
  } = props;
  const sx = useMemo(() => Math.min(1, 40 / Math.max(T, 1)), [T]);
  const plan = useMemo(() => normalizePlan(scope, L), [scope, L]);
  const slotIds = useMemo(() => plan.map((p) => p.slot_id), [plan]);
  const uids = useMemo(() => {
    if (tokenUids && tokenUids.length >= T) return tokenUids.slice(0, T);
    const fromScope = scope?.token_uids;
    if (fromScope && fromScope.length >= T) return fromScope.slice(0, T);
    return Array.from({ length: T }, (_, i) => i);
  }, [tokenUids, scope, T]);
  const texts = useMemo(() => {
    if (tokenTexts && tokenTexts.length >= T) return tokenTexts.slice(0, T);
    return Array.from({ length: T }, (_, i) => `#${i}`);
  }, [tokenTexts, T]);
  const { maxVal, minVal } = useMemo(() => {
    let max = 1e-6, min = Infinity;
    for (const v of values) if (isFinite(v) && v > 0) { if (v > max) max = v; if (v < min) min = v; }
    return { maxVal: max, minVal: isFinite(min) ? min : 1e-6 };
  }, [values]);

  const items = useMemo<ViewportItem[]>(() => {
    const out: ViewportItem[] = [];
    for (let l = 0; l < L; l++) {
      for (let t = 0; t < T; t++) {
        const idx = l * T + t;
        const v = values[idx];
        const norm = Math.max(0, Math.log(Math.max(v, minVal) / minVal) / Math.log(maxVal / minVal || 2));
        const h = 0.05 + norm * 6;
        const world: [number, number, number] = [(t - T / 2) * sx, h, (l - L / 2) * 0.9];
        const slot = plan[l];
        const id = `sky|${slot.slot_id}|${uids[t]}`;
        const text = texts[t];
        const label = `token #${t} ${text} · slot ${l} ${slot.slot_id} → ${slotLayerText(slot)}`;
        out.push({
          id,
          world,
          label,
          value: v,
          cells: [
            `#${t} ${shortText(text)}`,
            t,
            l,
            slot.slot_id,
            slotLayerText(slot),
            fmt(v, 4),
          ],
          searchText: `${id} token ${t} pos ${t} ${text} slot ${l} ${slot.slot_id} layer ${slot.source} ${slotLayerText(slot)} ${metricLabel ?? ""}`,
          extra: { slot: l, pos: t, slotId: slot.slot_id, source: slot.source, uid: uids[t] },
        });
      }
    }
    return out;
  }, [values, L, T, sx, maxVal, minVal, plan, uids, texts, metricLabel]);

  const byId = useMemo(() => new Map(items.map((it) => [it.id, it])), [items]);
  const scopeKey = viewportScopeKey(scope, currentRevision);
  const externalPrimaryId = useMemo(() => {
    if (selPos === null || selPos < 0 || selPos >= T) return null;
    if (selLayer < 0 || selLayer >= L) return null;
    const id = `sky|${plan[selLayer].slot_id}|${uids[selPos]}`;
    return byId.has(id) ? id : null;
  }, [selPos, selLayer, T, L, plan, uids, byId]);

  const selection = useViewportSelection({
    scopeKey,
    items,
    externalPrimaryId,
    onPrimaryChange: (id) => {
      if (!id) {
        onClearSelection?.();
        return;
      }
      const it = byId.get(id);
      if (it) onPick(it.extra.slot, it.extra.pos);
    },
  });

  const defaultCamera = useMemo(
    () => ({ position: [T * sx * 0.55 + 14, 22, L * 0.9] as [number, number, number], target: [0, 0, 0] as [number, number, number], fov: 45 }),
    [T, sx, L],
  );
  const derivedLabels = useMemo(() => [labels?.values, labels?.height].filter(Boolean) as string[], [labels]);
  const renderScene = useCallback(
    (ctx: SceneContext) => (
      <SkylineScene
        ctx={ctx}
        values={values}
        L={L}
        T={T}
        sx={sx}
        maxVal={maxVal}
        minVal={minVal}
        theme={theme === "dark" ? "dark" : "light"}
        slotIds={slotIds}
        uids={uids}
      />
    ),
    [values, L, T, sx, maxVal, minVal, theme, slotIds, uids],
  );

  const legend = (
    <div className="vp-legend">
      <span><span className="ramp" style={{ background: gradientCss("seq") }} /> norm low → high</span>
      <span><span className="swatch" style={{ background: "#f07a1a" }} /> selected cell</span>
      <span><span className="swatch" style={{ background: "var(--accent-soft)" }} /> selected row / column</span>
    </div>
  );

  return (
    <Viewport
      viewKey="overview-skyline"
      sceneKind="skyline"
      title="Forward pass skyline 3D viewport"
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
      axisLabels={["token position", "norm value (log display)", "layer slot"]}
      legend={legend}
      hud={hud}
      scope={scope}
      currentRevision={currentRevision}
      scopeNotice={selection.scopeNotice}
      derivedLabels={derivedLabels}
      tableLabel={`${metricLabel ?? "Norm"} values by slot × token (exact Python-derived, bound to scope)`}
      searchPlaceholder="filter rows (token, slot id, layer…)"
    />
  );
}
