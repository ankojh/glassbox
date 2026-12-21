import { useCallback, useLayoutEffect, useMemo, useRef } from "react";
import { ThreeEvent, useThree } from "@react-three/fiber";
import * as THREE from "three";
import type { ViewportScope } from "../store";
import { viewportScopeKey } from "../store";
import { fmt, getRamp, gradientCss, vis } from "../lib/color";
import { Viewport } from "./viewport/Viewport";
import type { SceneContext, ViewportColumn, ViewportItem } from "./viewport/types";
import { useViewportSelection } from "./viewport/selection";
import { normalizePlan, slotLayerText } from "./viewport/plan";
import { additiveFromEvent, isClickGesture, pickHit } from "./viewport/picking";

export type CacheSlotMeta = {
  slot: number;
  id?: number;
  uid?: number;
  text: string;
  pos: number;
  ctx?: number | null;
  ghost?: boolean;
  stale?: boolean;
  disabled?: boolean;
  edited?: boolean;
  hidden?: boolean;
};

type Props = {
  norms: Float32Array;
  L: number;
  Hkv: number;
  S: number;
  flags: ("ghost" | "stale" | "disabled" | "edited" | null)[];
  sel: { slot: number; layer: number; head: number } | null;
  onPick: (slot: number, layer: number, head: number) => void;
  onClearSelection?: () => void;
  theme: string;
  scope?: ViewportScope | null;
  currentRevision?: number;
  slotMeta?: CacheSlotMeta[];
  kNorms?: Float32Array;
  vNorms?: Float32Array;
  which?: "k" | "v";
  labels?: { display?: string; values?: string; display_scale?: string } | null;
  height?: number;
};

const COLUMNS: ViewportColumn[] = [
  { key: "slot", label: "slot", width: "42px", align: "right", title: "cache slot index" },
  { key: "token", label: "token", width: "minmax(72px, 1.2fr)" },
  { key: "pos", label: "pos", width: "40px", align: "right" },
  { key: "layer", label: "layer", width: "44px", align: "right", title: "execution slot" },
  { key: "slot_id", label: "slot id", width: "100px", title: "stable graph_plan slot id" },
  { key: "source", label: "source", width: "68px", title: "source layer" },
  { key: "head", label: "KV h", width: "40px", align: "right" },
  { key: "state", label: "state", width: "66px" },
  { key: "k", label: "K norm", width: "74px", align: "right", title: "derived in Python: L2 norm" },
  { key: "v", label: "V norm", width: "74px", align: "right", title: "derived in Python: L2 norm" },
];

function CacheScene({
  ctx, norms, L, Hkv, S, sx, flags, theme, slotIds,
}: {
  ctx: SceneContext;
  norms: Float32Array;
  L: number;
  Hkv: number;
  S: number;
  sx: number;
  flags: ("ghost" | "stale" | "disabled" | "edited" | null)[];
  theme: "light" | "dark";
  slotIds: string[];
}) {
  const ref = useRef<THREE.InstancedMesh>(null);
  const invalidate = useThree((s) => s.invalidate);
  const n = L * Hkv * S;

  useLayoutEffect(() => {
    const m = ref.current;
    if (!m) return;
    let mx = 1e-9;
    for (const v of norms) mx = Math.max(mx, v);
    const ramp = getRamp("seq");
    const o = new THREE.Object3D();
    const c = new THREE.Color();
    const hasSel = ctx.selectedIds.size > 0;
    for (let l = 0; l < L; l++)
      for (let h = 0; h < Hkv; h++)
        for (let s = 0; s < S; s++) {
          const i = (l * Hkv + h) * S + s;
          const id = `cache|${s}|${slotIds[l]}|${h}`;
          const hidden = ctx.isolate && hasSel && !ctx.selectedIds.has(id);
          const v = norms[i] / mx;
          const k = 0.35 + 0.65 * v;
          o.position.set((s - S / 2) * sx, (l - L / 2) * 0.32, (h - Hkv / 2) * 0.8);
          o.scale.set(hidden ? 0 : sx * 0.85 * k, hidden ? 0 : 0.26 * k, hidden ? 0 : 0.6 * k);
          o.updateMatrix();
          m.setMatrixAt(i, o.matrix);
          const f = flags[s];
          if (ctx.selectedIds.has(id)) {
            c.set(id === ctx.primaryId ? "#f07a1a" : "#f0b45a");
          } else if (f === "ghost") {
            c.set(theme === "dark" ? "#b69cff" : "#7c3aed");
          } else if (f === "stale") {
            c.set(theme === "dark" ? "#f0b45a" : "#c27c0e");
          } else if (f === "disabled") {
            c.set(theme === "dark" ? "#444" : "#bbb");
          } else {
            const r = ramp(0.25 + 0.75 * v);
            c.setRGB(r[0] / 255, r[1] / 255, r[2] / 255, THREE.SRGBColorSpace);
          }
          m.setColorAt(i, c);
        }
    m.instanceMatrix.needsUpdate = true;
    if (m.instanceColor) m.instanceColor.needsUpdate = true;
    if (m.boundingSphere) m.boundingSphere = null as any;
    try { (m as any).computeBoundingSphere?.(); } catch {}
    invalidate();
  }, [norms, L, Hkv, S, sx, flags, theme, ctx.selectedIds, ctx.primaryId, ctx.isolate, slotIds, invalidate]);

  const hitId = (e: ThreeEvent<MouseEvent> | ThreeEvent<PointerEvent>): string | null => {
    const hit = pickHit(e, ctx.clip, ref.current, "instances");
    if (!hit || hit.instanceId === undefined) return null;
    const i = hit.instanceId;
    if (i < 0 || i >= n) return null;
    const s = i % S;
    const lh = Math.floor(i / S);
    const h = lh % Hkv;
    const l = Math.floor(lh / Hkv);
    const id = `cache|${s}|${slotIds[l]}|${h}`;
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
      <ambientLight intensity={0.8} />
      <directionalLight position={[5, 10, 8]} intensity={1.1} />
      <instancedMesh
        ref={ref}
        args={[undefined as any, undefined as any, Math.max(1, n)]}
        frustumCulled={false}
        onClick={onClick}
        onDoubleClick={onDoubleClick}
        onPointerMove={onPointerMove}
        onPointerOut={() => ctx.onHover(null)}
      >
        <boxGeometry args={[1, 1, 1]} />
        <meshLambertMaterial />
      </instancedMesh>
    </>
  );
}

export default function Cache3D(props: Props) {
  const {
    norms, L, Hkv, S, flags, sel, onPick, onClearSelection, theme, scope, currentRevision,
    slotMeta, kNorms, vNorms, which = "k", labels, height = 330,
  } = props;
  const sx = useMemo(() => Math.min(0.5, 30 / Math.max(S, 1)), [S]);
  const plan = useMemo(() => normalizePlan(scope, L), [scope, L]);
  const slotIds = useMemo(() => plan.map((p) => p.slot_id), [plan]);
  const kN = kNorms ?? norms;
  const vN = vNorms ?? norms;

  const items = useMemo<ViewportItem[]>(() => {
    const out: ViewportItem[] = [];
    for (let l = 0; l < L; l++) {
      for (let h = 0; h < Hkv; h++) {
        for (let s = 0; s < S; s++) {
          const i = (l * Hkv + h) * S + s;
          const slot = plan[l];
          const meta = slotMeta?.[s];
          const flag = flags[s] ?? null;
          const stateParts: string[] = [];
          if (flag) stateParts.push(flag);
          if (meta?.hidden) stateParts.push("hidden");
          const state = stateParts.join("+") || (meta?.ctx === null ? "–" : "ok");
          const id = `cache|${s}|${slot.slot_id}|${h}`;
          const tokenText = meta?.text ?? `slot ${s}`;
          const world: [number, number, number] = [
            (s - S / 2) * sx,
            (l - L / 2) * 0.32,
            (h - Hkv / 2) * 0.8,
          ];
          const label = `slot ${s} ${vis(tokenText)} · layer ${l} ${slot.slot_id} → ${slotLayerText(slot)} · KV head ${h}${state ? ` · ${state}` : ""}`;
          out.push({
            id,
            world,
            label,
            value: norms[i],
            cells: [
              s,
              vis(tokenText),
              meta?.pos ?? "–",
              l,
              slot.slot_id,
              slotLayerText(slot),
              h,
              state,
              fmt(kN[i], 3),
              fmt(vN[i], 3),
            ],
            searchText: `${id} cache slot ${s} token ${tokenText} pos ${meta?.pos ?? ""} layer ${l} ${slot.slot_id} source L${slot.source} head ${h} ${state}`,
            extra: { slot: s, layer: l, head: h, slotId: slot.slot_id, source: slot.source, flag, uid: meta?.uid },
          });
        }
      }
    }
    return out;
  }, [L, Hkv, S, sx, plan, flags, norms, kN, vN, slotMeta]);

  const byId = useMemo(() => new Map(items.map((it) => [it.id, it])), [items]);
  const scopeKey = viewportScopeKey(scope, currentRevision);
  const externalPrimaryId = useMemo(() => {
    if (!sel) return null;
    if (sel.slot < 0 || sel.slot >= S || sel.layer < 0 || sel.layer >= L || sel.head < 0 || sel.head >= Hkv) return null;
    const id = `cache|${sel.slot}|${plan[sel.layer].slot_id}|${sel.head}`;
    return byId.has(id) ? id : null;
  }, [sel, S, L, Hkv, plan, byId]);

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
      if (it) onPick(it.extra.slot, it.extra.layer, it.extra.head);
    },
  });

  const defaultCamera = useMemo(
    () => ({ position: [S * sx * 0.25 + 3, 5, S * sx * 0.5 + 9] as [number, number, number], target: [0, 0, 0] as [number, number, number], fov: 50 }),
    [S, sx],
  );
  const derivedLabels = useMemo(
    () => [labels?.values, labels?.display_scale].filter(Boolean) as string[],
    [labels],
  );
  const renderScene = useCallback(
    (ctx: SceneContext) => (
      <CacheScene
        ctx={ctx}
        norms={norms}
        L={L}
        Hkv={Hkv}
        S={S}
        sx={sx}
        flags={flags}
        theme={theme === "dark" ? "dark" : "light"}
        slotIds={slotIds}
      />
    ),
    [norms, L, Hkv, S, sx, flags, theme, slotIds],
  );

  const legend = (
    <div className="vp-legend">
      <span><span className="ramp" style={{ background: gradientCss("seq") }} /> displayed {which === "k" ? "K" : "V"} norm</span>
      <span><span className="swatch" style={{ background: "#f07a1a" }} /> selected voxel</span>
      <span><span className="swatch" style={{ background: theme === "dark" ? "#b69cff" : "#7c3aed" }} /> ghost</span>
      <span><span className="swatch" style={{ background: theme === "dark" ? "#f0b45a" : "#c27c0e" }} /> stale</span>
      <span><span className="swatch" style={{ background: theme === "dark" ? "#444" : "#bbb" }} /> masked</span>
    </div>
  );

  return (
    <Viewport
      viewKey="cache-kv"
      sceneKind="cache"
      title="KV cache 3D viewport"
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
      axisLabels={["cache slot", "layer slot", "KV head"]}
      legend={legend}
      hud={which === "k" ? "K norms" : "V norms"}
      scope={scope}
      currentRevision={currentRevision}
      scopeNotice={selection.scopeNotice}
      derivedLabels={derivedLabels}
      tableLabel="KV cache voxels (exact stored-vector norms derived in Python, bound to scope)"
      searchPlaceholder="filter rows (slot, token, layer, head…)"
    />
  );
}
