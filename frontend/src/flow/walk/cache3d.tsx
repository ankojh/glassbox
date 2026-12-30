import { useMemo } from "react";
import { Line } from "@react-three/drei";
import * as THREE from "three";
import type { Enc } from "../../api";
import type { ViewportScope } from "../../store";
import { nameOf } from "../glass/outShared";
import { cleanWord } from "../glass/partShared";
import { many } from "../glass/wayShared";
import type { CacheData } from "../journey/data";
import type { Walk } from "./data";
import { boundedTokenCols, fmtSigned } from "./math";
import { Arrow, Boxes, Scene, Tag, useColors, type Box, type LegendItem, type ListRow, type V3 } from "./scene";

/* ------------------------------------------------------------------ types */

export type CacheSlotMeta = {
  slot: number;
  id?: number;
  uid?: number;
  text: string;
  pos?: number;
  ctx: number | null;
  ghost?: boolean;
  stale?: boolean;
  disabled?: boolean;
  edited?: boolean;
  hidden?: boolean;
};

export type CacheResponse = Omit<CacheData, "slots"> & {
  slots: CacheSlotMeta[];
  v_norm: Enc | null;
  order?: number[];
  hits?: number;
  misses?: number;
  scope?: ViewportScope;
  labels?: Record<string, string>;
};

export type CacheMetric = "k" | "v" | "both";

export type SlotStatus = "reusable" | "ghost" | "disabled" | "stale" | "edited" | "hidden";

export type SlotClassification = {
  primary: SlotStatus;
  flags: SlotStatus[];
  reusable: boolean;
  label: string;
};

export type DecodedCacheNorms = {
  layers: number;
  kvSets: number;
  slots: number;
  k: ArrayLike<number>;
  v: ArrayLike<number>;
  kAt: (layerSlot: number, kvSet: number, slot: number) => number | null;
  vAt: (layerSlot: number, kvSet: number, slot: number) => number | null;
};

export type LayerSlotInfo = {
  slot: number;
  source: number;
  occurrence: number;
  moved: boolean;
  label: string;
  shortLabel: string;
};

export type KvSetInfo = {
  kvSet: number;
  queryHeads: number[];
  source: "heads" | "ratio" | "none";
  label: string;
};

/* ------------------------------------------------------------------ pure helpers */

const STATUS_LABEL: Record<SlotStatus, string> = {
  reusable: "Reusable",
  ghost: "Ghost",
  disabled: "Disabled",
  stale: "Stale",
  edited: "Edited",
  hidden: "Hidden",
};

export function classifyCacheSlot(s: Pick<CacheSlotMeta, "ghost" | "disabled" | "stale" | "edited" | "hidden">): SlotClassification {
  const flags: SlotStatus[] = [];
  if (s.ghost) flags.push("ghost");
  if (s.disabled) flags.push("disabled");
  if (s.stale) flags.push("stale");
  if (s.edited) flags.push("edited");
  if (s.hidden) flags.push("hidden");
  const primary: SlotStatus = flags[0] ?? "reusable";
  const reusable = !s.ghost && !s.disabled && !s.stale && !s.edited;
  return {
    primary,
    flags,
    reusable,
    label: flags.length ? flags.map((f) => STATUS_LABEL[f]).join(" · ") : STATUS_LABEL.reusable,
  };
}

export function decodeCacheNorms(
  kEnc: { shape: number[]; data: ArrayLike<number> } | null | undefined,
  vEnc: { shape: number[]; data: ArrayLike<number> } | null | undefined,
): DecodedCacheNorms | null {
  if (!kEnc || !vEnc) return null;
  if (kEnc.shape.length !== 3 || vEnc.shape.length !== 3) return null;
  const [layers, kvSets, slots] = kEnc.shape;
  const [vL, vH, vS] = vEnc.shape;
  if (layers <= 0 || kvSets <= 0 || slots <= 0) return null;
  if (vL !== layers || vH !== kvSets || vS !== slots) return null;
  const need = layers * kvSets * slots;
  if (kEnc.data.length < need || vEnc.data.length < need) return null;
  const read = (arr: ArrayLike<number>, l: number, h: number, s: number): number | null => {
    if (l < 0 || l >= layers || h < 0 || h >= kvSets || s < 0 || s >= slots) return null;
    const v = Number(arr[(l * kvSets + h) * slots + s]);
    return Number.isFinite(v) ? v : null;
  };
  return {
    layers,
    kvSets,
    slots,
    k: kEnc.data,
    v: vEnc.data,
    kAt: (l, h, s) => read(kEnc.data, l, h, s),
    vAt: (l, h, s) => read(vEnc.data, l, h, s),
  };
}

export function layerSlotInfos(
  layerCount: number,
  data: Pick<CacheResponse, "order" | "scope">,
): LayerSlotInfo[] {
  const plan = data.scope?.graph_plan;
  const hasPlan = Array.isArray(plan) && plan.length === layerCount;
  const hasOrder = Array.isArray(data.order) && data.order.length === layerCount;
  const seen = new Map<number, number>();
  return Array.from({ length: layerCount }, (_, slot) => {
    const p = hasPlan ? plan![slot] : null;
    const source = p ? Number(p.source) : hasOrder ? Number(data.order![slot]) : slot;
    const prevCount = seen.get(source) ?? 0;
    const occurrence = p && typeof p.occurrence === "number" ? p.occurrence : prevCount;
    seen.set(source, prevCount + 1);
    const moved = source !== slot || occurrence > 0;
    const occSuffix = occurrence > 0 ? ` (run ${occurrence + 1})` : "";
    return {
      slot,
      source,
      occurrence,
      moved,
      label: moved ? `Slot ${slot} → Layer ${source}${occSuffix}` : `Layer ${source}`,
      shortLabel: moved ? `Slot ${slot} → Layer ${source}${occurrence > 0 ? ` ×${occurrence + 1}` : ""}` : `Layer ${source}`,
    };
  });
}

export function kvSetInfos(
  kvSets: number,
  W: Pick<Walk, "ins" | "j">,
): KvSetInfo[] {
  const insHeads = W.ins?.heads;
  const nHeads = W.j.model.heads;
  if (insHeads && insHeads.length > 0 && kvSets > 0) {
    const buckets: number[][] = Array.from({ length: kvSets }, () => []);
    for (const h of insHeads) {
      if (h.kv_head >= 0 && h.kv_head < kvSets) buckets[h.kv_head].push(h.head);
    }
    return buckets.map((qh, kvSet) => {
      const sorted = [...new Set(qh)].sort((a, b) => a - b);
      const qLabel =
        sorted.length === 0
          ? "no Q heads"
          : sorted.length === 1
            ? `Q ${sorted[0]}`
            : `Q ${formatHeadList(sorted)}`;
      return {
        kvSet,
        queryHeads: sorted,
        source: "heads",
        label: `KV ${kvSet} · ${qLabel}`,
      };
    });
  }
  if (nHeads > 0 && kvSets > 0) {
    const buckets: number[][] = Array.from({ length: kvSets }, () => []);
    for (let h = 0; h < nHeads; h++) {
      const kv = Math.min(kvSets - 1, Math.floor((h * kvSets) / nHeads));
      buckets[kv].push(h);
    }
    return buckets.map((qh, kvSet) => {
      const qLabel = qh.length === 1 ? `Q ${qh[0]}` : `Q ${formatHeadList(qh)}`;
      return {
        kvSet,
        queryHeads: qh,
        source: "ratio",
        label: `KV ${kvSet} · ${qLabel}`,
      };
    });
  }
  return Array.from({ length: kvSets }, (_, kvSet) => ({
    kvSet,
    queryHeads: [],
    source: "none",
    label: `KV ${kvSet}`,
  }));
}

function formatHeadList(heads: number[]): string {
  if (heads.length <= 2) return heads.join(", ");
  let contiguous = true;
  for (let i = 1; i < heads.length; i++) {
    if (heads[i] !== heads[i - 1] + 1) {
      contiguous = false;
      break;
    }
  }
  return contiguous ? `${heads[0]}–${heads[heads.length - 1]}` : heads.join(",");
}

export function findMissingTokens(
  ctxTokens: { i: number; text: string }[],
  slots: CacheSlotMeta[],
): { i: number; text: string }[] {
  const present = new Set<number>();
  for (const s of slots) {
    if (!s.ghost && s.ctx !== null) present.add(s.ctx);
  }
  return ctxTokens.filter((t) => !present.has(t.i));
}

export function resolveActiveKvSet(W: Pick<Walk, "ins" | "opened" | "j">, kvSets: number): number {
  const fromIns = W.ins?.heads.find((h) => h.head === W.opened.head)?.kv_head;
  if (fromIns !== undefined && fromIns >= 0 && fromIns < kvSets) return fromIns;
  const nHeads = W.j.model.heads;
  if (nHeads > 0 && kvSets > 0) {
    return Math.min(kvSets - 1, Math.max(0, Math.floor((W.opened.head * kvSets) / nHeads)));
  }
  return 0;
}

const tagWord = (text: string, max = 9) => {
  const c = cleanWord(text).trim();
  const base = c || nameOf(text);
  const chars = Array.from(base);
  return chars.length > max ? chars.slice(0, max - 1).join("") + "…" : base;
};

/* ------------------------------------------------------------------ 3D primitives */

/**
 * Wireframe hollow box using the same foot-based coordinate convention as `scene.tsx` `Boxes`:
 * `at` is `[centerX, footY, centerZ]`, and the box rises from `y = footY` to `y = footY + size[1]`.
 */
function OutlineBox({
  at,
  size,
  color,
  dashed = true,
  lineWidth = 2,
}: {
  at: V3;
  size: V3;
  color: string;
  dashed?: boolean;
  lineWidth?: number;
}) {
  const [x, y, z] = at;
  const [w, h, d] = size;
  const x0 = x - w / 2, x1 = x + w / 2;
  const y0 = y, y1 = y + h;
  const z0 = z - d / 2, z1 = z + d / 2;
  const edges: [V3, V3][] = [
    [[x0, y0, z0], [x1, y0, z0]],
    [[x1, y0, z0], [x1, y0, z1]],
    [[x1, y0, z1], [x0, y0, z1]],
    [[x0, y0, z1], [x0, y0, z0]],
    [[x0, y1, z0], [x1, y1, z0]],
    [[x1, y1, z0], [x1, y1, z1]],
    [[x1, y1, z1], [x0, y1, z1]],
    [[x0, y1, z1], [x0, y1, z0]],
    [[x0, y0, z0], [x0, y1, z0]],
    [[x1, y0, z0], [x1, y1, z0]],
    [[x1, y0, z1], [x1, y1, z1]],
    [[x0, y0, z1], [x0, y1, z1]],
  ];
  return (
    <>
      {edges.map(([a, b], i) => (
        <Line
          key={i}
          points={[a, b]}
          color={color}
          lineWidth={lineWidth}
          dashed={dashed}
          dashSize={0.1}
          gapSize={0.07}
        />
      ))}
    </>
  );
}

/* ------------------------------------------------------------------ 1. append boundary */

export function AppendBoundary3D({
  W,
  pending,
  closed,
  full,
}: {
  W: Walk;
  pending: { id: number; text: string; p: number } | null;
  closed: boolean;
  full: number | null;
}) {
  const c = useColors();
  const tokens = W.j.flow.tokens;
  const T = tokens.length;
  const maxShown = 6;
  const startIdx = Math.max(0, T - maxShown);
  const tailTokens = tokens.slice(startIdx);
  const omitted = startIdx;
  const showPending = !closed && full === null && pending !== null;
  const showWall = full !== null && !closed;

  const slotCount = tailTokens.length + (showPending || showWall ? 1 : 0);
  const stepX = 1.2;
  const centerX = ((slotCount - 1) * stepX) / 2;
  const xOf = (idx: number) => idx * stepX - centerX;
  const blockW = 0.84;

  const committedBoxes = useMemo<Box[]>(() => {
    return tailTokens.map((t, n) => {
      const isAsking = t.i === W.pos;
      const isClosedEnd = closed && isAsking;
      const h = isClosedEnd ? 1.5 : isAsking ? 1.32 : 0.72 + Math.min(0.28, (n / Math.max(1, tailTokens.length - 1)) * 0.28);
      return {
        // Boxes expects at.y = foot (0 sits flush on the floor plane)
        at: [xOf(n), 0, 0] as V3,
        size: [blockW, h, isAsking ? 0.9 : 0.72] as V3,
        color: isClosedEnd ? c.sparkDeep : isAsking ? c.blue : c.calm,
      };
    });
  }, [tailTokens, W.pos, closed, c.sparkDeep, c.blue, c.calm, centerX]);

  const askSlotX = xOf(Math.max(0, tailTokens.length - 1));
  const nextSlotX = xOf(tailTokens.length);
  const askHeight = closed ? 1.5 : 1.32;
  const pendingHeight = 1.32;

  const floorLeft = xOf(0) - 0.62;
  const floorRight = xOf(Math.max(0, slotCount - 1)) + 0.62;
  const floorW = floorRight - floorLeft;
  const floorCenterX = (floorLeft + floorRight) / 2;

  const legend = useMemo<LegendItem[]>(() => {
    const items: LegendItem[] = [
      { color: c.calm, label: "Committed" },
      { color: closed ? c.sparkDeep : c.blue, label: closed ? "End marker (closed)" : `Asking (#${W.T})` },
    ];
    if (showPending) items.push({ color: c.spark, label: "Pending (not added)", shape: "hollow" });
    if (showWall) items.push({ color: c.sparkDeep, label: "Context full", shape: "hollow" });
    return items;
  }, [c.calm, c.blue, c.spark, c.sparkDeep, closed, showPending, showWall, W.T]);

  const listRows = useMemo<ListRow[]>(() => {
    const rows: ListRow[] = [];
    if (omitted > 0) {
      rows.push({ name: `Earlier ${omitted} tokens`, value: "committed", detail: `positions 1–${omitted}` });
    }
    for (const t of tailTokens) {
      const isAsking = t.i === W.pos;
      const isClosedEnd = closed && isAsking;
      rows.push({
        name: `#${t.i + 1} · ${nameOf(t.text)}`,
        value: isClosedEnd ? "End marker" : isAsking ? "Asking now" : "Committed",
        on: isAsking,
        detail: isClosedEnd ? `token ID ${t.id} · reply closed` : isAsking ? `token ID ${t.id} · committed boundary` : `token ID ${t.id}`,
      });
    }
    if (showPending && pending) {
      rows.push({
        name: `#${T + 1} · ${nameOf(pending.text)}`,
        value: "Pending",
        detail: `token ID ${pending.id} · preview only, becomes next asking position when added`,
      });
    }
    if (showWall && full !== null) {
      rows.push({
        name: `Limit (${full.toLocaleString()})`,
        value: "Full",
        detail: "No more places available",
      });
    }
    return rows;
  }, [omitted, tailTokens, W.pos, closed, showPending, pending, T, showWall, full]);

  const spanX = Math.max(4.6, floorW);

  return (
    <div className="wc-3d-wrap">
      <Scene
        label={`Append boundary: ${many(T, "token")} committed${showPending && pending ? `, ${nameOf(pending.text)} pending at position ${T + 1}` : closed ? ", reply closed at end marker" : showWall ? ", context limit reached" : ""}`}
        list={listRows}
        listHead={["Position / token", "State"]}
        from={[0, 2.85, Math.max(7.6, spanX * 1.18)]}
        look={[0, 0.65, 0]}
        legend={legend}
        note={
          <>
            {omitted > 0 && <>Showing last {tailTokens.length} of {many(T, "token")}. </>}
            {showPending
              ? "Solid blocks sit on the baseline and are already written in the text; the dashed frame is only a preview until you press Add the token."
              : closed
                ? "The end marker closed the reply. Nothing new is pending."
                : showWall
                  ? "Every place in this model's context is filled."
                  : "Waiting for a confirmed preview token."}
          </>
        }
      >
        {/* Grounded floor plate & baseline */}
        <Boxes
          items={[{ at: [floorCenterX, -0.02, 0], size: [floorW, 0.02, 1.38], color: c.rowOff }]}
          opacity={0.45}
        />
        <Line points={[[floorLeft, 0.004, 0], [floorRight, 0.004, 0]]} color={c.zero} lineWidth={1.35} />
        <Boxes items={committedBoxes} grow={`append:${T}:${closed}`} />

        {/* Boundary divider right after the committed tail */}
        <Line
          points={[[askSlotX + stepX * 0.5, 0, -0.7], [askSlotX + stepX * 0.5, 1.85, -0.7]]}
          color={closed || showWall ? c.sparkDeep : c.blue}
          lineWidth={1.7}
          dashed
          dashSize={0.12}
          gapSize={0.08}
        />

        {/* Asking position tag */}
        {tailTokens.length > 0 && (
          <Tag
            at={[askSlotX, askHeight + 0.42, 0]}
            anchor={[askSlotX, askHeight, 0]}
            tone={closed ? "hot" : "own"}
            leader
            leaderColor={closed ? c.sparkDeep : c.blue}
          >
            {closed ? `End · ${W.j.last.text}` : `#${T} ${tagWord(tailTokens[tailTokens.length - 1].text)}`}
          </Tag>
        )}

        {/* Separate pending hollow outline (foot y=0, never solid) */}
        {showPending && pending && (
          <>
            <OutlineBox at={[nextSlotX, 0, 0]} size={[blockW, pendingHeight, 0.88]} color={c.spark} dashed lineWidth={2.3} />
            <Arrow
              from={[askSlotX + blockW / 2, pendingHeight / 2, 0]}
              to={[nextSlotX - blockW / 2, pendingHeight / 2, 0]}
              color={c.spark}
              width={2.2}
              head={0.15}
              dashed
            />
            <Tag
              at={[nextSlotX, pendingHeight + 0.46, 0]}
              anchor={[nextSlotX, pendingHeight, 0]}
              tone="hot"
              leader
              leaderColor={c.spark}
            >
              {`Pending: ${tagWord(pending.text)}`}
            </Tag>
          </>
        )}

        {/* Hard context limit wall (foot y=0) */}
        {showWall && (
          <>
            <OutlineBox at={[nextSlotX, 0, 0]} size={[0.24, 1.72, 1.08]} color={c.sparkDeep} dashed={false} lineWidth={2.5} />
            <Tag at={[nextSlotX, 2.1, 0]} anchor={[nextSlotX, 1.72, 0]} tone="hot" leader leaderColor={c.sparkDeep}>
              Limit
            </Tag>
          </>
        )}

        {/* Earlier boundary label */}
        {tailTokens.length > 2 && (
          <Tag at={[xOf(0), 1.12, 0]} tone="dim">
            {omitted > 0 ? `#${startIdx + 1}` : "#1"}
          </Tag>
        )}
      </Scene>
    </div>
  );
}

/* ------------------------------------------------------------------ 2. KV cache 3D slice */

const GHOST_COLOR_LIGHT = "#8b6fb8";
const GHOST_COLOR_DARK = "#a78be0";
const VALUE_COLOR_LIGHT = "#3a88c8";
const VALUE_COLOR_DARK = "#5db4e8";

function colorForStatus(status: SlotStatus, c: ReturnType<typeof useColors>, isDark: boolean): string {
  switch (status) {
    case "ghost": return isDark ? GHOST_COLOR_DARK : GHOST_COLOR_LIGHT;
    case "disabled": return c.pale;
    case "stale": return c.spark;
    case "edited": return c.sparkDeep;
    case "hidden": return c.minus;
    case "reusable": return c.blue;
  }
}

export function CacheSlice3D({
  W,
  slots,
  norms,
  layerSlot,
  layerLabel,
  kvSet,
  kvSetLabel,
  metric,
  selectedSlot,
  onSelectSlot,
  missing,
  pending,
  isDark,
}: {
  W: Walk;
  slots: CacheSlotMeta[];
  norms: DecodedCacheNorms;
  layerSlot: number;
  layerLabel: string;
  kvSet: number;
  kvSetLabel: string;
  metric: CacheMetric;
  selectedSlot: number;
  onSelectSlot: (slot: number) => void;
  missing: { i: number; text: string }[];
  pending: { id: number; text: string } | null;
  isDark: boolean;
}) {
  const c = useColors();
  const keyColor = c.blue;
  const valColor = isDark ? VALUE_COLOR_DARK : VALUE_COLOR_LIGHT;

  // Bound displayed saved slots to keep 3D bars readable on phone and desktop.
  // Always pin the selected slot, any flagged (ghost/stale/disabled/edited/hidden) slot, and the newest slots.
  const { cols, omitted } = useMemo(() => {
    const pinned: number[] = [];
    slots.forEach((s, idx) => {
      const cls = classifyCacheSlot(s);
      if (s.slot === selectedSlot || cls.flags.length > 0 || idx === slots.length - 1 || idx === 0) {
        pinned.push(idx);
      }
    });
    return boundedTokenCols(
      slots.length,
      pinned,
      (idx) => {
        const s = slots[idx];
        const kv = metric === "v" ? norms.vAt(layerSlot, kvSet, s.slot) : norms.kAt(layerSlot, kvSet, s.slot);
        return kv ?? 0;
      },
      8,
    );
  }, [slots, selectedSlot, metric, norms, layerSlot, kvSet]);

  const shownSlots = useMemo(() => cols.map((idx) => slots[idx]), [cols, slots]);

  // Shared max across the active metric(s) for the selected slice (0 when all values are zero).
  const { rawMaxNorm, hasNonZero, hasExactZero } = useMemo(() => {
    let m = 0;
    let zeroSeen = false;
    for (const s of shownSlots) {
      if (metric === "k" || metric === "both") {
        const k = norms.kAt(layerSlot, kvSet, s.slot);
        if (k !== null && Number.isFinite(k)) {
          if (k === 0) zeroSeen = true;
          else if (k > m) m = k;
        }
      }
      if (metric === "v" || metric === "both") {
        const v = norms.vAt(layerSlot, kvSet, s.slot);
        if (v !== null && Number.isFinite(v)) {
          if (v === 0) zeroSeen = true;
          else if (v > m) m = v;
        }
      }
    }
    return { rawMaxNorm: m, hasNonZero: m > 0, hasExactZero: zeroSeen };
  }, [shownSlots, norms, layerSlot, kvSet, metric]);

  const scale = hasNonZero ? rawMaxNorm : 1;
  const maxBarH = 2.05;
  // Strictly proportional height; exact zero returns 0 (never rendered as a solid bar).
  const heightOf = (val: number | null) =>
    !hasNonZero || val === null || !Number.isFinite(val) || val <= 0 ? 0 : (val / scale) * maxBarH;

  const showMissingOutline = missing.length > 0;
  const showPendingOutline = pending !== null;
  const extraCount = (showMissingOutline ? 1 : 0) + (showPendingOutline ? 1 : 0);
  const totalCols = shownSlots.length + extraCount;

  const stepX = 1.12;
  const centerX = ((totalCols - 1) * stepX) / 2;
  const xOf = (idx: number) => idx * stepX - centerX;

  const zK = metric === "both" ? -0.58 : 0;
  const zV = metric === "both" ? 0.58 : 0;
  const barDepth = metric === "both" ? 0.52 : 0.68;

  const { boxes, boxToSlot, hasFlags, hasReusableK, hasReusableV } = useMemo(() => {
    const items: Box[] = [];
    const map: number[] = [];
    const presentFlags = new Set<SlotStatus>();
    let reusableK = false;
    let reusableV = false;
    shownSlots.forEach((s, col) => {
      const cls = classifyCacheSlot(s);
      const isSel = s.slot === selectedSlot;
      const barW = isSel ? 0.72 : 0.58;
      const baseColor = colorForStatus(cls.primary, c, isDark);
      const kVal = norms.kAt(layerSlot, kvSet, s.slot);
      const vVal = norms.vAt(layerSlot, kvSet, s.slot);
      const x = xOf(col);
      if (metric === "k" || metric === "both") {
        const h = heightOf(kVal);
        if (h > 0) {
          items.push({
            // Boxes expects at.y = foot (0 sits flush on the zero plane)
            at: [x, 0, zK],
            size: [barW, h, barDepth],
            color: baseColor,
          });
          map.push(s.slot);
          presentFlags.add(cls.primary);
          if (cls.primary === "reusable") reusableK = true;
        }
      }
      if (metric === "v" || metric === "both") {
        const h = heightOf(vVal);
        if (h > 0) {
          const vColor = cls.primary === "reusable" ? valColor : baseColor;
          items.push({
            at: [x, 0, zV],
            size: [barW, h, barDepth],
            color: vColor,
          });
          map.push(s.slot);
          presentFlags.add(cls.primary);
          if (cls.primary === "reusable") reusableV = true;
        }
      }
    });
    return { boxes: items, boxToSlot: map, hasFlags: presentFlags, hasReusableK: reusableK, hasReusableV: reusableV };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [shownSlots, selectedSlot, metric, norms, layerSlot, kvSet, scale, hasNonZero, c, isDark, centerX, zK, zV, barDepth, valColor]);

  const laneLeft = xOf(0) - 0.56;
  const laneRight = xOf(Math.max(0, totalCols - 1)) + 0.56;
  const laneW = laneRight - laneLeft;
  const laneCenterX = (laneLeft + laneRight) / 2;
  const depthSpan = metric === "both" ? 2.04 : 1.04;

  const laneStrips = useMemo<Box[]>(() => {
    const out: Box[] = [];
    if (metric === "k" || metric === "both") {
      out.push({ at: [laneCenterX, -0.02, zK], size: [laneW, 0.02, metric === "both" ? 0.8 : 0.92], color: c.rowOff });
    }
    if (metric === "v" || metric === "both") {
      out.push({ at: [laneCenterX, -0.02, zV], size: [laneW, 0.02, metric === "both" ? 0.8 : 0.92], color: c.rowOff });
    }
    return out;
  }, [metric, laneCenterX, laneW, zK, zV, c.rowOff]);

  const legend = useMemo<LegendItem[]>(() => {
    const items: LegendItem[] = [];
    if (hasReusableK) items.push({ color: keyColor, label: "Key (reusable)" });
    if (hasReusableV) items.push({ color: valColor, label: "Value (reusable)" });
    if (hasFlags.has("stale")) items.push({ color: c.spark, label: "Stale" });
    if (hasFlags.has("edited")) items.push({ color: c.sparkDeep, label: "Edited" });
    if (hasFlags.has("ghost")) items.push({ color: isDark ? GHOST_COLOR_DARK : GHOST_COLOR_LIGHT, label: "Ghost" });
    if (hasFlags.has("disabled")) items.push({ color: c.pale, label: "Disabled" });
    if (hasFlags.has("hidden")) items.push({ color: c.minus, label: "Hidden" });
    if (showMissingOutline) items.push({ color: c.mute, label: "Missing (not saved)", shape: "hollow" });
    if (showPendingOutline) items.push({ color: c.spark, label: "Pending (not saved)", shape: "hollow" });
    items.push({ color: c.zero, label: "Baseline (0)", shape: "line" });
    return items;
  }, [hasFlags, hasReusableK, hasReusableV, keyColor, valColor, c, isDark, showMissingOutline, showPendingOutline]);

  const listRows = useMemo<ListRow[]>(() => {
    const rows: ListRow[] = shownSlots.map((s) => {
      const cls = classifyCacheSlot(s);
      const k = norms.kAt(layerSlot, kvSet, s.slot);
      const v = norms.vAt(layerSlot, kvSet, s.slot);
      const valStr =
        metric === "k"
          ? k !== null ? fmtSigned(k, 3) : "—"
          : metric === "v"
            ? v !== null ? fmtSigned(v, 3) : "—"
            : `Key ${k !== null ? fmtSigned(k, 2) : "—"} · Value ${v !== null ? fmtSigned(v, 2) : "—"}`;
      const posDetail = s.pos !== undefined && s.pos !== s.slot ? ` · position ${s.pos}` : "";
      return {
        name: `Slot ${s.slot} · ${nameOf(s.text)}`,
        value: valStr,
        on: s.slot === selectedSlot,
        detail: `${cls.label}${s.ctx !== null ? ` · text token ${s.ctx + 1}` : " · not in text"}${posDetail}`,
      };
    });
    if (showMissingOutline) {
      rows.push({
        name: `${many(missing.length, "missing token")}`,
        value: "—",
        detail: "In current text, not stored in cache",
      });
    }
    if (showPendingOutline && pending) {
      rows.push({
        name: `Pending · ${nameOf(pending.text)}`,
        value: "Not saved",
        detail: "Preview only — never plotted as a measured norm",
      });
    }
    return rows;
  }, [shownSlots, norms, layerSlot, kvSet, metric, selectedSlot, showMissingOutline, missing.length, showPendingOutline, pending]);

  const selCol = shownSlots.findIndex((s) => s.slot === selectedSlot);
  const selSlotObj = selCol >= 0 ? shownSlots[selCol] : null;
  const selK = selSlotObj ? norms.kAt(layerSlot, kvSet, selSlotObj.slot) : null;
  const selV = selSlotObj ? norms.vAt(layerSlot, kvSet, selSlotObj.slot) : null;
  const selTopH =
    metric === "k"
      ? heightOf(selK)
      : metric === "v"
        ? heightOf(selV)
        : Math.max(heightOf(selK), heightOf(selV));
  // Frame wraps exact bar height from foot y=0 (or a thin floor ring if exact zero)
  const selFrameH = selTopH > 0 ? selTopH + 0.06 : 0.06;
  const selFrameDepth = metric === "both" ? 1.8 : 0.8;
  const selStatus = selSlotObj ? classifyCacheSlot(selSlotObj) : null;
  const selAnchorZ =
    metric === "both"
      ? heightOf(selK) >= heightOf(selV) ? zK : zV
      : 0;

  const missingCol = shownSlots.length;
  const pendingCol = shownSlots.length + (showMissingOutline ? 1 : 0);
  const spanX = Math.max(5.0, laneW + 1.1);
  const camZ = Math.max(8.6, spanX * 1.24);

  return (
    <div className="wc-3d-wrap">
      <Scene
        label={`KV cache strengths for ${layerLabel}, ${kvSetLabel}, showing ${metric === "both" ? "key and value" : metric === "k" ? "key" : "value"} L2 norms across saved slots`}
        list={listRows}
        listHead={["Slot / token", metric === "k" ? "Key norm" : metric === "v" ? "Value norm" : "Key / Value norm"]}
        onSelectRow={(idx) => {
          if (idx < shownSlots.length) onSelectSlot(shownSlots[idx].slot);
        }}
        from={[1.6, 3.85, camZ]}
        look={[-0.18, 0.72, 0]}
        legend={legend}
        note={
          <>
            {hasNonZero
              ? `Bar height = decoded L2 norm (max ${fmtSigned(rawMaxNorm, 3)} in this slice).`
              : "All values in this slice are 0 (flat baseline; no bars drawn)."}{" "}
            {hasNonZero && hasExactZero && "Exact 0 values have no bar height. "}
            {omitted > 0 && <>Showing {shownSlots.length} of {many(slots.length, "saved slot")}; full slice in the table below. </>}
            {showPendingOutline || showMissingOutline
              ? "Dashed frames mark unmeasured slots (missing or pending) — never plotted as stored norms."
              : "Tap a bar or table row to inspect its exact Key and Value norms."}
          </>
        }
      >
        {/* Grounded lane strips & zero plane (matches SignedSeries3D visual language) */}
        <Boxes items={laneStrips} opacity={0.45} />
        {selSlotObj && selCol >= 0 && (
          <Boxes
            items={[{ at: [xOf(selCol), -0.026, 0], size: [0.92, 0.02, depthSpan], color: c.rowOn }]}
            opacity={0.78}
          />
        )}
        <mesh position={[laneCenterX, 0, 0]} rotation={[-Math.PI / 2, 0, 0]} renderOrder={-1}>
          <planeGeometry args={[laneW + 0.25, depthSpan]} />
          <meshBasicMaterial color={c.zero} transparent opacity={0.1} depthWrite={false} side={THREE.DoubleSide} />
        </mesh>

        {/* Floor baseline axes */}
        <Line points={[[laneLeft, 0.004, zK], [laneRight, 0.004, zK]]} color={c.zero} lineWidth={1.2} />
        {metric === "both" && (
          <Line points={[[laneLeft, 0.004, zV], [laneRight, 0.004, zV]]} color={c.zero} lineWidth={1.2} />
        )}

        <Boxes
          items={boxes}
          grow={`cache:${layerSlot}:${kvSet}:${metric}:${slots.length}:${hasNonZero ? 1 : 0}`}
          onClickIndex={(i) => {
            const slotId = boxToSlot[i];
            if (slotId !== undefined) onSelectSlot(slotId);
          }}
        />

        {/* Selected slot highlight frame seated flush at foot y=0 */}
        {selSlotObj && selCol >= 0 && selStatus && (
          <>
            <OutlineBox
              at={[xOf(selCol), 0, 0]}
              size={[0.84, selFrameH, selFrameDepth]}
              color={selStatus.primary === "reusable" ? c.ink : colorForStatus(selStatus.primary, c, isDark)}
              dashed={false}
              lineWidth={1.6}
            />
            <Tag
              at={[xOf(selCol), Math.max(0.58, selTopH + 0.44), selAnchorZ]}
              anchor={[xOf(selCol), selTopH, selAnchorZ]}
              tone={selStatus.reusable ? "own" : "hot"}
              leader
              leaderColor={selStatus.reusable ? (metric === "v" ? valColor : keyColor) : c.sparkDeep}
            >
              {`Slot ${selSlotObj.slot} · ${tagWord(selSlotObj.text, 7)}`}
            </Tag>
          </>
        )}

        {/* Grouped row leaders for Key and Value lanes (scene.tsx grouped leaders) */}
        {shownSlots.length > 0 && (metric === "k" || metric === "both") && (
          <Tag
            at={[laneLeft - 0.72, 0.14, zK]}
            anchor={[laneLeft + 0.05, 0.02, zK]}
            swatch={keyColor}
            leaderColor={keyColor}
            leader
            group="cache-rows"
          >
            Key
          </Tag>
        )}
        {shownSlots.length > 0 && (metric === "v" || metric === "both") && (
          <Tag
            at={[laneLeft - 0.72, 0.14, zV]}
            anchor={[laneLeft + 0.05, 0.02, zV]}
            swatch={valColor}
            leaderColor={valColor}
            leader
            group="cache-rows"
          >
            Value
          </Tag>
        )}

        {/* Separate divider before unmeasured outlines */}
        {(showMissingOutline || showPendingOutline) && shownSlots.length > 0 && (
          <Line
            points={[[xOf(shownSlots.length - 1) + stepX * 0.5, 0, -depthSpan / 2], [xOf(shownSlots.length - 1) + stepX * 0.5, 1.95, -depthSpan / 2]]}
            color={c.mute}
            lineWidth={1.25}
            dashed
            dashSize={0.1}
            gapSize={0.08}
          />
        )}

        {/* Missing context slot(s) — outlined separately from foot y=0, never measured */}
        {showMissingOutline && (
          <>
            <OutlineBox
              at={[xOf(missingCol), 0, 0]}
              size={[0.66, 1.12, metric === "both" ? 1.66 : 0.72]}
              color={c.mute}
              dashed
              lineWidth={1.9}
            />
            <Tag
              at={[xOf(missingCol), 1.56, 0]}
              anchor={[xOf(missingCol), 1.12, 0]}
              tone="dim"
              leader
              leaderColor={c.mute}
            >
              {missing.length === 1 ? "Missing" : `${missing.length} missing`}
            </Tag>
          </>
        )}

        {/* Pending piece — outlined separately from foot y=0, never measured */}
        {showPendingOutline && pending && (
          <>
            <OutlineBox
              at={[xOf(pendingCol), 0, 0]}
              size={[0.66, 1.12, metric === "both" ? 1.66 : 0.72]}
              color={c.spark}
              dashed
              lineWidth={2.2}
            />
            <Tag
              at={[xOf(pendingCol), 1.6, 0]}
              anchor={[xOf(pendingCol), 1.12, 0]}
              tone="hot"
              leader
              leaderColor={c.spark}
            >
              {`Pending: ${tagWord(pending.text, 6)}`}
            </Tag>
          </>
        )}
      </Scene>
    </div>
  );
}

/* ------------------------------------------------------------------ 3. Stop / continue path */

export type StopReason =
  | { kind: "eos"; label: string; detail: string; halted: true }
  | { kind: "context_limit"; label: string; detail: string; halted: true }
  | { kind: "stop_phrase"; label: string; detail: string; halted: true }
  | { kind: "you"; label: string; detail: string; halted: true }
  | { kind: "ignored_eos"; label: string; detail: string; halted: false }
  | { kind: "about_eos"; label: string; detail: string; halted: false }
  | { kind: "continue"; label: string; detail: string; halted: false };

export function StopPath3D({
  W,
  reason,
  room,
  stopChanceLabel,
  latestIsGenerated,
}: {
  W: Walk;
  reason: StopReason;
  room: number;
  stopChanceLabel: string;
  /** True when the latest piece in the sequence was generated by the model (not the original prompt). */
  latestIsGenerated: boolean;
}) {
  const c = useColors();
  const halted = reason.halted;
  const endAbout = reason.kind === "about_eos";

  const latestColor = c.calm;
  const gateColor = halted ? c.sparkDeep : endAbout ? c.spark : c.blue;
  const continueColor = halted ? c.pale : c.blue;
  const stopColor = halted ? c.sparkDeep : endAbout ? c.spark : c.pale;
  const latestLegendLabel = latestIsGenerated ? "Generated token" : "Latest prompt token";

  // All nodes sit flush on the floor plane (at.y = 0)
  const nodes = useMemo<Box[]>(() => [
    // Latest piece node (left): x in [-3.35, -2.05], z in [-0.45, 0.45], h = 0.85
    { at: [-2.7, 0, 0], size: [1.3, 0.85, 0.9], color: latestColor },
    // Decision gate (center): x in [-0.575, 0.575], z in [-0.5, 0.5], h = 1.1
    { at: [0, 0, 0], size: [1.15, 1.1, 1.0], color: gateColor },
    // Continue branch (right-front): x in [2.025, 3.475], z in [0.55, 1.35], h = 0.88
    { at: [2.75, 0, 0.95], size: [1.45, 0.88, 0.8], color: continueColor },
    // Stop branch (right-back): x in [2.025, 3.475], z in [-1.35, -0.55], h = 0.88
    { at: [2.75, 0, -0.95], size: [1.45, 0.88, 0.8], color: stopColor },
  ], [latestColor, gateColor, continueColor, stopColor]);

  // Every legend item matches the exact color rendered on a node in this state.
  const legend = useMemo<LegendItem[]>(() => {
    if (halted) {
      return [
        { color: latestColor, label: latestLegendLabel },
        { color: c.sparkDeep, label: "Stopped here" },
        { color: c.pale, label: "Inactive (loop off)" },
      ];
    }
    if (endAbout) {
      return [
        { color: latestColor, label: latestLegendLabel },
        { color: c.spark, label: "Next pick stops" },
        { color: c.blue, label: "Loop still open" },
      ];
    }
    return [
      { color: latestColor, label: latestLegendLabel },
      { color: c.blue, label: "Active path (continue)" },
      { color: c.pale, label: "Inactive (stop waiting)" },
    ];
  }, [latestColor, latestLegendLabel, c.sparkDeep, c.spark, c.blue, c.pale, halted, endAbout]);

  const listRows = useMemo<ListRow[]>(() => [
    {
      name: latestIsGenerated ? "1 · Latest added" : "1 · Latest prompt token",
      value: many(W.T, "token"),
      detail: `${latestIsGenerated ? "Generated" : "From prompt"}: ${nameOf(W.j.last.text)}`,
    },
    { name: "2 · Check stop", value: stopChanceLabel, detail: reason.detail },
    {
      name: "3a · Continue",
      value: !halted ? "Active" : reason.kind === "stop_phrase" || reason.kind === "you" ? "Not taken" : "Blocked",
      on: !halted,
      detail: room > 0 ? `${Math.max(0, room - W.T).toLocaleString()} places remaining` : "No fixed context limit reported",
    },
    {
      name: "3b · Stop",
      value: halted ? reason.label : endAbout ? "Next pick" : "Waiting",
      on: halted || endAbout,
      detail: reason.label,
    },
  ], [latestIsGenerated, W.T, W.j.last.text, stopChanceLabel, reason.detail, reason.label, reason.kind, halted, room, endAbout]);

  const stopBranchTag = halted
    ? reason.kind === "stop_phrase"
      ? "Stop: phrase hit"
      : reason.kind === "you"
        ? "Stop: by you"
        : `Stop: ${reason.label}`
    : endAbout
      ? "Stop next"
      : "Stop";

  const gateTag =
    reason.kind === "eos"
      ? "End marker hit"
      : reason.kind === "context_limit"
        ? "Limit hit"
        : reason.kind === "stop_phrase"
          ? "Phrase hit"
          : reason.kind === "you"
            ? "Stop pressed"
          : endAbout
            ? "Ends next"
            : "Check";

  return (
    <div className="wc-3d-wrap">
      <Scene
        label={`Decision path after ${latestIsGenerated ? "appending a generated token" : "the latest prompt token"}: ${reason.label}. ${reason.detail}`}
        list={listRows}
        listHead={["Stage", "State"]}
        from={[0, 4.1, 8.9]}
        look={[0.05, 0.35, 0.25]}
        legend={legend}
      >
        {/* Subtle grounded stage plate */}
        <Boxes items={[{ at: [0, -0.02, 0.25], size: [7.9, 0.02, 4.1], color: c.rowOff }]} opacity={0.34} />

        <Boxes items={nodes} grow={`stop:${reason.kind}`} />

        {/* Latest -> Check gate (face center to face center, y=0.425) */}
        <Arrow from={[-2.05, 0.425, 0]} to={[-0.575, 0.425, 0]} color={c.calm} width={2.5} head={0.16} />

        {/* Check gate right face -> orthogonal elbow -> Continue left face center */}
        <Line
          points={[[0.575, 0.44, 0.24], [1.28, 0.44, 0.24], [1.28, 0.44, 0.95]]}
          color={halted ? c.pale : c.blue}
          lineWidth={halted ? 1.8 : 2.6}
          dashed={halted}
          dashSize={0.12}
          gapSize={0.09}
        />
        <Arrow
          from={[1.28, 0.44, 0.95]}
          to={[2.025, 0.44, 0.95]}
          color={halted ? c.pale : c.blue}
          width={halted ? 1.8 : 2.6}
          head={0.16}
          dashed={halted}
        />

        {/* Check gate right face -> orthogonal elbow -> Stop left face center */}
        <Line
          points={[[0.575, 0.44, -0.24], [1.28, 0.44, -0.24], [1.28, 0.44, -0.95]]}
          color={halted ? c.sparkDeep : endAbout ? c.spark : c.mute}
          lineWidth={halted || endAbout ? 2.6 : 1.7}
          dashed={!halted && !endAbout}
          dashSize={0.12}
          gapSize={0.09}
        />
        <Arrow
          from={[1.28, 0.44, -0.95]}
          to={[2.025, 0.44, -0.95]}
          color={halted ? c.sparkDeep : endAbout ? c.spark : c.mute}
          width={halted || endAbout ? 2.6 : 1.7}
          head={0.16}
          dashed={!halted && !endAbout}
        />

        {/* Connected floor return loop from Continue front face center back to Latest front face center */}
        {!halted && (
          <>
            <Line
              points={[
                [2.75, 0.04, 1.35],
                [2.75, 0.04, 1.92],
                [-2.7, 0.04, 1.92],
              ]}
              color={c.blue}
              lineWidth={1.9}
              dashed
              dashSize={0.14}
              gapSize={0.1}
            />
            <Arrow
              from={[-2.7, 0.04, 1.92]}
              to={[-2.7, 0.04, 0.45]}
              color={c.blue}
              width={1.9}
              head={0.17}
              dashed
            />
          </>
        )}

        <Tag at={[-2.7, 1.25, 0]} anchor={[-2.7, 0.85, 0]} tone="dim" leader leaderColor={c.calm}>
          {latestIsGenerated ? `#${W.T} generated` : `#${W.T} prompt`}
        </Tag>
        <Tag at={[0, 1.52, 0]} anchor={[0, 1.1, 0]} tone={halted || endAbout ? "hot" : "own"} leader leaderColor={gateColor}>
          {gateTag}
        </Tag>
        <Tag at={[2.75, 1.28, 0.95]} anchor={[2.75, 0.88, 0.95]} tone={halted ? "dim" : "own"} leader leaderColor={continueColor}>
          {halted ? "Continue (off)" : "Continue ↺"}
        </Tag>
        <Tag at={[2.75, 1.28, -0.95]} anchor={[2.75, 0.88, -0.95]} tone={halted || endAbout ? "hot" : "dim"} leader leaderColor={stopColor}>
          {stopBranchTag}
        </Tag>
      </Scene>
    </div>
  );
}
