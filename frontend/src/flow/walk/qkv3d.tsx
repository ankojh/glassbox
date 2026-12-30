import React, { useMemo, useState } from "react";
import { Line } from "@react-three/drei";
import type { InsideData, MatchData } from "../journey/data";
import type { AttnWalk, Walk } from "./data";
import { fmtSigned, groupVector, sharedAbsScale } from "./math";
import { Boxes, Scene, SignedSeries3D, Tag, useColors, type Box, type LegendItem, type ListRow, type V3 } from "./scene";

/* Dedicated 3D QKV components for Ticket 04 (steps `level` through `reach`). */

export const matchFor = (W: Walk): MatchData | null => {
  const m = W.match;
  if (!m || m.empty) return null;
  if (m.slot !== W.opened.slot || m.head !== W.opened.head || m.i !== W.sel) return null;
  return m;
};

export const moreFor = (W: Walk): AttnWalk | null => {
  const d = W.more;
  if (!d || d.empty) return null;
  if (d.slot !== W.opened.slot || d.head !== W.opened.head || d.pos !== W.pos) return null;
  return d;
};

export const flowScopeKey = (W: Walk, includeSel = true) => {
  const toks = W.j.flow.tokens.map((t) => t.id).join(",");
  return `${W.j.flow.version.model_revision}:${toks}:${W.opened.slot}:${W.opened.head}:${W.pos}:${includeSel ? W.sel : "all"}`;
};

/**
 * Always-visible context strip above QKV pictures so prompt piece, layer/head,
 * selected piece and position/role labels stay visible in BOTH 3D and list mode.
 */
export function QkvContext({
  W,
  role,
  showSel = false,
  tone = "neutral",
}: {
  W: Walk;
  role: string;
  showSel?: boolean;
  tone?: "neutral" | "pre" | "post" | "hyp" | "key" | "value";
}) {
  const layerLabel = /^(layer|l\d|embed)/i.test(W.layer) ? W.layer : `Layer ${W.layer}`;
  return (
    <div className="wl-ctx" aria-label="Current comparison context">
      <span className="wl-chip">
        <b>{layerLabel}</b> · Head {W.opened.head}
      </span>
      <span className="wl-chip">
        Asking: <b>#{W.pos + 1}</b> <bdi>{W.me}</bdi>
      </span>
      {showSel && (
        <span className="wl-chip wl-chip-key">
          Selected: <b>#{W.sel + 1}</b> <bdi>{W.name(W.sel)}</bdi>
        </span>
      )}
      <span className={`wl-chip wl-chip-role is-${tone}`}>{role}</span>
    </div>
  );
}

/**
 * Undo RoPE turn on a vector when RoPE is active. Returns the vector unchanged
 * for learned-position or unrotated models.
 */
export function unrotate(list: number[], d: InsideData, i: number): number[] {
  const speeds = d.rope.speeds;
  if (!d.rope.enabled || !speeds || !d.query.keys[i]) return list;
  const out = list.slice();
  const half = speeds.length;
  speeds.forEach((speed, j) => {
    const a = d.query.keys[i].position * speed;
    const c = Math.cos(a);
    const s = Math.sin(a);
    out[j] = list[j] * c + list[j + half] * s;
    out[j + half] = list[j + half] * c - list[j] * s;
  });
  return out;
}

const shortTag = (label: string, i: number, dup: boolean) => {
  const clean = label.trim() || `#${i + 1}`;
  const clipped = Array.from(clean).length > 8 ? Array.from(clean).slice(0, 7).join("") + "…" : clean;
  return dup ? `${clipped} #${i + 1}` : clipped;
};

/* ------------------------------------------------------------------ 1. level: before vs after norm on matched axes */

export function Level3D({
  W,
  before,
  after,
  mode,
  other,
}: {
  W: Walk;
  before: number[];
  after: number[];
  mode: "both" | "before" | "after";
  /** The token compared with the asking one above the scene. */
  other: number | null;
}) {
  const c = useColors();
  const rows = W.rows;
  const cols = rows.length;
  const hasNonZero = useMemo(
    () =>
      rows.some((r) => {
        const b = before[r.i] ?? 0;
        const a = after[r.i] ?? 0;
        return (Number.isFinite(b) && b > 0) || (Number.isFinite(a) && a > 0);
      }),
    [rows, before, after],
  );
  const scale = useMemo(
    () =>
      Math.max(
        1e-12,
        ...rows.flatMap((r) => {
          const b = before[r.i] ?? 0;
          const a = after[r.i] ?? 0;
          return [Number.isFinite(b) && b > 0 ? b : 0, Number.isFinite(a) && a > 0 ? a : 0];
        }),
      ),
    [rows, before, after],
  );
  const maxH = 2.6;
  const colSpan = Math.min(8.4, Math.max(4.4, cols * 0.92));
  const stepX = cols > 1 ? colSpan / cols : 1.4;
  const xAt = (k: number) => (k - (cols - 1) / 2) * stepX;
  const zBefore = -1.05;
  const zAfter = 1.05;

  const { solidBoxes, solidTokens, dimBoxes, dimTokens, plates } = useMemo(() => {
    const solid: Box[] = [], solidOf: number[] = [];
    const dim: Box[] = [], dimOf: number[] = [];
    const base: Box[] = [
      { at: [0, -0.02, zBefore], size: [colSpan + 0.5, 0.04, 1.0], color: c.rowOff },
      { at: [0, -0.02, zAfter], size: [colSpan + 0.5, 0.04, 1.0], color: c.rowOff },
    ];
    rows.forEach((r, k) => {
      const isMe = r.i === W.pos;
      const w = Math.min(0.56, stepX * 0.62);
      const rawB = before[r.i] ?? 0;
      const rawA = after[r.i] ?? 0;
      if (isMe || r.i === other) {
        base.push({
          at: [xAt(k), -0.03, 0],
          size: [Math.max(0.45, stepX * 0.86), 0.02, zAfter - zBefore + 1.1],
          color: c.rowOn,
        });
      }
      if (hasNonZero && Number.isFinite(rawB) && rawB > 0) {
        const bh = (rawB / scale) * maxH;
        if (bh > 0) {
          const bBox: Box = {
            at: [xAt(k), 0, zBefore],
            size: [w, bh, 0.48],
            color: c.calm,
          };
          (mode === "after" ? dim : solid).push(bBox);
          (mode === "after" ? dimOf : solidOf).push(r.i);
        }
      }
      if (hasNonZero && Number.isFinite(rawA) && rawA > 0) {
        const ah = (rawA / scale) * maxH;
        if (ah > 0) {
          const aBox: Box = {
            at: [xAt(k), 0, zAfter],
            size: [w, ah, 0.48],
            color: c.blue,
          };
          (mode === "before" ? dim : solid).push(aBox);
          (mode === "before" ? dimOf : solidOf).push(r.i);
        }
      }
    });
    return { solidBoxes: solid, solidTokens: solidOf, dimBoxes: dim, dimTokens: dimOf, plates: base };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rows, before, after, mode, scale, hasNonZero, W.pos, other, c, colSpan, stepX]);

  if (!cols) return null;

  const list: ListRow[] = rows.map((r) => {
    const b = before[r.i] ?? 0;
    const a = after[r.i] ?? 0;
    return {
      name: `#${r.i + 1} ${r.name}${r.i === W.pos ? " (asking)" : r.i === other ? " (compared)" : ""}`,
      value: `Before ${fmtSigned(b, 1)} → After ${fmtSigned(a, 1)}`,
      on: r.i === W.pos || r.i === other,
      detail: mode === "before" ? "Showing before" : mode === "after" ? "Showing after levelling" : undefined,
    };
  });

  const legend: LegendItem[] = [
    { color: c.calm, label: "Before (back row)" },
    { color: c.blue, label: "After levelling (front row)" },
  ];

  const dupSet = (label: string) => rows.filter((o) => o.label === label).length > 1;
  // The largest list can be far off this scale, so say when it is one of the tokens left out.
  const top = before.reduce((a, v, i) => (v > before[a] ? i : a), 0);
  const topHidden = !rows.some((r) => r.i === top);
  const maxShownText = hasNonZero ? fmtSigned(scale, 1) : "0";

  return (
    <Scene
      label={`Note sizes before and after ${W.j.model.norm} on matched axes`}
      from={[3.8, 4.3, 10.6]}
      look={[0, 0.9, 0]}
      listHead={["Token", "Size before → after (matched scale)"]}
      list={list}
      legend={legend}
      note={`${hasNonZero ? `Both rows use one scale, 0 to ${maxShownText}.` : "All values shown are 0."}${rows.length < W.T ? ` Showing ${rows.length} of ${W.T} tokens.${topHidden ? ` The largest, ${W.name(top)} (#${top + 1}), is not drawn.` : ""}` : ""}`}
      onSelectRow={(n) => rows[n] && W.setSel(rows[n].i)}
      hint="Click a bar to compare it, or drag to turn"
    >
      <Boxes items={plates} opacity={0.5} />
      {/* Matched ceiling reference lines at top scale */}
      <Line points={[[-colSpan / 2 - 0.3, maxH, zBefore], [colSpan / 2 + 0.3, maxH, zBefore]]} color={c.zero} lineWidth={1.2} dashed />
      <Line points={[[-colSpan / 2 - 0.3, maxH, zAfter], [colSpan / 2 + 0.3, maxH, zAfter]]} color={c.zero} lineWidth={1.2} dashed />
      {/* Zero floor baseline */}
      <Line points={[[-colSpan / 2 - 0.3, 0, zBefore + 0.5], [colSpan / 2 + 0.3, 0, zBefore + 0.5]]} color={c.zero} lineWidth={1.4} />
      <Line points={[[-colSpan / 2 - 0.3, 0, zAfter + 0.5], [colSpan / 2 + 0.3, 0, zAfter + 0.5]]} color={c.zero} lineWidth={1.4} />
      {solidBoxes.length > 0 && <Boxes items={solidBoxes} onClickIndex={(n) => solidTokens[n] !== undefined && W.setSel(solidTokens[n])} />}
      {dimBoxes.length > 0 && <Boxes items={dimBoxes} opacity={0.18} onClickIndex={(n) => dimTokens[n] !== undefined && W.setSel(dimTokens[n])} />}
      <Tag
        at={[-colSpan / 2 - 0.85, 0.1, zBefore]}
        anchor={[-colSpan / 2 - 0.25, 0.04, zBefore]}
        tone={mode === "after" ? "dim" : undefined}
        swatch={c.calm}
        leaderColor={c.calm}
        leader
        group="level-rows"
      >
        Before
      </Tag>
      <Tag
        at={[-colSpan / 2 - 0.85, 0.1, zAfter]}
        anchor={[-colSpan / 2 - 0.25, 0.04, zAfter]}
        tone={mode === "before" ? "dim" : undefined}
        swatch={c.blue}
        leaderColor={c.blue}
        leader
        group="level-rows"
      >
        After
      </Tag>
      <Tag
        at={[colSpan / 2 + 0.72, maxH, zBefore]}
        anchor={[colSpan / 2 + 0.3, maxH, zBefore]}
        tone="dim"
        leaderColor={c.zero}
        leader
        group="level-scale"
      >
        {maxShownText}
      </Tag>
      <Tag
        at={[colSpan / 2 + 0.72, maxH, zAfter]}
        anchor={[colSpan / 2 + 0.3, maxH, zAfter]}
        tone="dim"
        leaderColor={c.zero}
        leader
        group="level-scale"
      >
        {maxShownText}
      </Tag>
      {rows.map((r, k) => (
        <Tag
          key={r.i}
          at={[xAt(k), -0.18, zAfter + 0.68]}
          tone={r.i === W.pos ? "hot" : r.i === other ? "own" : "dim"}
        >
          {shortTag(r.label, r.i, dupSet(r.label))}
        </Tag>
      ))}
    </Scene>
  );
}

/* ------------------------------------------------------------------ 4, 5, 6. query, key, value aligned rows */

export function QkvVectors3D({
  W,
  stage,
  queryVec,
  keyVec,
  valueVec,
  selectedComp,
  onSelectComp,
  roleNote,
}: {
  W: Walk;
  stage: "query" | "key" | "value";
  queryVec: number[];
  keyVec?: number[];
  valueVec?: number[];
  selectedComp?: number;
  onSelectComp?: (col: number) => void;
  roleNote?: React.ReactNode;
}) {
  const c = useColors();
  const rows = useMemo(() => {
    const out = [{ label: "Query (ask)", values: queryVec, color: c.ink, negColor: c.calm }];
    if (keyVec) out.push({ label: "Key (label)", values: keyVec, color: c.blue, negColor: c.minus });
    if (valueVec) out.push({ label: "Value (offer)", values: valueVec, color: c.sparkDeep, negColor: "#a6632a" });
    return out;
  }, [queryVec, keyVec, valueVec, c]);

  const maxCols = 24;
  const isGrouped = queryVec.length > maxCols;
  const label =
    stage === "query"
      ? `Pre-position query vector for ${W.me}`
      : stage === "key"
        ? `Aligned query from ${W.me} and key from ${W.name(W.sel)}`
        : `Aligned query, key, and separate value vectors (${W.name(W.sel)})`;

  return (
    <SignedSeries3D
      label={label}
      rows={rows}
      unit="entry"
      maxCols={maxCols}
      selected={selectedComp}
      onSelect={onSelectComp}
      indexLabel={(_, [s, e]) => (e - s > 1 ? `c${s}–${e - 1}` : `c${s}`)}
      from={rows.length === 1 ? [2.8, 3.8, 9.8] : rows.length === 2 ? [3.4, 4.3, 10.6] : [4.0, 4.8, 11.4]}
      note={
        <>
          {isGrouped ? `Grouped across all ${queryVec.length} entries. ` : `All ${queryVec.length} entries shown directly. `}
          {roleNote}
        </>
      }
    />
  );
}

/* ------------------------------------------------------------------ 7. tables: real input × learned weight -> one output */

type MadeTable = NonNullable<AttnWalk["made"]>;

export function TableFlow3D({
  W,
  made,
  activeRow,
  onSelectRow,
}: {
  W: Walk;
  made: MadeTable;
  activeRow: number;
  onSelectRow: (idx: number) => void;
}) {
  const c = useColors();
  const nParts = made.parts.length;
  const hasRest = made.rest_n > 0;
  const hasBias = made.bias !== 0 || Boolean(W.ins?.biases?.includes("q"));

  // Build aligned item rows: top contributors, then omitted rest, then bias, then final output.
  const extras: { key: string; label: string; kind: "rest" | "bias" | "total"; x: number | null; w: number | null; out: number }[] = [];
  if (hasRest) extras.push({ key: "rest", label: `Other ${made.rest_n}`, kind: "rest", x: null, w: null, out: made.rest });
  if (hasBias) extras.push({ key: "bias", label: "Bias", kind: "bias", x: null, w: null, out: made.bias });
  extras.push({ key: "total", label: `Output q[${made.n}]`, kind: "total", x: null, w: null, out: made.total });

  const totalSlots = nParts + extras.length;
  const clampedActive = Math.min(Math.max(0, activeRow), Math.max(0, totalSlots - 1));

  // Separate honest scales? Actually x, w, and products have different units, so use a clear shared scale
  // per stage column (labeled explicitly) while keeping zero aligned across every bar!
  const scaleX = useMemo(() => sharedAbsScale([made.parts.map((p) => p.x)]), [made.parts]);
  const scaleW = useMemo(() => sharedAbsScale([made.parts.map((p) => p.w)]), [made.parts]);
  const scaleOut = useMemo(
    () => sharedAbsScale([[...made.parts.map((p) => p.product), made.rest, made.bias, made.total]]),
    [made],
  );

  const zInput = -1.6;
  const zWeight = 0;
  const zProd = 1.6;
  const spanX = Math.min(8.4, Math.max(5.2, totalSlots * 0.96));
  const stepX = totalSlots > 1 ? spanX / totalSlots : 1.3;
  const xAt = (k: number) => (k - (totalSlots - 1) / 2) * stepX;
  const maxH = 1.95;

  const { boxes, plates, boxSlot } = useMemo(() => {
    const items: Box[] = [];
    const base: Box[] = [
      { at: [0, -0.02, zInput], size: [spanX + 0.45, 0.035, 0.88], color: c.rowOff },
      { at: [0, -0.02, zWeight], size: [spanX + 0.45, 0.035, 0.88], color: c.rowOff },
      { at: [0, -0.02, zProd], size: [spanX + 0.45, 0.035, 0.96], color: c.rowOff },
      { at: [xAt(clampedActive), -0.03, 0], size: [Math.max(0.42, stepX * 0.88), 0.02, zProd - zInput + 1.05], color: c.rowOn },
    ];
    const map: number[] = [];
    const bw = Math.min(0.52, stepX * 0.64);
    const pushBar = (x: number, z: number, v: number, s: number, d: number, color: string, slot: number) => {
      if (!Number.isFinite(v) || v === 0 || !Number.isFinite(s) || s <= 0) return;
      const h = (v / s) * maxH;
      if (h === 0) return;
      items.push({ at: [x, 0, z], size: [bw, h, d], color });
      map.push(slot);
    };

    made.parts.forEach((p, k) => {
      const on = k === clampedActive;
      pushBar(xAt(k), zInput, p.x, scaleX, on ? 0.5 : 0.38, on ? c.spark : p.x >= 0 ? c.ink : c.calm, k);
      pushBar(xAt(k), zWeight, p.w, scaleW, on ? 0.5 : 0.38, on ? c.spark : p.w >= 0 ? c.blue : c.minus, k);
      pushBar(xAt(k), zProd, p.product, scaleOut, on ? 0.52 : 0.4, on ? c.spark : p.product >= 0 ? c.ink : c.minus, k);
    });

    extras.forEach((ex, idx) => {
      const k = nParts + idx;
      const on = k === clampedActive;
      const color = on
        ? c.spark
        : ex.kind === "total"
          ? c.ink
          : ex.kind === "bias"
            ? c.sparkDeep
            : c.calm;
      pushBar(xAt(k), zProd, ex.out, scaleOut, on ? 0.54 : 0.42, color, k);
    });

    return { boxes: items, plates: base, boxSlot: map };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [made, nParts, clampedActive, scaleX, scaleW, scaleOut, c, spanX, stepX]);

  const list: ListRow[] = [
    ...made.parts.map((p, k) => ({
      name: `Note #${p.i + 1}`,
      value: `${fmtSigned(p.x, 3)} × ${fmtSigned(p.w, 3)} = ${fmtSigned(p.product, 3)}`,
      on: k === clampedActive,
      detail: "Top contributor by |product|",
    })),
    ...extras.map((ex, idx) => ({
      name: ex.kind === "total" ? `Output q[${made.n}] (sum)` : ex.kind === "bias" ? "Learned offset (bias)" : `Other ${made.rest_n} products`,
      value: fmtSigned(ex.out, 3),
      on: nParts + idx === clampedActive,
      detail: ex.kind === "rest" ? "Grouped remaining terms" : ex.kind === "total" ? (made.matches ? "Matches recorded query entry" : "Differs from recorded query") : "Added after products",
    })),
  ];

  const legend: LegendItem[] = [
    { color: c.ink, label: "Input notes & product / output" },
    { color: c.blue, label: "Learned weights" },
    { color: c.calm, label: "Negative / omitted terms" },
    { color: c.sparkDeep, label: "Bias offset" },
    { color: c.spark, label: "Selected column" },
  ];

  return (
    <Scene
      label={`Real input notes multiplied by learned weights producing query entry ${made.n}`}
      from={[4.4, 4.9, 11.4]}
      look={[0, 0.35, 0]}
      listHead={["Term", "Input × Weight = Contribution"]}
      list={list}
      legend={legend}
      onSelectRow={onSelectRow}
      hint="Click a bar or drag to turn"
      note={`Three rows with labeled scales: Notes (±${fmtSigned(scaleX, 2)}), Weights (±${fmtSigned(scaleW, 3)}), Contribution & Sum (±${fmtSigned(scaleOut, 2)}). Showing top ${nParts} of ${W.dim} terms; the other ${made.rest_n} terms are grouped as one bar${hasBias ? " plus bias" : ""}.`}
    >
      <Boxes items={plates} opacity={0.48} />
      <mesh
        position={[0, 0, 0]}
        rotation={[-Math.PI / 2, 0, 0]}
        renderOrder={-1}
        onClick={(e) => {
          if (e.delta >= 5) return;
          e.stopPropagation();
          const slot = Math.round(e.point.x / stepX + (totalSlots - 1) / 2);
          if (slot >= 0 && slot < totalSlots) onSelectRow(slot);
        }}
      >
        <planeGeometry args={[spanX + 0.65, zProd - zInput + 1.1]} />
        <meshBasicMaterial color={c.zero} transparent opacity={0.1} depthWrite={false} side={2} />
      </mesh>
      <Boxes
        items={boxes}
        onClickIndex={(instIdx) => {
          const slot = boxSlot[instIdx];
          if (slot !== undefined) onSelectRow(slot);
        }}
      />
      {/* Connecting lines from active input -> weight -> contribution */}
      {clampedActive < nParts && (
        <>
          <Line
            points={[[xAt(clampedActive), 0.08, zInput], [xAt(clampedActive), 0.08, zProd]]}
            color={c.spark}
            lineWidth={2.4}
          />
        </>
      )}
      <Tag
        at={[-spanX / 2 - 0.85, 0.1, zInput]}
        anchor={[-spanX / 2 - 0.225, 0.04, zInput]}
        swatch={c.ink}
        leaderColor={c.ink}
        leader
        group="table-rows"
      >
        Input x
      </Tag>
      <Tag
        at={[-spanX / 2 - 0.85, 0.1, zWeight]}
        anchor={[-spanX / 2 - 0.225, 0.04, zWeight]}
        swatch={c.blue}
        leaderColor={c.blue}
        leader
        group="table-rows"
      >
        Weight w
      </Tag>
      <Tag
        at={[-spanX / 2 - 0.85, 0.1, zProd]}
        anchor={[-spanX / 2 - 0.225, 0.04, zProd]}
        swatch={c.sparkDeep}
        leaderColor={c.sparkDeep}
        leader
        group="table-rows"
      >
        Term / Sum
      </Tag>
      {made.parts.map((p, k) => (
        <Tag key={p.i} at={[xAt(k), -0.18, zProd + 0.65]} tone={k === clampedActive ? "hot" : "dim"}>
          {`#${p.i + 1}`}
        </Tag>
      ))}
      {extras.map((ex, idx) => {
        const k = nParts + idx;
        return (
          <Tag
            key={ex.key}
            at={[xAt(k), -0.18, zProd + 0.65]}
            tone={k === clampedActive ? "hot" : ex.kind === "total" ? "big" : "dim"}
          >
            {ex.kind === "total" ? `q[${made.n}]` : ex.kind === "bias" ? "bias" : `+${made.rest_n}`}
          </Tag>
        );
      })}
    </Scene>
  );
}

/* ------------------------------------------------------------------ 9. score: post-position Q × K = products (never Value) */

export function ScoreProducts3D({
  W,
  match,
  selectedCol,
  onSelectCol,
}: {
  W: Walk;
  match: MatchData;
  selectedCol: number;
  onSelectCol: (col: number) => void;
}) {
  const c = useColors();
  const rows = useMemo(
    () => [
      { label: "Query (Q)", values: match.query, color: c.ink, negColor: c.calm },
      { label: "Key (K)", values: match.key, color: c.blue, negColor: c.minus },
      { label: "Product (Q×K)", values: match.products, color: c.sparkDeep, negColor: "#9f6234" },
    ],
    [match.query, match.key, match.products, c],
  );
  const maxCols = 24;
  const isGrouped = match.query.length > maxCols;
  const posLabel = W.has.rope
    ? "after RoPE rotation"
    : W.has.learnedPlaces
      ? "with learned positions (no rotation)"
      : "with unrotated positions";

  return (
    <SignedSeries3D
      label={`Post-position query, key, and elementwise products between ${W.me} and ${W.name(W.sel)}`}
      rows={rows}
      unit="value"
      maxCols={maxCols}
      selected={selectedCol}
      onSelect={onSelectCol}
      indexLabel={(_, [s, e]) => (e - s > 1 ? `c${s}–${e - 1}` : `c${s}`)}
      from={[4.0, 4.8, 11.4]}
      note={
        <>
          Measured {posLabel}. Only Query and Key enter the dot product — Value never participates.{" "}
          {isGrouped
            ? "Each bar averages a group. Products are calculated before averaging. Check a single pair below."
            : `All ${match.products.length} entries shown directly.`}
        </>
      }
    />
  );
}
