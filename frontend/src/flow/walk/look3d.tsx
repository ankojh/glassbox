import React, { useEffect, useMemo } from "react";
import { Line } from "@react-three/drei";
import { useThree } from "@react-three/fiber";
import * as THREE from "three";
import { percent } from "../glass/moments";
import { cleanWord } from "../glass/partShared";
import type { Walk } from "./data";
import { fmtSigned } from "./math";
import {
  buildTakeSteps,
  scoreScaleStats,
  selectHeadSlice,
  softmaxByScore,
  subsetShareSummary,
  type HeadsMatrixResult,
} from "./attentionMath";
import { Arrow, Boxes, Dot, Scene, Tag, useColors, type Box, type Colors, type LegendItem, type ListRow, type V3 } from "./scene";

const placeLabel = (W: Walk, i: number) => {
  const txt = W.j.flow.tokens[i]?.text ?? "";
  const dup = W.j.flow.tokens.some((t) => t.i !== i && t.text === txt);
  const clean = cleanWord(txt);
  return dup ? `${clean} #${i + 1}` : clean;
};

const shortPct = (w: number) =>
  w === 1 ? "100%" : w >= 0.995 && w < 1 ? ">99%" : w > 0 && w < 0.005 ? "<1%" : `${Math.round(w * 100)}%`;

/** Hollow dashed rectangle outline lying flat on y = height to distinguish blocked/selected regions. */
function FlatOutline({
  x,
  z,
  w,
  d,
  y = 0.03,
  color,
  lineWidth = 2.2,
  dashed = false,
}: {
  x: number;
  z: number;
  w: number;
  d: number;
  y?: number;
  color: string;
  lineWidth?: number;
  dashed?: boolean;
}) {
  const hw = w / 2;
  const hd = d / 2;
  const pts: V3[] = [
    [x - hw, y, z - hd],
    [x + hw, y, z - hd],
    [x + hw, y, z + hd],
    [x - hw, y, z + hd],
    [x - hw, y, z - hd],
  ];
  return <Line points={pts} color={color} lineWidth={lineWidth} dashed={dashed} dashSize={0.14} gapSize={0.1} />;
}

/** Flat X cross marker for blocked or missing entries so they never read like measured zeros. */
function BlockedMark({ x, z, size, y = 0.04, color }: { x: number; z: number; size: number; y?: number; color: string }) {
  const r = size * 0.36;
  return (
    <>
      <Line points={[[x - r, y, z - r], [x + r, y, z + r]]} color={color} lineWidth={2} />
      <Line points={[[x - r, y, z + r], [x + r, y, z - r]]} color={color} lineWidth={2} />
    </>
  );
}

/** Flat solid baseline cue (no vertical volume) for exact-0 measured values, distinct from dashed/X blocked marks. */
function ZeroCue({
  x,
  z,
  w,
  d,
  y = 0.02,
  color,
}: {
  x: number;
  z: number;
  w: number;
  d: number;
  y?: number;
  color: string;
}) {
  const hw = w * 0.44;
  return (
    <>
      <FlatOutline x={x} z={z} w={w} d={d} y={y - 0.004} color={color} lineWidth={1.3} />
      <Line points={[[x - hw, y + 0.006, z], [x + hw, y + 0.006, z]]} color={color} lineWidth={2.8} />
    </>
  );
}

/** Instanced zero-height flat baseline tick strips for dense grids (one draw call, no solid bar volume). */
function ZeroTicks({
  items,
}: {
  items: { x: number; z: number; w: number; d: number; color: string }[];
}) {
  const ref = React.useRef<THREE.InstancedMesh>(null);
  React.useLayoutEffect(() => {
    const mesh = ref.current;
    if (!mesh || items.length === 0) return;
    const mat = new THREE.Matrix4();
    const rot = new THREE.Matrix4().makeRotationX(-Math.PI / 2);
    const scale = new THREE.Matrix4();
    const pos = new THREE.Matrix4();
    const col = new THREE.Color();
    items.forEach((it, idx) => {
      scale.makeScale(Math.max(0.06, it.w), Math.max(0.025, it.d), 1);
      pos.makeTranslation(it.x, 0.008, it.z);
      mat.copy(pos).multiply(rot).multiply(scale);
      mesh.setMatrixAt(idx, mat);
      col.set(it.color);
      mesh.setColorAt(idx, col);
    });
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    mesh.computeBoundingSphere();
  }, [items]);
  useEffect(() => {
    const mesh = ref.current;
    return () => {
      mesh?.geometry?.dispose();
    };
  }, [items.length]);
  if (items.length === 0) return null;
  return (
    <instancedMesh
      key={items.length}
      ref={ref}
      args={[undefined, undefined, items.length]}
      raycast={() => null}
    >
      <planeGeometry args={[1, 1]} />
      <meshBasicMaterial side={THREE.DoubleSide} />
    </instancedMesh>
  );
}

/** Grouped head-row labels ordered strictly by projected row anchor, thinning automatically on tight/dense views. */
function HeadRowTags({
  visibleRows,
  previewHead,
  followedHead,
  colSpan,
  zAt,
  colors,
}: {
  visibleRows: HeadsMatrixResult["rows"];
  previewHead: number;
  followedHead: number;
  colSpan: number;
  zAt: (hi: number) => number;
  colors: Colors;
}) {
  const size = useThree((s) => s.size);
  const nHeads = visibleRows.length;
  const tight = size.width < 460 || size.height < 280;
  const sparse = nHeads > 9 || tight;
  return (
    <>
      {visibleRows.map((hr, hi) => {
        const isPreview = hr.head === previewHead;
        const isFollow = hr.head === followedHead;
        const show = !sparse || isPreview || isFollow || hi === 0 || hi === nHeads - 1;
        if (!show) return null;
        const text =
          isPreview && isFollow
            ? `H${hr.head} · now`
            : isPreview
              ? `H${hr.head}`
              : isFollow
                ? `H${hr.head} · now`
                : `${hr.head}`;
        const leaderColor = isPreview ? colors.sparkDeep : isFollow ? colors.blue : colors.zero;
        return (
          <Tag
            key={`ht-${hr.head}`}
            at={[colSpan / 2 + 0.72, 0.02, zAt(hi)]}
            anchor={[colSpan / 2 + 0.22, 0.0, zAt(hi)]}
            group="heads-rows"
            leader
            leaderColor={leaderColor}
            swatch={isPreview ? colors.spark : isFollow ? colors.blue : undefined}
            tone={isPreview ? "hot" : isFollow ? "own" : "dim"}
          >
            {text}
          </Tag>
        );
      })}
    </>
  );
}

// ---------------------------------------------------------------- the turn that marks a place
export function TurnPicture({ W, pair, shift }: { W: Walk; pair: number; shift: number }) {
  const c = useColors(), rope = W.ins?.rope, per = rope?.speeds?.[pair] ?? 0;
  const keys = W.ins?.query.keys;
  if (!rope?.enabled || !keys || !keys[W.pos] || !keys[W.sel]) return null;
  // As many places as fit, always with the word that is looked at and the one that asks.
  const a = Math.min(W.sel, W.pos), span = Math.max(10, W.pos - a + 1), start = Math.max(0, W.pos - Math.min(span, 26) + 1);
  const shown = Array.from({ length: W.pos - start + 1 }, (_, n) => start + n);
  const places = shown.includes(W.sel) ? shown : [W.sel, ...shown.slice(1)];
  const step = Math.min(0.42, 7 / places.length), x = (n: number) => (n - (places.length - 1) / 2) * step, R = 1.15;
  const tip = (i: number, n: number): V3 => { const t = (keys[i].position + shift) * per; return [x(n), Math.sin(t) * R, Math.cos(t) * R]; };
  // Split into contiguous runs so a far-away selected word does not draw a straight jump across the gap.
  const runs: V3[][] = [];
  let cur: V3[] = [];
  places.forEach((i, n) => {
    if (cur.length && places[n - 1] !== i - 1) { if (cur.length > 1) runs.push(cur); cur = []; }
    if (n < places.length - 1 && places[n + 1] === i + 1) {
      const parts = Math.max(1, Math.min(24, Math.ceil(per * 5)));
      for (let p = 0; p < parts; p++) {
        const t = (keys[i].position + shift + p / parts) * per;
        cur.push([x(n) + (p / parts) * step, Math.sin(t) * R, Math.cos(t) * R]);
      }
    } else cur.push(tip(i, n));
  });
  if (cur.length > 1) runs.push(cur);
  const half = rope.n_pairs ?? (rope.speeds?.length ?? 0);
  const legend: LegendItem[] = [
    { color: c.ink, label: `Asking Query (${W.me})` },
    { color: c.blue, label: `Selected Key (${W.name(W.sel)})` },
    { color: c.calm, label: "Other places / turn curve", shape: "line" },
  ];
  return (
    <Scene
      label="Each place turns the hand a little further" from={[5.4, 2.6, 6.4]} listHead={["Token", "Turned by"]} fov={36}
      legend={legend}
      note={`Pair (${pair}, ${pair + half}) turns by ${fmtSigned(per, 4)} rad per place. Shifting the whole text moves every hand equally, so the angle between Query and Key stays identical. Value is never rotated.`}
      list={places.map((i) => {
        const pos = keys[i].position + shift;
        const rad = pos * per;
        const deg = Math.round(((rad * 180) / Math.PI) % 360);
        return {
          name: `${W.name(i)}, place ${pos}`,
          value: `${deg}° (${fmtSigned(rad, 2)} rad)`,
          on: i === W.pos || i === W.sel,
          detail: i === W.pos && i === W.sel ? "Asking & selected" : i === W.pos ? "Asking (Query)" : i === W.sel ? "Selected (Key)" : undefined,
        };
      })}
    >
      <Line points={[[x(0) - 0.5, 0, 0], [x(places.length - 1) + 0.5, 0, 0]]} color={c.calm} lineWidth={2} />
      {runs.map((pts, k) => <Line key={k} points={pts} color={c.calm} lineWidth={1.6} transparent opacity={0.7} />)}
      {places.map((i, n) => {
        const mine = i === W.pos, seen = i === W.sel;
        return (
          <React.Fragment key={i}>
            <Arrow from={[x(n), 0, 0]} to={tip(i, n)} color={mine ? c.ink : seen ? c.blue : c.calm} width={mine || seen ? 5 : 2.4} head={mine || seen ? 0.3 : 0.17} />
            {(mine || seen) && <Tag at={[x(n), R + 0.55 + (mine && !seen && W.pos - W.sel < 3 ? 0.4 : 0), 0]} tone={mine ? "big" : "own"}>{cleanWord(W.j.flow.tokens[i].text)} · place {keys[i].position + shift}</Tag>}
          </React.Fragment>
        );
      })}
    </Scene>
  );
}

// ---------------------------------------------------------------- how far a label reaches along the question
export function ReachPicture({ W }: { W: Walk }) {
  const c = useColors(), d = W.more, keys = W.ins?.query.keys;
  if (!d || !keys) return null;
  const rows = W.rows, pts = rows.map((r) => d.reach.keys[r.i] ?? [0, 0, 0]);
  const tall = Math.max(...pts.map((p) => Math.abs(p[0])), 1e-6), wide = Math.max(...pts.flatMap((p) => [Math.abs(p[1]), Math.abs(p[2])]), 1e-6);
  const up = 3.6 / tall, side = 3.4 / wide;
  const at = (i: number): V3 => { const p = d.reach.keys[i] ?? [0, 0, 0]; return [p[1] * side, p[0] * up, p[2] * side]; };
  const low = Math.min(0, ...pts.map((p) => p[0] * up));
  const tagName = (r: (typeof rows)[number]) => rows.some((o) => o.i !== r.i && o.label === r.label) ? `${r.label} #${r.i + 1}` : r.label;
  const headDim = W.ins?.dims.head_dim ?? 0;
  const qSize = d.reach.size;
  const legend: LegendItem[] = [
    { color: c.ink, label: `Question direction (${W.me})` },
    { color: c.blue, label: `Selected Key (${W.name(W.sel)})` },
    ...(W.best && W.best.i !== W.sel ? [{ color: c.minus, label: `Top key (${W.bestName})` }] : []),
    { color: c.calm, label: "Other keys (Value not shown)" },
  ];
  return (
    <Scene
      label="Labels as arrows; up is the direction of the question" from={[6.4, 3.4, 8.8]} look={[0, 1.3, 0]} listHead={["Label of", "Reach · Implied dot"]}
      legend={legend}
      note={qSize > 1e-9
        ? `Only height along the question axis is exact (reach = dot ÷ ${fmtSigned(qSize, 2)}). The two sideways axes compress the remaining ${Math.max(0, headDim - 1)} perpendicular dimensions via SVD, so sideways angles and distances are approximate. Value is never included.`
        : "The question vector has zero length, so it has no direction and every reach is 0."}
      list={[...rows].sort((a, b) => (d.reach.keys[b.i]?.[0] ?? 0) - (d.reach.keys[a.i]?.[0] ?? 0)).map((r) => {
        const reach = d.reach.keys[r.i]?.[0] ?? 0;
        const impliedDot = reach * qSize;
        return {
          name: r.name,
          value: `reach ${fmtSigned(reach, 2)} · dot ≈ ${fmtSigned(impliedDot, 1)}`,
          on: r.i === W.sel,
          detail: r.i === W.best?.i ? "Top-scoring key in this head" : r.i === W.pos ? "Asking token's own key" : undefined,
        };
      })}
    >
      <gridHelper args={[8, 8, c.calm, c.pale]} />
      <Arrow from={[0, Math.min(low, 0), 0]} to={[0, 4.5, 0]} color={c.ink} width={5} head={0.36} />
      <Tag at={[0, 4.85, 0]} tone="big">the question</Tag>
      {rows.map((r) => {
        const p = at(r.i), on = r.i === W.sel, top = r.i === W.best?.i;
        return (
          <React.Fragment key={r.i}>
            <Arrow from={[0, 0, 0]} to={p} color={on ? c.blue : top ? c.minus : c.calm} width={on ? 5 : top ? 3 : 2} head={on ? 0.32 : 0.2} />
            {on && <Line points={[p, [0, p[1], 0]]} color={c.blue} lineWidth={2} dashed dashSize={0.14} gapSize={0.1} />}
            {on && <Dot at={[0, p[1], 0]} r={0.09} color={c.blue} />}
            <Tag at={[p[0] * 1.07, p[1] + 0.24, p[2] * 1.07]} tone={on ? "own" : top ? "" : "dim"}>{tagName(r)}</Tag>
          </React.Fragment>
        );
      })}
    </Scene>
  );
}

// ---------------------------------------------------------------- Ticket 05: signed raw vs scaled scores
export function Scores3D({
  W,
  mode,
}: {
  W: Walk;
  mode: "both" | "scaled" | "raw";
}) {
  const c = useColors();
  const ins = W.ins;
  if (!ins) return null;
  const keys = ins.query.keys;
  const rows = W.rows;
  const rowIndices = rows.map((r) => r.i);
  const stats = scoreScaleStats(keys, rowIndices, mode === "raw");
  const scale = stats.sharedScale;
  const softRaw = softmaxByScore(keys, true);
  const softScaled = softmaxByScore(keys, false);
  const activeRows: ("raw" | "scaled")[] =
    mode === "both" ? ["raw", "scaled"] : mode === "raw" ? ["raw"] : ["scaled"];

  const cols = rows.length;
  const colSpan = Math.min(8.2, Math.max(4.6, cols * 0.78));
  const stepX = cols > 0 ? colSpan / cols : 1;
  const xAt = (idx: number) => (idx - (cols - 1) / 2) * stepX;
  const rowGap = 1.65;
  const zAt = (ri: number) => (ri - (activeRows.length - 1) / 2) * rowGap;
  const maxH = 1.95;
  const depthSpan = Math.max(1.3, (activeRows.length - 1) * rowGap + 1.2);

  const { plates, bars, barTokens, hasZero, hasNonZero } = useMemo(() => {
    const pItems: Box[] = [];
    const bItems: Box[] = [];
    const tokMap: number[] = [];
    let zeroFound = false;
    let nonZeroFound = false;
    activeRows.forEach((kind, ri) => {
      const z = zAt(ri);
      pItems.push({
        at: [0, -0.02, z],
        size: [colSpan + 0.45, 0.03, 0.96],
        color: c.rowOff,
      });
      rows.forEach((r, ci) => {
        const k = keys[r.i];
        if (!k || !k.allowed) return;
        const val = kind === "raw" ? k.dot : k.score;
        if (!Number.isFinite(val)) return;
        if (val === 0) {
          zeroFound = true;
          return;
        }
        nonZeroFound = true;
        const h = (val / scale) * maxH;
        const isBest = r.i === W.best?.i;
        const isSel = r.i === W.sel;
        const color = isBest
          ? c.spark
          : kind === "raw"
            ? val >= 0 ? c.calm : c.minus
            : val >= 0 ? c.blue : c.minus;
        bItems.push({
          at: [xAt(ci), 0, z],
          size: [Math.max(0.14, stepX * 0.6), h, isSel || isBest ? 0.54 : 0.42],
          color,
        });
        tokMap.push(r.i);
      });
    });
    return { plates: pItems, bars: bItems, barTokens: tokMap, hasZero: zeroFound, hasNonZero: nonZeroFound };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeRows, rows, keys, scale, c, W.best?.i, W.sel, colSpan, stepX]);

  const list: ListRow[] = rows.map((r) => {
    const k = keys[r.i];
    const parts: string[] = [];
    if (mode === "both" || mode === "raw") {
      parts.push(`raw ${fmtSigned(k.dot, 2)}`);
    }
    if (mode === "both" || mode === "scaled") {
      parts.push(`scaled ${fmtSigned(k.score, 2)}`);
    }
    if (!k.allowed) {
      parts.push("blocked (excluded before softmax)");
    } else if (mode === "both") {
      parts.push(`by score ${shortPct(softScaled.shares[r.i])}`);
    } else {
      parts.push(`by score ${shortPct((mode === "raw" ? softRaw : softScaled).shares[r.i])}`);
    }
    const tags: string[] = [];
    if (r.i === W.best?.i) tags.push("top used");
    if (r.i === W.sel) tags.push("selected");
    if (!k.allowed) tags.push("blocked");
    return {
      name: `${r.i + 1} · ${placeLabel(W, r.i)}`,
      value: parts.join(" · "),
      on: r.i === W.best?.i || r.i === W.sel,
      detail: tags.length ? tags.join(" · ") : undefined,
    };
  });

  const legend: LegendItem[] = [
    ...(mode !== "scaled" ? [{ color: c.calm, label: "Raw dot product (signed score)" }] : []),
    ...(mode !== "raw" ? [{ color: c.blue, label: "Scaled score (signed)" }] : []),
    { color: c.spark, label: `Top used (${W.bestName})` },
    ...(stats.blockedShown > 0 ? [{ color: c.mute, label: "Blocked (× excluded from softmax)", shape: "hollow" as const }] : []),
    ...(hasZero ? [{ color: c.zero, label: "Measured 0 (baseline tick)", shape: "line" as const }] : []),
    { color: c.zero, label: "Zero plane (shared score axis)", shape: "line" },
  ];

  const hasOmitted = rows.length < W.T;
  const noteText =
    (hasNonZero
      ? `Both rows share one signed score axis (−${fmtSigned(scale, 1)} to +${fmtSigned(scale, 1)} score; percentages are shown separately below).`
      : "All shown eligible scores are 0 on the shared zero plane (percentages are shown separately below).") +
    (hasOmitted ? ` Showing ${rows.length} of ${W.T} tokens (softmax still uses all eligible tokens).` : "") +
    (!ins.checks.attention ? " Edits changed this head's recorded shares; softmax-by-score stays distinct below." : "");

  const bestRowIdx = rows.findIndex((r) => r.i === W.best?.i);
  const bestScoreVal = bestRowIdx >= 0 && W.best
    ? mode === "raw"
      ? keys[W.best.i]?.dot ?? 0
      : keys[W.best.i]?.score ?? 0
    : 0;
  const bestBarTop = Math.max(0, (bestScoreVal / scale) * maxH);

  return (
    <Scene
      label="Raw dot products and scaled scores on a shared signed zero axis"
      from={[3.2, 4.1, activeRows.length > 1 ? 10.6 : 9.6]}
      look={[0, 0.25, 0]}
      listHead={["Token", "Score (signed) · share shown separately"]}
      list={list}
      legend={legend}
      note={noteText}
      onSelectRow={(idx) => {
        const r = rows[idx];
        if (r) W.setSel(r.i);
      }}
      hint="Click a bar to pick a token, or drag to turn"
    >
      <Boxes items={plates} opacity={0.42} />
      {/* Zero plane (also handles clicks on exact-0 baseline cues and empty column slots) */}
      <mesh
        position={[0, 0, 0]}
        rotation={[-Math.PI / 2, 0, 0]}
        renderOrder={-1}
        onClick={(e) => {
          if (e.delta >= 5) return;
          e.stopPropagation();
          const col = Math.round(e.point.x / stepX + (cols - 1) / 2);
          if (col >= 0 && col < cols && rows[col]) W.setSel(rows[col].i);
        }}
      >
        <planeGeometry args={[colSpan + 0.65, depthSpan]} />
        <meshBasicMaterial color={c.zero} transparent opacity={0.14} depthWrite={false} side={THREE.DoubleSide} />
      </mesh>
      <Line
        points={[[-colSpan / 2 - 0.3, 0, zAt(0) - 0.56], [colSpan / 2 + 0.3, 0, zAt(0) - 0.56]]}
        color={c.zero}
        lineWidth={1.6}
      />
      <Line
        points={[[-colSpan / 2 - 0.3, 0, zAt(activeRows.length - 1) + 0.56], [colSpan / 2 + 0.3, 0, zAt(activeRows.length - 1) + 0.56]]}
        color={c.zero}
        lineWidth={1.6}
      />
      <Boxes
        items={bars}
        grow={`${mode}:${ins.slot}:${ins.head}:${W.pos}`}
        onClickIndex={(instIdx) => {
          const tok = barTokens[instIdx];
          if (tok !== undefined) W.setSel(tok);
        }}
      />
      {/* Blocked entries get an explicit X mark & dashed outline; exact-0 eligible entries get a flat baseline cue */}
      {activeRows.map((kind, ri) =>
        rows.map((r, ci) => {
          const k = keys[r.i];
          if (!k) return null;
          if (!k.allowed) {
            return (
              <React.Fragment key={`blk-${kind}-${r.i}`}>
                <FlatOutline x={xAt(ci)} z={zAt(ri)} w={Math.max(0.18, stepX * 0.66)} d={0.48} y={0.03} color={c.mute} lineWidth={1.6} dashed />
                <BlockedMark x={xAt(ci)} z={zAt(ri)} size={Math.min(stepX * 0.7, 0.56)} y={0.045} color={c.mute} />
              </React.Fragment>
            );
          }
          const val = kind === "raw" ? k.dot : k.score;
          if (val === 0) {
            const cueCol = r.i === W.best?.i ? c.sparkDeep : r.i === W.sel ? c.blue : c.zero;
            return (
              <ZeroCue
                key={`zero-${kind}-${r.i}`}
                x={xAt(ci)}
                z={zAt(ri)}
                w={Math.max(0.18, stepX * 0.64)}
                d={0.46}
                color={cueCol}
              />
            );
          }
          return null;
        }),
      )}
      {activeRows.map((kind, ri) => (
        <Tag
          key={kind}
          at={[-colSpan / 2 - 0.78, 0.08, zAt(ri)]}
          anchor={[-colSpan / 2 - 0.22, 0.02, zAt(ri)]}
          group="score-rows"
          leader
          leaderColor={kind === "scaled" ? c.blue : c.calm}
          swatch={kind === "scaled" ? c.blue : c.calm}
          tone={kind === "scaled" ? "own" : "dim"}
        >
          {kind === "raw" ? "Raw dot" : "Scaled"}
        </Tag>
      ))}
      {rows.map((r, ci) => {
        const isBest = r.i === W.best?.i;
        const isSel = r.i === W.sel;
        const showTag = isBest || isSel || cols <= 6;
        if (!showTag) return null;
        return (
          <Tag
            key={r.i}
            at={[xAt(ci), isBest ? bestBarTop + 0.35 : -0.35, zAt(activeRows.length - 1) + 0.72]}
            tone={isBest ? "hot" : isSel ? "own" : "dim"}
          >
            {placeLabel(W, r.i)}
          </Tag>
        );
      })}
      <Tag at={[colSpan / 2 + 0.68, 0.02, zAt(0)]} tone="dim">0</Tag>
    </Scene>
  );
}

// ---------------------------------------------------------------- Ticket 05: attention shares (0–100%)
export function Shares3D({ W }: { W: Walk }) {
  const c = useColors();
  const ins = W.ins;
  if (!ins) return null;
  const keys = ins.query.keys;
  const rows = W.rows;
  const rowIndices = rows.map((r) => r.i);
  const edited = !ins.checks.attention;
  const soft = softmaxByScore(keys, false);
  const usedShares = keys.map((k) => k.w);
  const summary = subsetShareSummary(usedShares, rowIndices);
  const seriesRows = edited ? (["softmax", "used"] as const) : (["used"] as const);
  const hasNegShare = seriesRows.some((kind) =>
    rowIndices.some((i) => {
      const k = keys[i];
      if (!k) return false;
      if (kind === "softmax" && !k.allowed) return false;
      const w = kind === "softmax" ? soft.shares[i] ?? 0 : k.w;
      if (kind === "used" && !k.allowed && w === 0) return false;
      return Number.isFinite(w) && w < 0;
    }),
  );
  const maxAbsShare = Math.max(
    0.08,
    ...rowIndices.map((i) =>
      Math.max(Math.abs(usedShares[i] ?? 0), edited ? Math.abs(soft.shares[i] ?? 0) : 0),
    ),
  );
  const barCap = maxAbsShare <= 0.5 ? Math.min(1, maxAbsShare * 1.15) : 1;

  const cols = rows.length;
  const colSpan = Math.min(8.2, Math.max(4.6, cols * 0.8));
  const stepX = cols > 0 ? colSpan / cols : 1;
  const xAt = (idx: number) => (idx - (cols - 1) / 2) * stepX;
  const rowGap = 1.6;
  const zAt = (ri: number) => (ri - (seriesRows.length - 1) / 2) * rowGap;
  const maxH = 2.4;
  const depthSpan = Math.max(1.3, (seriesRows.length - 1) * rowGap + 1.2);

  const { plates, bars, barTokens, hasZero } = useMemo(() => {
    const pItems: Box[] = [];
    const bItems: Box[] = [];
    const tokMap: number[] = [];
    let zeroFound = false;
    seriesRows.forEach((kind, ri) => {
      const z = zAt(ri);
      pItems.push({
        at: [0, -0.02, z],
        size: [colSpan + 0.45, 0.03, 0.96],
        color: kind === "used" && edited ? c.rowOn : c.rowOff,
      });
      rows.forEach((r, ci) => {
        const k = keys[r.i];
        if (!k) return;
        const w = kind === "softmax" ? soft.shares[r.i] ?? 0 : k.w;
        // Blocked entries in softmax row (or unedited blocked used row) are excluded (drawn as hollow X markers).
        if (kind === "softmax" && !k.allowed) return;
        if (kind === "used" && !k.allowed && w === 0) return;
        if (!Number.isFinite(w)) return;
        if (w === 0) {
          zeroFound = true;
          return;
        }
        const h = (w / barCap) * maxH;
        const isBest = r.i === W.best?.i;
        const isSel = r.i === W.sel;
        const color =
          kind === "softmax"
            ? c.calm
            : isBest
              ? c.spark
              : w < 0
                ? c.minus
                : c.blue;
        bItems.push({
          at: [xAt(ci), 0, z],
          size: [Math.max(0.14, stepX * 0.6), h, isBest || isSel ? 0.54 : 0.42],
          color,
        });
        tokMap.push(r.i);
      });
    });
    return { plates: pItems, bars: bItems, barTokens: tokMap, hasZero: zeroFound };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [seriesRows, rows, keys, soft.shares, barCap, c, edited, W.best?.i, W.sel, colSpan, stepX]);

  const list: ListRow[] = rows.map((r) => {
    const k = keys[r.i];
    const usedText = !k.allowed && k.w === 0 ? "blocked (excluded)" : shortPct(k.w);
    const softText = !k.allowed ? "−∞ · blocked" : shortPct(soft.shares[r.i] ?? 0);
    const flags: string[] = [];
    if (r.i === W.best?.i) flags.push("top");
    if (W.picks.includes(r.i)) flags.push("your pick");
    if (k.allowed && k.w === 0) flags.push("measured 0%");
    if (!k.allowed && k.w > 0) flags.push("blocked, given share by edit");
    if (k.w < 0) flags.push("negative share from edit");
    return {
      name: `${r.i + 1} · ${placeLabel(W, r.i)}`,
      value: edited ? `used ${usedText} · by score ${softText}` : `${usedText} (score ${fmtSigned(k.score, 2)})`,
      on: r.i === W.best?.i || r.i === W.sel,
      detail: flags.length ? flags.join(" · ") : undefined,
    };
  });

  const legend: LegendItem[] = [
    ...(edited ? [{ color: c.calm, label: "Softmax by score (%)" }] : []),
    { color: c.blue, label: edited ? "Used after edit (%)" : "Attention share (%)" },
    ...(hasNegShare ? [{ color: c.minus, label: "Negative edited share (%)" }] : []),
    { color: c.spark, label: `Top token (${W.bestName})` },
    ...(rows.some((r) => !keys[r.i]?.allowed) ? [{ color: c.mute, label: "Blocked (× not a measured zero)", shape: "hollow" as const }] : []),
    ...(hasZero ? [{ color: c.zero, label: "Measured 0% (baseline tick)", shape: "line" as const }] : []),
  ];

  const noteText =
    (hasNegShare
      ? `Signed share axis: −${Math.round(barCap * 100)}% to +${Math.round(barCap * 100)}%.`
      : `Proportion axis: 0% to ${Math.round(barCap * 100)}%.`) +
    (summary.isPartial
      ? ` Showing ${summary.shownCount} of ${summary.totalCount} tokens (${shortPct(summary.shownSum)} visible, ${shortPct(summary.omittedSum)} omitted — not re-normalized).`
      : ` All ${summary.totalCount} tokens sum to ${shortPct(summary.totalSum)}.`) +
    (edited ? " An edit changed the recorded shares; both rows stay separate." : "");

  return (
    <Scene
      label={edited ? "Softmax by score versus edited shares (0% to 100%)" : "Attention shares (0% to 100%)"}
      from={[3.0, 3.8, edited ? 10.6 : 9.6]}
      look={[0, 0.55, 0]}
      listHead={["Token", edited ? "Used share · Softmax by score" : "Share (score)"]}
      list={list}
      legend={legend}
      note={noteText}
      onSelectRow={(idx) => {
        const r = rows[idx];
        if (r) W.setSel(r.i);
      }}
      hint="Click a bar to pick a token, or drag to turn"
    >
      <Boxes items={plates} opacity={0.45} />
      {/* Zero baseline plane (also catches clicks on exact-0 baseline ticks) */}
      <mesh
        position={[0, 0, 0]}
        rotation={[-Math.PI / 2, 0, 0]}
        renderOrder={-1}
        onClick={(e) => {
          if (e.delta >= 5) return;
          e.stopPropagation();
          const col = Math.round(e.point.x / stepX + (cols - 1) / 2);
          if (col >= 0 && col < cols && rows[col]) W.setSel(rows[col].i);
        }}
      >
        <planeGeometry args={[colSpan + 0.65, depthSpan]} />
        <meshBasicMaterial color={c.zero} transparent opacity={0.09} depthWrite={false} side={THREE.DoubleSide} />
      </mesh>
      <Line
        points={[[-colSpan / 2 - 0.3, 0, zAt(0) - 0.56], [colSpan / 2 + 0.3, 0, zAt(0) - 0.56]]}
        color={c.zero}
        lineWidth={1.4}
      />
      <Line
        points={[[-colSpan / 2 - 0.3, 0, zAt(seriesRows.length - 1) + 0.56], [colSpan / 2 + 0.3, 0, zAt(seriesRows.length - 1) + 0.56]]}
        color={c.zero}
        lineWidth={1.4}
      />
      <Boxes
        items={bars}
        grow={`shares:${ins.slot}:${ins.head}:${W.pos}:${edited ? 1 : 0}`}
        onClickIndex={(instIdx) => {
          const tok = barTokens[instIdx];
          if (tok !== undefined) W.setSel(tok);
        }}
      />
      {/* Highlight floor outline for user's picks, blocked X marks, and flat exact-0 baseline cues */}
      {rows.map((r, ci) => {
        const k = keys[r.i];
        const isPick = W.picks.includes(r.i);
        const zUsed = zAt(seriesRows.length - 1);
        return (
          <React.Fragment key={`mark-${r.i}`}>
            {isPick && (
              <FlatOutline x={xAt(ci)} z={zUsed} w={Math.max(0.22, stepX * 0.78)} d={0.78} y={0.035} color={c.ink} lineWidth={2} />
            )}
            {seriesRows.map((kind, ri) => {
              if (!k) return null;
              const blockedHere = kind === "softmax" ? !k.allowed : !k.allowed && k.w === 0;
              if (blockedHere) {
                return (
                  <React.Fragment key={`blk-${kind}-${r.i}`}>
                    <FlatOutline x={xAt(ci)} z={zAt(ri)} w={Math.max(0.18, stepX * 0.66)} d={0.48} y={0.03} color={c.mute} lineWidth={1.6} dashed />
                    <BlockedMark x={xAt(ci)} z={zAt(ri)} size={Math.min(stepX * 0.7, 0.56)} y={0.045} color={c.mute} />
                  </React.Fragment>
                );
              }
              const w = kind === "softmax" ? soft.shares[r.i] ?? 0 : k.w;
              if (w === 0) {
                const cueCol = r.i === W.best?.i ? c.sparkDeep : r.i === W.sel ? c.blue : c.zero;
                return (
                  <ZeroCue
                    key={`zero-${kind}-${r.i}`}
                    x={xAt(ci)}
                    z={zAt(ri)}
                    w={Math.max(0.18, stepX * 0.64)}
                    d={0.46}
                    color={cueCol}
                  />
                );
              }
              return null;
            })}
          </React.Fragment>
        );
      })}
      {/* Ceiling guide line */}
      <Line
        points={[[-colSpan / 2 - 0.25, maxH, -depthSpan / 2], [colSpan / 2 + 0.25, maxH, -depthSpan / 2]]}
        color={c.zero}
        lineWidth={1.2}
        dashed
        dashSize={0.14}
        gapSize={0.1}
      />
      <Tag at={[colSpan / 2 + 0.62, maxH, -depthSpan / 2]} tone="dim">{Math.round(barCap * 100)}%</Tag>
      <Tag at={[colSpan / 2 + 0.52, 0.02, -depthSpan / 2]} tone="dim">0%</Tag>
      {edited &&
        seriesRows.map((kind, ri) => (
          <Tag
            key={kind}
            at={[-colSpan / 2 - 0.78, 0.08, zAt(ri)]}
            anchor={[-colSpan / 2 - 0.22, 0.02, zAt(ri)]}
            group="share-rows"
            leader
            leaderColor={kind === "used" ? c.blue : c.calm}
            swatch={kind === "used" ? c.blue : c.calm}
            tone={kind === "used" ? "own" : "dim"}
          >
            {kind === "softmax" ? "By score" : "Used"}
          </Tag>
        ))}
      {rows.map((r, ci) => {
        const isBest = r.i === W.best?.i;
        const isSel = r.i === W.sel;
        if (!isBest && !isSel && cols > 6) return null;
        const hBest = isBest ? Math.max(0, ((keys[r.i]?.w ?? 0) / barCap) * maxH) : 0;
        return (
          <Tag
            key={r.i}
            at={[xAt(ci), isBest ? hBest + 0.34 : -0.32, zAt(seriesRows.length - 1) + 0.68]}
            tone={isBest ? "hot" : isSel ? "own" : "dim"}
          >
            {isBest ? `${placeLabel(W, r.i)} ${shortPct(keys[r.i]?.w ?? 0)}` : placeLabel(W, r.i)}
          </Tag>
        );
      })}
    </Scene>
  );
}

// ---------------------------------------------------------------- shares of the offers, tip to tail
export function TakePicture({ W }: { W: Walk }) {
  const c = useColors(), d = W.more, ins = W.ins;
  if (!d || !ins) return null;
  const keys = ins.query.keys;
  const rawSteps = buildTakeSteps(keys, ins.query.blend, d.arrows.tokens, d.arrows.parts);
  const ends = [
    [0, 0, 0] as V3,
    ...rawSteps.map((s) => s.end),
  ];
  const maxCoord = Math.max(...ends.flatMap((e) => e.map(Math.abs)), 0);
  const hasMagnitude = maxCoord > 1e-6;
  const k = hasMagnitude ? 5.6 / maxCoord : 1;
  const centerX = hasMagnitude ? (ends[ends.length - 1][0] * k) / 2 : 0;
  const at = (p: V3): V3 => [p[0] * k - centerX, p[1] * k + 0.55, p[2] * k];
  const startPt = at([0, 0, 0]);
  const resultPt = at(ends[ends.length - 1]);

  // Warm orange family for value parts (blue stays reserved for keys).
  const tones = [c.spark, "#d89a56", "#bfa384", c.calm, c.calm, c.calm];
  const selInTop = rawSteps.findIndex((s) => s.kind === "token" && s.tokenIndex === W.sel);

  const legend: LegendItem[] = [
    { color: c.spark, label: "Top weighted value (share × V)" },
    { color: c.calm, label: "Smaller parts / other tokens" },
    { color: c.ink, label: `Total mixture (‖mixed‖ = ${ins.query.mixed_norm.toFixed(2)})` },
  ];

  const list: ListRow[] = [
    ...rawSteps.map((s) => {
      if (s.kind === "token" && s.tokenIndex !== null) {
        const name = placeLabel(W, s.tokenIndex);
        const vText = s.vNorm !== null ? ` × ‖V‖ ${s.vNorm.toFixed(2)}` : "";
        return {
          name: `${shortPct(s.weight)} of ${name}`,
          value: `part ${s.exactNorm.toFixed(2)}`,
          on: s.tokenIndex === W.sel,
          detail: `share ${percent(s.weight)}${vText} = ${s.exactNorm.toFixed(2)}`,
        };
      }
      return {
        name: `Other ${s.restCount} token${s.restCount === 1 ? "" : "s"} (${shortPct(s.weight)})`,
        value: `part ${s.exactNorm.toFixed(2)}`,
        on: selInTop < 0 && W.sel !== W.pos,
        detail: `combined share ${percent(s.weight)} (grouped)`,
      };
    }),
    {
      name: "Total mixture (mixed)",
      value: ins.query.mixed_norm.toFixed(2),
      on: true,
      detail: !ins.checks.mix
        ? `Before result edit (head handed on ${ins.query.used_norm.toFixed(2)})`
        : "Tip-to-tail sum of all weighted values",
    },
  ];

  const noteText = !hasMagnitude
    ? "All weighted value parts are zero here, so the mixture vector has length 0."
    : `Each arrow is one token's share × value. Arrows run tip to tail to the total mixture (‖mixed‖ = ${ins.query.mixed_norm.toFixed(2)}). Only distance along the total direction is exact; sideways axes compress remaining dimensions via SVD.` +
      (selInTop < 0 && rawSteps.some((s) => s.kind === "rest")
        ? ` Selected token ${placeLabel(W, W.sel)} is inside “other ${ins.query.blend.rest_n}”.`
        : "") +
      (!ins.checks.mix ? ` Result edit changed the head output from ${ins.query.mixed_norm.toFixed(2)} to ${ins.query.used_norm.toFixed(2)}.` : "");

  return (
    <Scene
      label="Each token's weighted value as an arrow, tip to tail to the total mixture"
      from={[1.6, 3.6, 9.4]}
      look={[0, 0.35, 0]}
      listHead={["Weighted contribution", "Full part size"]}
      list={list}
      legend={legend}
      note={noteText}
      onSelectRow={(idx) => {
        const s = rawSteps[idx];
        if (s?.kind === "token" && s.tokenIndex !== null) W.setSel(s.tokenIndex);
      }}
      hint="Click a row in the list or drag to turn"
    >
      <gridHelper args={[8, 8, c.calm, c.pale]} position={[0, -0.8, 0]} />
      {hasMagnitude ? (
        <>
          {rawSteps.map((s, x) => {
            const a = at(s.start);
            const b = at(s.end);
            const isSel = s.kind === "token" && s.tokenIndex === W.sel;
            const len = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
            if (len < 1e-4) return null;
            const color = isSel ? c.sparkDeep : s.kind === "rest" ? c.calm : tones[x] ?? c.calm;
            const lbl =
              s.kind === "token" && s.tokenIndex !== null
                ? `${shortPct(s.weight)} of ${placeLabel(W, s.tokenIndex)}`
                : `other ${s.restCount} (${shortPct(s.weight)})`;
            return (
              <React.Fragment key={x}>
                <Arrow from={a} to={b} color={color} width={isSel || x === 0 ? 6 : 4.2} head={isSel || x === 0 ? 0.32 : 0.24} />
                {(len > 0.55 || isSel) && (
                  <Tag
                    at={[(a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.4 + (x % 2) * 0.28, (a[2] + b[2]) / 2]}
                    tone={isSel || x === 0 ? "hot" : s.kind === "rest" ? "dim" : ""}
                  >
                    {lbl}
                  </Tag>
                )}
              </React.Fragment>
            );
          })}
          {/* Total mixture arrow drawn straight below the chain on a clean parallel baseline */}
          <Arrow from={[startPt[0], -0.45, startPt[2]]} to={[resultPt[0], -0.45, resultPt[2]]} color={c.ink} width={4.5} head={0.3} />
          <Line points={[startPt, [startPt[0], -0.45, startPt[2]]]} color={c.calm} lineWidth={1.2} dashed dashSize={0.12} gapSize={0.09} />
          <Line points={[resultPt, [resultPt[0], -0.45, resultPt[2]]]} color={c.calm} lineWidth={1.2} dashed dashSize={0.12} gapSize={0.09} />
          <Tag at={[(startPt[0] + resultPt[0]) / 2, -0.78, (startPt[2] + resultPt[2]) / 2]} tone="big">
            total ‖mixed‖ {ins.query.mixed_norm.toFixed(2)}
          </Tag>
        </>
      ) : (
        <Dot at={[0, 0, 0]} r={0.18} color={c.ink} />
      )}
    </Scene>
  );
}

// ---------------------------------------------------------------- Ticket 05: 3D piece × head × attention share
export function Heads3D({
  W,
  matrix,
  previewHead,
  followedHead,
  onPreviewHead,
}: {
  W: Walk;
  matrix: HeadsMatrixResult;
  previewHead: number;
  followedHead: number;
  onPreviewHead: (head: number) => void;
}) {
  const c = useColors();
  const rows = W.rows;
  const allHeadIds = matrix.rows.map((r) => r.head);
  const slice = selectHeadSlice(allHeadIds, previewHead, followedHead, 16);
  const visibleRows = matrix.rows.filter((r) => slice.visible.includes(r.head));

  const nCols = rows.length;
  const nHeads = visibleRows.length;
  const colSpan = Math.min(7.8, Math.max(3.6, nCols * 0.78));
  const headSpan = nHeads <= 1 ? 0 : Math.min(7.2, Math.max(2.4, (nHeads - 1) * 0.72));
  const stepX = nCols > 0 ? colSpan / nCols : 1;
  const stepZ = nHeads > 1 ? headSpan / (nHeads - 1) : 1;
  const xAt = (ci: number) => (ci - (nCols - 1) / 2) * stepX;
  const zAt = (hi: number) => (nHeads <= 1 ? 0 : (hi - (nHeads - 1) / 2) * stepZ);
  const barCap = matrix.maxVisible <= 0.55 ? Math.min(1, Math.max(0.25, matrix.maxVisible * 1.15)) : 1;
  const maxH = 2.45;
  const barW = Math.max(0.18, Math.min(0.56, stepX * 0.64));
  const barD = Math.max(0.18, Math.min(0.52, stepZ * 0.66));

  const { slabs, bars, barHeads, zeroTicks, hasNeg } = useMemo(() => {
    const sItems: Box[] = [];
    const bItems: Box[] = [];
    const hMap: number[] = [];
    const zTicks: { x: number; z: number; w: number; d: number; color: string }[] = [];
    let negFound = false;
    visibleRows.forEach((hr, hi) => {
      const z = zAt(hi);
      const isSelected = hr.head === previewHead;
      sItems.push({
        at: [0, -0.025, z],
        size: [colSpan + 0.45, 0.04, Math.min(0.84, Math.max(0.4, stepZ * 0.88))],
        color: isSelected ? c.rowOn : c.rowOff,
      });
      hr.values.forEach((w, ci) => {
        if (w === null || !Number.isFinite(w)) return;
        if (w === 0) {
          zTicks.push({
            x: xAt(ci),
            z,
            w: barW * 0.78,
            d: Math.min(0.08, Math.max(0.04, barD * 0.24)),
            color: isSelected ? c.sparkDeep : c.zero,
          });
          return;
        }
        if (w < 0) negFound = true;
        const h = (w / barCap) * maxH;
        bItems.push({
          at: [xAt(ci), 0, z],
          size: [barW, h, barD],
          color: isSelected ? c.spark : w < 0 ? c.minus : c.blue,
        });
        hMap.push(hr.head);
      });
    });
    return { slabs: sItems, bars: bItems, barHeads: hMap, zeroTicks: zTicks, hasNeg: negFound };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [visibleRows, previewHead, barCap, c, colSpan, stepX, stepZ, barW, barD]);

  const previewRow = matrix.rows.find((r) => r.head === previewHead) ?? matrix.rows[0];
  const previewZIndex = visibleRows.findIndex((r) => r.head === previewHead);
  const topVisibleCol = previewRow
    ? rows.findIndex((r) => r.i === previewRow.top.i)
    : -1;
  const topVisibleVal =
    previewRow && topVisibleCol >= 0 ? previewRow.values[topVisibleCol] : null;

  const list: ListRow[] = matrix.rows.map((hr) => {
    const topName = placeLabel(W, hr.top.i);
    const outFlag = hr.winnerOutsideRows ? " · outside displayed tokens" : "";
    const followFlag = hr.head === followedHead ? " · following" : "";
    const missingFlag = hr.hasMissing ? " · missing cells" : "";
    const partialText =
      matrix.isPartial && hr.shownApproxSum !== null
        ? ` · shown ≈ ${shortPct(hr.shownApproxSum)}`
        : "";
    return {
      name: `Head ${hr.head}${followFlag}`,
      value: `${topName} ${shortPct(hr.top.w)} (exact winner)`,
      on: hr.head === previewHead,
      detail: `token #${hr.top.i + 1}${outFlag}${partialText}${missingFlag}`,
    };
  });

  const legend: LegendItem[] = [
    { color: c.spark, label: `Previewed head ${previewHead} (outlined)` },
    { color: c.blue, label: "Other heads" },
    ...(hasNeg ? [{ color: c.minus, label: "Negative share" }] : []),
    ...(previewHead !== followedHead ? [{ color: c.ink, label: `Currently followed (head ${followedHead})`, shape: "dot" as const }] : []),
    ...(zeroTicks.length > 0 ? [{ color: c.zero, label: "Measured 0% (flat tick)", shape: "line" as const }] : []),
    ...(matrix.anyMissing ? [{ color: c.mute, label: "Missing share (×)", shape: "hollow" as const }] : []),
  ];

  const noteParts: string[] = [];
  if (matrix.quantized) {
    noteParts.push("Bar heights show rounded share approximations; the summary above and table below keep the exact top token and percentage.");
  }
  if (!matrix.hasDecoded) {
    noteParts.push("Per-token shares aren't available for this view, so bars are left blank (marked ×) rather than drawn as 0%.");
  }
  if (matrix.isPartial) {
    noteParts.push(`Showing ${rows.length} of ${matrix.totalCols} tokens (shares aren't rescaled to 100%).`);
  }
  if (slice.hiddenCount > 0) {
    noteParts.push(`Showing ${visibleRows.length} of ${matrix.rows.length} heads in 3D (all heads remain in the table below).`);
  }
  if (previewRow?.winnerOutsideRows) {
    noteParts.push(`Head ${previewRow.head}'s top token, ${placeLabel(W, previewRow.top.i)} (${shortPct(previewRow.top.w)}), isn't among the displayed tokens.`);
  }
  noteParts.push(`Scale: 0% to ${Math.round(barCap * 100)}%.`);

  return (
    <Scene
      label="Attention shares by head and token"
      from={[5.4, 4.6, Math.max(8.4, headSpan + 4.8)]}
      look={[0, 0.55, 0]}
      listHead={["Head", "Exact top token (full row)"]}
      list={list}
      legend={legend}
      note={noteParts.join(" ")}
      onSelectRow={(idx) => {
        const hr = matrix.rows[idx];
        if (hr) onPreviewHead(hr.head);
      }}
      hint="Click a row to preview, or drag to turn"
    >
      <Boxes
        items={slabs}
        opacity={0.92}
        onClickIndex={(instIdx) => {
          const hr = visibleRows[instIdx];
          if (hr) onPreviewHead(hr.head);
        }}
      />
      {matrix.hasDecoded && (
        <Boxes
          items={bars}
          grow={`heads:${W.ins?.slot}:${W.pos}:${nHeads}`}
          onClickIndex={(instIdx) => {
            const hId = barHeads[instIdx];
            if (hId !== undefined) onPreviewHead(hId);
          }}
        />
      )}
      {/* Flat zero-height baseline ticks for exact-0 measured cells (distinct from × missing marks) */}
      <ZeroTicks items={zeroTicks} />
      {/* Clear outline around the previewed head row */}
      {previewZIndex >= 0 && (
        <FlatOutline
          x={0}
          z={zAt(previewZIndex)}
          w={colSpan + 0.52}
          d={Math.min(0.9, Math.max(0.46, stepZ * 0.94))}
          y={0.025}
          color={c.sparkDeep}
          lineWidth={3}
        />
      )}
      {/* Missing cells get explicit X marks, never silent 0% */}
      {visibleRows.map((hr, hi) =>
        hr.values.map((w, ci) =>
          w === null ? (
            <BlockedMark key={`miss-${hr.head}-${ci}`} x={xAt(ci)} z={zAt(hi)} size={barW} y={0.04} color={c.mute} />
          ) : null,
        ),
      )}
      {/* Subtle ink dot on the currently followed head when previewing a different head */}
      {visibleRows.map((hr, hi) => {
        if (hr.head !== followedHead || hr.head === previewHead) return null;
        return <Dot key={`fol-${hr.head}`} at={[-colSpan / 2 - 0.34, 0.08, zAt(hi)]} r={0.09} color={c.ink} />;
      })}
      {/* Grouped, leader-linked head row labels kept in strict projected order */}
      <HeadRowTags
        visibleRows={visibleRows}
        previewHead={previewHead}
        followedHead={followedHead}
        colSpan={colSpan}
        zAt={zAt}
        colors={c}
      />
      {/* Piece labels along the front edge */}
      {rows.map((r, ci) => {
        const isWinner = previewRow?.top.i === r.i;
        const show = nCols <= 6 || isWinner || ci === 0 || ci === nCols - 1;
        if (!show) return null;
        return (
          <Tag
            key={`pt-${r.i}`}
            at={[xAt(ci), -0.35, (nHeads > 1 ? headSpan / 2 : 0) + 0.78]}
            tone={isWinner ? "hot" : "dim"}
          >
            {placeLabel(W, r.i)}
          </Tag>
        );
      })}
      {/* Highlight exact winner percentage above the previewed bar (when winner is in displayed subset) */}
      {previewRow && previewZIndex >= 0 && topVisibleCol >= 0 && topVisibleVal !== null && (
        <Tag
          at={[xAt(topVisibleCol), Math.max(0, (topVisibleVal / barCap) * maxH) + 0.38, zAt(previewZIndex)]}
          tone="hot"
        >
          {`${placeLabel(W, previewRow.top.i)} ${shortPct(previewRow.top.w)}`}
        </Tag>
      )}
    </Scene>
  );
}
