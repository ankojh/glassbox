import React, { useMemo, useState } from "react";
import { Line } from "@react-three/drei";
import { decode } from "../../api";
import { cleanWord } from "../glass/partShared";
import { chipText, many } from "../glass/wayShared";
import type { Walk } from "./data";
import { Waiting, WordPicker } from "./kit";
import { boundedTokenCols, fmtSigned, groupVector, sharedAbsScale } from "./math";
import { Boxes, Dot, Scene, Tag, useColors, type Box, type LegendItem, type V3 } from "./scene";

const formatPieces = (pieces: number[], max = 6) => {
  const labels = pieces.map((n) => `#${n}`);
  return labels.length <= max ? labels.join(", ") : `${labels.slice(0, max).join(", ")}, … (+${labels.length - max} more)`;
};

const tagText = (text: string) => {
  const cleaned = cleanWord(text);
  return cleaned.trim() ? cleaned : chipText(text);
};

export function SpacePicture({ W }: { W: Walk }) {
  const c = useColors(), d = W.space;
  const [pick, setPick] = useState<{ i: number; id: number }>();
  const picked = d && pick?.i === d.i ? pick.id : undefined;
  const sorted = useMemo(
    () => (d?.points.length ? d.points.slice(1).sort((a, b) => b.alike - a.alike) : []),
    [d],
  );
  if (!d?.points.length) return null;
  const home = d.points[0];
  const active = d.points.find((p) => p.id === picked) ?? home;
  const radius = Math.max(...d.points.map((p) => Math.hypot(...p.at)), 1e-6);
  const at = (p: V3): V3 => [(p[0] * 2.8) / radius, (p[1] * 2.8) / radius, (p[2] * 2.8) / radius];
  const landmarks = new Set([home.id, active.id, ...d.near.slice(0, 2).map((p) => p.id)]);
  const inspectedIsAsking = d.i === W.pos;
  const askingInText = W.j.flow.tokens[W.pos]?.id;
  const askingMatchesHome = !inspectedIsAsking && askingInText === d.id;
  const matches = W.j.flow.tokens.filter((t) => t.id === d.id).map((t) => t.i + 1);

  const legend: LegendItem[] = [
    { color: c.spark, label: "Inspected (large) & nearest neighbours", shape: "dot" },
    { color: c.blue, label: "Other pieces from your text / focused dot", shape: "dot" },
    { color: c.calm, label: "Other dictionary pieces", shape: "dot" },
  ];

  const list = [
    {
      name: `${chipText(home.text)} (ID ${home.id.toLocaleString()})`,
      value: "1.000 (selected)",
      on: active.id === home.id,
      detail: inspectedIsAsking
        ? "Also the asking piece"
        : askingMatchesHome
          ? `Piece #${d.i + 1} · same ID as asking piece #${W.pos + 1}`
          : matches.length > 1
            ? `Same map dot at pieces ${formatPieces(matches)}`
            : `Piece #${d.i + 1} in text`,
    },
    ...sorted.map((p) => ({
      name: `${chipText(p.text)} (ID ${p.id.toLocaleString()})`,
      value: fmtSigned(p.alike, 3),
      on: p.id === active.id,
      detail:
        p.group === 0
          ? "Nearest neighbour"
          : p.own
            ? p.id === askingInText
              ? "From your text (matches asking piece)"
              : "From your text"
            : "Dictionary sample",
    })),
  ];

  return (
    <div className="wn-space">
      <div className="wn-badges">
        <span className="wn-badge on">
          Inspecting #{d.i + 1} {W.name(d.i)} · ID {d.id.toLocaleString()}
        </span>
        {!inspectedIsAsking && (
          <span className="wn-badge ask">
            Asking piece: #{W.pos + 1} {W.me}
            {askingMatchesHome ? " (same dot)" : ""}
          </span>
        )}
        {matches.length > 1 && (
          <span className="wn-badge">Same ID at pieces {formatPieces(matches)} (one dot)</span>
        )}
      </div>
      {W.T > 1 && (
        <fieldset className="wn-picker-lock" disabled={W.j.locked}>
          <WordPicker
            W={W}
            selected={W.j.tokIdx}
            onPick={(i) => {
              if (!W.j.locked) {
                setPick(undefined);
                W.j.setTokIdx(i);
              }
            }}
            label="Map around"
          />
        </fieldset>
      )}
      <Scene
        label={`3D embedding map around ${W.name(d.i)}`}
        from={[3, 2.6, 9.8]}
        listHead={["Piece", `Exact similarity to ${W.name(d.i)}`]}
        hint="Drag, use arrows, or tap a dot"
        legend={legend}
        list={list}
        onSelectRow={(idx) => {
          const item = idx === 0 ? home : sorted[idx - 1];
          if (item) setPick({ i: d.i, id: item.id });
        }}
        note={`3D placement is a rough PCA projection (${Math.round(d.kept * 100)}% of spread kept). Similarity numbers are exact cosine similarity in all ${W.dim.toLocaleString()} dimensions.`}
      >
        <gridHelper args={[8, 8, c.calm, c.pale]} position={[0, -2.9, 0]} />
        {d.points.map((p) => {
          const a = at(p.at), mine = p.group === 0, focus = p.id === active.id;
          const isAskingDot = !inspectedIsAsking && p !== home && p.own && p.id === askingInText;
          return (
            <React.Fragment key={p.id}>
              <Dot
                at={a}
                r={p === home ? 0.19 : focus || p.own ? 0.135 : 0.092}
                color={mine ? c.spark : p.own || focus ? c.blue : c.calm}
                onClick={() => setPick({ i: d.i, id: p.id })}
              />
              {p !== home && mine && (
                <Line points={[at(home.at), a]} color={c.spark} lineWidth={1.5} transparent opacity={0.55} />
              )}
              {(landmarks.has(p.id) || p.own) && (
                <Tag
                  at={[a[0], a[1] + (p === home ? 0.47 : 0.34), a[2]]}
                  tone={p === home ? "hot" : focus ? "big" : p.own ? "own" : ""}
                >
                  {isAskingDot ? `${tagText(p.text)} · asking` : tagText(p.text)}
                </Tag>
              )}
            </React.Fragment>
          );
        })}
      </Scene>
      <p className="w-note" aria-live="polite">
        {active === home ? (
          <>
            {d.points.length > 1 ? `Gold lines connect ${W.name(d.i)} to its closest neighbours.` : `Only ${W.name(d.i)} is in this map view.`}
            {d.points.some((p) => p !== home && p.own) && " Blue dots are other pieces from your text."}
          </>
        ) : (
          <>
            Exact similarity of <b>{chipText(active.text)}</b> (ID {active.id.toLocaleString()}) to {W.name(d.i)}:{" "}
            <b>{fmtSigned(active.alike, 3)}</b>
          </>
        )}
      </p>
    </div>
  );
}

/**
 * Lifts the inspected piece's base embedding row out of a small 3D slice of token rows
 * from the current text: dimension groups across (X), piece positions in depth (Z), signed height (Y).
 */
export function EmbeddingSlice3D({ W }: { W: Walk }) {
  const c = useColors();
  const { flow, tokIdx, locked, setTokIdx } = W.j;
  const selectedToken = flow.tokens[tokIdx];
  const dupIndices = useMemo(
    () => (selectedToken ? flow.tokens.filter((t) => t.id === selectedToken.id && t.i !== tokIdx).map((t) => t.i) : []),
    [flow.tokens, selectedToken, tokIdx],
  );
  const { cols, omitted } = useMemo(
    () =>
      boundedTokenCols(
        W.T,
        [tokIdx, W.pos, ...dupIndices.slice(0, 1), ...W.rows.slice(0, 4).map((r) => r.i)],
        (i) => (i === tokIdx ? 10 : i === W.pos ? 9 : dupIndices.includes(i) ? 8 : W.looks.at(W.opened.slot, i)),
        7,
      ),
    [W.T, tokIdx, W.pos, dupIndices, W.rows, W.looks, W.opened.slot],
  );

  const decoded = useMemo(() => decode(flow.embeddings.strips), [flow.embeddings.strips]);

  const data = useMemo(() => {
    if (!decoded) return null;
    const width = decoded.shape[1] || 1;
    const rows = cols.map((i) => {
      const start = i * width;
      const slice = decoded.data.subarray(start, start + width);
      return groupVector(slice, 20);
    });
    const scale = sharedAbsScale(rows.map((r) => r.values));
    const hasNonZero = rows.some((r) => r.values.some((v) => Number.isFinite(v) && Math.abs(v) > 1e-12));
    const colCount = rows[0]?.values.length ?? 0;
    return { rows, scale, hasNonZero, colCount, width };
  }, [decoded, cols]);

  if (!decoded || !data || !data.colCount || !selectedToken) return null;

  const { rows, scale, hasNonZero, colCount } = data;
  const stepX = Math.min(0.42, 7.6 / Math.max(1, colCount));
  const stepZ = 1.05;
  const xAt = (k: number) => (k - (colCount - 1) / 2) * stepX;
  const zAt = (r: number) => (r - (rows.length - 1) / 2) * stepZ;
  const liftY = rows.length > 1 ? 0.72 : 0;
  const maxH = 1.55;
  const sameRowElsewhere = cols.filter((i) => i !== tokIdx && flow.tokens[i].id === selectedToken.id);
  const dupCount = dupIndices.length + 1;
  const approxPerBar = Math.max(1, Math.round(W.dim / colCount));

  const boxes: Box[] = [];
  const boxRows: number[] = [];
  const plates: Box[] = [];
  cols.forEach((tokI, r) => {
    const isSel = tokI === tokIdx;
    const isAsk = tokI === W.pos;
    const isDup = sameRowElsewhere.includes(tokI);
    const baseY = isSel ? liftY : 0;
    const z = zAt(r);
    plates.push({
      at: [0, baseY - 0.015, z],
      size: [colCount * stepX + 0.35, 0.03, 0.74],
      color: isSel || isDup ? c.rowOn : c.rowOff,
    });
    rows[r].values.forEach((v, k) => {
      if (!hasNonZero || !Number.isFinite(v) || v === 0) return;
      const h = (v / scale) * maxH;
      if (h === 0 || !Number.isFinite(h)) return;
      const color = isSel
        ? v >= 0
          ? c.spark
          : c.sparkDeep
        : isAsk
          ? v >= 0
            ? c.blue
            : c.minus
          : v >= 0
            ? c.calm
            : c.minus;
      boxes.push({
        at: [xAt(k), baseY, z],
        size: [stepX * 0.76, h, isSel ? 0.42 : 0.3],
        color,
      });
      boxRows.push(tokI);
    });
  });

  const selPos = cols.indexOf(tokIdx);
  const rowLabel = rows.length > 1 ? "Lifted row" : "Base row";
  const legend: LegendItem[] = [
    {
      color: c.spark,
      label: `${rowLabel}: #${tokIdx + 1} ${W.name(tokIdx)} (+)${tokIdx === W.pos ? " · asking" : ""}`,
    },
    { color: c.sparkDeep, label: `${rowLabel} (−)` },
    ...(tokIdx !== W.pos
      ? [{ color: c.blue, label: `Asking piece: #${W.pos + 1} ${W.me} (+)` }]
      : []),
    ...(sameRowElsewhere.length > 0
      ? [{ color: c.rowOn, label: "Same ID & base row (tinted plate)" }]
      : []),
    ...(rows.length > 1 && !(rows.length === 2 && tokIdx !== W.pos)
      ? [{ color: c.calm, label: "Other base rows (+)" }]
      : []),
    ...(rows.length > 1 ? [{ color: c.minus, label: "Other rows (−)" }] : []),
  ];

  const list = cols.map((tokI, r) => ({
    name: `#${tokI + 1} ${W.name(tokI)} (ID ${flow.tokens[tokI].id.toLocaleString()})${tokI === W.pos ? " · asking" : ""}`,
    value: rows[r].values.slice(0, 4).map((v) => fmtSigned(v, 3)).join(", ") + (colCount > 4 ? ", …" : ""),
    on: tokI === tokIdx,
    detail:
      tokI === tokIdx
        ? rows.length > 1
          ? "Lifted out of table"
          : "Only piece in text"
        : flow.tokens[tokI].id === selectedToken.id
          ? "Same ID & identical base row"
          : undefined,
  }));

  return (
    <div className="wn-row3d">
      <div className="wn-badges">
        <span className="wn-badge on">
          Inspecting #{tokIdx + 1} {W.name(tokIdx)} · ID {selectedToken.id.toLocaleString()}
        </span>
        {tokIdx !== W.pos && (
          <span className="wn-badge ask">Asking piece: #{W.pos + 1} {W.me}</span>
        )}
        {dupCount > 1 && (
          <span className="wn-badge">Appears {dupCount}× (same base row)</span>
        )}
      </div>
      <Scene
        label={`Base embedding rows for ${many(cols.length, "piece")}, with ${W.name(tokIdx)} ${rows.length > 1 ? "lifted out" : "shown"}`}
        from={[rows.length > 1 ? 1.8 : 4.2, rows.length > 1 ? 5.6 : 4.1, Math.max(11.2, rows.length * 1.8)]}
        look={[rows.length > 1 ? -1.25 : 0, 0.3, 0]}
        listHead={["Piece (number · ID)", "First grouped averages"]}
        list={list}
        legend={legend}
        onSelectRow={(idx) => {
          const i = cols[idx];
          if (!locked && i !== undefined) setTokIdx(i);
        }}
        hint={rows.length > 1 ? "Click a bar or drag to turn" : "Drag or use arrows to turn"}
        note={`Dimension groups across (${colCount} averages from ${W.dim.toLocaleString()} numbers; ≈${approxPerBar.toLocaleString()} per bar), ${rows.length > 1 ? "pieces in depth" : "1 piece"}${omitted > 0 ? ` (${omitted} other pieces omitted)` : ""}, ${hasNonZero ? `shared signed scale −${fmtSigned(scale, 3)} to +${fmtSigned(scale, 3)}.` : "all values are 0."} Base lookup values before position is added.`}
      >
        <Boxes
          items={plates}
          opacity={0.55}
          onClickIndex={(instIdx) => {
            if (locked) return;
            const tokI = cols[instIdx];
            if (tokI !== undefined) setTokIdx(tokI);
          }}
        />
        <Boxes
          items={boxes}
          onClickIndex={(instIdx) => {
            if (locked) return;
            const tokI = boxRows[instIdx];
            if (tokI !== undefined) setTokIdx(tokI);
          }}
        />
        {selPos >= 0 && (
          <Line
            points={[
              [-colCount * stepX * 0.5 - 0.18, liftY, zAt(selPos)],
              [colCount * stepX * 0.5 + 0.18, liftY, zAt(selPos)],
            ]}
            color={c.zero}
            lineWidth={1.4}
          />
        )}
        {cols.map((tokI, r) => {
          const isSel = tokI === tokIdx;
          const isAsk = tokI === W.pos;
          const isDup = sameRowElsewhere.includes(tokI);
          const baseY = isSel ? liftY : 0;
          const name = tagText(flow.tokens[tokI].text);
          const label = isAsk && !isSel ? `#${tokI + 1} ${name} · asking` : `#${tokI + 1} ${name}`;
          const rowColor = isSel ? c.spark : isAsk ? c.blue : isDup ? c.spark : c.calm;
          const markerColor = isSel || isDup ? c.spark : isAsk ? c.blue : c.zero;
          return (
            <Tag
              key={tokI}
              at={[-colCount * stepX * 0.5 - 0.72, baseY + 0.12, zAt(r)]}
              anchor={[-colCount * stepX * 0.5 - 0.175, baseY, zAt(r)]}
              tone={isSel ? "hot" : isAsk ? "own" : isDup ? "big" : "dim"}
              swatch={rowColor}
              leaderColor={markerColor}
              leader
              group="row-slice"
            >
              {label}
            </Tag>
          );
        })}
        {selPos >= 0 && (
          <Tag at={[0, liftY + maxH + 0.25, zAt(selPos)]} tone="hot">
            {rows.length > 1 ? `ID ${selectedToken.id.toLocaleString()} lifted` : `ID ${selectedToken.id.toLocaleString()}`}
          </Tag>
        )}
      </Scene>
    </div>
  );
}

export function NotesPicture({ W, end = false }: { W: Walk; end?: boolean }) {
  const c = useColors();
  const { flow } = W.j, out = end ? W.out?.columns : null;
  const [pick, setPick] = useState<{ flow: typeof flow; i: number } | null>(null);
  const selectedCol = pick?.flow === flow ? pick.i : null;
  const { items, itemCols, plates, plateCols, shown, values, maxes, hasPlaced, groupSize } = useMemo(() => {
    const shown = out ? out.values.map((_, n) => out.first + n) : W.rows.map((r) => r.i);
    const e = out ? null : decode(flow.embeddings.placed ?? flow.embeddings.strips);
    const hasPlaced = !out && Boolean(flow.embeddings.placed);
    const values = out
      ? out.values
      : e
        ? shown.map((i) => {
            const raw = e.data.subarray(i * e.shape[1], (i + 1) * e.shape[1]);
            return groupVector(raw, Math.min(24, Math.max(8, Math.floor(e.shape[1] / 2)))).values;
          })
        : [];
    const groupSize = out
      ? Math.max(1, Math.round(W.dim / Math.max(1, values[0]?.length ?? 1)))
      : e
        ? Math.ceil(e.shape[1] / Math.max(1, values[0]?.length ?? 1))
        : 1;
    const maxes = values.map((v) => Math.max(...v.map((x) => (Number.isFinite(x) ? Math.abs(x) : 0)), 0));
    const items: Box[] = [];
    const itemCols: number[] = [];
    const plates: Box[] = [];
    const plateCols: number[] = [];
    values.forEach((v, n) => {
      const tokI = shown[n];
      const last = tokI === W.pos;
      const isInspected = selectedCol === tokI && !last;
      const max = maxes[n];
      const step = 3.72 / Math.max(1, v.length);
      const barH = step * 0.77;
      const barW = 0.6;
      const padX = 0.06;
      const padY = 0.06;
      const barsTop = v.length > 0 ? (v.length - 1) * step + barH : 0;
      const xPos = (n - (shown.length - 1) / 2) * 0.86;
      plates.push({
        at: [xPos, -padY, 0],
        size: [barW + padX * 2, Math.max(0.2, barsTop + padY * 2), 0.04],
        color: last ? c.rowOn : isInspected ? c.blue : c.rowOff,
      });
      plateCols.push(tokI);
      if (max <= 0) return;
      v.forEach((x, k) => {
        if (!Number.isFinite(x) || x === 0) return;
        const z = (Math.abs(x) / max) * 0.78;
        if (z <= 0 || !Number.isFinite(z)) return;
        items.push({
          at: [xPos, k * step, z / 2 + 0.02],
          size: [barW, barH, z],
          color: last
            ? x >= 0
              ? c.spark
              : c.sparkDeep
            : isInspected
              ? x >= 0
                ? c.blue
                : c.minus
              : end
                ? c.pale
                : x >= 0
                  ? c.calm
                  : c.minus,
        });
        itemCols.push(tokI);
      });
    });
    return { items, itemCols, plates, plateCols, shown, values, maxes, hasPlaced, groupSize };
  }, [flow, W.rows, out, W.pos, end, c, selectedCol, W.dim]);

  if (end && !out) return W.error ? null : <Waiting forWhat="the final notes" />;
  if (!shown.length) return null;
  const x = (n: number) => (n - (shown.length - 1) / 2) * 0.86;
  const cells = values[0]?.length ?? 0;
  const askIdx = shown.indexOf(W.pos);
  const activeToken = selectedCol !== null && shown.includes(selectedCol) ? selectedCol : W.pos;
  const approxDimsPerBar = out ? groupSize : Math.max(1, Math.round(W.dim / Math.max(1, cells)));

  const legend: LegendItem[] = [
    { color: c.spark, label: `Asking piece: #${W.pos + 1} ${W.me} (+)` },
    { color: c.sparkDeep, label: `Asking piece (−)` },
    ...(activeToken !== W.pos
      ? [{ color: c.blue, label: `Inspected: #${activeToken + 1} ${W.name(activeToken)} (+)` }]
      : []),
    { color: end ? c.pale : c.calm, label: "Other pieces (per-column scale)" },
    ...(!end ? [{ color: c.minus, label: "Negative (−)" }] : []),
  ];

  return (
    <div className="wn-notes">
      <div className="wn-badges">
        <p className="wn-title">
          {many(W.dim, "number")} <span>per piece</span>
        </p>
        <span className="wn-badge ask">Asking: #{W.pos + 1} {W.me}</span>
      </div>
      <Scene
        label="One column of numbers for each piece shown (per-column scaling)"
        from={[3.6, 3.9, Math.max(9.8, shown.length * 1.19)]}
        look={[0, 1.75, 0]}
        listHead={["Piece", "First few group averages"]}
        legend={legend}
        onSelectRow={(idx) => {
          if (shown[idx] !== undefined) setPick({ flow, i: shown[idx] });
        }}
        list={shown.map((i, n) => ({
          name: `#${i + 1} · ${W.name(i)}${i === W.pos ? " (asking)" : ""}`,
          value: values[n]?.slice(0, 3).map((v) => fmtSigned(v, 3)).join(", ") ?? "—",
          on: i === activeToken,
          detail: maxes[n] !== undefined ? `Column peak ±${fmtSigned(maxes[n], 3)}` : undefined,
        }))}
        note={
          <>
            {shown.length < W.T && <>Showing {shown.length} of {many(W.T, "piece")}. </>}
            Each column shows {many(cells, "average")} (≈{many(approxDimsPerBar, "number")} per bar).
            {hasPlaced
              ? " Already includes learned position."
              : !out
                ? " Base embeddings (position is applied later in attention)."
                : ""}{" "}
            Per-column scaling: bar depth compares magnitudes inside each column only.
          </>
        }
      >
        <Boxes
          items={plates}
          opacity={0.42}
          onClickIndex={(instIdx) => {
            const tokI = plateCols[instIdx];
            if (tokI !== undefined) setPick({ flow, i: tokI });
          }}
        />
        <Boxes
          items={items}
          onClickIndex={(instIdx) => {
            const tokI = itemCols[instIdx];
            if (tokI !== undefined) setPick({ flow, i: tokI });
          }}
        />
        {shown.map((i, n) => (
          <Tag
            key={i}
            at={[x(n), -0.29 - (n % 2) * 0.54, 0.5]}
            tone={i === W.pos ? "hot" : i === activeToken ? "own" : ""}
          >
            {`#${i + 1} ${tagText(flow.tokens[i].text)}`}
          </Tag>
        ))}
        {askIdx >= 0 && (
          <Tag at={[x(askIdx), 4, 0]} tone="hot">
            {end ? "goes on" : "asking piece"}
          </Tag>
        )}
      </Scene>
    </div>
  );
}
