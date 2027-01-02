import { Fragment } from "react";
import { Line } from "@react-three/drei";
import { Color } from "three";
import { percent } from "../glass/moments";
import { cleanWord, quotedWord } from "../glass/partShared";
import { layerName } from "../layerOrder";
import type { Walk } from "./data";
import { Slider } from "./kit";
import { found } from "./plan";
import { isCustomLayerOrder, shortStopLabel, stopLabel } from "./residual3d";
import { Boxes, Dot, Scene, Tag, useColors, type Box, type LegendItem, type V3 } from "./scene";
import "./problem.css";

/** Bounds and selection are inclusive run slots, even when a layer runs twice. */
export type TowerProps = {
  W: Walk;
  from: number;
  to: number;
  at: number;
  all?: boolean;
  compact?: boolean;
  onPick?: (slot: number) => void;
};

const MAX_COLS = 36;

const clampSlot = (W: Walk, s: number) => Math.max(0, Math.min(Math.max(0, W.layers - 1), s));

export function lookAt(W: Walk, slot: number) {
  const safe = clampSlot(W, slot);
  // At the stop, keep the same search the next chapter will open. Otherwise
  // compare all the earlier words in view, even on a long sentence.
  if (safe === W.opened.slot && (!W.custom || W.ins)) return W.opened;
  let i = W.pos;
  for (const p of W.pieces) {
    if (p.i !== W.pos && (i === W.pos || W.looks.at(safe, p.i) > W.looks.at(safe, i))) i = p.i;
  }
  return { slot: safe, i, w: W.looks.at(safe, i), head: W.looks.head(safe, i) };
}

const share = (w: number) => (w === 1 ? "100%" : percent(w));
const pctExact = (p: number) => {
  if (!Number.isFinite(p)) return "—";
  if (p === 1) return "100%";
  if (p === 0) return "0%";
  if (p > 0 && p < 1e-4) return "<0.01%";
  if (p < 0.01) return `${(p * 100).toFixed(2)}%`;
  return percent(p);
};
const nameAt = (W: Walk, slot: number) => layerName(W.j.flow.layers, clampSlot(W, slot));
const floorStopLabel = (W: Walk, slot: number) => {
  const safe = clampSlot(W, slot);
  const custom = isCustomLayerOrder(W.j.flow.layers);
  const label = stopLabel(W.j.flow.layers, safe + 1);
  return custom ? `Slot ${safe + 1}/${W.layers} · ${label}` : label;
};
const label = (W: Walk, i: number) => {
  const word = cleanWord(W.j.flow.tokens[i]?.text ?? "");
  return word.length > 14 ? `Token ${i + 1}` : word;
};
const quotedLabel = (W: Walk, i: number) => {
  const word = cleanWord(W.j.flow.tokens[i]?.text ?? "");
  return word.length > 14 ? `Token ${i + 1}` : `“${word}”`;
};

function towerCols(W: Walk, must: number[], N: number) {
  const earlier = W.pieces.filter((p) => p.i !== W.pos).map((p) => p.i);
  const keep = [...new Set(must.filter((i) => i !== W.pos))];
  if (earlier.length <= MAX_COLS) {
    const out = [...earlier];
    for (const i of keep) if (!out.includes(i)) out.push(i);
    return { cols: out, totalEarlier: earlier.length, trimmed: false };
  }
  // On long texts, keep every marked piece and the highest-peak columns so bars stay readable and fast.
  const rest = earlier.filter((i) => !keep.includes(i));
  const peak = (i: number) => {
    let best = 0;
    for (let s = 0; s < N; s++) {
      const w = W.looks.at(s, i);
      if (w > best) best = w;
    }
    return best;
  };
  const room = Math.max(0, MAX_COLS - keep.length);
  const picked = rest
    .map((i) => ({ i, p: peak(i) }))
    .sort((a, b) => b.p - a.p)
    .slice(0, room)
    .map((x) => x.i);
  return {
    cols: [...keep, ...picked].sort((a, b) => a - b),
    totalEarlier: earlier.length,
    trimmed: true,
  };
}

export function TowerControls({ W, from, to, at, compact = false, onPick }: TowerProps) {
  const lo = clampSlot(W, from);
  const hi = Math.max(lo, clampSlot(W, to));
  const safeAt = Math.max(lo, Math.min(hi, clampSlot(W, at)));
  const { i, w, head } = lookAt(W, safeAt);
  const customOrder = isCustomLayerOrder(W.j.flow.layers);
  const layerRow = W.j.flow.layers[safeAt + 1];
  const guess = layerRow?.guess;
  const finalFav = W.j.flow.final.winner;
  const favP = layerRow?.final_p ?? 0;
  const usingChosenHead = safeAt === W.opened.slot && W.custom && W.ins;
  const headText = head !== null ? `head ${head}` : "strongest head";
  const slotCaption = floorStopLabel(W, safeAt);

  if (compact) {
    return (
      <div className="wp-controls">
        {lo < hi && onPick && (
          <div className="wp-climb">
            <Slider
              label={customOrder ? "Execution slot" : "Layer"}
              value={safeAt}
              min={lo}
              max={hi}
              format={(slot) => {
                const s = stopLabel(W.j.flow.layers, slot + 1);
                return customOrder ? `Slot ${slot + 1} · ${s}` : s;
              }}
              onChange={(slot) => onPick(slot)}
            />
          </div>
        )}
        {guess && (
          <p className="w-note" aria-live="polite">
            {slotCaption} guess: <b>{quotedWord(guess.text)}</b> ({percent(guess.p)})
          </p>
        )}
      </div>
    );
  }

  return (
    <div className="wp-controls">
      <div className="wp-reading" aria-live="polite">
        <span>
          <b>{slotCaption}</b> · {W.me} looks at <b>{i === W.pos ? "itself" : W.name(i)}</b> · {share(w)}{" "}
          <small className="w-note">({usingChosenHead ? `chosen ${headText}` : headText})</small>
        </span>
        {guess && (
          <span>
            Best guess here <b>{quotedWord(guess.text)}</b> · {pctExact(guess.p)}
            {" · "}
            Final favourite <b>{quotedWord(finalFav.text)}</b> · {pctExact(favP)}
          </span>
        )}
      </div>
      {guess && guess.id !== finalFav.id && (
        <p className="w-note">
          Intermediate guess ({quotedWord(guess.text)}) is what the model would say if it stopped after {slotCaption}. The remaining layers still change the notes, and end at {quotedWord(finalFav.text)}.
        </p>
      )}
      {lo < hi && onPick && (
        <div className="wp-climb">
          <Slider
            label={customOrder ? "Execution slot" : "Layer"}
            value={safeAt}
            min={lo}
            max={hi}
            format={(slot) => {
              const s = stopLabel(W.j.flow.layers, slot + 1);
              return customOrder ? `Slot ${slot + 1} · ${s}` : s;
            }}
            onChange={onPick}
          />
          <div className="w-step-btns" role="group" aria-label="Step and rewind layers">
            <button
              type="button"
              className="w-quiet"
              disabled={safeAt <= lo}
              onClick={() => onPick(lo)}
            >
              ⏮ Rewind
            </button>
            <button
              type="button"
              className="w-quiet"
              disabled={safeAt <= lo}
              onClick={() => onPick(safeAt - 1)}
            >
              ← Down
            </button>
            <button
              type="button"
              className="w-button"
              disabled={safeAt >= hi}
              onClick={() => onPick(safeAt + 1)}
            >
              One layer up ↑
            </button>
          </div>
        </div>
      )}
      {lo === hi && (
        <p className="w-note">{slotCaption} (no intervening layers to step through).</p>
      )}
    </div>
  );
}

/** Across a floor, pieces keep their order. Each bar reaches forward
 * strictly in proportion to the attention from the head that looks at it most
 * (zero attention has no bar — no artificial length floor). */
export function TowerPicture({ W, from, to, at, all = false, onPick }: TowerProps) {
  const c = useColors();
  const N = W.layers;
  const lo = clampSlot(W, from);
  const hi = Math.max(lo, clampSlot(W, to));
  const safeAt = clampSlot(W, at);
  const customOrder = isCustomLayerOrder(W.j.flow.layers);
  const gap = Math.min(1.25, 7.4 / Math.max(1, N - 1));
  const embedY = -((N - 1) / 2) * gap - Math.max(0.75, gap * 0.95);
  const y = (s: number) => (s - (N - 1) / 2) * gap + (all ? 0 : Math.sign(s - safeAt) * 0.62);
  const stop = lookAt(W, safeAt);
  const marks = all ? found(N, W.pos, W.pieces, W.looks) : [stop];
  const { cols, totalEarlier, trimmed } = towerCols(
    W,
    [stop.i, ...marks.map((m) => m.i)],
    N,
  );
  const single = cols.length === 0;
  const floorWidth = single ? 3.2 : 8;
  const spine = single ? 0 : 3.52;
  const pitch = cols.length > 0 ? 6 / cols.length : 1;
  const x = (i: number) => (i === W.pos ? spine : -3.65 + (cols.indexOf(i) + 0.5) * pitch);
  const layers = Array.from({ length: N }, (_, s) => s);
  const showEmbed = all || lo === 0;
  const glass: Box[] = [];
  const bars: Box[] = [];
  const edges: Box[] = [];
  const warm = new Color(c.spark);
  const cool = new Color(c.calm);
  const tint = new Color();

  if (showEmbed) {
    glass.push({ at: [0, embedY - 0.05, 0], size: [floorWidth, 0.05, 2.4], color: c.zero });
    edges.push({ at: [0, embedY - 0.05, 1.2], size: [floorWidth, 0.05, 0.06], color: c.zero });
  }

  for (const s of layers) {
    const active = s === safeAt;
    const seen = all || s <= safeAt;
    const front = active ? 1.85 : 1.44;
    const target = !all && s === hi;
    const rim = active || target ? c.blue : seen ? c.glass : c.calm;
    glass.push({
      at: [0, y(s) - 0.05, 0],
      size: [floorWidth, 0.045, 2 * front],
      color: active || target ? c.blue : c.glass,
    });
    edges.push({
      at: [0, y(s) - 0.05, front],
      size: [floorWidth, active || target ? 0.09 : 0.035, 0.05],
      color: rim,
    });
    for (const side of [-floorWidth / 2, floorWidth / 2]) {
      edges.push({
        at: [side, y(s) - 0.05, 0],
        size: [0.05, active || target ? 0.09 : 0.035, 2 * front],
        color: rim,
      });
    }
    if (!seen) continue;
    for (const i of cols) {
      const w = W.looks.at(s, i);
      // Zero attention renders no bar (no artificial height/length floor).
      if (!(w > 0)) continue;
      const length = 2.6 * w;
      const isSelectedToken = active && i === stop.i;
      bars.push({
        at: [x(i), y(s), -1.3 + length / 2],
        size: [Math.min(0.55, pitch * 0.8), Math.min(0.24, Math.max(0.06, gap * 0.36)), length],
        color: isSelectedToken
          ? c.spark
          : "#" + tint.copy(cool).lerp(warm, Math.min(1, w * 2)).getHexString(),
      });
    }
  }

  const bottom = showEmbed ? embedY : y(0) - 0.48;
  const top = y(Math.max(0, N - 1)) + 0.48;
  const sliceSlots = layers.slice(lo, hi + 1);
  const embedRow = W.j.flow.layers[0];
  const winnerText = quotedWord(W.j.flow.final.winner.text);

  const list = [
    ...(showEmbed && embedRow
      ? [
          {
            name: "Embedding",
            value: `Before Layer 0 · Best guess ${quotedWord(embedRow.guess.text)} (${pctExact(embedRow.guess.p)}) · ${winnerText} ${pctExact(embedRow.final_p)}`,
            on: false,
            detail: "Input token + position notes",
          },
        ]
      : []),
    ...sliceSlots.map((s) => {
      const { i, w, head } = marks.find((m) => m.slot === s) ?? lookAt(W, s);
      const lRow = W.j.flow.layers[s + 1];
      const guess = lRow?.guess;
      const favP = lRow?.final_p ?? 0;
      const isTarget = !all && s === hi;
      const isViewing = s === safeAt;
      const slotName = customOrder
        ? `Slot ${s + 1} · ${stopLabel(W.j.flow.layers, s + 1)}`
        : stopLabel(W.j.flow.layers, s + 1);
      return {
        name: slotName,
        value: `${i === W.pos ? "itself" : W.name(i)} (${share(w)}${head !== null ? `, h${head}` : ""})${guess ? ` · ${quotedWord(guess.text)} (${pctExact(guess.p)})` : ""} · ${winnerText} ${pctExact(favP)}`,
        on: isViewing || (all && marks.some((m) => m.slot === s)),
        detail: isViewing
          ? isTarget
            ? "Viewing · will open"
            : "Viewing now"
          : isTarget
            ? "Will open next"
            : undefined,
      };
    }),
  ];

  const embedOffset = showEmbed && embedRow ? 1 : 0;

  const legend: LegendItem[] = [
    { color: c.blue, label: `The newest token (${label(W, W.pos)}) and the layer you look at`, shape: "line" },
    { color: c.spark, label: single ? "Self-attention (1 token)" : "Selected look target", shape: "dot" },
    ...(!single ? [{ color: c.calm, label: "Earlier tokens (longer means more attention)", shape: "bar" as const }] : []),
    ...(showEmbed ? [{ color: c.zero, label: "Embedding (before Layer 0)", shape: "line" as const }] : []),
    ...(!all && safeAt < N - 1 ? [{ color: c.pale, label: "Above current slot (not visited)", shape: "bar" as const }] : []),
  ];

  const sceneLabel = `The notes of ${W.me} climb ${N} ${N === 1 ? "layer" : "layers"}${customOrder ? " in custom execution order" : ""}${trimmed ? ` (showing ${cols.length} of ${totalEarlier} earlier tokens)` : ""}`;
  const camFrom: V3 = single
    ? [5.2, N === 1 ? 3.8 : 5.4, N < 6 ? 9.8 : 13.4]
    : [8.4, N === 1 ? 4.4 : 6.6, N < 6 ? 11.8 : 15.6];

  const floorTag = (s: number) => {
    const base = shortStopLabel(W.j.flow.layers, s + 1);
    return customOrder ? `Slot ${s + 1} · ${base}` : stopLabel(W.j.flow.layers, s + 1);
  };

  // In `all` mode, render highlights for every found mark plus the manually inspected stop if missing.
  const drawnMarks = all
    ? marks.some((m) => m.slot === safeAt)
      ? marks
      : [...marks, stop]
    : [stop];

  return (
    <div className="wp-tower">
      <Scene
        label={sceneLabel}
        from={camFrom}
        fov={36}
        legend={legend}
        listHead={[customOrder ? "Slot · Layer" : "Stop", `Looks at · Guess · Final (${winnerText})`]}
        list={list}
        onSelectRow={
          onPick
            ? (idx) => {
                const s = sliceSlots[idx - embedOffset];
                if (s !== undefined) onPick(s);
              }
            : undefined
        }
        hint={onPick && lo < hi ? "Click a floor or drag to turn" : "Drag or use arrows to turn"}
        note={
          <>
            {single
              ? "Single token only: no earlier tokens or cross-token links. "
              : "Across (X): earlier tokens in text order. "}
            Up (Y): Embedding, then {customOrder ? "execution slots (custom layer order)" : "layer order"} from slot 1 to {N}.{" "}
            {!single && "Forward (Z): strongest attention share from any head (0% = no bar). "}
            {trimmed && `Showing ${cols.length} of ${totalEarlier} earlier tokens (marked + highest peak).`}
          </>
        }
      >
        <Boxes items={glass} opacity={0.22} />
        <Boxes items={edges} opacity={0.83} />
        {!!bars.length && <Boxes items={bars} />}
        <Line points={[[spine, bottom, 0], [spine, top, 0]]} color={c.calm} lineWidth={1.5} />
        <Line points={[[spine, bottom, 0], [spine, y(safeAt), 0]]} color={c.blue} lineWidth={4} />
        {showEmbed && (
          <Tag at={[-floorWidth / 2 - 0.8, embedY, 0.4]} tone="dim">
            Embedding
          </Tag>
        )}
        <Tag at={[-floorWidth / 2 - 0.85, y(safeAt), 0.8]} tone="big">
          {floorTag(safeAt)}
        </Tag>
        {!all && safeAt !== hi && (
          <Tag at={[-floorWidth / 2 - 0.95, y(hi), 0.8]} tone="stop">
            To {floorTag(hi)}
          </Tag>
        )}
        <Tag at={[spine + (single ? 1.1 : 1.2), y(safeAt), 0]} tone="own">
          {`#${W.pos + 1} ${label(W, W.pos)}`}
        </Tag>
        {drawnMarks.map(({ slot, i, w }) => {
          const isSelf = i === W.pos;
          const isSelected = slot === safeAt;
          const start: V3 = [spine, y(slot), 0];
          const end: V3 = [x(i), y(slot) + 0.08, 0.9];
          return (
            <Fragment key={slot}>
              <Dot at={start} r={isSelected ? 0.16 : 0.12} color={c.blue} />
              {w > 0 && isSelf && (
                <Line points={selfLoop(start)} color={c.spark} lineWidth={2.4 + w * 2} />
              )}
              {w > 0 && !isSelf && (
                <>
                  <Line points={bow(start, end)} color={c.spark} lineWidth={(isSelected ? 2.4 : 1.8) + w * 3} />
                  <Dot at={end} r={isSelected ? 0.15 : 0.11} color={c.spark} />
                </>
              )}
              <Tag
                at={
                  all
                    ? [spine + 1.65, y(slot), 0]
                    : isSelf
                      ? [spine - 0.2, y(slot) + 0.78, 0.65]
                      : [x(i), y(slot) + 0.78, 1.25]
                }
                tone={isSelected ? "hot" : "dim"}
              >
                {all
                  ? `${nameAt(W, slot)}${slot === N - 1 ? " (last)" : ""} · ${isSelf ? "itself" : label(W, i)}`
                  : isSelf
                    ? `Self ${share(w)}`
                    : `${quotedLabel(W, i)} ${share(w)}`}
              </Tag>
            </Fragment>
          );
        })}
        {onPick &&
          sliceSlots.map((s) => (
            <mesh
              key={s}
              position={[0, y(s), 0]}
              visible={false}
              onClick={(e) => {
                e.stopPropagation();
                if (e.delta < 5) onPick(s);
              }}
            >
              <boxGeometry args={[floorWidth, gap * 0.95, 1.92]} />
            </mesh>
          ))}
      </Scene>
    </div>
  );
}

const bow = (a: V3, b: V3): V3[] =>
  Array.from({ length: 21 }, (_, n) => {
    const t = n / 20;
    const up = Math.sin(Math.PI * t);
    return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t + up * 0.3, a[2] + (b[2] - a[2]) * t + up * 1.5];
  });

const selfLoop = (origin: V3): V3[] =>
  Array.from({ length: 21 }, (_, n) => {
    const a = (n / 20) * Math.PI * 1.8 - 0.4;
    return [origin[0] + Math.cos(a) * 0.46, origin[1] + 0.24 + Math.sin(a) * 0.3, origin[2] + 0.25];
  });
