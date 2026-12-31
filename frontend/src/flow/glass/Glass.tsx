import React, { forwardRef, useCallback, useEffect, useImperativeHandle, useLayoutEffect, useMemo, useRef, useState } from "react";
import { stopTokens } from "./out";
import { decode } from "../../api";
import type { Journey } from "../journey/data";
import { visible } from "../journey/parts";
import { Answer, Looks, PART, Piece, answerOf, endOf, isPart, kindOf, notableLayers, percent, piecesOf, hiddenAs, strongestLook } from "./moments";
import { factsOf } from "./facts";
import "./glass.css";

const clamp = (v: number, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const smooth = (t: number) => t * t * (3 - 2 * t);
/** Fades one form out before the next one comes in, so two are never read on top of each other. */
const cut = (v: number) => smooth(clamp(v * 1.8 - 0.8));
/** The light is soft, so each sheet's is painted once at a sixth of the size and stretched. Moving a sheet then costs nothing. */
const GLOW = 6;
const BARS = 48;
const EXAMPLES = ["The capital of France is", "Tell me a joke about cats.", "Why is the sky blue?"];

/** Room kept for the three facts along the pane's lower edge: the longest fact at this width, with room for wrapping. */
function factsHeight(W: number, room: number) {
  const gap = Math.max(16, Math.min(32, W * 0.024));
  const col = Math.max(80, (room - 2 * gap) / 3);
  const chars = Math.max(8, Math.floor(col / 6.1));
  return Math.ceil(30 + Math.ceil(210 / chars) * 17 + 4);
}

type Placed = Piece & { wText: number; wId: number; row: number; x: number; y: number; wave: string };
type Engine = {
  pos: number; target: number; raf: number; last: number; end: number; W: number;
  drag: null | { from: "dock" | "stage"; x: number; start: number; moved: boolean }; hover: number | null;
  placed: Placed[]; gap: number; fs: number; pad: number; waveW: number; idScale: number; xs: number[]; settled: number;
};

export type GlassHandle = { go: (k: number) => void };

/** Quotes that keep a line break or a space readable. */
function said(text: string) {
  const v = visible(text.replace(/^ (?=\S)/, ""));
  if (isPart(v)) return "part of a character";
  return /^↵+$/.test(v) ? "a line break" : /^·+$/.test(v) ? "a space" : `“${v}”`;
}

export const Glass = forwardRef<GlassHandle, {
  j: Journey; at: number; onSettle: (k: number) => void;
  prompt: string; onWrite: (text: string) => Promise<void>; busy: boolean;
  onAdd: () => void; onPlay: () => void; onStop: () => void; playing: boolean; canAdd: boolean;
  foot: React.ReactNode;
  /** The stage is too narrow for the facts in the pane; the details panel shows them there instead. */
  narrow?: boolean;
  onWritingChange?: (writing: boolean) => void;
}>(function Glass({ j, at, onSettle, prompt, onWrite, busy, onAdd, onPlay, onStop, playing, canAdd, foot, narrow = false, onWritingChange }, ref) {
  const layers = j.nLayers;
  const end = endOf(layers);
  const [near, setNear] = useState(at);
  const [settled, setSettled] = useState(at);
  const [all, setAll] = useState(false);
  const [tip, setTip] = useState<number | null>(null);
  const [draft, setDraft] = useState<string | null>(null);

  const stage = useRef<HTMLDivElement>(null);
  const dock = useRef<HTMLDivElement>(null);
  const words = useRef<HTMLDivElement>(null);
  const panes = useRef<HTMLDivElement>(null);
  const field = useRef<HTMLTextAreaElement>(null);
  const g = useRef<Engine>({
    pos: at, target: at, raf: 0, last: 0, end, W: 0, drag: null, hover: null, placed: [], gap: 0, fs: 40, pad: 0,
    waveW: 0, idScale: 1, xs: [], settled: at,
  }).current;

  // ---------------------------------------------------------------- what is on the glass
  const { pieces, cut: cutOff, unseen } = useMemo(() => piecesOf(j.flow, j.turns, all, visible), [j.flow, j.turns, all]);
  const strips = useMemo(() => decode(j.flow.embeddings.strips)?.data ?? new Float32Array(), [j.flow]);
  const looks = useMemo<Looks>(() => {
    const d = decode(j.flow.looks?.w), T = j.flow.tokens.length;
    return { at: (s, i) => d?.data[s * T + i] ?? 0, head: (s, i) => j.flow.looks?.head[s]?.[i] ?? null };
  }, [j.flow]);
  const stops = useMemo(
    () => [0, 1, 2, ...notableLayers(layers, pieces, looks).map((s) => s + 3), end],
    [layers, pieces, looks, end],
  );
  const strongest = useMemo(
    () => Array.from({ length: layers }, (_, s) => pieces.reduce((a, b) => (looks.at(s, b.i) > looks.at(s, a.i) ? b : a), pieces[0])),
    [layers, pieces, looks],
  );
  const live = useRef({ looks, strongest, layers, onSettle });
  live.current = { looks, strongest, layers, onSettle };

  // ---------------------------------------------------------------- drawing one position
  const xAt = (p: number) => {
    const a = clamp(Math.floor(p), 0, g.end - 1);
    return mix(g.xs[a], g.xs[a + 1], p - a);
  };
  const posAt = (x: number) => {
    if (x <= g.xs[0]) return 0;
    for (let k = 0; k < g.end; k++) if (x <= g.xs[k + 1]) return k + (x - g.xs[k]) / (g.xs[k + 1] - g.xs[k]);
    return g.end;
  };

  const draw = useCallback(() => {
    const p = g.pos, { looks, strongest, layers } = live.current;
    if (!g.xs.length || !panes.current || !words.current || !dock.current) return;

    // The sheets: the current layer sits in front, later ones wait behind, finished ones pass the viewer.
    [...panes.current.children].forEach((node, k) => {
      const e = node as HTMLElement, z = k - Math.max(0, p - 3), s = e.style;
      if (z <= -1) { s.visibility = "hidden"; s.transform = "none"; return; }
      const depth = z >= 0 ? -z * 46 - (z > 0 ? Math.min(z, 1) * 26 : 0) : -z * 190;
      const front = clamp(1 - Math.abs(z));
      s.visibility = "";
      s.zIndex = String(500 - k);
      s.opacity = (z >= 0 ? clamp(1.1 - z / 34) : clamp(1 + z * 1.3)).toFixed(3);
      s.transform = `perspective(1100px) translate3d(0,0,${depth.toFixed(1)}px)`;
      s.setProperty("--front", front.toFixed(3));
      s.backdropFilter = front > 0 ? `blur(${(front * 11).toFixed(1)}px) saturate(${(1 + front * 0.35).toFixed(2)})` : "none";
      (e.firstElementChild as HTMLElement).style.opacity = ((z >= 1 ? 0.42 : z >= 0 ? mix(0.42, 1, 1 - z) : 1) * clamp(p - 2)).toFixed(2);
    });

    // The pieces: text, then number, then pattern, then text again, lit by how hard the layer looks at them.
    const asId = cut(1 - Math.abs(p - 1)), asWave = cut(1 - Math.abs(p - 2)), asText = cut(p < 1 ? 1 - p : p - 2);
    const share = (k: number, i: number) => (k < 3 || k >= layers + 3 ? null : looks.at(k - 3, i));
    const lit = (v: number | null) => (v === null ? 1 : clamp((v - 0.04) / 0.5) ** 0.7);
    const a = Math.floor(p), f = p - a, soft = g.placed.length <= 24 && Math.abs(g.target - p) <= 1.2;
    let row = -1, x = 0;
    g.placed.forEach((w, n) => {
      const el = words.current!.children[n] as HTMLElement | undefined;
      if (!el) return;
      const wId = w.wId * g.idScale;
      const width = p < 1 ? mix(w.wText, wId, smooth(p)) : p < 2 ? mix(wId, g.waveW, smooth(p - 1))
        : p < 3 ? mix(g.waveW, w.wText, smooth(p - 2)) : w.wText;
      if (w.row !== row) { row = w.row; x = 0; }
      else x += w.joined ? mix(g.gap, 0, p < 1 ? 1 - smooth(p) : smooth(clamp(p - 2))) : g.gap;
      el.style.transform = `translate(${x.toFixed(1)}px,${w.y.toFixed(1)}px)`;
      el.style.width = `${width.toFixed(1)}px`;
      x += width;
      const show = (node: Element, v: number) => {
        const s = (node as HTMLElement).style;
        s.opacity = v.toFixed(3);
        s.filter = soft && v > 0.01 && v < 0.99 ? `blur(${((1 - v) * 7).toFixed(1)}px)` : "none";
      };
      show(el.children[0], asText); show(el.children[1], asId); show(el.children[2], asWave);
      const on = mix(lit(share(a, w.i)), lit(share(a + 1, w.i)), f);
      el.style.setProperty("--lit", `${(on * 100).toFixed(0)}%`);
      el.style.setProperty("--box", clamp(1 - p * 2.2).toFixed(2));
    });

    // The control: one bar per moment, growing toward the pointer.
    const here = xAt(p);
    [...dock.current.querySelectorAll<HTMLElement>(".g-bar")].forEach((r, k) => {
      const on = clamp(1 - Math.abs(k - p)), swell = Math.exp(-(((g.xs[k] - (g.hover ?? here)) / 34) ** 2));
      r.style.transform = `scale(${(1 + on * 0.5).toFixed(3)},${mix(0.42, 1, Math.max(swell * 0.8, on)).toFixed(3)})`;
      const hot = k > 2 && k < g.end && strongest[k - 3] && looks.at(k - 3, strongest[k - 3].i) >= 0.4;
      r.style.background = `color-mix(in oklab,var(--g-ink) ${(on * 100).toFixed(0)}%,var(${hot ? "--g-spark" : "--g-bar"}))`;
    });
    setNear(Math.round(p));
  }, [g]);

  // ---------------------------------------------------------------- placing the pieces
  const layout = useCallback(() => {
    const root = stage.current, box = words.current;
    if (!root || !box || !dock.current || !panes.current) return;
    const W = (g.W = root.clientWidth);
    if (!W) return;
    const small = W < 560;
    const pad = (g.pad = small ? 20 : clamp(W * 0.047, 24, 52)), room = W - 2 * pad;
    // Widths are measured at 100px and scale with the type size. Both sizes are set, or a second pass would reuse the last one.
    root.style.setProperty("--g-fs", "100px"); root.style.setProperty("--g-id", "100px");
    const measured = pieces.map((p, n) => {
      const el = box.children[n] as HTMLElement;
      return { ...p, wText: (el.children[0] as HTMLElement).offsetWidth / 100, wId: (el.children[1] as HTMLElement).offsetWidth / 100 };
    });
    const wrap = (fs: number, limit: number) => {
      const rows: number[] = []; let row = 0, x = 0;
      measured.forEach((w, n) => {
        const lead = n && !w.joined ? 0.28 * fs : 0;
        if (n && (w.startsRow || measured[n - 1].breakAfter)) { row++; x = 0; }
        // Pieces of one word stay together where they fit.
        else if (x > 0 && x + lead + w.wText * fs > limit) {
          let from = n;
          while (from > 0 && measured[from].joined && rows[from - 1] === row && !measured[from - 1].breakAfter) from--;
          if (from > 0 && rows[from - 1] === row) {
            row++; x = 0;
            for (let m = from; m < n; m++) { rows[m] = row; x += measured[m].wText * fs; }
          } else { row++; x = 0; }
        } else x += lead;
        rows.push(row);
        x += w.wText * fs;
      });
      return { rows, count: row + 1 };
    };
    const top = small ? clamp(W * 0.073, 25, 34) : Math.min(58, W * 0.059), tall = small ? 170 : 235;
    let fs = top;
    while (fs > 17 && wrap(fs, room).count * fs * 1.42 > tall) fs -= 1;
    // Even out the rows: the narrowest width that needs no extra row.
    const { count } = wrap(fs, room);
    let lo = room * 0.35, hi = room;
    for (let n = 0; n < 9; n++) { const mid = (lo + hi) / 2; wrap(fs, mid).count > count ? (lo = mid) : (hi = mid); }
    const { rows } = wrap(fs, hi);
    g.fs = fs;
    g.gap = 0.28 * fs;

    const perRow = rows.reduce<number[]>((c, r) => ((c[r] = (c[r] ?? 0) + 1), c), []);
    const most = Math.max(1, ...perRow);
    g.waveW = Math.max(3, Math.min(fs * 4.1, (room - (most - 1) * g.gap) / most - (small ? 0 : 2)));
    // Numbers are wider than short words, and unlike words they never touch, so they shrink to fit around their gaps.
    const idRows = rows.reduce<number[]>((c, r, n) => ((c[r] = (c[r] ?? 0) + measured[n].wId * 0.8 * fs), c), []);
    const idFit = Math.max(0.15, Math.min(1, ...idRows.map((w, r) => (room - (perRow[r] - 1) * g.gap) / Math.max(1, w))));
    g.idScale = 0.8 * idFit;

    const size = Math.max(1e-6, ...pieces.flatMap((p) => Array.from({ length: BARS }, (_, k) => Math.abs(strips[p.i * BARS + k] ?? 0)))) * 0.75;
    let row = -1, x = 0;
    g.placed = measured.map((w, n) => {
      if (rows[n] !== row) { row = rows[n]; x = 0; } else if (!w.joined) x += g.gap;
      const at = x;
      x += w.wText * fs;
      let wave = "";
      for (let k = 0; k < BARS; k++) {
        const v = strips[w.i * BARS + k] ?? 0, h = Math.max(1.5, Math.min(1, Math.abs(v) / size) * 50);
        wave += `M${k * 4} ${(v > 0 ? 50 - h : 50).toFixed(1)}h2.4v${h.toFixed(1)}h-2.4z`;
      }
      return { ...w, wText: w.wText * fs, wId: w.wId * fs, row, x: at, y: row * fs * 1.42, wave };
    });
    g.placed.forEach((w, n) => {
      const svg = (box.children[n] as HTMLElement).children[2] as SVGElement;
      svg.firstElementChild!.setAttribute("d", w.wave);
      svg.style.width = `${g.waveW}px`;
      (box.children[n] as HTMLElement).dataset.row = String(w.row);
    });

    const textH = count * fs * 1.42, answer = Math.max(26, Math.min(fs, 58));
    const factH = small ? 0 : factsHeight(W, room);
    const paneH = pad * 1.5 + textH + answer * 1.25 + (small ? 62 : 34) + factH;
    // The facts live in the front pane, and the sheets behind give up the same height so the stage keeps its size.
    const peek = small ? 84 : Math.max(0, Math.min(170, W * 0.17) - factH);
    const set = (k: string, v: string) => root.style.setProperty(k, v);
    set("--g-fs", `${fs}px`); set("--g-id", `${0.8 * idFit * fs}px`); set("--g-answer", `${answer}px`); set("--g-pad", `${pad}px`);
    set("--g-text", `${textH}px`); set("--g-pane", `${paneH}px`); set("--g-stage", `${paneH + peek}px`); set("--g-origin", `${-peek / 0.56}px`);
    set("--g-fact", `${factH}px`);

    // Light falls on each sheet where that layer's attention goes.
    [...panes.current.children].forEach((node, slot) => {
      const sheet = node.firstElementChild as HTMLCanvasElement, c = sheet.getContext("2d");
      sheet.width = Math.ceil(W / GLOW);
      sheet.height = Math.ceil(paneH / GLOW);
      if (!c) return;
      g.placed.map((w) => ({ w, a: clamp((live.current.looks.at(slot, w.i) - 0.03) / 0.72) ** 0.8 }))
        .filter((e) => e.a >= 0.03).sort((a, b) => a.a - b.a).slice(-10)
        .forEach(({ w, a }) => {
          const slim = w.wText < fs * 0.4;
          const rx = slim ? fs * 0.55 : w.wText / 2 + fs * 0.7, ry = slim ? fs * 0.6 : fs * 1.02;
          c.setTransform(rx / GLOW, 0, 0, ry / GLOW, (pad + w.x + w.wText / 2) / GLOW, (pad * 0.8 + w.y + fs * 0.71) / GLOW);
          const light = c.createRadialGradient(0, 0, 0, 0, 0, 1);
          [[0, a * 0.78], [0.45, a * 0.34], [1, 0]].forEach(([at, v]) => light.addColorStop(at, `rgba(255,164,57,${v.toFixed(3)})`));
          c.fillStyle = light;
          c.fillRect(-1, -1, 2, 2);
        });
    });

    const d = dock.current.clientWidth, tight = d < 560, n = live.current.layers;
    const side = d * (tight ? 0.17 : 0.105), a0 = d * (tight ? 0.07 : 0.035);
    const from = a0 + side * 2 + d * (tight ? 0.13 : 0.08), to = d - a0 - d * (tight ? 0.12 : 0.08);
    g.xs = [a0, a0 + side, a0 + side * 2, ...Array.from({ length: n }, (_, k) => (n > 1 ? mix(from, to, k / (n - 1)) : (from + to) / 2)), d - a0];
    dock.current.querySelectorAll<HTMLElement>(".g-bar").forEach((r, k) => { r.style.left = `${g.xs[k]}px`; });
    const names = dock.current.querySelectorAll<HTMLElement>(".g-name");
    [g.xs[0], g.xs[1], g.xs[2], (from + to) / 2, g.xs[g.xs.length - 1]].forEach((v, k) => { names[k].style.left = `${v}px`; });
    draw();
  }, [g, pieces, strips, draw]);

  // ---------------------------------------------------------------- moving
  const settle = useCallback(() => {
    if (g.drag?.moved || g.settled === g.target || !Number.isInteger(g.target)) return;
    g.settled = g.target;
    setSettled(g.target);
    live.current.onSettle(g.target);
  }, [g]);
  const tick = useCallback((t: number) => {
    g.raf = 0;
    const dt = g.last ? Math.min(250, t - g.last) : 16;
    g.last = t;
    const d = g.target - g.pos;
    if (Math.abs(d) < 0.002 || window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      g.pos = g.target; draw(); settle(); return;
    }
    g.pos += d * (1 - Math.exp(-dt / (g.drag ? 55 : 130)));
    draw();
    // The rest of the page follows on arrival, not after the last hair of movement.
    if (Math.abs(g.target - g.pos) < 0.06) settle();
    g.raf = requestAnimationFrame(tick);
  }, [g, draw, settle]);
  const go = useCallback((v: number) => {
    g.target = clamp(v, 0, g.end);
    if (!g.raf) { g.last = 0; g.raf = requestAnimationFrame(tick); }
  }, [g, tick]);
  useImperativeHandle(ref, () => ({ go }), [go]);

  useLayoutEffect(() => {
    // A model with a different number of layers keeps the reader at the same kind of moment.
    if (g.end !== end) {
      const wasEnd = g.target >= g.end;
      g.end = end;
      g.target = g.pos = wasEnd ? end : Math.min(g.target, end);
      g.settled = -1;
      window.setTimeout(settle, 0);
    }
    layout();
  }, [layout, end, g, settle, looks]);
  useEffect(() => {
    const seen = new ResizeObserver(() => { if (stage.current && stage.current.clientWidth !== g.W) layout(); });
    if (stage.current) seen.observe(stage.current);
    document.fonts?.ready.then(() => layout());
    return () => seen.disconnect();
  }, [g, layout]);
  useEffect(() => () => cancelAnimationFrame(g.raf), [g]);
  useEffect(() => { if (playing) go(end); }, [playing, end, go]);
  useEffect(() => { if (draft !== null) field.current?.focus(); }, [draft !== null]);
  useEffect(() => { onWritingChange?.(draft !== null); }, [draft, onWritingChange]);
  useEffect(() => () => { onWritingChange?.(false); }, [onWritingChange]);

  const step = (d: 1 | -1) => {
    const c = Math.round(g.target);
    go(d > 0 ? stops.find((s) => s > c) ?? end : [...stops].reverse().find((s) => s < c) ?? 0);
  };
  const dockX = (e: React.PointerEvent) => e.clientX - dock.current!.getBoundingClientRect().left;
  const drop = () => {
    if (!g.drag) return;
    const { from, moved } = g.drag;
    g.drag = null; g.hover = null;
    stage.current?.classList.remove("dragging");
    if (moved || from === "dock") go(Math.round(g.target));
  };
  const onDock = {
    onPointerDown: (e: React.PointerEvent) => {
      g.drag = { from: "dock", x: 0, start: 0, moved: true };
      dock.current!.setPointerCapture(e.pointerId);
      go(posAt(dockX(e)));
    },
    onPointerMove: (e: React.PointerEvent) => {
      if (e.buttons === 0) drop();
      if (e.pointerType === "mouse") g.hover = dockX(e);
      if (g.drag?.from === "dock") go(posAt(dockX(e))); else if (!g.raf) draw();
    },
    onPointerLeave: () => { g.hover = null; if (!g.raf) draw(); },
    onPointerUp: drop, onPointerCancel: drop,
    onKeyDown: (e: React.KeyboardEvent) => {
      const c = Math.round(g.target);
      const to = ({ ArrowRight: c + 1, ArrowUp: c + 1, ArrowLeft: c - 1, ArrowDown: c - 1, Home: 0, End: end, PageUp: c + 5, PageDown: c - 5 } as Record<string, number>)[e.key];
      if (to !== undefined) { e.preventDefault(); go(to); }
    },
  };
  const onStage = {
    onPointerDown: (e: React.PointerEvent) => {
      if (draft !== null || (e.target as HTMLElement).closest("[data-still]")) return;
      g.drag = { from: "stage", x: e.clientX, start: g.target, moved: false };
    },
    onPointerMove: (e: React.PointerEvent) => {
      // The button can come up outside the glass, where nothing reports it.
      if (e.buttons === 0) drop();
      const d = g.drag;
      if (d?.from !== "stage") return;
      if (!d.moved && Math.abs(e.clientX - d.x) < 6) return;
      if (!d.moved) { d.moved = true; setTip(null); stage.current!.setPointerCapture(e.pointerId); stage.current!.classList.add("dragging"); }
      go(d.start - (e.clientX - d.x) / (d.start < 3 ? g.W * 0.28 : 34));
    },
    onPointerUp: drop, onPointerCancel: drop,
  };

  const write = async (text: string) => {
    if (!text.trim() || busy) return;
    await onWrite(text);
    setDraft(null);
    setAll(false);
  };
  const openDraft = () => { go(0); setTip(null); setDraft(prompt); };

  // ---------------------------------------------------------------- words for this moment
  const kind = kindOf(near, layers), slot = near - 3;
  const answer = answerOf(j);
  const headline = (k: number) => headlineOf(j, k, layers, strongest, looks, answer, all);
  /** What a word outside the glass gets, when that is more than any word on it. */
  const also = (k: number) => {
    if (kindOf(k, layers) !== "layer") return null;
    const { shown, beyond } = strongestLook(k - 3, j.flow.tokens.length, pieces, looks);
    return beyond && `It looks ${shown.w < 0.4 ? "hardest" : "even harder"} at ${said(j.flow.tokens[beyond.i].text)}, ${hiddenAs(j.flow, j.turns, beyond.i)}.`;
  };
  const [title, line] = headline(near);
  const guess = kind === "layer" ? j.flow.layers[slot + 1]?.guess : null;
  const others = j.flow.top.filter((t) => t.id !== answer?.id).slice(0, g.W && g.W < 560 ? 2 : 3);
  const tipped = tip === null ? null : g.placed[tip];
  const sentence = pieces.map((p) => (p.joined ? "" : " ") + p.label).join("").trim();

  const realName =
    kind === "words" ? "Tokenizer"
    : kind === "numbers" ? "Token IDs"
    : kind === "meaning" ? "Embedding"
    : kind === "layer" ? `Transformer · ${layers === 1 ? "1 layer" : `${layers} layers`}`
    : "Output";
  const dockLabels: [string, string][] = [
    ["Tokenizer", "Tokens"],
    ["Token IDs", "IDs"],
    ["Embedding", "Embed"],
    [layers === 1 ? "Transformer · 1 layer of attention and MLP" : `Transformer · ${layers} layers of attention and MLP`, layers === 1 ? "1 layer" : `${layers} layers`],
    ["Output", "Output"],
  ];

  return (
    <section className="glass" aria-label="How the next token is chosen" data-moment={kind} data-k={near}>
      <p className="g-kicker">{realName}</p>
      <div className="g-top">
        <h1 className="g-head">{title} <span>{line}</span></h1>
        <p className="g-also" data-testid="glass-also">{also(near)}</p>
      </div>
      <p className="sr-only" role="status">{[...headline(settled), also(settled)].filter(Boolean).join(" ")}</p>

      <div className="g-stage" ref={stage} {...onStage}>
        <div ref={panes} aria-hidden="true">
          {Array.from({ length: layers }, (_, k) => <div key={k} className="g-pane"><canvas /></div>)}
        </div>
        <div className={`g-front${draft !== null ? " writing" : ""}`}>
          <div className="g-words" ref={words} role="group" aria-label={sentence} onPointerLeave={() => setTip(null)}>
            {pieces.map((p, n) => (
              <button
                key={p.key} type="button" tabIndex={-1} data-i={p.i}
                className={`g-word${p.special ? " special" : ""}${p.hidden ? " off" : ""}${p.label === PART ? " part" : ""}${p.i === j.tokIdx ? " picked" : ""}`}
                onPointerEnter={(e) => { if (e.pointerType === "mouse" && !g.drag?.moved) setTip(n); }}
                onClick={() => { j.setTokIdx(p.i); setTip(n); }}
              >
                <b>{p.label}</b>
                <em aria-hidden="true">{p.id}</em>
                <svg aria-hidden="true" viewBox="0 0 190 100" preserveAspectRatio="none"><path /></svg>
              </button>
            ))}
          </div>
          {tipped && draft === null && (
            <p className="g-tip" style={{ left: Math.max(0, tipped.x), top: tipped.y }} data-low={tipped.row === 0 || undefined}>
              {tipOf(j, tipped, kind, slot, looks)}
            </p>
          )}

          {draft !== null ? (
            <form className="g-write" data-still onSubmit={(e) => { e.preventDefault(); void write(draft); }}>
              <textarea
                ref={field} value={draft} aria-label="Your text" rows={3} maxLength={4000} onFocus={(e) => e.target.select()}
                onChange={(e) => setDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); void write(draft); }
                  if (e.key === "Escape") { e.stopPropagation(); setDraft(null); }
                }}
              />
              <div className="g-write-foot">
                <span>{EXAMPLES.map((x) => <button key={x} type="button" className="g-quiet" onClick={() => setDraft(x)}>{x}</button>)}</span>
                <button type="button" className="g-btn" onClick={() => setDraft(null)}>Cancel</button>
                <button type="submit" className="g-btn primary-go" disabled={busy || !draft.trim()}>{busy ? "Reading…" : "Use this"}</button>
              </div>
            </form>
          ) : (
            <div className="g-next" data-kind={kind}>
              {kind === "answer" ? (
                j.flow.finished ? <span className="g-guess plain">No next token</span> : (
                  <>
                    {answer && <span className={answer.ends ? "g-guess plain" : "g-guess"}>{answer.ends ? "End marker" : bare(answer.text)}<small>{answer.p === null ? "a rare pick" : percent(answer.p)}</small></span>}
                    {others.map((t) => <span key={t.id} className="g-guess lost">{stopTokens(j.flow).some((e) => e.id === t.id) ? "end" : bare(t.text)}<small>{percent(t.p)}</small></span>)}
                  </>
                )
              ) : guess ? (
                <>
                  <span className={`g-guess${/^[a-z ]/.test(said(guess.text)) ? " plain" : ""}`}>
                    {/^“/.test(said(guess.text)) ? <><i>“</i>{said(guess.text).slice(1, -1)}<i>”</i></> : said(guess.text)}
                  </span>
                  <small>best guess, {percent(guess.p)} sure</small>
                </>
              ) : <span className="g-caret" />}
              <span className="g-tools" data-still>
                {cutOff > 0 && <span>{cutOff} earlier tokens not drawn</span>}
                {kind === "answer" && j.full !== null && !answer?.ends && <span role="status" data-testid="glass-full">The text is full: all {j.full.toLocaleString()} places are taken</span>}
                {(unseen > 0 || all) && kind !== "answer" && (
                  <button type="button" className="g-quiet" aria-pressed={all} onClick={() => { setAll(!all); setTip(null); }}>
                    {all ? "Hide the extra tokens" : `Show ${unseen} hidden tokens`}
                  </button>
                )}
                {(kind === "words" || kind === "answer") && (
                  <button type="button" className="g-quiet" disabled={busy} onClick={openDraft}>Write your own</button>
                )}
              </span>
            </div>
          )}
          {draft === null && !narrow && (
            <div className="gd-facts c-facts" role="group" aria-label="Facts for this moment">
              {factsOf(j, near).map(([n, t], i) => <div key={i}><strong>{n}</strong><p>{t}</p></div>)}
            </div>
          )}
        </div>
      </div>

      <div
        className="g-dock" ref={dock} role="slider" tabIndex={0} aria-label="Move through the model"
        aria-valuemin={0} aria-valuemax={end} aria-valuenow={near} aria-valuetext={`${title} ${line}`} {...onDock}
      >
        {Array.from({ length: end + 1 }, (_, k) => <i key={k} className="g-bar" />)}
        {dockLabels.map(([full, short], i) => (
          <span key={i} className={`g-name${i === ["words", "numbers", "meaning", "layer", "answer"].indexOf(kind) ? " on" : ""}`}>
            <span className="g-name-full">{full}</span>
            <span className="g-name-short">{short}</span>
          </span>
        ))}
      </div>

      <div className="g-foot">
        <div>{foot}</div>
        <div>
          <button type="button" className="g-btn round" aria-label="Back" disabled={near === 0} onClick={() => step(-1)}>
            <svg width="20" height="20" viewBox="0 0 20 20" aria-hidden="true"><path d="M12.5 4.5 7 10l5.5 5.5" /></svg>
          </button>
          {kind !== "answer" ? (
            <button type="button" className="g-btn primary-go" onClick={() => step(1)}>Next</button>
          ) : playing ? (
            <button type="button" className="g-btn primary-go" onClick={onStop}>Stop</button>
          ) : j.flow.finished ? (
            <button type="button" className="g-btn primary-go" disabled={busy} onClick={openDraft}>Write another</button>
          ) : (
            <>
              <button type="button" className="g-btn" disabled={!canAdd} onClick={onPlay}>Keep going</button>
              <button type="button" className="g-btn primary-go" disabled={!canAdd || !answer} onClick={onAdd}>
                {answer ? <>Add <span>{said(answer.text)}</span></> : "Add"}
              </button>
            </>
          )}
        </div>
      </div>
    </section>
  );
});

const bare = (text: string) => { if (isPart(text)) return PART; const s = said(text); return s.startsWith("“") ? s.slice(1, -1) : s; };

function headlineOf(j: Journey, k: number, layers: number, strongest: Piece[], looks: Looks, answer: Answer, all: boolean): [string, string] {
  switch (kindOf(k, layers)) {
    case "words": return ["Words.", j.written ? "The model reads your text, and its own reply so far, in small pieces called tokens." : "The model reads your text in small pieces called tokens."];
    case "numbers": return ["Numbers.", "It works with numbers, so every token gets one."];
    case "meaning": return ["Meaning.", "Each number opens up into a pattern of its own."];
    case "answer":
      if (j.flow.finished) return ["The answer.", `The reply is finished. The model added ${said(j.last?.text ?? "")}, an end marker.`];
      if (!answer) return ["The answer.", "The settings leave no token to pick."];
      if (answer.steered) return ["The answer.", `The settings steer it to ${answer.ends ? "its end marker" : said(answer.text)}, not its own favourite, ${said(j.flow.top[0].text)}.`];
      if (answer.ends) return ["The answer.", "Add the end marker to finish the reply."];
      return ["The answer.", answer.favourite ? `${said(answer.text)} wins. Then it begins the next token.` : `The draw lands on ${said(answer.text)}, not the favourite, ${said(j.flow.top[0].text)}.`];
    default: {
      const p = strongest[k - 3], w = p ? looks.at(k - 3, p.i) : 0, name = `Layer ${j.flow.layers[k - 2]?.layer ?? k - 3}.`;
      if (w < 0.4) return [name, "It only glances at these words."];
      return [name, `${j.turns && !all ? "Of your words" : "Of all these words"}, it looks hardest at ${p.label === "." ? "the full stop" : said(p.label)}.`];
    }
  }
}

function tipOf(j: Journey, p: Piece, kind: string, slot: number, looks: Looks): React.ReactNode {
  if (p.hidden) return "Hidden, so the model can’t see this token";
  if (p.label === PART && kind !== "layer") return <>Token {p.i + 1}, number {p.id.toLocaleString()}. This character is rare here, so it takes several tokens</>;
  if (kind === "numbers") return <>{said(p.label)} is number {p.id.toLocaleString()} of {j.vocab.toLocaleString()}</>;
  if (kind === "meaning") {
    return j.token?.i === p.i && j.token.neighbors.length
      ? <>{said(p.label)} sits closest to {j.token.neighbors.slice(0, 3).map((n) => said(n.text)).join(", ")}</>
      : <>{said(p.label)}: {j.dim} numbers. Tap to see which words are close.</>;
  }
  if (kind === "layer") {
    const h = looks.head(slot, p.i);
    return <>{h === null ? "No attention data for this layer" : <>Head {h} gives {said(p.label)} <b>{percent(looks.at(slot, p.i))}</b> of its attention</>}</>;
  }
  return <>Token {p.i + 1} of {j.flow.tokens.length}{p.reply ? ", written by the model" : ""}</>;
}
