// Colour ramps for heatmaps. Sequential ramps run from the background colour to a strong ink,
// diverging ramps run blue -> neutral -> orange, so both themes read naturally.

type RGB = [number, number, number];

const hex = (h: string): RGB => {
  const n = parseInt(h.replace("#", ""), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
};
const mix = (a: RGB, b: RGB, t: number): RGB => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

function ramp(stops: string[]) {
  const cs = stops.map(hex);
  return (t: number): RGB => {
    t = Math.max(0, Math.min(1, isFinite(t) ? t : 0));
    const x = t * (cs.length - 1);
    const i = Math.min(cs.length - 2, Math.floor(x));
    return mix(cs[i], cs[i + 1], x - i);
  };
}

const RAMPS = {
  light: {
    seq: ramp(["#ffffff", "#c9d7f7", "#6f93e6", "#2d55c8", "#14286b"]),
    div: ramp(["#1f4fbf", "#8fb0ef", "#f7f7f5", "#f2b27a", "#c2410c"]),
    warm: ramp(["#ffffff", "#fde3c4", "#f5a25c", "#d4581d", "#7c2d12"]),
  },
  dark: {
    seq: ramp(["#191919", "#1f3463", "#3561d0", "#86a6ff", "#e3ebff"]),
    div: ramp(["#7ea2ff", "#2c4a8c", "#1d1d1d", "#8f4a1c", "#ffa45c"]),
    warm: ramp(["#191919", "#4a2510", "#a4501c", "#f28a3c", "#ffe1c2"]),
  },
};

export type RampName = "seq" | "div" | "warm";

export function getRamp(name: RampName, dark?: boolean): (t: number) => RGB {
  const isDark = dark ?? (document.documentElement.dataset.theme === "dark");
  return RAMPS[isDark ? "dark" : "light"][name];
}

export function rgb(c: RGB, a = 1) {
  return a === 1 ? `rgb(${c[0] | 0},${c[1] | 0},${c[2] | 0})` : `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;
}

export function css(name: RampName, t: number) {
  return rgb(getRamp(name)(t));
}

export function gradientCss(name: RampName) {
  const r = getRamp(name);
  return `linear-gradient(90deg, ${[0, 0.25, 0.5, 0.75, 1].map((t) => rgb(r(t))).join(",")})`;
}

/** Relative luminance (WCAG 2.1) for an sRGB triple in 0..255. */
function relLum(c: RGB): number {
  const ch = (v: number) => {
    const s = v / 255;
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  };
  return 0.2126 * ch(c[0]) + 0.7152 * ch(c[1]) + 0.0722 * ch(c[2]);
}

/** Text colour that stays at least 4.58:1 readable on top of any ramp colour. */
export function inkOn(c: RGB) {
  return relLum(c) > 0.1791 ? "#000000" : "#ffffff";
}

export function fmt(x: number | null | undefined, d = 3) {
  if (x === null || x === undefined || !isFinite(x)) return "–";
  const a = Math.abs(x);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return x.toExponential(2);
  return x.toFixed(d);
}

export function pct(x: number | null | undefined, d = 1) {
  if (x === null || x === undefined || !isFinite(x)) return "–";
  return (x * 100).toFixed(d) + "%";
}

export function bytes(n: number) {
  if (n < 1024) return `${n} B`;
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(1)} KB`;
  if (n < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(1)} MB`;
  return `${(n / 1024 ** 3).toFixed(2)} GB`;
}

export function big(n: number) {
  if (n >= 1e9) return (n / 1e9).toFixed(2) + "B";
  if (n >= 1e6) return (n / 1e6).toFixed(1) + "M";
  if (n >= 1e3) return (n / 1e3).toFixed(1) + "K";
  return String(n);
}

/** Show a token's text with whitespace made visible. */
export function vis(t: string) {
  return t.replace(/\n/g, "↵").replace(/\t/g, "⇥").replace(/^ /, "·").replace(/ $/, "·") || "∅";
}

/** Background + readable text colour for a value on a ramp. */
export function heatStyle(name: RampName, t: number, dark?: boolean): { background: string; color: string } {
  const c = getRamp(name, dark)(t);
  return { background: rgb(c), color: inkOn(c) };
}
