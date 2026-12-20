import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { getRamp, RampName, vis } from "../lib/color";
import { useLab } from "../store";
import { useReducedMotion } from "../lib/motion";

export function useWidth<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [w, setW] = useState(600);
  useLayoutEffect(() => {
    if (!ref.current) return;
    const ro = new ResizeObserver((es) => setW(Math.floor(es[0].contentRect.width)));
    ro.observe(ref.current);
    setW(Math.floor(ref.current.getBoundingClientRect().width));
    return () => ro.disconnect();
  }, []);
  return [ref, w] as const;
}

export function Tooltip({ tip }: { tip: { x: number; y: number; text: string } | null }) {
  if (!tip) return null;
  return (
    <div className="tooltip" style={{ left: Math.min(tip.x + 14, window.innerWidth - 330), top: tip.y + 14 }}>
      {tip.text}
    </div>
  );
}

type Props = {
  data: Float32Array | number[];
  rows: number;
  cols: number;
  ramp?: RampName;
  range?: [number, number];
  symmetric?: boolean;
  cellH?: number;
  maxCellW?: number;
  rowLabels?: string[];
  colLabels?: string[];
  labelW?: number;
  labelH?: number;
  tip?: (r: number, c: number, v: number) => string;
  onClick?: (r: number, c: number) => void;
  selRow?: number | null;
  selCol?: number | null;
  mask?: (r: number, c: number) => boolean; // true = draw as empty
  height?: number;
};

export function Heatmap(p: Props) {
  const theme = useLab((s) => s.theme);
  const reduced = useReducedMotion();
  const [wrap, width] = useWidth<HTMLDivElement>();
  const backCv = useRef<HTMLCanvasElement>(null);
  const frontCv = useRef<HTMLCanvasElement>(null);
  const hasDrawn = useRef(false);
  const fadeTimer = useRef<number | null>(null);
  const [tip, setTip] = useState<{ x: number; y: number; text: string } | null>(null);
  const labelW = p.rowLabels ? p.labelW ?? 70 : 0;
  const labelH = p.colLabels ? p.labelH ?? 56 : 0;
  const cw = Math.max(1, Math.min(p.maxCellW ?? 40, (width - labelW) / Math.max(1, p.cols)));
  const ch = p.height ? (p.height - labelH) / Math.max(1, p.rows) : p.cellH ?? cw;
  const W = labelW + cw * p.cols;
  const H = labelH + ch * p.rows;

  let lo = p.range?.[0], hi = p.range?.[1];
  if (lo === undefined || hi === undefined) {
    let mn = Infinity, mx = -Infinity;
    for (let i = 0; i < p.data.length; i++) {
      const v = p.data[i];
      if (!isFinite(v)) continue;
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    }
    if (!isFinite(mn)) { mn = 0; mx = 1; }
    if (p.symmetric) {
      const a = Math.max(Math.abs(mn), Math.abs(mx)) || 1;
      lo = -a; hi = a;
    } else {
      lo = lo ?? mn; hi = hi ?? mx;
    }
  }

  useEffect(() => {
    const front = frontCv.current;
    const back = backCv.current;
    if (!front || !back) return;
    const dpr = window.devicePixelRatio || 1;
    const cwPx = Math.ceil(W * dpr);
    const chPx = Math.ceil(H * dpr);

    // Snapshot previous front canvas onto back canvas for 240ms cross-fade when dimensions match
    const canCrossFade =
      hasDrawn.current && !reduced && front.width === cwPx && front.height === chPx && front.width > 0 && front.height > 0;

    if (fadeTimer.current !== null) {
      window.clearTimeout(fadeTimer.current);
      fadeTimer.current = null;
    }

    if (canCrossFade) {
      back.width = cwPx;
      back.height = chPx;
      back.style.width = `${W}px`;
      back.style.height = `${H}px`;
      const bg = back.getContext("2d");
      if (bg) {
        bg.setTransform(1, 0, 0, 1, 0, 0);
        bg.clearRect(0, 0, cwPx, chPx);
        bg.drawImage(front, 0, 0);
      }
      back.style.opacity = "1";
    } else {
      back.style.opacity = "0";
    }

    front.width = cwPx;
    front.height = chPx;
    front.style.width = `${W}px`;
    front.style.height = `${H}px`;
    const g = front.getContext("2d")!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    const ramp = getRamp(p.ramp ?? "seq");
    const span = (hi! - lo!) || 1;
    const img = g.createImageData(Math.max(1, p.cols), Math.max(1, p.rows));
    for (let r = 0; r < p.rows; r++) {
      for (let col = 0; col < p.cols; col++) {
        const v = p.data[r * p.cols + col];
        const k = (r * p.cols + col) * 4;
        if (!isFinite(v) || p.mask?.(r, col)) {
          img.data[k + 3] = 0;
          continue;
        }
        const rgb = ramp((v - lo!) / span);
        img.data[k] = rgb[0]; img.data[k + 1] = rgb[1]; img.data[k + 2] = rgb[2]; img.data[k + 3] = 255;
      }
    }
    const off = document.createElement("canvas");
    off.width = Math.max(1, p.cols);
    off.height = Math.max(1, p.rows);
    off.getContext("2d")!.putImageData(img, 0, 0);
    g.imageSmoothingEnabled = false;
    g.drawImage(off, labelW, labelH, cw * p.cols, ch * p.rows);
    const st = getComputedStyle(document.documentElement);
    const text3 = st.getPropertyValue("--text-3").trim() || "#888";
    const accent = st.getPropertyValue("--accent").trim() || "#36c";
    g.font = `11px ${st.getPropertyValue("--mono")}`;
    g.fillStyle = text3;
    if (p.rowLabels && ch >= 9) {
      g.textAlign = "right";
      g.textBaseline = "middle";
      p.rowLabels.forEach((l, r) => g.fillText(vis(l).slice(0, 10), labelW - 4, labelH + ch * (r + 0.5)));
    }
    if (p.colLabels && cw >= 9) {
      g.save();
      g.textAlign = "left";
      g.textBaseline = "middle";
      p.colLabels.forEach((l, col) => {
        g.save();
        g.translate(labelW + cw * (col + 0.5), labelH - 4);
        g.rotate(-Math.PI / 3);
        g.fillText(vis(l).slice(0, 9), 0, 0);
        g.restore();
      });
      g.restore();
    }
    g.strokeStyle = accent;
    g.lineWidth = 1.5;
    if (p.selRow !== null && p.selRow !== undefined && p.selRow < p.rows) g.strokeRect(labelW + 0.75, labelH + ch * p.selRow + 0.75, cw * p.cols - 1.5, ch - 1.5);
    if (p.selCol !== null && p.selCol !== undefined && p.selCol < p.cols) g.strokeRect(labelW + cw * p.selCol + 0.75, labelH + 0.75, cw - 1.5, ch * p.rows - 1.5);

    hasDrawn.current = true;

    if (canCrossFade) {
      front.style.transition = "none";
      front.style.opacity = "0";
      void front.offsetWidth;
      front.style.transition = "opacity 240ms var(--ease-out)";
      front.style.opacity = "1";
      fadeTimer.current = window.setTimeout(() => {
        fadeTimer.current = null;
        if (backCv.current) backCv.current.style.opacity = "0";
        if (frontCv.current) frontCv.current.style.transition = "";
      }, 260);
    } else {
      front.style.transition = "";
      front.style.opacity = "1";
    }

    return () => {
      if (fadeTimer.current !== null) {
        window.clearTimeout(fadeTimer.current);
        fadeTimer.current = null;
      }
    };
  }, [p.data, p.rows, p.cols, W, H, cw, ch, lo, hi, p.ramp, p.selRow, p.selCol, theme, p.rowLabels, p.colLabels, reduced]);

  const cell = (e: React.MouseEvent) => {
    const r = (e.target as HTMLCanvasElement).getBoundingClientRect();
    const x = e.clientX - r.left - labelW, y = e.clientY - r.top - labelH;
    if (x < 0 || y < 0) return null;
    const c = Math.floor(x / cw), rr = Math.floor(y / ch);
    if (c >= p.cols || rr >= p.rows) return null;
    return [rr, c] as const;
  };

  return (
    <div className="heat-wrap" ref={wrap}>
      <canvas ref={backCv} className="heat-back" aria-hidden="true" />
      <canvas
        ref={frontCv}
        className="heat-front"
        onMouseMove={(e) => {
          const c = cell(e);
          if (!c || !p.tip) return setTip(null);
          setTip({ x: e.clientX, y: e.clientY, text: p.tip(c[0], c[1], p.data[c[0] * p.cols + c[1]]) });
        }}
        onMouseLeave={() => setTip(null)}
        onClick={(e) => {
          const c = cell(e);
          if (c && p.onClick) p.onClick(c[0], c[1]);
        }}
      />
      <Tooltip tip={tip} />
    </div>
  );
}
