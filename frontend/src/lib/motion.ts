import React, { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useThree } from "@react-three/fiber";

/** Live reactive hook for prefers-reduced-motion: reduce. */
export function useReducedMotion(): boolean {
  const [reduced, setReduced] = useState<boolean>(() => {
    if (typeof window === "undefined" || !window.matchMedia) return false;
    return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  });

  useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) return;
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const onChange = () => setReduced(mq.matches);
    setReduced(mq.matches);
    if (mq.addEventListener) mq.addEventListener("change", onChange);
    else mq.addListener(onChange);
    return () => {
      if (mq.removeEventListener) mq.removeEventListener("change", onChange);
      else mq.removeListener(onChange);
    };
  }, []);

  return reduced;
}

const easeOutCubic = (t: number) => 1 - Math.pow(1 - t, 3);

/**
 * Counts smoothly from the previous numeric value to the next over `duration` ms (default 520ms).
 * Under prefers-reduced-motion, snaps immediately with no rAF loop.
 */
export function AnimatedNumber({
  value,
  from,
  format,
  duration = 520,
  className,
}: {
  value: number;
  from?: number;
  format: (v: number) => string;
  duration?: number;
  className?: string;
}) {
  const reduced = useReducedMotion();
  const [shown, setShown] = useState<number>(() => (from !== undefined && !reduced ? from : value));
  const curRef = useRef<number>(shown);
  curRef.current = shown;

  useEffect(() => {
    if (!Number.isFinite(value)) {
      setShown(value);
      return;
    }
    if (reduced || duration <= 1) {
      setShown(value);
      return;
    }
    const startVal = Number.isFinite(curRef.current) ? curRef.current : value;
    if (Math.abs(startVal - value) < 1e-6) {
      setShown(value);
      return;
    }
    let raf = 0;
    const t0 = performance.now();
    const tick = (now: number) => {
      const k = Math.min(1, (now - t0) / duration);
      const next = startVal + (value - startVal) * easeOutCubic(k);
      setShown(next);
      if (k < 1) raf = requestAnimationFrame(tick);
      else setShown(value);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [value, duration, reduced]);

  return React.createElement("span", { className }, format(shown));
}

/**
 * FLIP helper for re-sorting lists (e.g., ProbBars, Flow probability rows).
 * Slides moved rows vertically over `duration` ms using GPU transform only.
 */
export function useFlipList(orderKey: string, duration = 220) {
  const reduced = useReducedMotion();
  const containerRef = useRef<HTMLDivElement>(null);
  const prevRects = useRef<Map<string, number>>(new Map());

  useLayoutEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const children = Array.from(el.querySelectorAll<HTMLElement>("[data-flip-key]"));
    const nextRects = new Map<string, number>();
    for (const child of children) {
      const k = child.dataset.flipKey!;
      nextRects.set(k, child.getBoundingClientRect().top);
    }

    if (!reduced && prevRects.current.size > 0) {
      const moved: { el: HTMLElement; dy: number }[] = [];
      for (const child of children) {
        const k = child.dataset.flipKey!;
        const oldTop = prevRects.current.get(k);
        const newTop = nextRects.get(k);
        if (oldTop !== undefined && newTop !== undefined) {
          const dy = oldTop - newTop;
          if (Math.abs(dy) >= 1) {
            moved.push({ el: child, dy });
          }
        }
      }
      if (moved.length > 0) {
        for (const { el: item, dy } of moved) {
          item.style.transition = "none";
          item.style.transform = `translateY(${dy}px)`;
        }
        // Force style flush once for all moved items
        void el.offsetHeight;
        for (const { el: item } of moved) {
          item.style.transition = `transform ${duration}ms var(--ease-out)`;
          item.style.transform = "";
        }
        const timer = window.setTimeout(() => {
          for (const { el: item } of moved) {
            item.style.transition = "";
          }
        }, duration + 40);
        prevRects.current = nextRects;
        return () => window.clearTimeout(timer);
      }
    }

    prevRects.current = nextRects;
  }, [orderKey, duration, reduced]);

  return containerRef;
}

/**
 * R3F camera ease-in on first mount: starts 15% further from the origin and eases
 * to its configured position over 900ms, calling invalidate() each frame and stopping cleanly.
 */
export function CameraEaseIn({ duration = 900 }: { duration?: number }) {
  const camera = useThree((s) => s.camera);
  const invalidate = useThree((s) => s.invalidate);
  const reduced = useReducedMotion();
  const doneRef = useRef(false);

  useEffect(() => {
    if (doneRef.current) return;
    doneRef.current = true;
    if (reduced || duration <= 1) {
      invalidate();
      return;
    }
    const target = camera.position.clone();
    const start = target.clone().multiplyScalar(1.15);
    camera.position.copy(start);
    invalidate();

    let raf = 0;
    const t0 = performance.now();
    const step = (now: number) => {
      const k = Math.min(1, (now - t0) / duration);
      const e = easeOutCubic(k);
      camera.position.lerpVectors(start, target, e);
      invalidate();
      if (k < 1) {
        raf = requestAnimationFrame(step);
      }
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [camera, invalidate, duration, reduced]);

  return null;
}
