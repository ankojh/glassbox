import React, { useEffect, useMemo, useRef, useState } from "react";
import { useLab } from "../../../store";
import { createWorld, type WorldHandle, type WorldMode } from "./createWorld";
import { poseLabel } from "./poses";
import type { WorldData } from "./worldData";
import "./world.css";

let cachedWebGL: boolean | null = null;
function has3D(): boolean {
  if (typeof document !== "undefined" && document.documentElement.dataset.forceNo3d === "1") return false;
  if (cachedWebGL !== null) return cachedWebGL;
  try {
    const gl = document.createElement("canvas").getContext("webgl2") ?? document.createElement("canvas").getContext("webgl");
    gl?.getExtension("WEBGL_lose_context")?.loseContext();
    cachedWebGL = Boolean(gl);
  } catch {
    cachedWebGL = false;
  }
  return cachedWebGL;
}

function useReducedMotion(): boolean {
  const [still, setStill] = useState(() =>
    typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches,
  );
  useEffect(() => {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const on = () => setStill(mq.matches);
    mq.addEventListener?.("change", on);
    return () => mq.removeEventListener?.("change", on);
  }, []);
  return still;
}

export type WorldProps = {
  data: WorldData;
  /** Pose index (0–11). */
  pose: number;
  /** Optional layer slot override for poses 4–10. */
  layer?: number;
  /** Jump directly to pose without easing (e.g., on initial load or tests). */
  snap?: boolean;
  /** Optional specialized framing/behavior mode for ticket 06 views. */
  mode?: WorldMode;
  /** In `append` mode, climbs only the newly added token while the row waits below. */
  appendClimb?: boolean;
  className?: string;
  onRow?: (slot: number) => void;
  /** Optional handle callback for diagnostics / tests. */
  onHandle?: (handle: WorldHandle | null) => void;
  fallback?: React.ReactNode;
};

export function World({ data, pose, layer, snap = false, mode = "default", appendClimb = false, className, onRow, onHandle, fallback }: WorldProps) {
  const hostRef = useRef<HTMLDivElement>(null);
  const worldRef = useRef<WorldHandle | null>(null);
  const dataRef = useRef(data);
  const onRowRef = useRef(onRow);
  const onHandleRef = useRef(onHandle);
  dataRef.current = data;
  onRowRef.current = onRow;
  onHandleRef.current = onHandle;

  const theme = useLab((s) => s.theme);
  const dark = theme === "dark";
  const still = useReducedMotion();
  const [ok, setOk] = useState(has3D);

  // Mount one persistent Three.js world & WebGL context; dispose cleanly on unmount.
  useEffect(() => {
    if (!ok || !hostRef.current) return;
    if (document.documentElement.dataset.forceNo3d === "1") {
      setOk(false);
      return;
    }
    try {
      const handle = createWorld(hostRef.current, dataRef.current, {
        dark,
        still,
        mode,
        appendClimb,
        initialPose: pose,
        initialLayer: layer,
        onRow: (s) => onRowRef.current?.(s),
        onContextLost: () => setOk(false),
      });
      worldRef.current = handle;
      onHandleRef.current?.(handle);
      return () => {
        worldRef.current = null;
        onHandleRef.current?.(null);
        handle.dispose();
      };
    } catch {
      setOk(false);
    }
    // Intentionally create the WebGL context only once per mount.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ok]);

  useEffect(() => {
    worldRef.current?.updateData(data);
  }, [data]);

  useEffect(() => {
    if (snap) worldRef.current?.jump(pose, layer);
    else worldRef.current?.goTo(pose, layer);
  }, [pose, layer, snap]);

  useEffect(() => {
    worldRef.current?.setTheme(dark);
  }, [dark]);

  useEffect(() => {
    worldRef.current?.setStill(still);
  }, [still]);

  useEffect(() => {
    worldRef.current?.setAppendClimb(appendClimb);
  }, [appendClimb]);

  const ariaLabel = useMemo(() => {
    const focusLabel = data.layerLabels[layer ?? data.focusSlot] ?? String(data.focusSlot);
    const topLabel = data.layerLabels[Math.max(0, data.layers - 1)] ?? String(Math.max(0, data.layers - 1));
    return poseLabel(pose, {
      layers: data.layers,
      focusSlot: data.focusSlot,
      focusLabel,
      topLabel,
      shown: data.shownCount,
      total: data.totalCount,
      topText: data.picked?.text ?? data.top[0]?.text,
      lastText: data.lastPhrase,
    });
  }, [data, pose, layer]);

  if (!ok) {
    if (fallback === null) return null;
    return (
      <div className={`ww-fallback${className ? ` ${className}` : ""}`} data-world="fallback">
        {fallback ?? <p className="ww-no3d">3D view is unavailable here.</p>}
      </div>
    );
  }

  return (
    <div
      ref={hostRef}
      className={`ww-stage${className ? ` ${className}` : ""}`}
      role="img"
      aria-label={ariaLabel}
      data-world="3d"
      data-pose={pose}
    />
  );
}
