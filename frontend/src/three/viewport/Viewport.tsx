import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Canvas } from "@react-three/fiber";
import type { ViewportScope } from "../../store";
import { viewportScopeKey } from "../../store";
import type {
  CameraApi,
  CameraState,
  ClipAxis,
  ClipState,
  DefaultCamera,
  Projection,
  RenderScene,
  SavedView,
  SceneContext,
  ViewportBounds,
  ViewportColumn,
  ViewportItem,
} from "./types";
import {
  clampClipValue,
  clipValueForAxis,
  cloneClip,
  computeWorldBounds,
  detectWebGL,
  fmtCoord,
  fmtWorld,
  getViewportMetrics,
  loadCamera,
  makeDefaultCamera,
  readSavedViews,
  writeSavedViews,
} from "./state";
import { makeClippingPlane } from "./picking";
import { scopeSummary } from "./plan";
import { CameraRig } from "./CameraRig";
import { TableView } from "./TableView";
import {
  ClippingRuntime,
  ContextWatcher,
  CutPlaneVisual,
  DirtyOnChange,
  FramePulse,
  HoverTag,
  ResourceGuard,
  SharedAxes,
  SharedCrosshair,
  sceneClipFrom,
} from "./CanvasShared";

class CanvasErrorBoundary extends React.Component<
  { resetKey: number; onError: (message: string) => void; children: React.ReactNode },
  { failed: boolean }
> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  componentDidCatch(error: unknown) {
    this.props.onError(String((error as any)?.message ?? error));
  }
  componentDidUpdate(prevProps: { resetKey: number }) {
    if (prevProps.resetKey !== this.props.resetKey && this.state.failed) {
      this.setState({ failed: false });
    }
  }
  render() {
    return this.state.failed ? null : this.props.children;
  }
}

export type ViewportProps = {
  viewKey: string;
  sceneKind: string;
  title: string;
  items: ViewportItem[];
  columns: ViewportColumn[];
  selectedIds: string[];
  primaryId: string | null;
  onSelect?: (id: string, additive: boolean, source: "scene" | "table") => void;
  onClearSelection?: () => void;
  renderScene: RenderScene;
  theme: "light" | "dark";
  defaultCamera: DefaultCamera;
  height?: number;
  axisLabels: [string, string, string];
  legend?: React.ReactNode;
  hud?: React.ReactNode;
  scope?: ViewportScope | null;
  currentRevision?: number;
  scopeNotice?: string | null;
  derivedLabels?: string[];
  tableLabel: string;
  searchPlaceholder?: string;
  overlay?: React.ReactNode;
};

export function Viewport(props: ViewportProps) {
  const {
    viewKey, sceneKind, title, items, columns, selectedIds, primaryId, onSelect, onClearSelection,
    renderScene, theme, defaultCamera, height = 330, axisLabels, legend, hud, scope, currentRevision,
    scopeNotice, derivedLabels = [], tableLabel, searchPlaceholder, overlay,
  } = props;

  const bounds: ViewportBounds = useMemo(() => computeWorldBounds(items), [items]);
  const itemsById = useMemo(() => new Map(items.map((it) => [it.id, it])), [items]);
  const itemsByIdRef = useRef(itemsById);
  itemsByIdRef.current = itemsById;
  const selectedSet = useMemo(() => new Set(selectedIds), [selectedIds]);
  const primaryItem = primaryId ? itemsById.get(primaryId) ?? null : null;
  const primaryItemRef = useRef(primaryItem);
  primaryItemRef.current = primaryItem;
  const selectedIdsRef = useRef(selectedIds);
  selectedIdsRef.current = selectedIds;

  const [projection, setProjection] = useState<Projection>(() => loadCamera(viewKey, makeDefaultCamera(defaultCamera, "perspective")).projection);
  const [clip, setClip] = useState<ClipState>(() => ({ enabled: false, axis: "x", value: clipValueForAxis(bounds, "x"), flip: false }));
  const [isolate, setIsolate] = useState(false);
  const [crosshairOn, setCrosshairOn] = useState(true);
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [savedViews, setSavedViews] = useState<SavedView[]>(() => readSavedViews(viewKey));
  const [savedName, setSavedName] = useState("");
  const [selectedSaved, setSelectedSaved] = useState("");
  const [webglState, setWebglState] = useState<"ok" | "unavailable" | "context-lost" | "error">(() => (detectWebGL() ? "ok" : "unavailable"));
  const [webglError, setWebglError] = useState<string | null>(null);
  const [canvasKey, setCanvasKey] = useState(0);
  const webglStateRef = useRef(webglState);
  webglStateRef.current = webglState;

  const stageRef = useRef<HTMLDivElement>(null);
  const portalHostRef = useRef<HTMLDivElement>(null!);
  const apiRef = useRef<CameraApi | null>(null);
  const rendersRef = useRef(0);
  const clipRef = useRef(clip);
  clipRef.current = clip;
  const projectionRef = useRef(projection);
  projectionRef.current = projection;
  const defaultCameraRef = useRef(defaultCamera);
  defaultCameraRef.current = defaultCamera;
  const onSelectRef = useRef(onSelect);
  onSelectRef.current = onSelect;
  const onClearSelectionRef = useRef(onClearSelection);
  onClearSelectionRef.current = onClearSelection;
  const scopeKey = viewportScopeKey(scope, currentRevision);
  const stale = !!(scope && currentRevision !== undefined && scope.revision !== currentRevision);

  useEffect(() => {
    if (!selectedIds.length && isolate) setIsolate(false);
  }, [selectedIds.length, isolate]);

  useEffect(() => {
    setClip((c) => {
      const value = clampClipValue(c.value, bounds, c.axis);
      return value === c.value ? c : { ...c, value };
    });
  }, [bounds]);

  useEffect(() => {
    if (hoveredId && !itemsById.has(hoveredId)) setHoveredId(null);
  }, [hoveredId, itemsById]);

  useEffect(() => {
    const m = getViewportMetrics();
    m.viewportsMounted += 1;
    return () => { m.viewportsUnmounted += 1; };
  }, []);

  const plane = useMemo(() => makeClippingPlane(clip), [clip.axis, clip.value, clip.flip]);
  const sceneClip = useMemo(() => sceneClipFrom(clip, plane), [clip, plane]);
  const clipAxisIdx = clip.axis === "x" ? 0 : clip.axis === "y" ? 1 : 2;
  const axisMin = bounds.min[clipAxisIdx];
  const axisMax = bounds.max[clipAxisIdx];
  const axisSpan = Math.max(1e-6, axisMax - axisMin);

  const handleCreated = useCallback(() => {
    const m = getViewportMetrics();
    m.contextsCreated += 1;
    m.liveContexts += 1;
  }, []);

  const handleFrame = useCallback(() => {
    rendersRef.current += 1;
    const el = stageRef.current;
    if (el) el.dataset.renderCount = String(rendersRef.current);
  }, []);

  const handleCamera = useCallback((cs: CameraState) => {
    const el = stageRef.current;
    if (!el) return;
    el.dataset.cameraPos = cs.position.join(",");
    el.dataset.cameraTarget = cs.target.join(",");
    el.dataset.cameraProjection = cs.projection;
    el.dataset.cameraZoom = String(cs.zoom);
    el.dataset.cameraFov = String(cs.fov);
  }, []);

  const handleDispose = useCallback((info: { geometries: number; materials: number }) => {
    const m = getViewportMetrics();
    m.contextsDisposed += 1;
    m.liveContexts = Math.max(0, m.liveContexts - 1);
    m.geometriesDisposed += info.geometries;
    m.materialsDisposed += info.materials;
  }, []);

  const handleContextLost = useCallback(() => {
    setWebglState("context-lost");
  }, []);

  const handleCanvasError = useCallback((message: string) => {
    setWebglError(message);
    setWebglState("error");
  }, []);

  const recover = () => {
    setWebglError(null);
    if (!detectWebGL()) {
      setWebglState("unavailable");
      return;
    }
    setWebglState("ok");
    setCanvasKey((k) => k + 1);
  };

  const focusPrimary = useCallback(() => {
    const item = primaryItemRef.current;
    if (item) apiRef.current?.focusPoint(item.world);
  }, []);

  const focusId = useCallback((id: string) => {
    const item = itemsByIdRef.current.get(id);
    if (item) apiRef.current?.focusPoint(item.world);
  }, []);

  const toggleProjection = useCallback(() => {
    if (webglStateRef.current !== "ok") return;
    setProjection((p) => (p === "perspective" ? "orthographic" : "perspective"));
  }, []);

  const toggleClip = useCallback(() => {
    if (webglStateRef.current !== "ok") return;
    setClip((c) => {
      if (c.enabled) return { ...c, enabled: false };
      return { ...c, enabled: true, value: clampClipValue(c.value, bounds, c.axis) };
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [bounds]);

  const setClipAxis = (axis: ClipAxis) => {
    setClip((c) => ({ ...c, axis, value: clipValueForAxis(bounds, axis) }));
  };

  const saveCurrentView = () => {
    if (webglStateRef.current !== "ok") return;
    const name = savedName.trim() || `View ${savedViews.length + 1}`;
    const camera = apiRef.current?.getCamera() ?? loadCamera(viewKey, makeDefaultCamera(defaultCameraRef.current, projectionRef.current));
    const entry: SavedView = { name, camera, clip: cloneClip(clip), savedAt: Date.now() };
    const idx = savedViews.findIndex((v) => v.name === name);
    const next = idx >= 0 ? savedViews.map((v, i) => (i === idx ? entry : v)) : [...savedViews, entry];
    writeSavedViews(viewKey, next);
    setSavedViews(next);
    setSavedName("");
    setSelectedSaved(name);
  };

  const applySavedView = (name: string) => {
    const sv = savedViews.find((v) => v.name === name);
    if (!sv || webglStateRef.current !== "ok") return;
    setProjection(sv.camera.projection);
    setClip({ ...cloneClip(sv.clip), value: clampClipValue(sv.clip.value, bounds, sv.clip.axis) });
    apiRef.current?.applyCamera(sv.camera);
  };

  const deleteSavedView = (name: string) => {
    const next = savedViews.filter((v) => v.name !== name);
    writeSavedViews(viewKey, next);
    setSavedViews(next);
    if (selectedSaved === name) setSelectedSaved("");
  };

  const handleStageKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const target = e.target as HTMLElement | null;
    if (target && target !== e.currentTarget) {
      const tag = target.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || tag === "BUTTON" || tag === "A") return;
    }
    if (e.altKey || e.metaKey) return;
    const api = apiRef.current;
    const shift = e.shiftKey;
    const key = e.key;
    if (key === "ArrowLeft") { e.preventDefault(); if (shift) api?.pan(-1, 0); else api?.orbit(-0.16, 0); return; }
    if (key === "ArrowRight") { e.preventDefault(); if (shift) api?.pan(1, 0); else api?.orbit(0.16, 0); return; }
    if (key === "ArrowUp") { e.preventDefault(); if (shift) api?.pan(0, 1); else api?.orbit(0, -0.14); return; }
    if (key === "ArrowDown") { e.preventDefault(); if (shift) api?.pan(0, -1); else api?.orbit(0, 0.14); return; }
    if (key === "+" || key === "=") { e.preventDefault(); api?.zoom(0.86); return; }
    if (key === "-" || key === "_") { e.preventDefault(); api?.zoom(1.16); return; }
    if (key === "f" || key === "F") { e.preventDefault(); focusPrimary(); return; }
    if (key === "r" || key === "R") { e.preventDefault(); api?.reset(); return; }
    if (key === "p" || key === "P") { e.preventDefault(); toggleProjection(); return; }
    if (key === "c" || key === "C") { e.preventDefault(); setCrosshairOn((v) => !v); return; }
    if (key === "i" || key === "I") { e.preventDefault(); if (selectedIdsRef.current.length) setIsolate((v) => !v); return; }
    if (key === "x" || key === "X") { e.preventDefault(); toggleClip(); return; }
    if (key === "Escape" && !selectedIdsRef.current.length) return;
    if (key === "Escape" || key === "Delete" || key === "Backspace") { e.preventDefault(); onClearSelection?.(); return; }
  };

  const handleHover = useCallback((id: string | null) => {
    setHoveredId((prev) => (prev === id ? prev : id));
  }, []);

  const handlePick = useCallback((id: string, additive: boolean) => {
    onSelectRef.current?.(id, additive, "scene");
  }, []);

  const hoveredItem = hoveredId ? itemsById.get(hoveredId) ?? null : null;

  const sceneCtx: SceneContext = useMemo(() => ({
    items,
    byId: itemsById,
    selectedIds: selectedSet,
    primaryId,
    hoveredId,
    isolate,
    theme,
    clip: sceneClip,
    portal: portalHostRef,
    invalidate: () => apiRef.current?.invalidate(),
    onHover: handleHover,
    onPick: handlePick,
    onFocusPick: focusId,
  }), [items, itemsById, selectedSet, primaryId, hoveredId, isolate, theme, sceneClip, handleHover, handlePick, focusId]);

  const registryState = useRef({ selectedIds, primaryItem, clip, webglState, scopeKey, stale, defaultCamera, projection });
  registryState.current = { selectedIds, primaryItem, clip, webglState, scopeKey, stale, defaultCamera, projection };

  useEffect(() => {
    if (typeof window === "undefined") return;
    const entry = {
      viewKey,
      sceneKind,
      getCamera: () => apiRef.current?.getCamera() ?? loadCamera(viewKey, makeDefaultCamera(registryState.current.defaultCamera, registryState.current.projection)),
      getRenderCount: () => rendersRef.current,
      getSelectedIds: () => registryState.current.selectedIds,
      getPrimaryId: () => registryState.current.primaryItem?.id ?? null,
      getPrimaryWorld: () => registryState.current.primaryItem?.world ?? null,
      getClip: () => ({ ...registryState.current.clip }),
      getWebglState: () => registryState.current.webglState,
      getScopeKey: () => registryState.current.scopeKey,
      isStale: () => registryState.current.stale,
      orbit: (dx: number, dy: number) => apiRef.current?.orbit(dx, dy),
      pan: (dx: number, dy: number) => apiRef.current?.pan(dx, dy),
      zoom: (factor: number) => apiRef.current?.zoom(factor),
      focus: () => { const item = registryState.current.primaryItem; if (item) apiRef.current?.focusPoint(item.world); },
      reset: () => apiRef.current?.reset(),
      getDom: () => stageRef.current,
      // Ticket 30 saved experiment restore: camera, cut plane, selection and saved views.
      applyCamera: (cs: CameraState) => {
        if (!cs || typeof cs !== "object") return false;
        const pos = Array.isArray(cs.position) && cs.position.length === 3 && cs.position.every((x) => Number.isFinite(Number(x)));
        const tgt = Array.isArray(cs.target) && cs.target.length === 3 && cs.target.every((x) => Number.isFinite(Number(x)));
        if (!pos || !tgt) return false;
        const projectionNext: Projection = cs.projection === "orthographic" ? "orthographic" : "perspective";
        const camera: CameraState = {
          projection: projectionNext,
          position: [Number(cs.position[0]), Number(cs.position[1]), Number(cs.position[2])],
          target: [Number(cs.target[0]), Number(cs.target[1]), Number(cs.target[2])],
          fov: Number.isFinite(Number(cs.fov)) && Number(cs.fov) > 0 ? Number(cs.fov) : 50,
          zoom: Number.isFinite(Number(cs.zoom)) && Number(cs.zoom) > 0 ? Number(cs.zoom) : 1,
          orthoHeight: Number.isFinite(Number(cs.orthoHeight)) && Number(cs.orthoHeight) > 0 ? Number(cs.orthoHeight) : 1,
        };
        setProjection(projectionNext);
        apiRef.current?.applyCamera(camera);
        return true;
      },
      applyClip: (rawClip: any) => {
        if (!rawClip || typeof rawClip !== "object") return false;
        const axis: ClipAxis = rawClip.axis === "y" || rawClip.axis === "z" ? rawClip.axis : "x";
        const value = Number.isFinite(Number(rawClip.value)) ? Number(rawClip.value) : 0;
        setClip({ enabled: !!rawClip.enabled, axis, value, flip: !!rawClip.flip });
        return true;
      },
      applySelection: (ids: string[], primary: string | null) => {
        const wanted = (Array.isArray(ids) ? ids : []).map(String).filter((id) => itemsByIdRef.current.has(id));
        const ordered = primary && wanted.includes(primary)
          ? [...wanted.filter((id) => id !== primary), primary]
          : wanted;
        onClearSelectionRef.current?.();
        ordered.forEach((id, idx) => onSelectRef.current?.(id, idx > 0, "table"));
        return ordered;
      },
      applySavedViews: (views: SavedView[]) => {
        const clean = (Array.isArray(views) ? views : []).filter((v) => v && typeof v.name === "string").slice(0, 32);
        writeSavedViews(viewKey, clean);
        setSavedViews(clean);
        return clean.length;
      },
    };
    window.__labViewports = window.__labViewports || {};
    window.__labViewports[viewKey] = entry;
    return () => {
      if (window.__labViewports && window.__labViewports[viewKey] === entry) delete window.__labViewports[viewKey];
    };
  }, [viewKey, sceneKind]);

  const dirtyToken = [
    theme,
    selectedIds.join(","),
    primaryId ?? "",
    isolate ? "iso" : "",
    crosshairOn ? "xh" : "",
    clip.enabled ? `cut:${clip.axis}:${clip.flip ? 1 : 0}` : "nocut",
    clip.value.toFixed(5),
    items.length,
    scopeKey,
  ].join("|");

  const axisSummary = `${axisLabels[0]}; ${axisLabels[1]}; ${axisLabels[2]}`;
  const clipAttr = clip.enabled ? `${clip.axis}:${clip.value.toFixed(3)}:${clip.flip ? "le" : "ge"}` : "off";

  return (
    <div
      className={`vp viewport-${sceneKind}`}
      data-testid={`viewport-${sceneKind}`}
      data-view-key={viewKey}
      data-scene-kind={sceneKind}
      data-primary-id={primaryId ?? ""}
      data-selected-ids={selectedIds.join(",")}
      data-crosshair={primaryItem ? fmtWorld(primaryItem.world) : ""}
      data-crosshair-on={crosshairOn ? "1" : "0"}
      data-isolate={isolate ? "1" : "0"}
      data-stale={stale ? "1" : "0"}
      data-scope-key={scopeKey}
      data-clip={clipAttr}
    >
      <div className="vp-toolbar" role="toolbar" aria-label={`${title} controls`}>
        <div className="vp-group">
          <button
            type="button" className="btn sm" disabled={!primaryItem || webglState !== "ok"}
            onClick={focusPrimary} title="Focus camera on selected item (F)" data-testid={`vp-focus-${sceneKind}`}
          >
            Focus
          </button>
          <button
            type="button" className="btn sm" disabled={webglState !== "ok"}
            onClick={() => apiRef.current?.reset()} title="Reset camera (R)" data-testid={`vp-reset-${sceneKind}`}
          >
            Reset
          </button>
          <button
            type="button" className={`btn sm${projection === "orthographic" ? " active-toggle" : ""}`}
            disabled={webglState !== "ok"} onClick={toggleProjection}
            aria-pressed={projection === "orthographic"} title="Toggle perspective / orthographic (P)"
            data-testid={`vp-projection-${sceneKind}`}
          >
            {projection === "orthographic" ? "Orthographic" : "Perspective"}
          </button>
          <button
            type="button" className={`btn sm${crosshairOn ? " active-toggle" : ""}`}
            aria-pressed={crosshairOn} onClick={() => setCrosshairOn((v) => !v)}
            title="Toggle linked crosshair (C)" data-testid={`vp-crosshair-toggle-${sceneKind}`}
          >
            Crosshair
          </button>
          <button
            type="button" className={`btn sm${isolate ? " active-toggle" : ""}`}
            aria-pressed={isolate} disabled={!selectedIds.length || webglState !== "ok"}
            onClick={() => setIsolate((v) => !v)} title="Show only selected items (I)"
            data-testid={`vp-isolate-${sceneKind}`}
          >
            Isolate
          </button>
        </div>
        <div className="vp-group">
          <label className="vp-check">
            <input
              type="checkbox" checked={clip.enabled} disabled={webglState !== "ok"}
              onChange={toggleClip} data-testid={`vp-cut-${sceneKind}`}
            />
            Cut plane
          </label>
          <select
            className="input vp-select" aria-label="Cut plane axis" value={clip.axis}
            disabled={!clip.enabled || webglState !== "ok"} onChange={(e) => setClipAxis(e.target.value as ClipAxis)}
            data-testid={`vp-clip-axis-${sceneKind}`}
          >
            <option value="x">X</option>
            <option value="y">Y</option>
            <option value="z">Z</option>
          </select>
          <input
            className="vp-clip-range" type="range" aria-label="Cut plane position"
            min={axisMin} max={axisMax} step={Math.max(axisSpan / 200, 0.001)}
            value={Math.max(axisMin, Math.min(axisMax, clip.value))}
            disabled={!clip.enabled || webglState !== "ok"}
            onChange={(e) => setClip((c) => ({ ...c, value: clampClipValue(parseFloat(e.target.value), bounds, c.axis) }))}
            data-testid={`vp-clip-range-${sceneKind}`}
          />
          <span className="mono small vp-clip-val">{clip.value.toFixed(2)}</span>
          <button
            type="button" className="btn sm ghost" disabled={!clip.enabled || webglState !== "ok"}
            onClick={() => setClip((c) => ({ ...c, flip: !c.flip }))}
            title="Flip which side of the cut plane remains visible"
            data-testid={`vp-clip-flip-${sceneKind}`}
          >
            {clip.flip ? `keep ≤ ${clip.axis.toUpperCase()}` : `keep ≥ ${clip.axis.toUpperCase()}`}
          </button>
        </div>
        <div className="vp-group">
          <input
            className="input vp-saved-name" value={savedName} placeholder="view name"
            aria-label="Saved view name" disabled={webglState !== "ok"}
            onChange={(e) => setSavedName(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); saveCurrentView(); } }}
            data-testid={`vp-view-name-${sceneKind}`}
          />
          <button
            type="button" className="btn sm" disabled={webglState !== "ok"} onClick={saveCurrentView}
            title="Save current camera + cut plane as a named view" data-testid={`vp-save-view-${sceneKind}`}
          >
            Save view
          </button>
          <select
            className="input vp-select" aria-label={`Saved views for ${title}`} value={selectedSaved}
            disabled={webglState !== "ok"} onChange={(e) => setSelectedSaved(e.target.value)}
            data-testid={`vp-saved-select-${sceneKind}`}
          >
            <option value="">Saved views…</option>
            {savedViews.map((v) => <option key={v.name} value={v.name}>{v.name}</option>)}
          </select>
          <button
            type="button" className="btn sm" disabled={!selectedSaved || webglState !== "ok"}
            onClick={() => applySavedView(selectedSaved)} data-testid={`vp-apply-view-${sceneKind}`}
          >
            Apply
          </button>
          <button
            type="button" className="btn sm ghost" disabled={!selectedSaved || webglState !== "ok"}
            onClick={() => deleteSavedView(selectedSaved)} data-testid={`vp-delete-view-${sceneKind}`}
          >
            Delete
          </button>
        </div>
      </div>

      <div className="vp-stage vp-stage-shared"
        ref={stageRef}
        style={{ height }}
        tabIndex={0}
        role="application"
        aria-label={`${title}. Axes: ${axisSummary}. Keyboard: arrows orbit, Shift+arrows pan, +/- zoom, F focus, R reset, P projection, C crosshair, I isolate, X cut plane, Esc clear selection.`}
        data-vp-stage="1"
        data-testid={`vp-stage-${sceneKind}`}
        data-projection={projection}
        data-clip={clipAttr}
        data-render-count="0"
        data-webgl-fallback={webglState !== "ok" ? webglState : undefined}
        onPointerDown={(e) => {
          const tag = (e.target as HTMLElement | null)?.tagName;
          if (tag === "CANVAS") stageRef.current?.focus({ preventScroll: true });
        }}
        onKeyDown={handleStageKeyDown}
      >
        <div className="vp-portal" ref={portalHostRef} aria-hidden="true" />
        {webglState === "ok" ? (
          <div className="vp-canvas-layer" key={`layer-${canvasKey}`}>
            <CanvasErrorBoundary resetKey={canvasKey} onError={handleCanvasError}>
              <Canvas
                key={`canvas-${canvasKey}`}
                frameloop="demand"
                dpr={[1, 1.5]}
                camera={{
                  position: defaultCamera.position,
                  fov: defaultCamera.fov ?? 50,
                  near: 0.05,
                  far: 500,
                }}
                gl={{ antialias: true, alpha: true, powerPreference: "default" }}
                raycaster={{ params: { Points: { threshold: 0.06 } } } as any}
                onCreated={handleCreated}
              >
                <FramePulse onFrame={handleFrame} />
                <CameraRig
                  viewKey={viewKey}
                  projection={projection}
                  defaultCamera={defaultCamera}
                  apiRef={apiRef}
                  onCamera={handleCamera}
                />
                <ContextWatcher onLost={handleContextLost} />
                <ClippingRuntime clip={clip} plane={plane} />
                <DirtyOnChange token={dirtyToken} />
                <SharedAxes axisLabels={axisLabels} bounds={bounds} portal={portalHostRef} />
                {renderScene(sceneCtx)}
                <CutPlaneVisual clip={clip} bounds={bounds} portal={portalHostRef} />
                <SharedCrosshair item={primaryItem} visible={crosshairOn} bounds={bounds} portal={portalHostRef} />
                <HoverTag item={hoveredItem && hoveredId !== primaryId ? hoveredItem : null} portal={portalHostRef} />
                <ResourceGuard onDispose={handleDispose} />
              </Canvas>
            </CanvasErrorBoundary>
          </div>
        ) : (
          <div className="vp-fallback" role="alert" data-testid={`vp-fallback-${sceneKind}`}>
            <div>
              <strong>
                {webglState === "context-lost" ? "WebGL context lost" : webglState === "unavailable" ? "WebGL unavailable" : "3D view failed to start"}
              </strong>
              <p className="small faint">
                {webglState === "context-lost"
                  ? "The 3D canvas stopped rendering and its GPU resources were released. Selection and the linked numeric table below remain fully available."
                  : webglState === "unavailable"
                    ? "This browser or device does not provide WebGL. The linked numeric table below remains fully interactive for selection and keyboard navigation."
                    : `The 3D canvas reported an error${webglError ? `: ${webglError}` : ""}. The linked numeric table below remains fully available.`}
              </p>
              <button type="button" className="btn sm primary" onClick={recover} data-testid={`vp-recover-${sceneKind}`}>
                {webglState === "unavailable" ? "Retry WebGL check" : "Recover 3D view"}
              </button>
            </div>
          </div>
        )}
        {hud && <div className="vp-hud">{hud}</div>}
        {overlay}
        <div className="vp-stage-readout">
          <span className="vp-selected-readout" data-testid={`vp-selected-${sceneKind}`}>
            selected: {primaryItem ? primaryItem.label : "none"}
            {selectedIds.length > 1 ? ` (+${selectedIds.length - 1} more)` : ""}
          </span>
          {crosshairOn && primaryItem && (
            <span className="vp-crosshair-readout" data-testid={`vp-crosshair-${sceneKind}`}>
              crosshair · x {fmtCoord(primaryItem.world[0])} · y {fmtCoord(primaryItem.world[1])} · z {fmtCoord(primaryItem.world[2])}
            </span>
          )}
        </div>
      </div>

      <div className="vp-meta-row">
        <span className="pill accent" title="Viewport data is bound to the same run, branch, sequence, revision and graph plan fields used by selection scopes" data-testid={`vp-scope-${sceneKind}`}>
          {scopeSummary(scope, currentRevision)}
        </span>
        <span className={`pill ${stale ? "warn" : "ghost"}`} data-testid={`vp-stale-${sceneKind}`}>
          {stale ? `stale · showing rev ${scope?.revision} while session is rev ${currentRevision}` : `current · rev ${scope?.revision ?? currentRevision ?? "?"}`}
        </span>
        {scopeNotice && <span className="pill warn" data-testid={`vp-scope-notice-${sceneKind}`}>{scopeNotice}</span>}
        <span className="faint vp-axis-key" data-testid={`vp-axes-${sceneKind}`}>
          axes · X {axisLabels[0]} · Y {axisLabels[1]} · Z {axisLabels[2]}
        </span>
        <span className="spacer" />
        <span className="faint vp-keys-hint">drag orbit · right-drag pan · wheel zoom · keys on canvas</span>
      </div>
      {(legend || derivedLabels.length > 0) && (
        <div className="vp-legend-row">
          {legend}
          {derivedLabels.length > 0 && (
            <div className="vp-label-notes">
              {derivedLabels.map((d, i) => <span key={i}>{d}</span>)}
            </div>
          )}
        </div>
      )}
      <TableView
        sceneKind={sceneKind}
        tableLabel={tableLabel}
        items={items}
        columns={columns}
        selectedIds={selectedIds}
        primaryId={primaryId}
        onSelect={(id, additive, source) => onSelectRef.current?.(id, additive, source)}
        onClearSelection={onClearSelection}
        onFocusPrimary={(id) => (id ? focusId(id) : focusPrimary())}
        derivedLabels={derivedLabels}
        searchPlaceholder={searchPlaceholder}
      />
    </div>
  );
}
