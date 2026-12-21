import type * as THREE from "three";
import type { ReactNode, RefObject } from "react";

export type ClipAxis = "x" | "y" | "z";
export type Projection = "perspective" | "orthographic";

export type ClipState = {
  enabled: boolean;
  axis: ClipAxis;
  value: number;
  flip: boolean;
};

export type CameraState = {
  projection: Projection;
  position: [number, number, number];
  target: [number, number, number];
  fov: number;
  zoom: number;
  orthoHeight: number;
};

export type DefaultCamera = {
  position: [number, number, number];
  target?: [number, number, number];
  fov?: number;
};

export type SavedView = {
  name: string;
  camera: CameraState;
  clip: ClipState;
  savedAt: number;
};

export type ViewportColumn = {
  key: string;
  label: string;
  width?: string;
  align?: "left" | "right";
  title?: string;
};

export type ViewportItem = {
  /** Stable identity (token UID / graph slot_id / cache slot address + head). */
  id: string;
  cells: (string | number)[];
  searchText: string;
  /** World-space coordinate used for the shared linked crosshair. */
  world: [number, number, number];
  label: string;
  value?: number | null;
  extra?: any;
};

export type ViewportBounds = {
  min: [number, number, number];
  max: [number, number, number];
};

export type SceneClip = {
  enabled: boolean;
  axis: ClipAxis;
  value: number;
  flip: boolean;
  plane: THREE.Plane;
  isClipped: (p: THREE.Vector3 | [number, number, number]) => boolean;
};

export type SceneContext = {
  items: ViewportItem[];
  byId: Map<string, ViewportItem>;
  selectedIds: Set<string>;
  primaryId: string | null;
  hoveredId: string | null;
  isolate: boolean;
  theme: "light" | "dark";
  clip: SceneClip;
  portal: RefObject<HTMLDivElement>;
  invalidate: () => void;
  onHover: (id: string | null) => void;
  onPick: (id: string, additive: boolean) => void;
  onFocusPick: (id: string) => void;
};

export type RenderScene = (ctx: SceneContext) => ReactNode;

export type CameraApi = {
  orbit: (dx: number, dy: number) => void;
  pan: (dx: number, dy: number) => void;
  zoom: (factor: number) => void;
  focusPoint: (point: [number, number, number]) => void;
  reset: () => void;
  getCamera: () => CameraState;
  applyCamera: (state: CameraState) => void;
  invalidate: () => void;
};
