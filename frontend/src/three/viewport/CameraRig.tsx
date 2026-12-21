import { useCallback, useEffect, useLayoutEffect, useRef } from "react";
import { useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type { CameraApi, CameraState, DefaultCamera, Projection } from "./types";
import { loadCamera, makeDefaultCamera, saveCamera } from "./state";

function round6(n: number): number {
  return Math.abs(n) < 1e-9 ? 0 : Math.round(n * 1e6) / 1e6;
}

function roundVec(v: [number, number, number]): [number, number, number] {
  return [round6(v[0]), round6(v[1]), round6(v[2])];
}

function copyState(st: CameraState): CameraState {
  return {
    projection: st.projection,
    position: roundVec([st.position[0], st.position[1], st.position[2]]),
    target: roundVec([st.target[0], st.target[1], st.target[2]]),
    fov: round6(st.fov),
    zoom: round6(st.zoom),
    orthoHeight: round6(st.orthoHeight),
  };
}

function applyCameraToObject(cam: THREE.PerspectiveCamera | THREE.OrthographicCamera, st: CameraState, width: number, height: number) {
  const aspect = Math.max(0.05, width / Math.max(1, height));
  cam.position.set(st.position[0], st.position[1], st.position[2]);
  cam.up.set(0, 1, 0);
  cam.lookAt(st.target[0], st.target[1], st.target[2]);
  if ((cam as THREE.PerspectiveCamera).isPerspectiveCamera) {
    const p = cam as THREE.PerspectiveCamera;
    p.fov = st.fov;
    p.aspect = aspect;
    p.near = 0.05;
    p.far = 500;
    p.zoom = 1;
  } else {
    const o = cam as THREE.OrthographicCamera;
    const h = Math.max(0.05, st.orthoHeight);
    o.left = (-h * aspect) / 2;
    o.right = (h * aspect) / 2;
    o.top = h / 2;
    o.bottom = -h / 2;
    o.near = -1000;
    o.far = 1000;
    o.zoom = st.zoom;
  }
  cam.updateProjectionMatrix();
  cam.updateMatrixWorld();
}

export function CameraRig({
  viewKey,
  projection,
  defaultCamera,
  apiRef,
  onCamera,
}: {
  viewKey: string;
  projection: Projection;
  defaultCamera: DefaultCamera;
  apiRef: React.MutableRefObject<CameraApi | null>;
  onCamera?: (state: CameraState) => void;
}) {
  const size = useThree((s) => s.size);
  const set = useThree((s) => s.set);
  const invalidate = useThree((s) => s.invalidate);
  const controlsRef = useRef<any>(null);
  const aliveRef = useRef(true);

  const initialRef = useRef<CameraState | null>(null);
  if (!initialRef.current) {
    initialRef.current = loadCamera(viewKey, makeDefaultCamera(defaultCamera, projection));
  }
  const stateRef = useRef<CameraState>(initialRef.current);
  const camsRef = useRef<{ persp: THREE.PerspectiveCamera; ortho: THREE.OrthographicCamera } | null>(null);
  if (!camsRef.current) {
    const aspect = Math.max(0.05, size.width / Math.max(1, size.height));
    const st = stateRef.current;
    camsRef.current = {
      persp: new THREE.PerspectiveCamera(st.fov, aspect, 0.05, 500),
      ortho: new THREE.OrthographicCamera(-1, 1, 1, -1, -1000, 1000),
    };
  }
  const active = projection === "perspective" ? camsRef.current.persp : camsRef.current.ortho;
  const activeRef = useRef(active);
  activeRef.current = active;
  const projectionRef = useRef(projection);
  projectionRef.current = projection;
  const sizeRef = useRef(size);
  sizeRef.current = size;
  const onCameraRef = useRef(onCamera);
  onCameraRef.current = onCamera;
  const defaultCameraRef = useRef(defaultCamera);
  defaultCameraRef.current = defaultCamera;
  const invalidateRef = useRef(invalidate);
  invalidateRef.current = invalidate;

  const syncFromActive = useCallback((persist: boolean) => {
    if (!aliveRef.current) return;
    const cam = activeRef.current;
    const ctl = controlsRef.current;
    const st = stateRef.current;
    st.position = [cam.position.x, cam.position.y, cam.position.z];
    if (ctl) st.target = [ctl.target.x, ctl.target.y, ctl.target.z];
    if ((cam as THREE.OrthographicCamera).isOrthographicCamera) st.zoom = (cam as THREE.OrthographicCamera).zoom;
    st.projection = projectionRef.current;
    if (persist) saveCamera(viewKey, st);
    onCameraRef.current?.(copyState(st));
    invalidateRef.current();
  }, [viewKey]);

  const handleControlsChange = useCallback(() => {
    syncFromActive(true);
  }, [syncFromActive]);

  const commitPose = useCallback((patch: Partial<CameraState>) => {
    const st = stateRef.current;
    if (patch.position) st.position = [patch.position[0], patch.position[1], patch.position[2]];
    if (patch.target) st.target = [patch.target[0], patch.target[1], patch.target[2]];
    if (patch.zoom !== undefined) st.zoom = patch.zoom;
    if (patch.orthoHeight !== undefined) st.orthoHeight = patch.orthoHeight;
    if (patch.fov !== undefined) st.fov = patch.fov;
    st.projection = projectionRef.current;
    const cam = activeRef.current;
    applyCameraToObject(cam, st, sizeRef.current.width, sizeRef.current.height);
    const ctl = controlsRef.current;
    if (ctl) {
      ctl.target.set(st.target[0], st.target[1], st.target[2]);
      ctl.update();
    }
    saveCamera(viewKey, st);
    onCameraRef.current?.(copyState(st));
    invalidateRef.current();
  }, [viewKey]);

  // Mount / projection switch: apply saved pose to the active camera.
  useLayoutEffect(() => {
    const st = stateRef.current;
    if (st.projection !== projection) {
      if (projection === "orthographic") {
        const dx = st.position[0] - st.target[0];
        const dy = st.position[1] - st.target[1];
        const dz = st.position[2] - st.target[2];
        const dist = Math.max(0.25, Math.sqrt(dx * dx + dy * dy + dz * dz));
        st.orthoHeight = Math.max(0.5, 2 * dist * Math.tan((st.fov * Math.PI) / 360));
        st.zoom = 1;
      } else {
        st.zoom = 1;
      }
      st.projection = projection;
      saveCamera(viewKey, st);
    }
    const cam = activeRef.current;
    applyCameraToObject(cam, st, sizeRef.current.width, sizeRef.current.height);
    set({ camera: cam });
    const ctl = controlsRef.current;
    if (ctl) {
      ctl.target.set(st.target[0], st.target[1], st.target[2]);
      ctl.update();
    }
    onCameraRef.current?.(copyState(st));
    invalidateRef.current();
  }, [projection, set, viewKey]);

  // Re-apply the stored ortho frustum / perspective aspect on resize without moving the camera.
  useLayoutEffect(() => {
    const st = stateRef.current;
    const cam = activeRef.current;
    const aspect = Math.max(0.05, size.width / Math.max(1, size.height));
    if ((cam as THREE.PerspectiveCamera).isPerspectiveCamera) {
      (cam as THREE.PerspectiveCamera).aspect = aspect;
    } else {
      const o = cam as THREE.OrthographicCamera;
      const h = Math.max(0.05, st.orthoHeight);
      o.left = (-h * aspect) / 2;
      o.right = (h * aspect) / 2;
      o.top = h / 2;
      o.bottom = -h / 2;
    }
    cam.updateProjectionMatrix();
    invalidateRef.current();
  }, [size.width, size.height]);

  // Re-attach controls target after the OrbitControls instance remounts.
  useEffect(() => {
    const ctl = controlsRef.current;
    const st = stateRef.current;
    if (!ctl) return;
    ctl.target.set(st.target[0], st.target[1], st.target[2]);
    ctl.enabled = true;
    ctl.enableDamping = false;
    ctl.autoRotate = false;
    ctl.minDistance = 0.05;
    ctl.maxDistance = 1000;
    ctl.update();
  }, [projection]);

  useEffect(() => {
    aliveRef.current = true;
    const api: CameraApi = {
      orbit(dx: number, dy: number) {
        const st = stateRef.current;
        const target = new THREE.Vector3(st.target[0], st.target[1], st.target[2]);
        const offset = new THREE.Vector3(st.position[0], st.position[1], st.position[2]).sub(target);
        if (offset.lengthSq() < 1e-9) offset.set(0, 0, 1);
        const sph = new THREE.Spherical().setFromVector3(offset);
        sph.theta += dx;
        sph.phi = THREE.MathUtils.clamp(sph.phi + dy, 0.08, Math.PI - 0.08);
        offset.setFromSpherical(sph);
        const pos = target.clone().add(offset);
        commitPose({ position: [pos.x, pos.y, pos.z] });
      },
      pan(dx: number, dy: number) {
        const st = stateRef.current;
        const cam = activeRef.current;
        cam.updateMatrixWorld();
        const right = new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 0).normalize();
        const up = new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 1).normalize();
        const dist = new THREE.Vector3(st.position[0], st.position[1], st.position[2])
          .sub(new THREE.Vector3(st.target[0], st.target[1], st.target[2])).length();
        const scale = (cam as THREE.OrthographicCamera).isOrthographicCamera
          ? (st.orthoHeight / Math.max(0.05, st.zoom)) * 0.08
          : Math.max(0.2, dist) * 0.08;
        const delta = right.multiplyScalar(dx * scale).add(up.multiplyScalar(dy * scale));
        commitPose({
          position: [st.position[0] + delta.x, st.position[1] + delta.y, st.position[2] + delta.z],
          target: [st.target[0] + delta.x, st.target[1] + delta.y, st.target[2] + delta.z],
        });
      },
      zoom(factor: number) {
        const st = stateRef.current;
        const cam = activeRef.current;
        if ((cam as THREE.OrthographicCamera).isOrthographicCamera) {
          const z = THREE.MathUtils.clamp(st.zoom * factor, 0.03, 500);
          commitPose({ zoom: z });
          return;
        }
        const target = new THREE.Vector3(st.target[0], st.target[1], st.target[2]);
        const offset = new THREE.Vector3(st.position[0], st.position[1], st.position[2]).sub(target);
        const len = offset.length();
        const nextLen = THREE.MathUtils.clamp(len * factor, 0.2, 500);
        if (len > 1e-6) offset.multiplyScalar(nextLen / len);
        const pos = target.add(offset);
        commitPose({ position: [pos.x, pos.y, pos.z] });
      },
      focusPoint(point: [number, number, number]) {
        const st = stateRef.current;
        const target = new THREE.Vector3(st.target[0], st.target[1], st.target[2]);
        const pos = new THREE.Vector3(st.position[0], st.position[1], st.position[2]);
        const offset = pos.clone().sub(target);
        const dist = Math.max(0.1, offset.length());
        const dir = offset.clone().multiplyScalar(1 / dist);
        const focus = new THREE.Vector3(point[0], point[1], point[2]);
        if ((activeRef.current as THREE.OrthographicCamera).isOrthographicCamera) {
          const nextPos = focus.clone().add(offset);
          commitPose({
            target: [focus.x, focus.y, focus.z],
            position: [nextPos.x, nextPos.y, nextPos.z],
            zoom: THREE.MathUtils.clamp(st.zoom * 1.35, 0.03, 500),
          });
        } else {
          const nextDist = THREE.MathUtils.clamp(dist * 0.6, 0.45, 120);
          const nextPos = focus.clone().add(dir.multiplyScalar(nextDist));
          commitPose({
            target: [focus.x, focus.y, focus.z],
            position: [nextPos.x, nextPos.y, nextPos.z],
          });
        }
      },
      reset() {
        const def = makeDefaultCamera(defaultCameraRef.current, projectionRef.current);
        commitPose({
          position: def.position,
          target: def.target,
          fov: def.fov,
          zoom: def.zoom,
          orthoHeight: def.orthoHeight,
        });
      },
      getCamera() {
        const st = stateRef.current;
        const cam = activeRef.current;
        const ctl = controlsRef.current;
        const isOrtho = (cam as THREE.OrthographicCamera).isOrthographicCamera;
        return copyState({
          projection: projectionRef.current,
          position: [cam.position.x, cam.position.y, cam.position.z],
          target: ctl ? [ctl.target.x, ctl.target.y, ctl.target.z] : [st.target[0], st.target[1], st.target[2]],
          fov: st.fov,
          zoom: isOrtho ? (cam as THREE.OrthographicCamera).zoom : st.zoom,
          orthoHeight: st.orthoHeight,
        });
      },
      applyCamera(next: CameraState) {
        stateRef.current = copyState(next);
        const st = stateRef.current;
        const cam = activeRef.current;
        applyCameraToObject(cam, st, sizeRef.current.width, sizeRef.current.height);
        const ctl = controlsRef.current;
        if (ctl) {
          ctl.target.set(st.target[0], st.target[1], st.target[2]);
          ctl.update();
        }
        saveCamera(viewKey, st);
        onCameraRef.current?.(copyState(st));
        invalidateRef.current();
      },
      invalidate() {
        invalidateRef.current();
      },
    };
    apiRef.current = api;
    return () => {
      aliveRef.current = false;
      if (apiRef.current === api) apiRef.current = null;
      saveCamera(viewKey, stateRef.current);
    };
  }, [viewKey, commitPose, apiRef]);

  return (
    <OrbitControls
      key={projection}
      ref={controlsRef}
      camera={active}
      enableDamping={false}
      enablePan
      enableZoom
      enableRotate
      autoRotate={false}
      makeDefault={false}
      onChange={handleControlsChange}
    />
  );
}
