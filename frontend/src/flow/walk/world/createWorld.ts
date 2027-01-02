import * as THREE from "three";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";
import { buildPose, gapFor, POSE_KEYS, type Pose, type PoseValues } from "./poses";
import { selectOwnList, WORLD_CELLS, worldGeometryKey, type WorldData } from "./worldData";

const AIR = 0.18;
const PIN_STEP = 0.19;
const BASE_FLOORS_PER_SECOND = 7;

export type WorldMode = "default" | "ride" | "map" | "layer" | "append";

export type WorldOptions = {
  still?: boolean;
  dark?: boolean;
  mode?: WorldMode;
  appendClimb?: boolean;
  initialPose?: number;
  initialLayer?: number;
  onContextLost?: () => void;
};

export type WorldHandle = {
  goTo: (index: number, layer?: number) => void;
  jump: (index: number, layer?: number) => void;
  updateData: (next: WorldData) => void;
  setTheme: (dark: boolean) => void;
  setStill: (still: boolean) => void;
  setAppendClimb: (climb: boolean) => void;
  dispose: () => void;
};

type InkKey = "token" | "spark" | "up" | "down" | "floor" | "calm" | "rail";

const LIGHT_INK: Record<InkKey, string> = {
  token: "#c2d0ea",
  spark: "#e8862a",
  up: "#2e7fe2",
  down: "#8fa2c2",
  floor: "#8ba6db",
  calm: "#a8b6cf",
  rail: "#9aa9c4",
};

const DARK_INK: Record<InkKey, string> = {
  token: "#7e96c7",
  spark: "#f0a44c",
  up: "#5ca0f2",
  down: "#566a8f",
  floor: "#93b4f0",
  calm: "#6f80a3",
  rail: "#4e5f80",
};

const clamp = (t: number) => Math.max(0, Math.min(1, t));
const ease = (t: number) => t * t * (3 - 2 * t);
const widthFor = (text: string) => 0.44 + 0.118 * Math.min(12, [...text].length);
const scaleList = (list: number[]) => {
  let max = 0;
  for (const v of list) if (Math.abs(v) > max) max = Math.abs(v);
  const top = max || 1;
  return list.map((v) => v / top);
};

export function createWorld(host: HTMLElement, initialData: WorldData, opts: WorldOptions = {}): WorldHandle {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "default" });
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
  host.append(renderer.domElement);

  const tagsEl = document.createElement("div");
  tagsEl.className = "ww-tags";
  tagsEl.setAttribute("aria-hidden", "true");
  host.append(tagsEl);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(35, 2, 0.1, 240);
  const sky = new THREE.HemisphereLight(0xffffff, 0xb8c6de, 1.9);
  const sun = new THREE.DirectionalLight(0xffffff, 1.65);
  sun.position.set(5, 13, 10);
  const rim = new THREE.DirectionalLight(0xdbe8ff, 0.55);
  rim.position.set(-7, 6, -9);
  scene.add(sky, sun, rim);

  const rowGroup = new THREE.Group();
  scene.add(rowGroup);
  const dynamicGroup = new THREE.Group();
  rowGroup.add(dynamicGroup);
  const floorGroup = new THREE.Group();
  scene.add(floorGroup);

  // Shared reusable geometries (disposed on unmount)
  // Thin round vertical pin for vector lists (0.05 across in both X and Z, never stacked boxes)
  const cellGeo = new THREE.CylinderGeometry(0.025, 0.025, 1, 10);
  // Sleek rounded prism for candidate chance bars (never bloated capsules)
  const barGeo = new RoundedBoxGeometry(1, 1, 1, 3, 0.14);
  const railGeo = new THREE.CylinderGeometry(0.008, 0.008, 1, 6);
  railGeo.rotateX(Math.PI / 2);
  const dropGeo = new THREE.SphereGeometry(1, 16, 12);
  const neuronGeo = new THREE.SphereGeometry(1, 10, 8);
  const thoughtGeo = new THREE.SphereGeometry(0.11, 16, 12);

  const mode: WorldMode = opts.mode ?? "default";
  let isDark = Boolean(opts.dark);
  let still = Boolean(opts.still);
  let appendGoal = opts.appendClimb ? 1 : 0;
  let appendT = appendGoal;
  let data = initialData;
  let dataSig = "";

  // Managed material factory so theme swaps are instant and disposal is exact.
  const mats: [THREE.MeshStandardMaterial, InkKey][] = [];
  const makeMat = (key: InkKey, extra: THREE.MeshStandardMaterialParameters = {}) => {
    const ink = isDark ? DARK_INK : LIGHT_INK;
    const m = new THREE.MeshStandardMaterial({
      color: ink[key],
      roughness: 0.44,
      metalness: 0.02,
      transparent: true,
      ...extra,
    });
    mats.push([m, key]);
    return m;
  };
  const baseMats = {
    up: makeMat("up", { roughness: 0.48 }),
    down: makeMat("down", { roughness: 0.54 }),
    own: makeMat("spark", { roughness: 0.44 }),
    floor: makeMat("floor", { depthWrite: false, roughness: 0.7 }),
    rail: makeMat("rail", { depthWrite: false, roughness: 0.8 }),
    thought: makeMat("spark", { roughness: 0.32 }),
    dots: makeMat("spark", { roughness: 0.38 }),
    chanceHot: makeMat("spark", { roughness: 0.38 }),
    chanceCalm: makeMat("calm", { roughness: 0.5 }),
    slot: makeMat("spark", { roughness: 0.5 }),
    next: makeMat("spark", { roughness: 0.36 }),
  };

  function applyTheme() {
    const ink = isDark ? DARK_INK : LIGHT_INK;
    for (const [m, k] of mats) m.color.set(ink[k]);
    sky.groundColor.set(isDark ? 0x1d2433 : 0xb8c6de);
    sky.intensity = isDark ? 1.55 : 1.9;
    sun.intensity = isDark ? 1.4 : 1.65;
  }

  // Per-data disposable resources & references
  let ownedGeos: THREE.BufferGeometry[] = [];
  let ownedMats: THREE.Material[] = [];
  let tagEls: HTMLSpanElement[] = [];

  function makeTag(text: string, kind: string): HTMLSpanElement {
    const el = document.createElement("span");
    el.textContent = text;
    el.className = kind;
    el.dir = "auto";
    tagsEl.append(el);
    tagEls.push(el);
    return el;
  }

  function clearDynamic() {
    for (const m of [othersUp, othersDown, ownBars, neuronMesh]) m?.dispose();
    othersUp = othersDown = ownBars = neuronMesh = null;
    dynamicGroup.clear();
    floorGroup.clear();
    for (const g of ownedGeos) g.dispose();
    for (const m of ownedMats) m.dispose();
    // Remove per-data materials from theme list while keeping baseMats
    const baseSet = new Set(mats.slice(0, Object.keys(baseMats).length).map(([m]) => m));
    for (let i = mats.length - 1; i >= 0; i--) {
      if (!baseSet.has(mats[i][0])) mats.splice(i, 1);
    }
    for (const el of tagEls) el.remove();
    ownedGeos = [];
    ownedMats = [];
    tagEls = [];
  }

  function trackGeo<T extends THREE.BufferGeometry>(g: T): T {
    ownedGeos.push(g);
    return g;
  }
  function trackMat(key: InkKey, extra: THREE.MeshStandardMaterialParameters = {}) {
    const m = makeMat(key, extra);
    ownedMats.push(m);
    return m;
  }

  // Scene state populated by rebuildScene()
  let lastIdx = 0;
  let totalW = 1;
  let widths: number[] = [];
  let middles: number[] = [];
  let nextAt = 0;
  let gap = 0.78;
  let tokenObjs: { mesh: THREE.Mesh; mat: THREE.MeshStandardMaterial; tag: HTMLSpanElement; asks: boolean; x: number }[] = [];
  let nextMesh: THREE.Mesh | null = null;
  let nextTag: HTMLSpanElement | null = null;
  let slotMesh: THREE.Mesh | null = null;
  let slotTag: HTMLSpanElement | null = null;
  let othersUp: THREE.InstancedMesh | null = null;
  let othersDown: THREE.InstancedMesh | null = null;
  let ownBars: THREE.InstancedMesh | null = null;
  let listRails: THREE.Mesh[] = [];
  let tokenLists: (number[] | null)[] = [];
  let wayScaled: (number[] | null)[] = [null, null, null, null];
  let floorMeshes: { mesh: THREE.Mesh; mat: THREE.MeshStandardMaterial }[] = [];
  let floorTag: HTMLSpanElement | null = null;
  let guessTag: HTMLSpanElement | null = null;
  let countTag: HTMLSpanElement | null = null;
  let looks: {
    path: THREE.CubicBezierCurve3;
    tube: THREE.Mesh;
    tubeMat: THREE.MeshStandardMaterial;
    drop: THREE.Mesh;
    dropMat: THREE.MeshStandardMaterial;
    dropRadius: number;
    share: number;
    tag: HTMLSpanElement | null;
    segs: number;
  }[] = [];
  let neuronMesh: THREE.InstancedMesh | null = null;
  let neuronSpots: { x: number; y: number; z: number; r: number; d: number }[] = [];
  let thoughtMesh: THREE.Mesh | null = null;
  let chanceObjs: {
    mesh: THREE.Mesh;
    mat: THREE.MeshStandardMaterial;
    p: number;
    x: number;
    tag: HTMLSpanElement;
    valTag: HTMLSpanElement;
  }[] = [];
  let chanceRail: THREE.Mesh | null = null;
  // Single reusable arc showing the strongest look of the active floor in `ride` mode (`every-layer`).
  let rideSlot = -999;
  let rideArc: {
    path: THREE.CubicBezierCurve3;
    tube: THREE.Mesh;
    tubeMat: THREE.MeshStandardMaterial;
    drop: THREE.Mesh;
    dropMat: THREE.MeshStandardMaterial;
    tag: HTMLSpanElement;
    share: number;
  } | null = null;

  function clearRideArc() {
    if (!rideArc) return;
    dynamicGroup.remove(rideArc.tube, rideArc.drop);
    rideArc.tube.geometry.dispose();
    rideArc.tubeMat.dispose();
    rideArc.dropMat.dispose();
    rideArc.tag.remove();
    rideArc = null;
    rideSlot = -999;
  }

  function updateRideArc(slot: number) {
    if (mode !== "ride" || slot === rideSlot) return;
    clearRideArc();
    rideSlot = slot;
    const entry = slot >= 0 ? data.layerLooks?.[slot] ?? null : null;
    if (!entry || entry.from < 0 || entry.from >= tokenObjs.length || entry.from === lastIdx) return;
    const fromX = tokenObjs[entry.from].x;
    const toX = tokenObjs[lastIdx]?.x ?? 0;
    const a = new THREE.Vector3(fromX, 0.2, 0);
    const b = new THREE.Vector3(toX, 0.2, 0);
    const span = Math.abs(lastIdx - entry.from);
    const lift = 0.65 + Math.min(1.35, span * 0.16);
    const path = new THREE.CubicBezierCurve3(
      a,
      new THREE.Vector3(a.x + 0.24, lift, 0.14),
      new THREE.Vector3(b.x - 0.24, lift, 0.14),
      b,
    );
    const radius = 0.016 + 0.095 * entry.share;
    const ink = isDark ? DARK_INK.spark : LIGHT_INK.spark;
    const tubeMat = new THREE.MeshStandardMaterial({ color: ink, roughness: 0.34, transparent: true, opacity: 0.42 + 0.48 * entry.share });
    const dropMat = new THREE.MeshStandardMaterial({ color: ink, roughness: 0.28, transparent: true, opacity: 0.92 });
    const tube = new THREE.Mesh(new THREE.TubeGeometry(path, 40, radius, 8), tubeMat);
    const drop = new THREE.Mesh(dropGeo, dropMat);
    const tag = makeTag(`${Math.round(entry.share * 100)}%`, "ww-share");
    dynamicGroup.add(tube, drop);
    rideArc = { path, tube, tubeMat, drop, dropMat, tag, share: entry.share };
  }

  function floorHeight(s: number): number {
    return s < 0 ? (s + 1) * 1.4 : 1.4 + s * gap;
  }

  function poseFor(index: number, layer?: number): Pose {
    gap = gapFor(data.layers);
    const basePose = buildPose(index, {
      layers: data.layers,
      focusSlot: data.focusSlot,
      layer,
      hasAttention: data.hasAttention,
    });
    if (mode === "layer" && index === 4) {
      const top = Math.max(0, data.layers - 1);
      const focus = Math.max(0, Math.min(top, layer ?? data.focusSlot));
      return { ...basePose, row: focus, floors: data.hasAttention ? 1 : 0, follow: 1, cam: [8.8, 2.25, 10.6], look: [0, 0.15, 0] };
    }
    if (mode === "map" && index === 4 && data.hasAttention && data.layers > 0) {
      const topY = floorHeight(Math.max(0, data.layers - 1)) + 3.2;
      const midY = topY * 0.50;
      const dist = Math.max(14.0, Math.min(34, 11.8 + topY * 1.08));
      return { ...basePose, row: -1, floors: 1, chances: 1, guess: 0, follow: 0, cam: [13.5, midY + 3.4, dist], look: [0, midY, 0] };
    }
    return basePose;
  }

  function rebuildScene() {
    clearRideArc();
    clearDynamic();
    const toks = data.tokens;
    const n = Math.max(1, toks.length);
    lastIdx = toks.findIndex((t) => t.asks);
    if (lastIdx < 0) lastIdx = toks.length - 1;
    gap = gapFor(data.layers);

    widths = toks.map((t) => widthFor(t.text));
    totalW = widths.reduce((a, b) => a + b + AIR, -AIR);
    if (totalW < 1) totalW = 1;
    middles = widths.map((w, i) => {
      let sum = 0;
      for (let j = 0; j < i; j++) sum += widths[j] + AIR;
      return sum + w / 2 - totalW / 2;
    });
    const xOf = (i: number) => middles[i] ?? 0;
    const lastX = xOf(lastIdx);

    // Token tiles (sleeker pebbles)
    tokenObjs = toks.map((t, i) => {
      const geo = trackGeo(new RoundedBoxGeometry(widths[i], 0.3, 0.56, 4, 0.12));
      const m = trackMat(i === lastIdx ? "spark" : "token", { roughness: 0.4 });
      const mesh = new THREE.Mesh(geo, m);
      dynamicGroup.add(mesh);
      return { mesh, mat: m, tag: makeTag(t.text, i === lastIdx ? "ww-own" : "ww-tile"), asks: i === lastIdx, x: xOf(i) };
    });

    const pickedText = data.picked?.text ?? "";
    const nextW = widthFor(pickedText || "next");
    const nextGap = mode === "append" ? AIR + 0.38 : AIR;
    nextAt = lastX + (widths[lastIdx] ?? 0.5) / 2 + nextGap + nextW / 2;
    nextMesh = new THREE.Mesh(trackGeo(new RoundedBoxGeometry(nextW, 0.3, 0.56, 4, 0.12)), baseMats.next);
    dynamicGroup.add(nextMesh);
    nextTag = pickedText ? makeTag(pickedText, "ww-own") : null;

    const slotW = widthFor("next?");
    slotMesh = new THREE.Mesh(trackGeo(new RoundedBoxGeometry(slotW, 0.3, 0.56, 4, 0.12)), baseMats.slot);
    dynamicGroup.add(slotMesh);
    slotTag = makeTag("next?", "ww-own");

    // Delicate vertical pins behind each token (lists of numbers)
    tokenLists = toks.map((t) => (t.list ? scaleList(t.list) : null));
    const otherCount = (n - 1) * WORLD_CELLS;
    if (otherCount > 0) {
      othersUp = new THREE.InstancedMesh(cellGeo, baseMats.up, otherCount);
      othersDown = new THREE.InstancedMesh(cellGeo, baseMats.down, otherCount);
      othersUp.frustumCulled = othersDown.frustumCulled = false;
      dynamicGroup.add(othersUp, othersDown);
    } else {
      othersUp = null;
      othersDown = null;
    }
    ownBars = new THREE.InstancedMesh(cellGeo, baseMats.own, WORLD_CELLS);
    ownBars.frustumCulled = false;
    dynamicGroup.add(ownBars);

    // Subtle hairline axis rails under each token's list
    const railLen = WORLD_CELLS * PIN_STEP;
    listRails = toks.map((_, i) => {
      const mesh = new THREE.Mesh(railGeo, baseMats.rail);
      mesh.scale.set(1, 1, railLen);
      mesh.position.set(xOf(i), 0, -0.46 - railLen / 2);
      dynamicGroup.add(mesh);
      return mesh;
    });

    // Last token's list along the opened layer (shared scale across pre/mid/post)
    const { before, mid, after, end } = data.way;
    const trio = [before, mid, after].filter((l): l is number[] => l !== null);
    let top3 = 0;
    for (const l of trio) for (const v of l) if (Math.abs(v) > top3) top3 = Math.abs(v);
    const scale3 = top3 || 1;
    wayScaled = [
      before ? before.map((v) => v / scale3) : null,
      mid ? mid.map((v) => v / scale3) : null,
      after ? after.map((v) => v / scale3) : null,
      end ? scaleList(end) : null,
    ];

    // Translucent glass floors (generous width/depth so the tower reads as a calm architectural stack)
    const fShape = trackGeo(new RoundedBoxGeometry(totalW + 2.6, 0.032, 4.0, 2, 0.016));
    floorMeshes = Array.from({ length: data.layers }, (_, s) => {
      const m = trackMat("floor", { depthWrite: false, roughness: 0.72 });
      const mesh = new THREE.Mesh(fShape, m);
      mesh.position.y = floorHeight(s) - 0.22;
      floorGroup.add(mesh);
      return { mesh, mat: m };
    });
    floorTag = makeTag("", "ww-floor");
    guessTag = makeTag("", "ww-guess");
    countTag = data.countLabel ? makeTag(`${data.countLabel} tokens`, "ww-count") : null;

    // Attention arcs (sleek tubes + soft travelling drop)
    const from = new THREE.Vector3(lastX, 0.19, 0);
    looks = [];
    if (data.hasAttention) {
      const segs = 48;
      for (let i = 0; i < toks.length; i++) {
        if (i === lastIdx) continue;
        const share = toks[i].share;
        if (share === null || share <= 0.0005) continue;
        const a = new THREE.Vector3(xOf(i), 0.19, 0);
        const span = Math.abs(lastIdx - i);
        const lift = 0.8 + Math.min(2.6, span * 0.28);
        const path = new THREE.CubicBezierCurve3(
          a,
          new THREE.Vector3(a.x + 0.28, lift, 0.12),
          new THREE.Vector3(from.x - 0.28, lift, 0.12),
          from,
        );
        const radius = 0.008 + 0.105 * share;
        const tubeGeo = trackGeo(new THREE.TubeGeometry(path, segs, radius, 8));
        const tubeMat = trackMat("spark", { roughness: 0.36 });
        const tube = new THREE.Mesh(tubeGeo, tubeMat);
        const dropRadius = 0.055 + 0.12 * Math.sqrt(share);
        const dropMat = trackMat("spark", { roughness: 0.28 });
        const drop = new THREE.Mesh(dropGeo, dropMat);
        dynamicGroup.add(tube, drop);
        looks.push({
          path,
          tube,
          tubeMat,
          drop,
          dropMat,
          dropRadius,
          share,
          tag: share >= 0.08 ? makeTag(`${Math.round(share * 100)}%`, "ww-share") : null,
          segs,
        });
      }
    }

    // Neurons phyllotaxis cloud (left out when unavailable, e.g., MoE)
    neuronSpots = [];
    if (data.neurons && data.neurons.values.length > 0) {
      const vals = data.neurons.values;
      const peak = data.neurons.peak || 1;
      neuronMesh = new THREE.InstancedMesh(neuronGeo, baseMats.dots, vals.length);
      neuronMesh.frustumCulled = false;
      dynamicGroup.add(neuronMesh);
      const nCount = vals.length;
      for (let i = 0; i < nCount; i++) {
        const r = 1.65 * Math.sqrt((i + 0.5) / nCount);
        const ang = i * 2.39996;
        const strength = Math.abs(vals[i]) / peak;
        neuronSpots.push({
          x: lastX + Math.cos(ang) * r * 1.25,
          y: 2.2 + Math.sin(ang) * r * 0.68,
          z: -0.85 + Math.sin(ang) * 0.28,
          r: 0.014 + 0.125 * Math.pow(strength, 0.85),
          d: r,
        });
      }
      thoughtMesh = new THREE.Mesh(thoughtGeo, baseMats.thought);
      dynamicGroup.add(thoughtMesh);
    } else {
      neuronMesh = null;
      thoughtMesh = null;
    }

    // Candidate chance columns (sleek vertical pillars + quiet baseline rail)
    const mapSpan = data.top.length > 0 ? (data.top.length - 1) * 1.05 : 0;
    chanceObjs = data.top.map((c, i) => {
      const mat = trackMat(i === 0 ? "spark" : "calm", { roughness: i === 0 ? 0.34 : 0.48 });
      const mesh = new THREE.Mesh(barGeo, mat);
      (mode === "map" ? floorGroup : dynamicGroup).add(mesh);
      return {
        mesh,
        mat,
        p: c.p,
        x: mode === "map" ? -mapSpan / 2 + i * 1.05 : lastX + 1.75 + i * 0.92,
        tag: makeTag(c.text, i === 0 ? "ww-cand ww-cand-top" : "ww-cand"),
        valTag: makeTag(`${Math.round(c.p * 100)}%`, i === 0 ? "ww-share" : "ww-dim"),
      };
    });
    if (chanceObjs.length > 0) {
      const span = chanceObjs[chanceObjs.length - 1].x - chanceObjs[0].x + 0.9;
      chanceRail = new THREE.Mesh(trackGeo(new RoundedBoxGeometry(span, 0.02, 0.24, 1, 0.01)), baseMats.rail);
      chanceRail.position.set((chanceObjs[0].x + chanceObjs[chanceObjs.length - 1].x) / 2, -0.17, 0);
      (mode === "map" ? floorGroup : dynamicGroup).add(chanceRail);
    } else {
      chanceRail = null;
    }

    dataSig = worldGeometryKey(data);
  }

  // ------------------------------------------------------------ animation & camera state
  let poseIdx = opts.initialPose ?? 0;
  let poseLayer = opts.initialLayer;
  let goal: Pose = poseFor(poseIdx, poseLayer);
  const now: PoseValues & { cam: THREE.Vector3; look: THREE.Vector3 } = {
    ...goal,
    cam: new THREE.Vector3(...goal.cam),
    look: new THREE.Vector3(...goal.look),
  };

  let floorSpeed = BASE_FLOORS_PER_SECOND;
  let clock = 0;
  let orbitYaw = 0;
  let orbitPitch = 0;
  let targetYaw = 0;
  let targetPitch = 0;
  let W = 1;
  let H = 1;
  let onScreen = true;
  let disposed = false;

  const tmpMat = new THREE.Matrix4();
  const eye = new THREE.Vector3();
  const aim = new THREE.Vector3();
  const offset = new THREE.Vector3();
  const proj = new THREE.Vector3();
  let placed: [number, number, number, number][] = [];

  function pin(el: HTMLSpanElement | null, px: number, py: number, pz: number, show: number, inRow = true, dy = 0) {
    if (!el) return;
    if (show < 0.22) {
      el.style.opacity = "0";
      return;
    }
    proj.set(px, py + (inRow ? rowGroup.position.y : 0), pz).project(camera);
    let sx = (proj.x / 2 + 0.5) * W;
    const sy = (-proj.y / 2 + 0.5) * H + dy;
    const cached = el.dataset.w && el.dataset.s === el.textContent ? Number(el.dataset.w) : 0;
    const tw = cached > 0 ? cached : el.offsetWidth || 16;
    if (!cached) {
      el.dataset.w = String(tw);
      el.dataset.s = el.textContent ?? "";
    }
    if (el.classList.contains("ww-guess") && W > tw + 12) {
      sx = Math.max(tw / 2 + 6, Math.min(W - tw / 2 - 6, sx));
    }
    const isTile = el.classList.contains("ww-tile") || el.classList.contains("ww-own");
    const th = el.classList.contains("ww-floor") || el.classList.contains("ww-guess") ? 22 : isTile ? 14 : 16;
    const padX = isTile ? 2 : 3;
    const box: [number, number, number, number] = [sx - tw / 2 - padX, sy - th / 2 - 1, sx + tw / 2 + padX, sy + th / 2 + 1];
    const fits = proj.z < 1 && box[0] >= 2 && box[2] <= W - 2 && box[1] >= 2 && box[3] <= H - 2;
    const clear = fits && !placed.some((p) => box[0] < p[2] && box[2] > p[0] && box[1] < p[3] && box[3] > p[1]);
    if (clear) placed.push(box);
    el.style.opacity = clear ? String(Math.min(1, show)) : "0";
    el.style.transform = `translate(${sx.toFixed(1)}px,${sy.toFixed(1)}px) translate(-50%,-50%)`;
  }

  function setBar(mesh: THREE.InstancedMesh, k: number, px: number, v: number, c: number, open: number) {
    if (open <= 0.002) {
      tmpMat.makeScale(0, 0, 0);
      mesh.setMatrixAt(k, tmpMat);
      return;
    }
    const h = Math.max(0.016, Math.abs(v) * 0.92) * open;
    // Thin round pins (~0.05 across in X and Z) with generous open air between them.
    tmpMat.makeScale(open, Math.max(1e-4, h), open);
    tmpMat.setPosition(px, (v >= 0 ? h : -h) / 2, -0.46 - c * PIN_STEP * open);
    mesh.setMatrixAt(k, tmpMat);
  }

  function stepSim(dt: number) {
    const snap = still || dt === Infinity;
    const k = snap ? 1 : 1 - Math.exp(-dt * 4.2);
    const kRow = snap ? 1 : mode === "ride" ? 1 - Math.exp(-dt * 11) : k;
    for (const key of POSE_KEYS) {
      let d = (goal[key] - now[key]) * (key === "row" ? kRow : k);
      if (key === "row" && !snap) {
        d = Math.max(-floorSpeed * dt, Math.min(floorSpeed * dt, d));
      }
      now[key] += d;
    }
    now.cam.lerp(eye.set(...goal.cam), k);
    now.look.lerp(aim.set(...goal.look), k);
    const ok = snap ? 1 : 1 - Math.exp(-dt * 6);
    orbitYaw += (targetYaw - orbitYaw) * ok;
    orbitPitch += (targetPitch - orbitPitch) * ok;
    const ak = snap ? 1 : 1 - Math.exp(-dt * 2.8);
    appendT += (appendGoal - appendT) * ak;
  }

  function draw() {
    rowGroup.position.y = mode === "append" ? 0 : floorHeight(now.row);
    const base = now.follow * rowGroup.position.y;
    const aspect = Math.max(0.45, W / H);
    const isPortrait = aspect < 1.05 || W < 560;
    const isLowWide = H <= 265 && aspect > 2.2;
    const isRowFocus = now.others > 0.5 && now.floors < 0.4 && now.chances < 0.4;
    const isJoinFocus = now.joined > 0.35;
    let back = aspect < 1.85 ? Math.min(2.75, 1.85 / aspect) : 1;
    if (isLowWide && (isRowFocus || isJoinFocus)) {
      back = Math.min(back, 0.72);
    }

    aim.copy(now.look);
    aim.y += base;
    if (mode === "append" && appendT > 0.005) {
      const climbEase = ease(appendT);
      aim.y += 1.05 * climbEase;
      back *= 1 + 0.24 * climbEase;
    }
    if (mode === "ride") {
      // Reserve headroom above the row so the arc, its percentage, and the guess chip all stay inside the band.
      const ridePeak = rideArc ? rideArc.path.getPoint(0.5, proj).y : 0.9;
      aim.y += isPortrait ? Math.max(0.45, ridePeak * 0.42) : Math.max(0.28, ridePeak * 0.28);
      if (isPortrait) {
        const rideLeft = (tokenObjs[0]?.x ?? 0) - (widths[0] ?? 0.5) / 2 - 0.3;
        const rideRight = (tokenObjs[lastIdx]?.x ?? 0) + (widths[lastIdx] ?? 0.5) / 2 + 0.45;
        aim.x = (rideLeft + rideRight) / 2;
        back = Math.max(back, Math.min(2.85, (ridePeak + 2.35) / 3.05));
      } else {
        back = Math.max(back, Math.min(2.35, (ridePeak + 2.15) / 3.45));
      }
    } else if (isPortrait) {
      if (mode === "map" && now.floors > 0.6) {
        back = Math.min(2.2, 1.88 / Math.max(0.58, aspect));
      } else if (now.chances > 0.4 && mode !== "map" && chanceObjs.length > 0 && tokenObjs.length === 1) {
        // Fit the single token and its chance bars cleanly without pulling back on multi-token rows.
        const leftX = (tokenObjs[lastIdx]?.x ?? 0) - (widths[lastIdx] ?? 0.5) / 2 - 0.35;
        const rightX = (chanceObjs[chanceObjs.length - 1]?.x ?? nextAt) + 0.45;
        aim.x = (leftX + rightX) / 2;
        const span = rightX - leftX;
        back = isLowWide
          ? Math.max(0.85, Math.min(1.6, span / 4.2))
          : Math.min(2.1, Math.max(1.25 / Math.max(0.58, aspect), span / 3.1));
      } else if (now.guess > 0.5 && now.floors < 0.2 && now.arcs < 0.1) {
        aim.y -= 0.12;
        back = Math.min(2.15, 1.72 / Math.max(0.58, aspect));
      } else if (mode === "layer") {
        const lx = tokenObjs[lastIdx]?.x ?? 0;
        aim.x = lx - 1.15;
        back = Math.min(1.9, Math.max(1.15, 1.38 / Math.max(0.58, aspect)));
      } else if (now.neurons > 0.3 && H <= 220) {
        aim.x = (tokenObjs[lastIdx]?.x ?? 0) - 0.35;
        aim.y += 0.04;
        back = Math.min(2.85, 2.25 / Math.max(0.58, aspect));
      } else if (now.neurons > 0.3) {
        // Tall portrait picture (short walk stop 8): keep the neuron cloud and token large as in s09.
        aim.x = (tokenObjs[lastIdx]?.x ?? 0) - 0.35;
        aim.y += 0.36;
        back = Math.min(1.65, 1.38 / Math.max(0.58, aspect));
      } else if (now.arcs > 0.2 && tokenObjs.length > 1) {
        // Always keep the most looked-at token AND the last token in view with the full arc between them.
        let bestI = 0;
        let bestShare = -1;
        for (let i = 0; i < data.tokens.length; i++) {
          if (i === lastIdx) continue;
          const sh = data.tokens[i]?.share ?? -1;
          if (sh > bestShare) { bestShare = sh; bestI = i; }
        }
        const aTok = tokenObjs[bestI];
        const bTok = tokenObjs[lastIdx];
        const minX = (aTok?.x ?? 0) - (widths[bestI] ?? 0.5) / 2 - 0.35;
        const maxX = (bTok?.x ?? 0) + (widths[lastIdx] ?? 0.5) / 2 + 0.35;
        aim.x = (minX + maxX) / 2;
        const span = Math.max(4.4, maxX - minX);
        const div = H <= 180 ? 5.2 : 4.2;
        back = Math.min(2.1, Math.max(0.95, span / div));
      } else if (isRowFocus || isJoinFocus) {
        // Frame the last ~4-6 tokens close enough that every tile in view keeps its word >= 11 px.
        back = Math.min(1.38, Math.max(0.95, 0.88 / Math.max(0.58, aspect)));
        const lx = tokenObjs[lastIdx]?.x ?? 0;
        const lw = widths[lastIdx] ?? 0.5;
        const rightEdge = now.slot > 0.3
          ? lx * (0.9 + 0.1 * now.split) + lw / 2 + AIR + widthFor("next?")
          : isJoinFocus
            ? nextAt + widthFor(data.picked?.text ?? "next") / 2
            : lx + lw / 2;
        const desiredAimX = rightEdge - 2.05;
        if (totalW > 4.2) {
          aim.x = Math.max(aim.x, desiredAimX);
        } else {
          aim.x = (rightEdge + (middles[0] ?? 0) - (widths[0] ?? 0.5) / 2) / 2;
        }
      } else if (now.floors > 0.6) {
        back = Math.min(1.9, 1.32 / Math.max(0.58, aspect));
      } else {
        back = Math.min(1.85, 1.25 / Math.max(0.58, aspect));
      }
    }
    offset.copy(now.cam).sub(now.look).multiplyScalar(back);
    if (Math.abs(orbitYaw) > 1e-4 || Math.abs(orbitPitch) > 1e-4) {
      const spherical = new THREE.Spherical().setFromVector3(offset);
      spherical.theta += orbitYaw;
      spherical.phi = Math.max(0.25, Math.min(Math.PI / 2 - 0.05, spherical.phi + orbitPitch));
      offset.setFromSpherical(spherical);
    }
    eye.copy(aim).add(offset);
    camera.position.copy(eye);
    camera.lookAt(aim);
    camera.updateMatrixWorld();

    placed = [];
    const s = data.layers > 0 ? Math.max(-1, Math.min(data.layers - 1, Math.round(now.row))) : -1;
    // In `ride` mode (`every-layer`), drive tags/guess/arc from the active heading slot so they never lag behind.
    const shownSlot = mode === "ride" && poseLayer !== undefined
      ? Math.max(0, Math.min(Math.max(0, data.layers - 1), poseLayer))
      : s;
    if (mode === "ride") updateRideArc(shownSlot);
    const gEntry = data.guesses[Math.max(0, Math.min(data.guesses.length - 1, shownSlot + 1))];
    if (guessTag && gEntry) {
      const pText = `${Math.round(gEntry.p * 100)}%`;
      const isAlonePose = now.guess > 0.5 && now.floors < 0.2 && now.arcs < 0.1;
      const underLast = mode === "ride" || now.arcs > 0.1;
      // Hide immediately when leaving guess poses for candidate bars so no stale chip flashes behind them.
      const showGuess = goal.guess < 0.05 || now.chances > 0.08 ? 0 : now.guess;
      guessTag.textContent = `${shownSlot < 0 ? "Guess now" : "Guess here"}: ${gEntry.chip ?? gEntry.text} · ${pText}`;
      const gY = isAlonePose ? 1.18 : mode === "ride" ? -0.34 : underLast ? -0.42 : 0.95;
      // On narrow ride bands, drop the guess chip below the floor tag so long guesses like "a line break" never collide.
      const gDy = isAlonePose ? -28 : mode === "ride" ? (isPortrait ? 34 : 10) : underLast ? 12 : now.floors > 0.55 ? -14 : 0;
      pin(guessTag, tokenObjs[lastIdx]?.x ?? 0, gY, isAlonePose ? 0.1 : 0.25, showGuess, true, gDy);
    }
    if (floorTag) {
      const climbing = mode !== "ride" && Math.abs(now.row - goal.row) > 0.45;
      floorTag.textContent = shownSlot < 0 ? "Before any layer" : `Layer ${data.layerLabels[shownSlot] ?? shownSlot}`;
      pin(floorTag, -totalW / 2 - 0.1, -0.35, 1.5, now.floors > 0.55 && !climbing ? 1 : 0, true, 22);
    }
    if (countTag) {
      const showCount = now.split > 0.5 && now.others > 0.7 && now.floors < 0.2 && now.arcs < 0.2 ? 0.85 : 0;
      pin(countTag, isPortrait ? aim.x : 0, -0.62, 0.2, showCount, true, 10);
    }

    const dist = camera.position.distanceTo(aim);
    const near = dist < (W < 560 ? 28 : 20) || (now.arcs > 0.2 && isLowWide);
    // Lift labels slightly toward the top face only in the top-down list view (never float them above tiles on the tower).
    const pitchLift = now.lists > 0.2 ? clamp((eye.y - aim.y) / 6) * clamp(now.lists) : 0;
    const labelY = 0.01 + pitchLift * 0.11;
    const labelZ = 0.30 * (1 - pitchLift * 0.72);

    // Position picked token & candidate tags BEFORE general token labels so picked word wins on 390px.
    const appendClimbY = mode === "append" ? Math.min(2.8, floorHeight(Math.max(0, data.layers - 1)) * 0.45) * ease(appendT) : 0;
    if (nextMesh) {
      const topX = chanceObjs[0]?.x ?? nextAt;
      const topH = (chanceObjs[0]?.p ?? 0) * 2.65 + 0.65;
      const go = ease(clamp(now.joined));
      nextMesh.position.set(topX + (nextAt - topX) * go, topH * (1 - go) * now.pick, 0);
      // In `append` mode, the waiting candidate is not added yet — draw it clearly translucent and apart.
      baseMats.next.opacity = mode === "append" ? now.pick * 0.36 : now.pick;
      nextMesh.visible = now.pick > 0.02;
      if (nextTag) pin(nextTag, nextMesh.position.x, nextMesh.position.y + 0.01, 0.29, now.pick > 0.55 ? (mode === "append" ? 0.85 : 1) : 0);
    }

    // Draw slot tag ("next?") before general token labels so pose 1 never drops it on 390px.
    if (slotMesh) {
      const lx = tokenObjs[lastIdx]?.x ?? 0;
      const lw = widths[lastIdx] ?? 0.5;
      slotMesh.position.set(lx * 0.9 + lw / 2 + AIR + widthFor("next?") / 2, 0, 0);
      baseMats.slot.opacity = now.slot * 0.34;
      slotMesh.visible = now.slot > 0.02;
      pin(slotTag, slotMesh.position.x, 0.01, 0.29, now.slot);
    }

    // Draw tokens (in `append` mode while climbing, ONLY the newly added last token climbs through floors)
    for (let i = 0; i < tokenObjs.length; i++) {
      const t = tokenObjs[i];
      const show = t.asks ? 1 : now.others;
      const px = t.x * (0.9 + 0.1 * now.split);
      t.mesh.position.set(px, t.asks ? appendClimbY : 0, 0);
      t.mat.opacity = show;
      t.mesh.visible = show > 0.02;
    }
    const labelOrder = tokenObjs.map((t, i) => ({ t, i, score: t.asks ? 999 : now.arcs > 0.2 ? (data.tokens[i]?.share ?? 0) : 0 }))
      .sort((a, b) => b.score - a.score || b.i - a.i);
    // All-or-last rule on towers and low wide frames: never render a patchy row with blanks between words.
    const strictAllOrLast = (now.floors > 0.45 && now.arcs < 0.2) || (isLowWide && now.lists < 0.2);
    if (now.arcs > 0.2 && isLowWide && tokenObjs.length > 1) {
      // On a low wide arc band (e.g. `level` at 390 px), always place the word the thick arc comes from below the row.
      let bestI = 0;
      let bestShare = -1;
      for (let i = 0; i < data.tokens.length; i++) {
        if (i === lastIdx) continue;
        const sh = data.tokens[i]?.share ?? -1;
        if (sh > bestShare) { bestShare = sh; bestI = i; }
      }
      for (let i = 0; i < tokenObjs.length; i++) {
        const t = tokenObjs[i];
        if (i === bestI) {
          pin(t.tag, t.mesh.position.x, -0.34, 0.3, 1, true, 12);
        } else if (t.asks) {
          pin(t.tag, t.mesh.position.x, labelY, labelZ, 1);
        } else {
          t.tag.style.opacity = "0";
        }
      }
    } else if (strictAllOrLast && tokenObjs.length > 1) {
      const snapPlaced = placed.slice();
      let allVisibleFit = true;
      for (const { t } of labelOrder) {
        const show = t.asks ? 1 : now.others;
        if (show <= 0.5 || !(near || t.asks)) {
          t.tag.style.opacity = "0";
          continue;
        }
        pin(t.tag, t.mesh.position.x, t.mesh.position.y + labelY, labelZ, show);
        if (!t.asks && t.tag.style.opacity === "0") {
          proj.set(t.mesh.position.x, t.mesh.position.y + labelY + rowGroup.position.y, labelZ).project(camera);
          const sx = (proj.x / 2 + 0.5) * W;
          if (sx > 18 && sx < W - 18) allVisibleFit = false;
        }
      }
      if (!allVisibleFit) {
        placed = snapPlaced;
        for (const { t } of labelOrder) {
          if (t.asks) pin(t.tag, t.mesh.position.x, t.mesh.position.y + labelY, labelZ, 1);
          else t.tag.style.opacity = "0";
        }
      }
    } else {
      for (const { t } of labelOrder) {
        const show = t.asks ? 1 : now.others;
        pin(t.tag, t.mesh.position.x, t.mesh.position.y + labelY, labelZ, show > 0.5 && (near || t.asks) ? show : 0);
      }
    }

    // Lists of numbers (other tokens)
    if (othersUp && othersDown) {
      let ok = 0;
      const showOthersLists = now.lists > 0.02;
      othersUp.visible = othersDown.visible = showOthersLists;
      if (showOthersLists) {
        for (let i = 0; i < tokenObjs.length; i++) {
          if (i === lastIdx) continue;
          const list = tokenLists[i];
          const px = tokenObjs[i].x;
          for (let c = 0; c < WORLD_CELLS; c++) {
            const v = list ? list[c] : 0;
            const open = list ? clamp(now.lists * 1.45 - (c / WORLD_CELLS) * 0.45) : 0;
            setBar(othersUp, ok, px, v, c, v >= 0 ? open : 0);
            setBar(othersDown, ok, px, v, c, v < 0 ? open : 0);
            ok++;
          }
        }
        othersUp.instanceMatrix.needsUpdate = true;
        othersDown.instanceMatrix.needsUpdate = true;
      }
    }

    // Last token's own list (strictly real data for the current layer; never substitute a neighbor or embedding)
    const ownList = selectOwnList(now.row, now.add, tokenLists[lastIdx], [wayScaled[0], wayScaled[1], wayScaled[2], wayScaled[3]]);
    if (ownBars) {
      const showOwn = now.own > 0.02 && ownList !== null;
      ownBars.visible = showOwn;
      if (showOwn && ownList) {
        const lx = tokenObjs[lastIdx]?.x ?? 0;
        for (let c = 0; c < WORLD_CELLS; c++) {
          setBar(ownBars, c, lx, ownList[c], c, clamp(now.own * 1.45 - (c / WORLD_CELLS) * 0.45));
        }
        ownBars.instanceMatrix.needsUpdate = true;
      }
    }

    // Delicate baseline rails under visible lists
    for (let i = 0; i < listRails.length; i++) {
      const isLast = i === lastIdx;
      const vis = isLast ? now.own : now.lists;
      listRails[i].visible = vis > 0.15 && Boolean(isLast ? ownList !== null : tokenLists[i]);
      baseMats.rail.opacity = Math.max(now.own, now.lists, now.chances) * 0.36;
    }

    // Glass floors — strong, glowing presence in both light and dark themes
    const appendFloors = mode === "append" ? ease(appendT) * 0.45 : 0;
    const floorStrength = Math.max(now.floors, appendFloors);
    for (let fi = 0; fi < floorMeshes.length; fi++) {
      const f = floorMeshes[fi];
      const distFloor = Math.abs(fi - now.row);
      const closeness = Math.max(0, 1 - distFloor);
      const localSlice = mode === "layer" ? clamp((3.2 - distFloor) / 1.4) : 1;
      const away = (now.floors > 0.55 || appendFloors > 0.05) ? localSlice : Math.max(0, 1 - distFloor / 1.8);
      const baseOp = isDark ? 0.30 : 0.25;
      const hitOp = isDark ? 0.52 : 0.48;
      f.mat.opacity = floorStrength * (baseOp * away + hitOp * closeness * localSlice);
      f.mesh.visible = f.mat.opacity > 0.01;
    }

    // Active floor strongest-look arc in `ride` mode (`every-layer`)
    if (rideArc) {
      const showRide = mode === "ride" && now.floors > 0.4;
      rideArc.tube.visible = rideArc.drop.visible = showRide;
      if (showRide) {
        const dropT = still ? 0.5 : (clock * 0.42) % 1;
        rideArc.path.getPoint(ease(dropT), rideArc.drop.position);
        const sPulse = (Math.sin(Math.PI * dropT) * 0.45 + 0.55) * (0.05 + 0.1 * Math.sqrt(rideArc.share));
        rideArc.drop.scale.setScalar(sPulse);
        rideArc.path.getPoint(0.45, proj);
        pin(rideArc.tag, proj.x, proj.y + 0.18 + rideArc.share * 0.1, proj.z, 1, true, -6);
      } else {
        rideArc.tag.style.opacity = "0";
      }
    }

    // Attention arcs
    const arcDrawn = ease(clamp(now.arcs * 1.15));
    const dropT = still ? 0.5 : (clock * 0.38) % 1;
    for (const l of looks) {
      l.tube.visible = l.drop.visible = arcDrawn > 0.02;
      if (l.tube.visible) {
        const idxCount = l.tube.geometry.index?.count ?? 0;
        const unit = idxCount / l.segs;
        l.tube.geometry.setDrawRange(0, Math.floor(arcDrawn * l.segs) * unit);
        l.tubeMat.opacity = 0.28 + 0.52 * l.share;
        l.path.getPoint(ease(dropT), l.drop.position);
        const sPulse = (Math.sin(Math.PI * dropT) * 0.45 + 0.55) * l.dropRadius;
        l.drop.scale.setScalar(sPulse);
        l.dropMat.opacity = arcDrawn * 0.9;
        if (l.tag) {
          l.path.getPoint(0.45, proj);
          // Offset cleanly above the arc peak so the percentage never touches the orange tube.
          pin(l.tag, proj.x, proj.y + 0.28 + l.share * 0.14, proj.z, now.arcs, true, -10);
        }
      } else if (l.tag) {
        l.tag.style.opacity = "0";
      }
    }

    // Neuron cloud
    if (neuronMesh && thoughtMesh) {
      const showN = now.neurons > 0.02;
      neuronMesh.visible = thoughtMesh.visible = showN;
      if (showN) {
        const lx = tokenObjs[lastIdx]?.x ?? 0;
        for (let i = 0; i < neuronSpots.length; i++) {
          const p = neuronSpots[i];
          const open = ease(clamp(now.neurons * 1.7 - (p.d / 1.65) * 0.75));
          const r = p.r * open;
          tmpMat.makeScale(r, r, r);
          tmpMat.setPosition(lx + (p.x - lx) * open, 0.2 + (p.y - 0.2) * open, p.z * open);
          neuronMesh.setMatrixAt(i, tmpMat);
        }
        neuronMesh.instanceMatrix.needsUpdate = true;
        const beat = still ? 0.5 : (clock * 0.46) % 1;
        thoughtMesh.position.set(lx, 0.2 + Math.sin(Math.PI * beat) * 1.4, 0.1 - 0.45 * Math.sin(Math.PI * beat));
        baseMats.thought.opacity = now.neurons * 0.9;
        baseMats.dots.opacity = now.neurons * 0.78;
      }
    }

    // Candidate chance columns (mounted cleanly above the top floor in `map` mode)
    const chanceInRow = mode !== "map";
    const mapTopY = mode === "map" ? floorHeight(Math.max(0, data.layers - 1)) + 0.95 : 0;
    for (let i = 0; i < chanceObjs.length; i++) {
      const c = chanceObjs[i];
      const scaleH = mode === "map" ? 1.85 : 2.65;
      const h = Math.max(0.03, c.p * scaleH * ease(clamp(now.chances * 1.35 - i * 0.08)));
      const fade = i === 0 ? 1 : 1 - 0.72 * now.pick;
      const show = now.chances * fade;
      c.mesh.scale.set(0.46, h, 0.24);
      c.mesh.position.set(c.x, mapTopY + h / 2 - 0.16, 0);
      c.mat.opacity = show;
      c.mesh.visible = show > 0.02;
      pin(c.valTag, c.x, mapTopY + Math.max(0.28, h) + (mode === "map" ? 0.22 : 0.24), 0, show > 0.3 ? (mode === "map" && i > 0 ? 0 : show) : 0, chanceInRow, mode === "map" ? 0 : -4);
      pin(c.tag, c.x, mapTopY - 0.36, 0.2, show > 0.3 ? (mode === "map" && i > 0 ? 0 : show) : 0, chanceInRow);
    }
    if (chanceRail) {
      chanceRail.position.y = mapTopY - 0.17;
      chanceRail.visible = now.chances > 0.08;
    }

    // Slot and picked token already placed above so their names stay visible on 390px.

    renderer.render(scene, camera);
  }

  // ------------------------------------------------------------ render loop
  let raf = 0;
  let then = 0;

  const isSettled = () =>
    POSE_KEYS.every((k) => Math.abs(goal[k] - now[k]) < 2e-3) &&
    Math.abs(appendGoal - appendT) < 2e-3 &&
    now.cam.distanceTo(eye.set(...goal.cam)) < 5e-3 &&
    now.look.distanceTo(aim.set(...goal.look)) < 5e-3 &&
    Math.abs(targetYaw - orbitYaw) < 2e-3 &&
    Math.abs(targetPitch - orbitPitch) < 2e-3;

  const needsLoop = () =>
    !disposed &&
    !still &&
    onScreen &&
    !document.hidden &&
    (!isSettled() || (goal.arcs > 0 && looks.length > 0) || (mode === "ride" && rideArc !== null) || (goal.neurons > 0 && neuronMesh !== null));

  function frame(t: number) {
    raf = 0;
    if (disposed || !onScreen || document.hidden) return;
    const dt = Math.min(0.05, (t - then) / 1000 || 0.016);
    then = t;
    clock += dt;
    stepSim(dt);
    draw();
    if (needsLoop()) raf = requestAnimationFrame(frame);
  }

  function wake() {
    if (disposed || !onScreen || document.hidden) return;
    if (!raf && needsLoop()) {
      then = performance.now();
      raf = requestAnimationFrame(frame);
    }
  }

  function resize() {
    if (disposed) return;
    const r = host.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) return;
    W = r.width;
    H = r.height;
    renderer.setSize(W, H, false);
    camera.aspect = W / H;
    camera.updateProjectionMatrix();
    draw();
  }

  // ------------------------------------------------------------ gentle drag to orbit (vertical scroll preserved)
  let dragging = false;
  let dragPointer: number | null = null;
  let startX = 0;
  let startY = 0;
  let startYaw = 0;
  let startPitch = 0;
  let axisLock: "none" | "orbit" | "scroll" = "none";

  const onDown = (e: PointerEvent) => {
    if (e.button !== 0) return;
    dragPointer = e.pointerId;
    startX = e.clientX;
    startY = e.clientY;
    startYaw = targetYaw;
    startPitch = targetPitch;
    axisLock = e.pointerType === "mouse" ? "orbit" : "none";
    dragging = true;
    if (axisLock === "orbit") {
      try { renderer.domElement.setPointerCapture(e.pointerId); } catch { /* ignore */ }
    }
  };
  const onMove = (e: PointerEvent) => {
    if (!dragging || e.pointerId !== dragPointer) return;
    const dx = e.clientX - startX;
    const dy = e.clientY - startY;
    if (axisLock === "none") {
      if (Math.hypot(dx, dy) < 6) return;
      axisLock = Math.abs(dy) > Math.abs(dx) * 1.1 ? "scroll" : "orbit";
      if (axisLock === "scroll") { dragging = false; return; }
      try { renderer.domElement.setPointerCapture(e.pointerId); } catch { /* ignore */ }
    }
    targetYaw = Math.max(-0.85, Math.min(0.85, startYaw - dx * 0.0045));
    targetPitch = Math.max(-0.42, Math.min(0.42, startPitch - dy * 0.0038));
    if (still) {
      orbitYaw = targetYaw;
      orbitPitch = targetPitch;
      draw();
    } else {
      wake();
    }
  };
  const onUp = (e: PointerEvent) => {
    if (e.pointerId !== dragPointer) return;
    dragging = false;
    dragPointer = null;
    axisLock = "none";
  };

  const onLost = (e: Event) => {
    e.preventDefault();
    if (!disposed) opts.onContextLost?.();
  };
  const onVis = () => {
    if (document.hidden && raf) {
      cancelAnimationFrame(raf);
      raf = 0;
    } else {
      wake();
    }
  };

  const ro = new ResizeObserver(resize);
  ro.observe(host);
  const io = new IntersectionObserver(
    (entries) => {
      onScreen = entries.some((en) => en.isIntersecting);
      if (!onScreen && raf) {
        cancelAnimationFrame(raf);
        raf = 0;
      } else if (onScreen) {
        draw();
        wake();
      }
    },
    { threshold: 0.02 },
  );
  io.observe(host);

  renderer.domElement.addEventListener("pointerdown", onDown);
  renderer.domElement.addEventListener("pointermove", onMove);
  renderer.domElement.addEventListener("pointerup", onUp);
  renderer.domElement.addEventListener("pointercancel", onUp);
  renderer.domElement.addEventListener("webglcontextlost", onLost);
  document.addEventListener("visibilitychange", onVis);

  rebuildScene();
  goal = poseFor(poseIdx, poseLayer);
  applyTheme();
  resize();
  stepSim(Infinity);
  draw();

  function setGoal(index: number, layer?: number, snap = false) {
    poseIdx = index;
    poseLayer = layer;
    goal = poseFor(poseIdx, poseLayer);
    // Adapt climb speed so any flight finishes smoothly (and `ride` keeps up with the heading interval).
    const minSpeed = mode === "ride" ? 14 : BASE_FLOORS_PER_SECOND;
    floorSpeed = Math.max(minSpeed, Math.abs(goal.row - now.row) / 1.15);
    // Swing back gently when moving to a new pose
    targetYaw = 0;
    targetPitch = 0;
    if (snap || still) {
      stepSim(Infinity);
      draw();
    } else {
      wake();
    }
  }

  return {
    goTo(index, layer) { setGoal(index, layer, false); },
    jump(index, layer) { setGoal(index, layer, true); },
    updateData(next) {
      const prevGap = gap;
      const nextSig = worldGeometryKey(next);
      data = next;
      if (nextSig !== dataSig) rebuildScene();
      goal = poseFor(poseIdx, poseLayer);
      if (still || Math.abs(gap - prevGap) > 1e-4) { stepSim(Infinity); draw(); }
      else { draw(); wake(); }
    },
    setAppendClimb(climb) {
      appendGoal = climb ? 1 : 0;
      if (still) { appendT = appendGoal; draw(); }
      else wake();
    },
    setTheme(dark) {
      if (isDark === dark) return;
      isDark = dark;
      applyTheme();
      draw();
    },
    setStill(nextStill) {
      still = nextStill;
      if (still && raf) {
        cancelAnimationFrame(raf);
        raf = 0;
        stepSim(Infinity);
        draw();
      } else {
        wake();
      }
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      if (raf) cancelAnimationFrame(raf);
      ro.disconnect();
      io.disconnect();
      renderer.domElement.removeEventListener("pointerdown", onDown);
      renderer.domElement.removeEventListener("pointermove", onMove);
      renderer.domElement.removeEventListener("pointerup", onUp);
      renderer.domElement.removeEventListener("pointercancel", onUp);
      renderer.domElement.removeEventListener("webglcontextlost", onLost);
      document.removeEventListener("visibilitychange", onVis);
      clearRideArc();
      clearDynamic();
      cellGeo.dispose();
      barGeo.dispose();
      railGeo.dispose();
      dropGeo.dispose();
      neuronGeo.dispose();
      thoughtGeo.dispose();
      for (const [m] of mats) m.dispose();
      renderer.dispose();
      // Release the underlying WebGL context right after the route switch commits so unmount never stalls navigation.
      window.setTimeout(() => { try { renderer.forceContextLoss(); } catch { /* already gone */ } }, 0);
      renderer.domElement.remove();
      tagsEl.remove();
    },
  };
}
