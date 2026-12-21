import { create } from "zustand";

export type LayoutPreset = "beginner" | "detailed" | "custom";
export type SideDock = "left" | "right" | "bottom";
export type TourDock = "floating" | "left" | "right" | "bottom";

export type LayoutConfig = {
  preset: LayoutPreset;
  fontScale: number;
  sideWidth: number;
  tourWidth: number;
  tourHeight: number;
  dock: SideDock;
  tourDock: TourDock;
  compact: boolean;
};

export type SavedSelection = {
  id: string;
  name: string;
  config: LayoutConfig;
  tab?: string;
  lessonId?: string | null;
  savedAt: number;
};

type LayoutStore = {
  config: LayoutConfig;
  saved: SavedSelection[];
  applyPreset: (preset: LayoutPreset) => void;
  update: (patch: Partial<LayoutConfig>) => void;
  saveSelection: (name: string, extra?: { tab?: string; lessonId?: string | null }) => SavedSelection | null;
  loadSelection: (id: string) => SavedSelection | null;
  deleteSelection: (id: string) => void;
  reset: () => void;
};

const STORAGE_KEY = "lab-layout-v1";

export const PRESETS: Record<Exclude<LayoutPreset, "custom">, LayoutConfig> = {
  beginner: {
    preset: "beginner",
    fontScale: 1.08,
    sideWidth: 400,
    tourWidth: 430,
    tourHeight: 320,
    dock: "left",
    tourDock: "right",
    compact: false,
  },
  detailed: {
    preset: "detailed",
    fontScale: 1,
    sideWidth: 340,
    tourWidth: 390,
    tourHeight: 290,
    dock: "left",
    tourDock: "right",
    compact: true,
  },
};

const DEFAULT_CONFIG: LayoutConfig = {
  preset: "detailed",
  fontScale: 1,
  sideWidth: 370,
  tourWidth: 400,
  tourHeight: 280,
  dock: "left",
  tourDock: "floating",
  compact: false,
};

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function sanitizeConfig(raw: any, fallback: LayoutConfig = DEFAULT_CONFIG): LayoutConfig {
  if (!raw || typeof raw !== "object") return { ...fallback };
  const preset: LayoutPreset = raw.preset === "beginner" || raw.preset === "detailed" || raw.preset === "custom" ? raw.preset : fallback.preset;
  const dock = ["left", "right", "bottom"].includes(raw.dock) ? raw.dock : fallback.dock;
  const tourDock = ["floating", "left", "right", "bottom"].includes(raw.tourDock) ? raw.tourDock : fallback.tourDock;
  return {
    preset,
    fontScale: clamp(Number.isFinite(Number(raw.fontScale)) ? Number(raw.fontScale) : fallback.fontScale, 0.85, 1.6),
    sideWidth: clamp(Number.isFinite(Number(raw.sideWidth)) ? Number(raw.sideWidth) : fallback.sideWidth, 240, 620),
    tourWidth: clamp(Number.isFinite(Number(raw.tourWidth)) ? Number(raw.tourWidth) : fallback.tourWidth, 280, 640),
    tourHeight: clamp(Number.isFinite(Number(raw.tourHeight)) ? Number(raw.tourHeight) : fallback.tourHeight, 180, 560),
    dock,
    tourDock,
    compact: raw.compact === undefined ? fallback.compact : !!raw.compact,
  };
}

function load(): { config: LayoutConfig; saved: SavedSelection[] } {
  try {
    const raw = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null");
    if (raw && typeof raw === "object") {
      const config = sanitizeConfig(raw.config);
      const saved: SavedSelection[] = Array.isArray(raw.saved)
        ? raw.saved.filter((s: any) => s && typeof s.id === "string" && typeof s.name === "string").map((s: any) => ({
            id: s.id, name: String(s.name).slice(0, 80), config: sanitizeConfig(s.config, config),
            tab: typeof s.tab === "string" ? s.tab : undefined,
            lessonId: typeof s.lessonId === "string" || s.lessonId === null ? s.lessonId : null,
            savedAt: Number(s.savedAt) || Date.now(),
          }))
        : [];
      return { config, saved };
    }
  } catch {}
  return { config: { ...DEFAULT_CONFIG }, saved: [] };
}

function persist(config: LayoutConfig, saved: SavedSelection[]): void {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify({ config, saved })); } catch {}
}

const initial = load();

export const useLayout = create<LayoutStore>((set, get) => ({
  config: initial.config,
  saved: initial.saved,
  applyPreset: (preset) => {
    if (preset === "custom") {
      const config: LayoutConfig = { ...get().config, preset: "custom" };
      persist(config, get().saved);
      set({ config });
      return;
    }
    const config: LayoutConfig = { ...PRESETS[preset] };
    persist(config, get().saved);
    set({ config });
  },
  update: (patch) => {
    const cur = get().config;
    const next: LayoutConfig = sanitizeConfig({ ...cur, ...patch, preset: patch.preset ?? "custom" }, cur);
    persist(next, get().saved);
    set({ config: next });
  },
  saveSelection: (name, extra) => {
    const trimmed = name.trim().slice(0, 80);
    if (!trimmed) return null;
    const saved: SavedSelection = {
      id: `sel-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`,
      name: trimmed,
      config: { ...get().config },
      tab: extra?.tab,
      lessonId: extra?.lessonId ?? null,
      savedAt: Date.now(),
    };
    const list = [...get().saved.filter((s) => s.name !== trimmed), saved].slice(-12);
    persist(get().config, list);
    set({ saved: list });
    return saved;
  },
  loadSelection: (id) => {
    const found = get().saved.find((s) => s.id === id) || null;
    if (!found) return null;
    const config = sanitizeConfig(found.config);
    persist(config, get().saved);
    set({ config });
    return found;
  },
  deleteSelection: (id) => {
    const list = get().saved.filter((s) => s.id !== id);
    persist(get().config, list);
    set({ saved: list });
  },
  reset: () => {
    const config = { ...DEFAULT_CONFIG };
    persist(config, get().saved);
    set({ config });
  },
}));
