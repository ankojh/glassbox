import { create } from "zustand";
import { useEffect, useRef, useState } from "react";
import { api } from "./api";
import type { FlowData, SamplerPreview } from "./flow/samplerPreview";

export type Token = {
  i: number; uid: number; id: number; text: string; piece: string; pos: number; custom_pos: boolean;
  hidden: boolean; src: string; cached: boolean; stale: boolean;
  surprisal?: number | null; rank?: number | null; entropy?: number; pred?: { id: number; text: string; p: number };
};
export type Intervention = { id: number; type: string; enabled: boolean; [k: string]: any };
export type LabState = {
  tokens: Token[]; text: string; traced: boolean;
  cache: { slots: number; ghost: number; stale: number; disabled: number; edited: number; bytes: number; hits: number; misses: number; policy: string };
  interventions: Intervention[];
  vectors: { name: string; source: string; norm: number; [k: string]: any }[];
  sampler: Record<string, any>;
  knobs: Record<string, any>;
  default_knobs: Record<string, any>;
  modified_weights: string[];
  compose: { mode: "chat" | "raw"; messages: { role: string; content: string }[]; raw: string; template?: Record<string, any> };
  pos_offset: number;
  branches: { id: number; name: string; parent: number | null; fork_at: number | null; length: number; tail: string; current: boolean }[];
  branch: number;
};
export type Info = {
  arch: any; activations: string[]; stages: string[]; default_sampler: Record<string, any>; special: Record<string, number>; eos: number; threads: number; template: any;
};

export type TabId =
  | "flow" | "overview" | "tokens" | "embeddings" | "attention" | "mlp" | "residual" | "cache"
  | "sampling" | "weights" | "surgery" | "training" | "experiments" | "learn" | "tour";

export type FlowChange = {
  id: string;
  label: string;
  ivId?: number;
  uid?: number;
  undo: () => Promise<void>;
};

export type FlowStoreState = {
  flow: FlowData | null;
  knownRev: number;
  flowInterventions: Intervention[];
  flowSamplerCfg: Record<string, any> | null;
  before: { flow: FlowData; preview: SamplerPreview | null; fromStation: number } | null;
  staleFrom: number | null;
  changes: Record<number, FlowChange[]>;
  editCounter: number;
  selLayerNum: number | null;
};

const INITIAL_FLOW_STATE: FlowStoreState = {
  flow: null,
  knownRev: -1,
  flowInterventions: [],
  flowSamplerCfg: null,
  before: null,
  staleFrom: null,
  changes: {},
  editCounter: 0,
  selLayerNum: null,
};

type Store = {
  state: LabState | null;
  info: Info | null;
  rev: number;
  tab: TabId;
  selPos: number | null;
  selLayer: number; // layer *slot* in the current layer order
  selHead: number;
  generating: boolean;
  online: boolean;
  lastStep: any | null;
  genLog: any[];
  error: string | null;
  theme: "light" | "dark";
  colorBy: "none" | "surprisal" | "entropy" | "cache" | "attention";
  lesson: number | null; // index of the active tour lesson
  tourOpen: boolean; // lesson panel expanded
  tourDone: Record<string, boolean>; // "lessonId:stepIndex" ticked steps
  tourData: Record<string, any>; // results stored by lesson actions
  flowSpeed: 1 | 2;
  flowDetailed: boolean;
  railCollapsed: Record<string, boolean>;
  flowState: FlowStoreState;
  setFlowSpeed: (v: 1 | 2) => void;
  setFlowDetailed: (v: boolean) => void;
  setRailCollapsed: (tab: TabId, collapsed: boolean) => void;
  toggleRail: (tab: TabId) => void;
  setFlowState: (patch: Partial<FlowStoreState> | ((prev: FlowStoreState) => Partial<FlowStoreState>)) => void;
  tickStep: (key: string, v: boolean) => void;
  setTab: (t: TabId) => void;
  select: (p: Partial<Pick<Store, "selPos" | "selLayer" | "selHead">>) => void;
  setState: (s: LabState) => void;
  refresh: () => Promise<void>;
  act: (path: string, body?: any) => Promise<any>;
  setError: (e: string | null) => void;
  set: (p: Partial<Store>) => void;
};

const initialTheme = (): "light" | "dark" => {
  try {
    const t = localStorage.getItem("lab-theme");
    if (t === "light" || t === "dark") return t;
  } catch {}
  return window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light";
};

function loadDone(): Record<string, boolean> {
  try { return JSON.parse(localStorage.getItem("lab-tour") || "{}"); } catch { return {}; }
}

function loadFlowSpeed(): 1 | 2 {
  try {
    const v = localStorage.getItem("lab-flow-speed");
    if (v === "2") return 2;
  } catch {}
  return 1;
}

function loadFlowDetailed(): boolean {
  try {
    return localStorage.getItem("lab-flow-detailed") === "1";
  } catch {}
  return false;
}

function loadRailCollapsed(): Record<string, boolean> {
  try {
    const raw = localStorage.getItem("lab-rail");
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === "object") return { flow: true, ...parsed };
    }
  } catch {}
  return { flow: true };
}

export const useLab = create<Store>((set, get) => ({
  state: null,
  info: null,
  rev: 0,
  tab: "flow",
  selPos: null,
  selLayer: 10,
  selHead: 0,
  generating: false,
  online: true,
  lastStep: null,
  genLog: [],
  error: null,
  theme: initialTheme(),
  colorBy: "surprisal",
  lesson: null,
  tourOpen: true,
  tourDone: loadDone(),
  tourData: {},
  flowSpeed: loadFlowSpeed(),
  flowDetailed: loadFlowDetailed(),
  railCollapsed: loadRailCollapsed(),
  flowState: INITIAL_FLOW_STATE,
  setFlowSpeed: (v) => {
    set({ flowSpeed: v });
    try { localStorage.setItem("lab-flow-speed", String(v)); } catch {}
  },
  setFlowDetailed: (v) => {
    set({ flowDetailed: v });
    try { localStorage.setItem("lab-flow-detailed", v ? "1" : "0"); } catch {}
  },
  setRailCollapsed: (tab, collapsed) => {
    const next = { ...get().railCollapsed, [tab]: collapsed };
    set({ railCollapsed: next });
    try { localStorage.setItem("lab-rail", JSON.stringify(next)); } catch {}
  },
  toggleRail: (tab) => {
    const cur = get().railCollapsed[tab] ?? (tab === "flow");
    get().setRailCollapsed(tab, !cur);
  },
  setFlowState: (patch) =>
    set((s) => ({
      flowState: {
        ...s.flowState,
        ...(typeof patch === "function" ? patch(s.flowState) : patch),
      },
    })),
  tickStep: (key, v) => {
    const d = { ...get().tourDone, [key]: v };
    set({ tourDone: d });
    try { localStorage.setItem("lab-tour", JSON.stringify(d)); } catch {}
  },
  setTab: (tab) => set({ tab }),
  select: (p) => set(p as any),
  setState: (s) => {
    const n = s.tokens.length;
    const sp = get().selPos;
    set({ state: s, rev: get().rev + 1, selPos: sp === null || sp >= n ? (n ? n - 1 : null) : sp });
  },
  refresh: async () => {
    try {
      const s = await api.get<LabState>("/state");
      get().setState(s);
      set({ online: true });
    } catch (e: any) {
      set({ online: false, error: String(e.message || e) });
    }
  },
  act: async (path, body) => {
    try {
      const res = await api.post(path, body);
      if (res && res.tokens && res.cache) get().setState(res);
      else if (res && res.state) get().setState(res.state);
      return res;
    } catch (e: any) {
      set({ error: String(e.message || e) });
      throw e;
    }
  },
  setError: (error) => set({ error }),
  set: (p) => set(p as any),
}));

/** Fetch an analysis endpoint, refetching whenever the lab state changes. */
export function useApi<T = any>(path: string | null, params?: Record<string, any>, extraDeps: any[] = []) {
  const rev = useLab((s) => s.rev);
  const generating = useLab((s) => s.generating);
  const [data, setData] = useState<T | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const key = JSON.stringify([path, params]);
  const seq = useRef(0);
  useEffect(() => {
    if (!path || generating) return;
    const my = ++seq.current;
    setLoading(true);
    api
      .get<T>(path, params)
      .then((d) => {
        if (my === seq.current) {
          setData(d);
          setError(null);
        }
      })
      .catch((e) => my === seq.current && setError(String(e.message || e)))
      .finally(() => my === seq.current && setLoading(false));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, rev, generating, ...extraDeps]);
  return { data, loading, error, setData };
}

/** Run a POST on demand (for experiments). */
export function useRun<T = any>() {
  const [data, setData] = useState<T | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const run = async (path: string, body?: any) => {
    setLoading(true);
    setError(null);
    try {
      const d = await api.post<T>(path, body);
      setData(d);
      const st: any = (d as any)?.state;
      if (st && st.tokens) useLab.getState().setState(st);
      return d;
    } catch (e: any) {
      setError(String(e.message || e));
    } finally {
      setLoading(false);
    }
  };
  return { data, loading, error, run, setData };
}

export function layerName(slot: number, state: LabState | null): string {
  const order = state?.knobs?.layer_order;
  const li = order ? order[slot] : slot;
  return `L${li}`;
}

export function layerOf(slot: number, state: LabState | null): number {
  const order = state?.knobs?.layer_order;
  return order ? order[slot] : slot;
}

export function nLayers(state: LabState | null, info: Info | null): number {
  const order = state?.knobs?.layer_order;
  return order ? order.length : info?.arch?.n_layers ?? 30;
}
