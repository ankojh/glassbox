import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { api, currentWorkspaceToken, onStaleFlow, decode, type FlowVersion } from "../api";
import { generate } from "../gen";
import { FlowChange, useLab } from "../store";
import { Info } from "../components/Info";
import { Narrator } from "../components/Narrator";
import { Check, NoPrompt, ErrorBox, Loading, Skeleton, Slider } from "../components/ui";
import { Opening } from "../shell/Connection";
import { css, fmt, pct, vis as visRaw } from "../lib/color";
import { FormattedNumber } from "../components/FormattedNumber";
import { TokenPicker } from "../panels/ContextPanel";
import {
  computeSamplerPreview,
  matchesServerCfg,
  isSamplerInitialized,
  FlowData,
  LocalSamplerCfg,
  SamplerPreview,
  summarizeShift,
} from "../flow/samplerPreview";
import { FlowModes, WalkPage, useReader } from "../flow/walk/Walk";
import { GLASS_HASH, startFromHash } from "../flow/walk/plan";
import { JourneyProvider, parseTurns, matchesFlow, useJourneyData } from "../flow/journey/data";
import { layerName, timeOf } from "../flow/layerOrder";
import { STEPS, Step, numberOf, stepById } from "../flow/journey/steps";
import { StepIntro, StepMaths, StepStation, TutorialPicker, TutorialPlayer, useTutorial } from "../flow/journey/Tutorials";
import { TurnsVisual } from "../flow/journey/visuals";
import "../flow/journey/journey.css";
import { Closer, useCloser } from "../flow/glass/Closer";
import { Details } from "../flow/glass/Details";
import { FreshNote, showsRun } from "../flow/glass/FreshNote";
import { Glass, GlassHandle } from "../flow/glass/Glass";
import { PART, kindOf, momentForStep, piecesOf, strongestLook } from "../flow/glass/moments";
import { InsideView, rememberPlace, type ReturnTour } from "../flow/glass/PartPage";
import {
  headFromHash,
  FLOW_HOME,
  isAzHash,
  isHeadScoped,
  isLayerScoped,
  isNeuronScoped,
  isWordScoped,
  momentForPart,
  nearestLayerSlot,
  neuronFromHash,
  parentOf,
  parseFlowHash,
  partForMoment,
  partToHash,
  wordFromHash,
  type PartId,
} from "../flow/glass/parts";
import { OWN_CHANCES, PLAY_LIMIT, lineOf } from "../flow/glass/out";
import { ChanceLine } from "../flow/glass/pictures";
import type { FlowActs } from "../flow/glass/outShared";
import { useModelWeights } from "../flow/glass/weights";
import "../flow/glass/inside.css";
import { StationLayers } from "../flow/StationLayers";
import { StationResult, StationSampler } from "../flow/StationSampler";
import { staleWatcher } from "../flow/staleWatch";
import { StateWorkbench } from "../state/StateWorkbench";
import { NotForModel } from "../components/NotForModel";
import { modelShape } from "../model/shape";

/** Rare characters are cut into pieces that have no letter of their own; show the same dotted ring as the pages do. */
const vis = (text: string) => visRaw(text).replace(/\uFFFD+/g, PART);

let nextChangeSeq = 1;
let flowMutedDepth = 0;
/** Counts every request for an answer, also across visits to this page: only the newest one may be shown. */
let flowAsked = 0;
let flowRequest: AbortController | null = null;
/** The text being fetched for an outdated page. An edit ends it, or the text from before the edit could come in late. */
let watchRequest: AbortController | null = null;

async function runMutedFlow<T>(fn: () => Promise<T>): Promise<T> {
  flowMutedDepth += 1;
  watchRequest?.abort();
  try {
    const res = await fn();
    useLab.getState().setFlowState({ knownRev: useLab.getState().rev });
    return res;
  } finally {
    window.setTimeout(() => {
      flowMutedDepth = Math.max(0, flowMutedDepth - 1);
    }, 0);
  }
}

function sleepAbortable(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal.aborted) {
      resolve();
      return;
    }
    const timer = window.setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      window.clearTimeout(timer);
      resolve();
    };
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

function renderTemplateText(rendered: string) {
  const parts = rendered.split(/(<\|[^|]+\|>)/g);
  return parts.map((part, i) =>
    part.startsWith("<|") && part.endsWith("|>") ? (
      <span key={i} className="flow-special">
        {part}
      </span>
    ) : (
      <React.Fragment key={i}>{part}</React.Fragment>
    ),
  );
}


export function Flow() {
  const {
    state,
    info,
    rev,
    generating,
    theme,
    flowState,
    setFlowState,
    flowDetailed,
    setFlowDetailed,
  } = useLab();
  const trouble = useLab((s) => s.trouble);
  const { flow, before, staleFrom, changes, flowInterventions, flowSamplerCfg } = flowState;

  const [loading, setLoading] = useState(false);
  const [rerunning, setRerunning] = useState(false);
  const [samplerPending, setSamplerPending] = useState(0);
  const samplerPendingRef = useRef(0);
  const samplerCommitSeq = useRef(0);
  const [samplerFailure, setSamplerFailure] = useState<{ phase: "save" | "result"; message: string; patch?: Partial<LocalSamplerCfg> } | null>(null);
  const [editBusy, setEditBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Inline "Change" drawers
  const [openEdit, setOpenEdit] = useState<Record<number, boolean>>({});
  const toggleEdit = (k: number) => {
    setOpenEdit((prev) => ({ ...prev, [k]: !prev[k] }));
  };

  // Station 1 draft compose state
  const [draftRaw, setDraftRaw] = useState("");
  const [draftMsgs, setDraftMsgs] = useState<{ role: string; content: string }[]>([]);

  // Station 2 optimistic checkbox state
  const [pendingTemplate, setPendingTemplate] = useState<boolean | null>(null);

  // Station 3 selected token (keyed by uid when available, fallback index)
  const [selTokUid, setSelTokUid] = useState<number | null>(null);
  const [replacingTok, setReplacingTok] = useState(false);

  // Station 4 embedding edit state
  const [selEmbIdx, setSelEmbIdx] = useState<number | null>(null);
  const [noiseStd, setNoiseStd] = useState(0.5);
  const [mixTok, setMixTok] = useState<number | null>(null);
  const [mixAlpha, setMixAlpha] = useState(0.5);

  // Station 6 selected token for Ban/Boost/Pick
  const [selLogitId, setSelLogitId] = useState<number | null>(null);

  // Station 7 local sampler draft (never fires network requests while dragging)
  const [localSampler, setLocalSampler] = useState<LocalSamplerCfg>(() => {
    const s = useLab.getState().state?.sampler;
    return {
      mode: s?.mode === "greedy" ? "greedy" : "sample",
      temperature: Number(s?.temperature ?? 0.7),
      top_k: Number(s?.top_k ?? 50),
      top_p: Number(s?.top_p ?? 0.95),
      min_p: Number(s?.min_p ?? 0),
    };
  });

  // Keep going loop state
  const [playing, setPlaying] = useState(false);
  const playRunRef = useRef<{ id: number; abort: AbortController; stopping?: Promise<unknown> } | null>(null);
  const playSeqRef = useRef(0);
  const tutorial = useTutorial();
  const glass = useRef<GlassHandle>(null);
  const chartFocusRef = useRef<number | null>(null);
  const [at, setAt] = useState(0);
  const colRef = useRef<HTMLDivElement>(null);
  const [narrowStage, setNarrowStage] = useState(false);
  const [writingText, setWritingText] = useState(false);
  useLayoutEffect(() => {
    const el = colRef.current;
    if (!el) return;
    const check = () => setNarrowStage(el.clientWidth > 0 && el.clientWidth < 560);
    check();
    const seen = new ResizeObserver(check);
    seen.observe(el);
    return () => seen.disconnect();
  }, []);
  const closer = useCloser();
  const [toursShown, setToursShown] = useState(false);
  const [start, setStart] = useState(() => startFromHash(window.location.hash));
  const [returnStep, setReturnStep] = useState<string | undefined>(() => history.state?.returnStep);
  const reader = useReader(flow);
  const walking = start?.view === "walk";
  const initialAz = useMemo(() => isAzHash(window.location.hash), []);
  const initialHash = useMemo(() => parseFlowHash(window.location.hash), []);
  const [azOpen, setAzOpen] = useState<boolean>(initialAz);
  const [insidePart, setInsidePart] = useState<PartId | null>(initialHash?.partId ?? (initialAz ? "transformer" : null));
  const [targetSection, setTargetSection] = useState<string | null>(null);
  const [returnTour, setReturnTour] = useState<ReturnTour | null>(null);
  /** True when the browser's Back or Forward button led to the open page. */
  const [returning, setReturning] = useState(false);
  // The browser reports a new address at once, while a press is still being handled. That is not a way back.
  const pressing = useRef(false);
  const setHash = (hash: string) => {
    pressing.current = true;
    const step = walking ? window.location.hash : returnStep;
    window.location.hash = hash;
    // A full page keeps its way back even across tabs and browser history.
    if (step) window.history.replaceState({ returnStep: step }, "", hash);
    setReturnStep(step);
    setStart(null);
    pressing.current = false;
  };
  const pendingHashLayerRef = useRef<{ layerNum: number; time?: number } | null>(initialHash && initialHash.layerNum !== null ? { layerNum: initialHash.layerNum, time: initialHash.time } : null);
  const pendingHashHeadRef = useRef<number | null>(headFromHash(window.location.hash));
  const pendingHashNeuronRef = useRef<number | null>(neuronFromHash(window.location.hash));
  const pendingHashWordRef = useRef<number | null>(wordFromHash(window.location.hash));
  const lastInsidePartRef = useRef<PartId | null>(initialHash?.partId ?? null);
  const { weights: modelWeights, loading: weightsLoading } = useModelWeights(insidePart !== null && staleFrom === null, flow);
  const [samplerOpenSignal, setSamplerOpenSignal] = useState(0);
  // Edit lock to prevent overlapping intervention/context writes
  const editBusyRef = useRef(false);
  const mounted = useRef(true);

  const busy = editBusy || playing || generating || rerunning;
  const generationBlocked = !isSamplerInitialized(state?.sampler) ||
    !matchesServerCfg(localSampler, flowSamplerCfg ?? undefined) ||
    samplerPending > 0 || loading || rerunning || samplerFailure?.phase === "result";
  const canGenerate = () => {
    const live = useLab.getState();
    return samplerPendingRef.current === 0 && !generationBlocked &&
      isSamplerInitialized(live.state?.sampler) && matchesServerCfg(localSampler, live.flowState.flowSamplerCfg ?? undefined);
  };

  const withEditLock = useCallback(async (fn: () => Promise<void>) => {
    if (editBusyRef.current) return;
    editBusyRef.current = true;
    setEditBusy(true);
    try {
      await fn();
    } finally {
      editBusyRef.current = false;
      setEditBusy(false);
    }
  }, []);

  const runMuted = runMutedFlow;

  const fetchFlow = useCallback(
    async (opts?: { isRerun?: boolean; keepChanges?: boolean }) => {
      if (modelShape(useLab.getState().info).special) {
        setLoading(false);
        setRerunning(false);
        return null;
      }
      // Nobody is looking any more: ask again when the reader comes back.
      if (!mounted.current) {
        setFlowState({ knownRev: -1 });
        return null;
      }
      const my = ++flowAsked;
      flowRequest?.abort();
      const request = new AbortController();
      flowRequest = request;
      const requested = useLab.getState();
      const requestedFor = { model: requested.modelRevision, workspace: currentWorkspaceToken(), edits: requested.flowState.editCounter };
      const requestedSampler = requested.state?.sampler ? { ...requested.state.sampler } : null;
      const requestedInterventions = (requested.state?.interventions ?? []).map(iv => ({ ...iv }));
      const requestedRev = requested.rev;
      if (opts?.isRerun) setRerunning(true);
      else setLoading(true);
      try {
        const d = await api.get<FlowData>("/flow", undefined, { signal: request.signal });
        if (my !== flowAsked) return null;
        const live = useLab.getState();
        if (live.rev !== requestedRev || live.modelRevision !== requestedFor.model ||
            live.flowState.editCounter !== requestedFor.edits) return null;
        if (requestedFor.workspace !== currentWorkspaceToken() ||
            !matchesFlow(d, live.state, currentWorkspaceToken(), live.modelRevision)) {
          // Refresh once. The revision effect below owns the next Flow request.
          await live.refresh({ signal: request.signal });
          return null;
        }
        const snapIvs = requestedInterventions;
        const snapSampler = requestedSampler;
        setFlowState((prev) => ({
          flow: d,
          knownRev: requestedRev,
          flowInterventions: snapIvs,
          flowSamplerCfg: snapSampler,
          changes: opts?.keepChanges ? prev.changes : {},
        }));
        setError(null);
        return d;
      } catch (e: any) {
        if (my === flowAsked) setError(String(e.message || e));
        return null;
      } finally {
        if (flowRequest === request) flowRequest = null;
        if (my === flowAsked) {
          setLoading(false);
          setRerunning(false);
        }
      }
    },
    [setFlowState],
  );

  // Sync local sampler sliders when server sampler config changes
  useEffect(() => {
    if (!state?.sampler) return;
    const s = state.sampler;
    setLocalSampler({
      mode: s.mode === "greedy" ? "greedy" : "sample",
      temperature: Number(s.temperature ?? 0.7),
      top_k: Number(s.top_k ?? 50),
      top_p: Number(s.top_p ?? 0.95),
      min_p: Number(s.min_p ?? 0),
    });
  }, [
    state?.sampler?.mode,
    state?.sampler?.temperature,
    state?.sampler?.top_k,
    state?.sampler?.top_p,
    state?.sampler?.min_p,
  ]);

  // Sync Station 1 draft when state.compose updates
  useEffect(() => {
    if (!state?.compose) return;
    setDraftRaw(state.compose.raw);
    setDraftMsgs(state.compose.messages.map((m) => ({ ...m })));
  }, [JSON.stringify(state?.compose)]);

  // Clean up any Change pill whose intervention was deleted from outside Flow
  useEffect(() => {
    if (!state) return;
    const ids = new Set(state.interventions.map((i) => i.id));
    setFlowState((prev) => {
      let dirty = false;
      const next: Record<number, FlowChange[]> = {};
      for (const [k, list] of Object.entries(prev.changes)) {
        const filtered = list.filter((ch) => ch.ivId === undefined || ids.has(ch.ivId));
        if (filtered.length !== list.length) dirty = true;
        if (filtered.length > 0) next[Number(k)] = filtered;
      }
      return dirty ? { changes: next } : {};
    });
  }, [state?.interventions, setFlowState]);

  useEffect(() => {
    const watch = staleWatcher<FlowVersion>({
      current: () => useLab.getState().flowState.flow?.version,
      busy: () => {
        const live = useLab.getState();
        return !!flowRequest || !!playRunRef.current || live.flowState.staleFrom !== null || live.rev !== live.flowState.knownRev || live.generating || flowMutedDepth > 0;
      },
      refresh: () => {
        const request = new AbortController();
        flowRequest = watchRequest = request;
        return useLab.getState().refresh({ signal: request.signal }).finally(() => {
          if (flowRequest === request) flowRequest = null;
          if (watchRequest === request) watchRequest = null;
        });
      },
    });
    const off = onStaleFlow(watch.stale);
    return () => { off(); watch.stop(); };
  }, []);

  // Initial load + refetch on external rev changes
  useEffect(() => {
    if (generating || playRunRef.current || flowMutedDepth > 0) return;
    const liveInfo = useLab.getState().info;
    if (!liveInfo || modelShape(liveInfo).special) return;
    const fs = useLab.getState().flowState;
    if (fs.flow === null) {
      fetchFlow({ keepChanges: true });
      return;
    }
    if (rev !== fs.knownRev) {
      const hadPendingStale = fs.staleFrom !== null;
      if (!hadPendingStale) {
        setFlowState({ before: null, staleFrom: 2 });
      } else {
        setFlowState({ before: null });
      }
      fetchFlow({ keepChanges: true }).then((d) => {
        if (d) {
          setFlowState((prev) => ({
            staleFrom: prev.editCounter === fs.editCounter ? null : prev.staleFrom,
          }));
        }
      });
    }
  }, [rev, generating, fetchFlow, setFlowState, info]);

  // Cancel Keep going cleanly on unmount / tab switch
  useEffect(() => {
    mounted.current = true;
    return () => {
      const run = playRunRef.current;
      playRunRef.current = null;
      if (run) run.abort.abort();
      // An answer on its way belongs to the text as it was. Let it go, and ask afresh on the next visit.
      mounted.current = false;
      if (flowRequest) {
        flowAsked++;
        flowRequest.abort();
        flowRequest = null;
        useLab.getState().setFlowState({ knownRev: -1 });
      }
    };
  }, []);


  const markEdited = useCallback(
    (station: number, change: Omit<FlowChange, "id">) => {
      const id = `ch-${nextChangeSeq++}`;
      setFlowState((prev) => ({
        changes: {
          ...prev.changes,
          [station]: [...(prev.changes[station] ?? []), { ...change, id }],
        },
        staleFrom: prev.staleFrom === null ? station + 1 : Math.min(prev.staleFrom, station + 1),
        before: null,
        editCounter: prev.editCounter + 1,
      }));
    },
    [setFlowState],
  );

  const handleUndo = useCallback(
    (station: number, changeId: string) => {
      return withEditLock(async () => {
        const list = useLab.getState().flowState.changes[station] ?? [];
        const ch = list.find((c) => c.id === changeId);
        if (!ch) return;
        await ch.undo();
        setFlowState((prev) => {
          const cur = prev.changes[station] ?? [];
          const nextList = cur.filter((c) => c.id !== changeId);
          const nextChanges = { ...prev.changes };
          if (nextList.length > 0) nextChanges[station] = nextList;
          else delete nextChanges[station];
          return {
            changes: nextChanges,
            staleFrom: prev.staleFrom === null ? station + 1 : Math.min(prev.staleFrom, station + 1),
            before: null,
            editCounter: prev.editCounter + 1,
          };
        });
      });
    },
    [withEditLock, setFlowState],
  );

  // Preview uses the interventions & sampler config frozen at fetch time, NOT live edits
  const preview = useMemo<SamplerPreview | null>(() => {
    if (!flow || flow.empty) return null;
    return computeSamplerPreview(
      flow,
      localSampler,
      flowInterventions,
      flowSamplerCfg ?? undefined,
      info?.arch?.vocab ?? 49152,
    );
  }, [flow, localSampler, flowInterventions, flowSamplerCfg, info?.arch?.vocab]);

  const dModel = info?.arch?.d_model ?? 576;
  const vocabSize = info?.arch?.vocab ?? 49152;

  const journey = useJourneyData(flow, preview, localSampler, staleFrom !== null);
  /** Every place this model has is taken. */
  const full = journey ? journey.full !== null : false;

  // ---------------------------------------------------------------- the glass and what is behind it
  const layerCount = flow && !flow.empty ? flow.layers.length - 1 : 0;
  const { selLayerNum, selLayerTime } = flowState;
  /** The link to a part, for a place in the run: a layer that runs twice has two of them. */
  const hashAt = useCallback((id: PartId, slot: number, head: number | null = null, neuron: number | null = null, word: number | null = null) => {
    const rows = flow && !flow.empty ? flow.layers : [];
    return partToHash(id, rows[slot + 1]?.layer ?? 0, head, neuron, word, timeOf(rows, slot));
  }, [flow]);
  /** The head the glass speaks of in one layer: the one that looks hardest at a word on it. */
  const glassHead = useCallback((slot: number) => {
    const looks = flow && !flow.empty ? flow.looks : null, w = decode(looks?.w)?.data, T = flow?.tokens.length ?? 0;
    if (!flow || flow.empty || !w || !looks) return null;
    const { pieces } = piecesOf(flow, journey?.turns ?? null, false, (s) => s);
    return strongestLook(slot, T, pieces, { at: (s, i) => w[s * T + i] ?? 0, head: (s, i) => looks.head[s]?.[i] ?? null }).shown.head;
  }, [flow, journey?.turns]);
  /** The head that was taken over from the glass, not picked by the reader. */
  const fromGlass = useRef<number | null>(null);
  /** The glass came to rest: the details below follow it. */
  const handleSettle = (k: number) => {
    setAt(k);
    if (kindOf(k, layerCount) !== "layer" || !journey) return;
    journey.setSlot(k - 3);
    // The steps below, and the attention pages opened from here, speak of the same head as the glass.
    fromGlass.current = glassHead(k - 3);
    journey.setHead(fromGlass.current);
    setFlowState({ selLayerNum: flow!.layers[k - 2].layer, selLayerTime: timeOf(flow!.layers, k - 3) });
  };
  /** A layer picked from the chart keeps the chart focused once the glass arrives. */
  useEffect(() => {
    const want = chartFocusRef.current;
    if (want === null || at !== want) return;
    chartFocusRef.current = null;
    const active = document.activeElement;
    if (!active || active === document.body || active.classList.contains("gd-growth-plot")) {
      document.querySelector<HTMLElement>(".gd-growth-plot")?.focus({ preventScroll: true });
    }
  }, [at]);
  const pickedHead = journey?.head ?? null;
  // Back on the glass, or with a new text on it: its layer has a head of its own again.
  const onLayerGlass = !walking && insidePart === null && kindOf(at, layerCount) === "layer" && journey !== null;
  useEffect(() => {
    if (!onLayerGlass) return;
    fromGlass.current = glassHead(at - 3);
    journey?.setHead(fromGlass.current);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [onLayerGlass, at, flow]);
  /** A head picked on an attention page goes into the link, so the link opens the same view. */
  const showHead = useCallback((head: number | null) => {
    fromGlass.current = null;
    journey?.setHead(head);
    if (!insidePart || !isHeadScoped(insidePart) || !flow || flow.empty || !journey) return;
    const nextHash = hashAt(insidePart, journey.slot, head);
    if (window.location.hash !== nextHash) {
      window.history.replaceState(window.history.state, "", `${window.location.pathname}${window.location.search}${nextHash}`);
    }
  }, [journey, flow, insidePart, hashAt]);
  const pickedNeuron = journey?.neuron ?? null;
  /** The same for a neuron on the MLP pages. */
  const showNeuron = useCallback((n: number) => {
    journey?.setNeuron(n);
    if (!insidePart || !isNeuronScoped(insidePart) || !flow || flow.empty || !journey) return;
    const nextHash = hashAt(insidePart, journey.slot, null, n);
    if (window.location.hash !== nextHash) {
      window.history.replaceState(window.history.state, "", `${window.location.pathname}${window.location.search}${nextHash}`);
    }
  }, [journey, flow, insidePart, hashAt]);
  const pickedWord = journey?.word ?? null;
  /** The same for a candidate on the way out. */
  const showWord = useCallback((id: number) => {
    journey?.setWord(id);
    if (!insidePart || !isWordScoped(insidePart)) return;
    const nextHash = partToHash(insidePart, 0, null, null, id);
    if (window.location.hash !== nextHash) {
      window.history.replaceState(window.history.state, "", `${window.location.pathname}${window.location.search}${nextHash}`);
    }
  }, [journey, insidePart]);
  /** A layer picked inside a step moves the glass and keeps layer-scoped hash URLs in sync. */
  const showLayer = useCallback((slot: number) => {
    if (insidePart === null) {
      if (kindOf(at, layerCount) === "layer") glass.current?.go(slot + 3);
    } else if (layerCount > 0) {
      setAt(slot + 3);
    }
    journey?.setSlot(slot);
    const layerNum = flow && !flow.empty ? flow.layers[slot + 1]?.layer : undefined;
    if (layerNum !== undefined) {
      setFlowState({ selLayerNum: layerNum, selLayerTime: timeOf(flow!.empty ? [] : flow!.layers, slot) });
      if (insidePart && isLayerScoped(insidePart)) {
        const nextHash = hashAt(insidePart, slot, pickedHead);
        if (window.location.hash !== nextHash) {
          window.history.replaceState(window.history.state, "", `${window.location.pathname}${window.location.search}${nextHash}`);
        }
      }
    }
  }, [at, layerCount, journey, flow, insidePart, pickedHead, setFlowState, hashAt]);

  // Resolve any requested layer number from the initial/updated URL hash once flow data is ready.
  useEffect(() => {
    if (!flow || flow.empty || !journey) return;
    if (pendingHashHeadRef.current !== null) {
      journey.setHead(pendingHashHeadRef.current);
      pendingHashHeadRef.current = null;
    }
    if (pendingHashWordRef.current !== null) {
      journey.setWord(pendingHashWordRef.current);
      pendingHashWordRef.current = null;
    }
    const reqLayer = pendingHashLayerRef.current;
    const reqNeuron = pendingHashNeuronRef.current;
    pendingHashNeuronRef.current = null;
    if (reqLayer === null) return;
    pendingHashLayerRef.current = null;
    const { slot, layer } = nearestLayerSlot(flow.layers, reqLayer.layerNum, reqLayer.time);
    journey.setSlot(slot);
    // A neuron belongs to its layer: when the link asked for a layer that is not there, it means nothing.
    if (reqNeuron !== null && layer === reqLayer.layerNum) journey.setNeuron(reqNeuron, slot);
    setFlowState({ selLayerNum: layer, selLayerTime: timeOf(flow.layers, slot) });
    if (insidePart && isLayerScoped(insidePart) && layer !== reqLayer.layerNum) {
      const clampedHash = hashAt(insidePart, slot, pickedHead);
      window.history.replaceState(window.history.state, "", `${window.location.pathname}${window.location.search}${clampedHash}`);
    }
  }, [flow, journey, insidePart, setFlowState, hashAt]);

  // Sync with browser Back/Forward and direct `#flow/...` hash changes.
  // Keep a single stable listener pair via ref so re-renders never detach listeners mid-dispatch.
  const syncFromHashRef = useRef<() => void>(() => {});
  syncFromHashRef.current = () => {
    const landing = startFromHash(window.location.hash);
    setStart(landing);
    if (!pressing.current) setReturnStep(history.state?.returnStep);
    if (landing?.view === "walk") {
      tutorial.close();
      setToursShown(false);
      setReturnTour(null);
      setInsidePart(null);
      setAzOpen(false);
      return;
    }
    if (isAzHash(window.location.hash)) {
      if (!azOpen) { rememberPlace(); setReturning(!pressing.current); }
      tutorial.close();
      setToursShown(false);
      setAzOpen(true);
      setInsidePart("transformer");
      return;
    }
    const parsed = parseFlowHash(window.location.hash);
    if (!parsed) {
      setAzOpen(false);
      if (insidePart !== null) {
        if (returnTour) {
          const rt = returnTour;
          setReturnTour(null);
          setInsidePart(null);
          tutorial.resume(rt.id, rt.at);
          return;
        }
        const returnPart = lastInsidePartRef.current;
        if (returnPart && returnPart !== "transformer" && returnPart !== "model" && journey) {
          setAt(momentForPart(returnPart, journey.slot, layerCount));
        }
        setInsidePart(null);
      }
      return;
    }
    // Opening a part sets the page first and the address after it, so a page that differs here came from Back or Forward.
    if (azOpen || parsed.partId !== insidePart) { rememberPlace(); setReturning(!pressing.current); }
    setAzOpen(false);
    tutorial.close();
    setToursShown(false);
    setInsidePart(parsed.partId);
    if (parsed.partId !== "transformer" && parsed.partId !== "model") {
      lastInsidePartRef.current = parsed.partId;
    }
    const linkedHead = headFromHash(window.location.hash);
    if (linkedHead !== null) {
      if (journey) journey.setHead(linkedHead);
      else pendingHashHeadRef.current = linkedHead;
    }
    const linkedWord = wordFromHash(window.location.hash);
    if (linkedWord !== null) {
      if (journey) journey.setWord(linkedWord);
      else pendingHashWordRef.current = linkedWord;
    }
    const linkedNeuron = neuronFromHash(window.location.hash);
    if (parsed.layerNum !== null) {
      if (flow && !flow.empty && journey) {
        const { slot, layer } = nearestLayerSlot(flow.layers, parsed.layerNum, parsed.time);
        journey.setSlot(slot);
        if (linkedNeuron !== null && layer === parsed.layerNum) journey.setNeuron(linkedNeuron, slot);
        const time = timeOf(flow.layers, slot), was = useLab.getState().flowState;
        if (was.selLayerNum !== layer || was.selLayerTime !== time) setFlowState({ selLayerNum: layer, selLayerTime: time });
        if (isLayerScoped(parsed.partId) && layer !== parsed.layerNum) {
          const clampedHash = hashAt(parsed.partId, slot, pickedHead);
          window.history.replaceState(window.history.state, "", `${window.location.pathname}${window.location.search}${clampedHash}`);
        }
      } else {
        pendingHashLayerRef.current = { layerNum: parsed.layerNum, time: parsed.time };
        pendingHashNeuronRef.current = linkedNeuron;
      }
    }
  };
  useEffect(() => {
    const onNav = () => syncFromHashRef.current();
    window.addEventListener("hashchange", onNav);
    window.addEventListener("popstate", onNav);
    return () => {
      window.removeEventListener("hashchange", onNav);
      window.removeEventListener("popstate", onNav);
    };
  }, []);

  const openPart = useCallback((id: PartId, section?: string) => {
    rememberPlace();
    setReturning(false);
    setAzOpen(false);
    setTargetSection(section ?? null);
    tutorial.close();
    setToursShown(false);
    if (id !== "transformer" && id !== "model") {
      lastInsidePartRef.current = id;
    } else if (insidePart === null) {
      lastInsidePartRef.current = null;
    }
    // The map and the layer pages start on the strongest head of all again.
    const drop = !walking && pickedHead !== null && pickedHead === fromGlass.current && !isHeadScoped(id);
    if (drop) { journey?.setHead(null); fromGlass.current = null; }
    const nextHash = hashAt(id, journey?.slot ?? 0, drop ? null : pickedHead, pickedNeuron, pickedWord);
    setInsidePart(id);
    if (window.location.hash !== nextHash) {
      setHash(nextHash);
    }
  }, [journey, insidePart, pickedHead, pickedNeuron, pickedWord, tutorial, hashAt, walking, returnStep]);

  const openAz = useCallback(() => {
    rememberPlace();
    setReturning(false);
    tutorial.close();
    setToursShown(false);
    setAzOpen(true);
    setInsidePart("transformer");
    if (window.location.hash !== "#flow/a-z") {
      setHash("#flow/a-z");
    }
  }, [tutorial, returnStep]);

  /** The start of the page: the reader's words on the glass. Nothing they wrote or set is touched. */
  const goHome = useCallback(() => {
    rememberPlace();
    tutorial.close();
    setToursShown(false);
    setReturnTour(null);
    setAzOpen(false);
    setAt(0);
    lastInsidePartRef.current = null;
    if (insidePart === null) glass.current?.go(0);
    setInsidePart(null);
    setStart({ view: "glass", step: null });
    setReturnStep(undefined);
    if (window.location.hash !== GLASS_HASH) window.history.pushState(null, "", GLASS_HASH);
    document.querySelector(".main")?.scrollTo(0, 0);
  }, [insidePart, tutorial]);
  useEffect(() => {
    const resume = () => { if (!walking) window.location.hash = "#flow"; };
    window.addEventListener(FLOW_HOME, resume);
    return () => window.removeEventListener(FLOW_HOME, resume);
  }, [walking]);

  const openPartFromTour = useCallback((id: PartId) => {
    if (tutorial.open) {
      setReturnTour({
        id: tutorial.open.id,
        title: tutorial.open.title,
        at: tutorial.at,
        total: tutorial.open.steps.length,
      });
    }
    openPart(id);
  }, [tutorial.open, tutorial.at, openPart]);

  const returnToTour = useCallback(() => {
    if (!returnTour) return;
    const rt = returnTour;
    setReturnTour(null);
    setAzOpen(false);
    setInsidePart(null);
    setStart({ view: "glass", step: null });
    setReturnStep(undefined);
    if (window.location.hash !== GLASS_HASH) window.history.pushState(null, "", GLASS_HASH);
    tutorial.resume(rt.id, rt.at);
  }, [returnTour, tutorial]);

  const backOut = useCallback(() => {
    if (azOpen) {
      openPart("transformer");
      return;
    }
    if (!insidePart) return;
    const parent = parentOf(insidePart);
    if (parent) {
      openPart(parent);
      return;
    }
    if (returnTour) {
      returnToTour();
      return;
    }
    if (returnStep) {
      window.location.hash = returnStep;
      return;
    }
    const returnPart = lastInsidePartRef.current;
    if (returnPart && journey) {
      setAt(momentForPart(returnPart, journey.slot, layerCount));
    }
    setInsidePart(null);
    setStart({ view: "glass", step: null });
    setReturnStep(undefined);
    if (window.location.hash !== GLASS_HASH) window.history.pushState(null, "", GLASS_HASH);
  }, [azOpen, insidePart, openPart, returnTour, returnToTour, journey, layerCount, returnStep]);
  useEffect(() => {
    if (selLayerNum === null || selLayerNum < 0 || !flow || flow.empty || !journey || !layerCount) return;
    const slot = journey.slot;
    journey.setSlot(slot);
    const layer = flow.layers[slot + 1].layer, time = timeOf(flow.layers, slot);
    if (layer !== selLayerNum || time !== selLayerTime) {
      setFlowState({ selLayerNum: layer, selLayerTime: time });
    }
    const k = slot + 3;
    if (insidePart === null) {
      if (kindOf(at, layerCount) === "layer" && k !== at) glass.current?.go(k);
    } else if (k !== at) {
      setAt(k);
    }
    if (insidePart && isLayerScoped(insidePart)) {
      const nextHash = hashAt(insidePart, slot, pickedHead, journey?.slot === slot ? pickedNeuron : null);
      if (window.location.hash !== nextHash) {
        window.history.replaceState(window.history.state, "", `${window.location.pathname}${window.location.search}${nextHash}`);
      }
    }
    // Only a new choice of layer moves the glass; the glass moving is handled above.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selLayerNum, selLayerTime, flow]);

  /** Leave the tutorial and open the controls that go with one of its steps. */
  const showControls = (step: Step) => {
    const station = step.station ?? ({ map: 5, heads: 5, filter: 7 } as Record<string, number>)[step.id];
    const id = STEPS.find((s) => s.station === station)?.id ?? step.id;
    setReturnTour(null);
    tutorial.close();
    setToursShown(false);
    setAt(momentForStep(id, at, layerCount));
    closer.setShown(true);
    closer.setWhole(false);
    closer.setOpen({ ...closer.open, [id]: true });
    if (station === 7) setSamplerOpenSignal((n) => n + 1);
    else if (station !== 2 && station !== 5) setOpenEdit((p) => ({ ...p, [station]: true }));
    window.setTimeout(() => {
      document.querySelector(`[data-step-row="${id}"]`)?.scrollIntoView({ block: "start", behavior: "instant" as ScrollBehavior });
    }, 0);
  };

  const handleRerun = async () => {
    const cur = useLab.getState().flowState;
    if (!cur.flow || cur.flow.empty) return;
    const prevFlow = cur.flow;
    const prevPreview = preview;
    const fromStation = cur.staleFrom !== null ? cur.staleFrom - 1 : 5;
    const startEditCounter = cur.editCounter;
    const d = await fetchFlow({ isRerun: true, keepChanges: true });
    if (d && !d.empty) {
      if (useLab.getState().flowState.editCounter === startEditCounter) {
        setFlowState({
          before: { flow: prevFlow, preview: prevPreview, fromStation },
          staleFrom: null,
        });
      }
    }
  };

  const handleNextToken = async () => {
    if (generating || playRunRef.current || editBusyRef.current || !canGenerate()) return;
    setFlowState({ before: null, staleFrom: null });
    await runMuted(() => generate(1, false));
    await fetchFlow({ keepChanges: true });
  };

  const handleStop = () => {
    const run = playRunRef.current;
    playRunRef.current = null;
    const stopping = api.post("/stop").catch(() => {});
    if (run) {
      run.stopping = stopping;
      run.abort.abort();
    }
    setPlaying(false);
  };

  const handlePlay = async () => {
    if (generating || playRunRef.current || editBusyRef.current || !canGenerate()) return;
    const myId = ++playSeqRef.current;
    const ac = new AbortController();
    const run: { id: number; abort: AbortController; stopping?: Promise<unknown> } = { id: myId, abort: ac };
    playRunRef.current = run;
    setPlaying(true);
    setFlowState({ before: null, staleFrom: null });
    try {
      for (let step = 0; step < PLAY_LIMIT; step++) {
        if (ac.signal.aborted || playRunRef.current?.id !== myId) break;
        const r = await runMuted(() => generate(1, false, step > 0));
        if (ac.signal.aborted || playRunRef.current?.id !== myId) break;
        await fetchFlow({ keepChanges: true });
        if (ac.signal.aborted || playRunRef.current?.id !== myId) break;
        setFlowState({ before: null, staleFrom: null });
        const { lastStep, info: liveInfo, state: liveState } = useLab.getState();
        const lastId = lastStep?.chosen?.id;
        const ended = !liveState?.sampler?.ignore_eos && (lastId === liveInfo?.eos || lastId === 0);
        if (r.count === 0 || r.reason === "context_limit" || r.reason === "stop string" || ended) break;
        await sleepAbortable(400, ac.signal);
      }
    } finally {
      if (playRunRef.current?.id === myId) {
        playRunRef.current = null;
        setPlaying(false);
      }
      // Read the page again after Stop, so it can say that the reader ended the run.
      if (run.stopping) {
        await run.stopping;
        if (!playRunRef.current && !useLab.getState().generating) await fetchFlow({ keepChanges: true });
      }
    }
  };

  const isStale = (station: number) => staleFrom !== null && station >= staleFrom;
  const isFirstStale = (station: number) => staleFrom !== null && station === staleFrom;


  const stationClass = (station: number) => {
    return [
      "flow-station",
      isStale(station) ? "stale" : "",
    ]
      .filter(Boolean)
      .join(" ");
  };

  const renderChanges = (station: number) => {
    const list = changes[station] ?? [];
    if (!list.length) return null;
    return list.map((ch) => (
      <span key={ch.id} className="flow-change-item">
        <span className="pill warn">Changed: {ch.label}</span>
        <button
          type="button"
          className="link-btn"
          disabled={busy}
          onClick={() => handleUndo(station, ch.id)}
        >
          Undo
        </button>
      </span>
    ));
  };

  // Station 1 actions
  const applyPrompt = () => {
    return withEditLock(async () => {
      const curState = useLab.getState().state;
      if (!curState) return;
      const prevCompose = JSON.parse(JSON.stringify(curState.compose));
      const nextCompose =
        curState.compose.mode === "raw"
          ? { ...curState.compose, raw: draftRaw }
          : { ...curState.compose, messages: draftMsgs };
      try {
        await runMuted(() => useLab.getState().act("/compose", nextCompose));
      } catch (e: any) {
        setError(`Your text could not be used: ${String(e.message || e)}`);
        return;
      }
      setError(null);
      setOpenEdit((p) => ({ ...p, 1: false }));
      markEdited(1, {
        label: "Prompt edited",
        undo: async () => {
          await runMuted(() => useLab.getState().act("/compose", prevCompose));
        },
      });
    });
  };

  const lastUser = state?.compose.messages.map((m) => m.role).lastIndexOf("user") ?? -1;
  const promptText = state?.compose.mode === "raw" ? state.compose.raw : state?.compose.messages[lastUser]?.content ?? "";
  /** Text typed on the glass replaces the last message and is run straight away. */
  const writePrompt = (text: string) => withEditLock(async () => {
    const compose = useLab.getState().state?.compose;
    if (!compose) return;
    const messages = lastUser >= 0
      ? compose.messages.map((m, i) => (i === lastUser ? { ...m, content: text } : m))
      : [...compose.messages, { role: "user", content: text }];
    try {
      await runMuted(() => useLab.getState().act("/compose", compose.mode === "raw" ? { ...compose, raw: text } : { ...compose, messages }));
      // Edits to single tokens belonged to the old text. The results stay marked as old until the new ones are here.
      setFlowState((prev) => ({ before: null, staleFrom: 2, changes: Object.fromEntries(Object.entries(prev.changes).filter(([k]) => Number(k) > 3)) }));
      if (await fetchFlow({ keepChanges: true })) setFlowState({ staleFrom: null });
    } catch (e: any) {
      setError(`Your text could not be used: ${String(e.message || e)}`);
    }
  });

  // Station 2 action
  const toggleChatTemplate = (useChat: boolean) => {
    if (busy) return;
    withEditLock(async () => {
      const curState = useLab.getState().state;
      if (!curState) return;
      const prevMode = curState.compose.mode;
      const nextMode = useChat ? "chat" : "raw";
      if (prevMode === nextMode) return;
      setPendingTemplate(useChat);
      try {
        await runMuted(() => useLab.getState().act("/compose", { mode: nextMode }));
        markEdited(2, {
          label: useChat ? "Chat template on" : "Chat template off",
          undo: async () => {
            await runMuted(() => useLab.getState().act("/compose", { mode: prevMode }));
          },
        });
      } finally {
        setPendingTemplate(null);
      }
    });
  };

  // Station 3 tokens + prompt/gen breakdown
  const displayTokens = useMemo(() => {
    if (!flow || flow.empty) return [];
    if (isStale(3)) return flow.tokens;
    if (!state) return flow.tokens;
    return state.tokens.map((t) => ({
      i: t.i,
      uid: t.uid,
      id: t.id,
      text: t.text,
      special: t.piece.startsWith("<|") && t.piece.endsWith("|>"),
      hidden: t.hidden,
    }));
  }, [flow, state, staleFrom]);

  const { nPromptTokens, nGenTokens } = useMemo(() => {
    const srcTokens = state?.tokens ?? [];
    let gen = 0;
    for (const t of srcTokens) {
      if (t.src === "gen") gen++;
    }
    return { nPromptTokens: Math.max(0, srcTokens.length - gen), nGenTokens: gen };
  }, [state?.tokens]);

  const activeTok = useMemo(() => {
    if (selTokUid === null) return null;
    return displayTokens.find((t) => (t.uid ?? t.i) === selTokUid) ?? null;
  }, [displayTokens, selTokUid]);

  const hideToken = (uid: number, idx: number, currentlyHidden: boolean, tokText: string) => {
    return withEditLock(async () => {
      const op = uid !== undefined ? { op: "hide_uid", uid, hidden: !currentlyHidden } : { op: "hide", indices: [idx], hidden: !currentlyHidden };
      await runMuted(() => useLab.getState().act("/context", op));
      markEdited(3, {
        label: currentlyHidden ? `Unhid “${tokText}”` : `Hid “${tokText}”`,
        uid,
        undo: async () => {
          const undoOp = uid !== undefined ? { op: "hide_uid", uid, hidden: currentlyHidden } : { op: "hide", indices: [idx], hidden: currentlyHidden };
          await runMuted(() => useLab.getState().act("/context", undoOp));
        },
      });
    });
  };

  const replaceToken = (uid: number, idx: number, oldId: number, newId: number, oldText: string) => {
    return withEditLock(async () => {
      const prevTokens = useLab.getState().state?.tokens ?? [];
      const curIdx = prevTokens.findIndex((t) => t.uid === uid);
      const targetIdx = curIdx >= 0 ? curIdx : idx;
      await runMuted(() => useLab.getState().act("/context", { op: "replace_uid", uid, id: newId }));
      const nextTokens = useLab.getState().state?.tokens ?? [];
      const replacedUid = nextTokens[targetIdx]?.uid ?? uid;
      setSelTokUid(replacedUid);
      setReplacingTok(false);
      markEdited(3, {
        label: `Replaced “${oldText}”`,
        uid: replacedUid,
        undo: async () => {
          await runMuted(() => useLab.getState().act("/context", { op: "replace_uid", uid: replacedUid, id: oldId }));
        },
      });
    });
  };

  const deleteToken = (uid: number, idx: number, oldId: number, oldText: string) => {
    return withEditLock(async () => {
      const prevTokens = useLab.getState().state?.tokens ?? [];
      const curIdx = prevTokens.findIndex((t) => t.uid === uid);
      const targetIdx = curIdx >= 0 ? curIdx : idx;
      const afterUid = targetIdx > 0 ? prevTokens[targetIdx - 1]?.uid ?? null : null;
      const beforeUid = targetIdx + 1 < prevTokens.length ? prevTokens[targetIdx + 1]?.uid ?? null : null;
      await runMuted(() => useLab.getState().act("/context", { op: "delete_uid", uid }));
      setSelTokUid(null);
      markEdited(3, {
        label: `Deleted “${oldText}”`,
        undo: async () => {
          await runMuted(() =>
            useLab.getState().act("/context", {
              op: "insert_uid",
              after_uid: afterUid,
              before_uid: beforeUid,
              fallback_at: targetIdx,
              ids: [oldId],
            }),
          );
        },
      });
    });
  };

  // Station 4 decoded embedding strips
  const embStrips = useMemo(() => {
    if (!flow || flow.empty) return null;
    return decode(flow.embeddings.strips);
  }, [flow, theme]);

  const addEmbNoise = () => {
    return withEditLock(async () => {
      const std = noiseStd;
      const res = await runMuted(() =>
        useLab.getState().act("/interventions", { type: "noise", hook: "embed", layer: "all", std, seed: 1 }),
      );
      const createdId: number | undefined = res?.created?.id;
      markEdited(4, {
        label: `Added noise σ=${std}`,
        ivId: createdId,
        undo: async () => {
          if (createdId !== undefined) {
            await runMuted(() =>
              api.del(`/interventions/${createdId}`).then((s) => useLab.getState().setState(s)),
            );
          }
        },
      });
    });
  };

  const addEmbBlend = () => {
    return withEditLock(async () => {
      if (!flow || flow.empty || mixTok === null) return;
      const targetIdx = selEmbIdx !== null && selEmbIdx < flow.tokens.length ? selEmbIdx : flow.pos;
      const tok = mixTok;
      const alpha = mixAlpha;
      const res = await runMuted(() =>
        useLab.getState().act("/interventions", {
          type: "embed_mix",
          token: tok,
          alpha,
          positions: [targetIdx],
        }),
      );
      const createdId: number | undefined = res?.created?.id;
      markEdited(4, {
        label: `Blended #${tok} (α=${alpha})`,
        ivId: createdId,
        undo: async () => {
          if (createdId !== undefined) {
            await runMuted(() =>
              api.del(`/interventions/${createdId}`).then((s) => useLab.getState().setState(s)),
            );
          }
        },
      });
    });
  };

  // Station 6 actions (Ban / Boost +5 / Pick)
  const addLogitBias = (id: number, text: string, ban: boolean) => {
    return withEditLock(async () => {
      const res = await runMuted(() =>
        useLab.getState().act("/interventions", {
          type: "logit_bias",
          token: id,
          bias: ban ? 0 : 5,
          ban,
          label: text,
        }),
      );
      const createdId: number | undefined = res?.created?.id;
      markEdited(6, {
        label: ban ? `Banned “${text}”` : `Boosted “${text}” +5`,
        ivId: createdId,
        undo: async () => {
          if (createdId !== undefined) {
            await runMuted(() =>
              api.del(`/interventions/${createdId}`).then((s) => useLab.getState().setState(s)),
            );
          }
        },
      });
    });
  };

  const pickToken = (id: number) => {
    if (!canGenerate()) return;
    return withEditLock(async () => {
      setFlowState({ before: null, staleFrom: null });
      await runMuted(() => useLab.getState().act("/pick", { id }));
      await fetchFlow({ keepChanges: true });
    });
  };

  // Station 7 actions
  const handleSamplerDraft = (patch: Partial<LocalSamplerCfg>) => {
    setLocalSampler((prev) => ({ ...prev, ...patch }));
  };

  const handleSamplerCommit = async (patch: Partial<LocalSamplerCfg>) => {
    const attempt = ++samplerCommitSeq.current;
    samplerPendingRef.current += 1;
    setSamplerPending(n => n + 1);
    setSamplerFailure(null);
    let saved = false;
    try {
      await runMuted(() => useLab.getState().act("/sampler", patch));
      saved = true;
      useLab.getState().setError(null);
      const curStale = useLab.getState().flowState.staleFrom;
      if (curStale === null || curStale > 7) {
        const result = await fetchFlow({ keepChanges: true });
        if (!result && attempt === samplerCommitSeq.current) {
          setSamplerFailure({ phase: "result", message: "The settings were saved, but their result could not be loaded. Retry the saved sampler result." });
        }
      }
    } catch (e: any) {
      if (attempt !== samplerCommitSeq.current) return;
      const message = `Sampler settings were not saved: ${String(e.message || e)}`;
      if (!saved) {
        const actual = useLab.getState().state?.sampler;
        if (isSamplerInitialized(actual)) setLocalSampler({ mode: actual.mode === "greedy" ? "greedy" : "sample", temperature: actual.temperature, top_k: actual.top_k, top_p: actual.top_p, min_p: actual.min_p });
      }
      setError(message);
      setSamplerFailure({ phase: saved ? "result" : "save", message, patch });
    } finally {
      samplerPendingRef.current -= 1;
      setSamplerPending(n => n - 1);
    }
  };

  const retrySampler = async () => {
    if (samplerPendingRef.current || loading || !samplerFailure) return;
    if (samplerFailure.phase === "save") {
      const patch = samplerFailure.patch ?? {};
      setLocalSampler(previous => ({ ...previous, ...patch }));
      await handleSamplerCommit(patch);
      return;
    }
    const result = await fetchFlow({ keepChanges: true });
    if (result) {
      setSamplerFailure(null);
      setError(null);
    }
  };

  /** Saves settings chosen by a button, the same way as the sliders do. */
  const saveSampler = (patch: Partial<LocalSamplerCfg> & { seed?: number }) => {
    const { seed: _seed, ...local } = patch;
    if (Object.keys(local).length) handleSamplerDraft(local);
    return handleSamplerCommit(patch);
  };
  /** The reader's own settings while the loosened ones are in use, as the server had them. */
  const [keptSampler, setKeptSampler] = useState<Partial<LocalSamplerCfg> | null>(null);
  const flowActs: FlowActs = {
    busy: busy || samplerPending > 0 || loading || staleFrom !== null,
    loosen: () => {
      const s = useLab.getState().state?.sampler;
      if (!isSamplerInitialized(s)) return;
      setKeptSampler({ mode: s.mode, temperature: s.temperature, top_k: s.top_k, top_p: s.top_p, min_p: s.min_p });
      saveSampler(OWN_CHANCES);
    },
    restore: keptSampler ? () => { saveSampler(keptSampler); setKeptSampler(null); } : null,
    drawAgain: () => { saveSampler({ seed: 1 + Math.floor(Math.random() * 99999) }); },
    canAdd: !(generating || playing || editBusy || generationBlocked || full),
    playing,
    add: handleNextToken, play: handlePlay, stop: handleStop,
  };

  // Active logit bias map for badges in station 6
  const biasBadges = useMemo(() => {
    const m = new Map<number, string>();
    for (const iv of state?.interventions ?? []) {
      if (iv.enabled && iv.type === "logit_bias") {
        m.set(Number(iv.token), iv.ban ? "banned" : `${iv.bias > 0 ? "+" : ""}${iv.bias}`);
      }
    }
    return m;
  }, [state?.interventions]);

  const showStation6Diff = Boolean(before && before.fromStation <= 5 && flow && !flow.empty);
  const showStation7Diff = Boolean(before && before.fromStation === 6 && flow && !flow.empty);

  const beforeTopMap = useMemo(() => {
    const m = new Map<number, number>();
    if (showStation6Diff && before) {
      for (const r of before.flow.top) m.set(r.id, r.p);
    }
    return m;
  }, [showStation6Diff, before]);

  const station6Summary = useMemo(() => {
    if (!showStation6Diff || !before || !flow || flow.empty) return null;
    return summarizeShift(before.flow.top, flow.top);
  }, [showStation6Diff, before, flow]);

  const station7Summary = useMemo(() => {
    if (!showStation7Diff || !before?.preview || !preview) return null;
    return summarizeShift(before.preview.rows, preview.rows);
  }, [showStation7Diff, before, preview]);

  const station6Top = useMemo(() => (flow && !flow.empty ? flow.top.slice(0, 6) : []), [flow]);

  // Visible embedding indices (cap to last 8 tokens if long, keeping selected)
  const visibleEmbIndices = useMemo(() => {
    if (!flow || flow.empty) return [];
    const T = flow.tokens.length;
    if (T <= 10) return Array.from({ length: T }, (_, i) => i);
    const tail = Array.from({ length: 8 }, (_, k) => T - 8 + k);
    if (selEmbIdx !== null && selEmbIdx >= 0 && selEmbIdx < T && !tail.includes(selEmbIdx)) {
      return [selEmbIdx, ...tail];
    }
    return tail;
  }, [flow, selEmbIdx]);

  const embTargetIdx =
    flow && !flow.empty ? (selEmbIdx !== null && selEmbIdx < flow.tokens.length ? selEmbIdx : flow.pos) : 0;
  const useChatChecked =
    pendingTemplate !== null
      ? pendingTemplate
      : flow && !flow.empty && isStale(2)
        ? flow.compose.template_used
        : state?.compose.mode === "chat";

  const activeLogitTok = useMemo(() => {
    if (!flow || flow.empty) return null;
    const id = selLogitId ?? station6Top[0]?.id ?? null;
    if (id === null) return null;
    return flow.top.find((r) => r.id === id) ?? station6Top[0] ?? null;
  }, [flow, selLogitId, station6Top]);

  if (info?.arch?.state?.enabled) {
    return (
      <div className="flow-col" data-testid="flow-state-disabled">
        <div className="flow-head">
          <h1>Recurrent state-space model</h1>
          <p className="flow-lede">
            The step-by-step guide follows an ordinary text model. This one carries a memory of fixed size from token to token instead. Use the workbench below to watch that memory, change it and step through it.
          </p>
        </div>
        <StateWorkbench />
      </div>
    );
  }
  const special = modelShape(info).special;
  if (special) return <NotForModel title="Flow" special={special} />;

  const rootCls = [
    "flow-col",
    flowDetailed ? "detailed" : "",
    tutorial.open ? "touring" : "",
  ]
    .filter(Boolean)
    .join(" ");
  const stepIsStale = (id: string) => staleFrom !== null && staleFrom <= stepById[id].stale;
  const stepStation = (id: string) => (
    <StepStation id={id} detailed={flowDetailed} stale={stepIsStale(id)} />
  );

  return (
    <div className={rootCls} ref={colRef}>
      {state && !trouble && (loading || rerunning || samplerPending > 0 || !matchesServerCfg(localSampler, flowSamplerCfg ?? undefined)) && (
        <div className="row flow-controls" role="status">
          <Loading on={loading || rerunning} label={rerunning ? "Running your change…" : "Reading your text…"} />
          {!loading && !rerunning && <span className="faint">Working out the new chances…</span>}
        </div>
      )}

      {samplerFailure && <div className="flow-sampler-failure row" role="alert">
        <span>{samplerFailure.message}</span>
        <button type="button" className="btn sm" disabled={samplerPending > 0 || loading || rerunning} onClick={retrySampler}>
          {samplerFailure.phase === "save" ? "Retry saving sampler settings" : "Retry saved sampler result"}
        </button>
      </div>}
      {staleFrom !== null && flow && !flow.empty && (
        <div className="row jr-stalebar" role="status">
          <span>Your change hasn’t been run yet, so everything after it is out of date.</span>
          <button type="button" className="btn sm primary" disabled={rerunning} onClick={handleRerun}>
            {rerunning ? "Rerunning…" : "Rerun now"}
          </button>
        </div>
      )}
      {(station6Summary ?? station7Summary) && (
        <Narrator stepLabel="Rerun done" caption={station6Summary ?? station7Summary} progress={1} />
      )}

      {!trouble && <ErrorBox error={error} />}
      {walking && error && !trouble && staleFrom === null && (
        <button className="btn" disabled={loading} onClick={() => void fetchFlow({ keepChanges: true })}>Try again</button>
      )}

      {!state && <Opening tab="flow" />}

      {state && flow?.empty && (
        <NoPrompt />
      )}

      {state && journey && tutorial.open && (
        <JourneyProvider value={journey}>
          <TutorialPlayer
            t={{ ...tutorial, open: tutorial.open }}
            detailed={flowDetailed}
            onTry={showControls}
            onOpenPart={openPartFromTour}
            actions={(step) => (step.id === "append" || step.id === "loop") && (
              <>
                <button type="button" className="btn primary" disabled={!flowActs.canAdd} onClick={handleNextToken}>
                  Add the token
                </button>
                {step.id === "loop" && (playing
                  ? <button type="button" className="btn" onClick={handleStop}>Stop</button>
                  : <button type="button" className="btn" disabled={!flowActs.canAdd} onClick={handlePlay}>Keep going ▶</button>)}
              </>
            )}
          />
        </JourneyProvider>
      )}

      {state && flow && !flow.empty && preview && journey && !tutorial.open && (() => {
        /** The steps that carry their own controls. Every other step is a plain explanation with its picture. */
        const stations: Record<string, () => React.ReactNode> = {
          text: () => (
            <section
            className={stationClass(1)}
            data-station="1"
            id="flow-step-text"
          >
            <span className="flow-num">{numberOf("text")}</span>
            <div className="card">
              <div className="card-head">
                <h3>{stepById.text.title}</h3>
                <span className="flow-term">
                  Prompt
                  <Info term="prompt" />
                </span>
                <span className="spacer" />
                <div className="row">
                  {renderChanges(1)}
                  <button
                    type="button"
                    className="btn sm ghost"
                    disabled={busy}
                    onClick={() => toggleEdit(1)}
                  >
                    {openEdit[1] ? "Close ▴" : "Change ▾"}
                  </button>
                </div>
              </div>
              <StepIntro id="text" />

              {!openEdit[1] ? (
                state.compose.mode === "raw" ? (
                  <p className="mono flow-prompt-text">{state.compose.raw || "(empty)"}</p>
                ) : (
                  <div className="col" style={{ gap: 6 }}>
                    {state.compose.messages.map((m, i) => (
                      <div key={i} className="row" style={{ alignItems: "baseline" }}>
                        <span className="pill">{m.role}</span>
                        <span className="mono flow-prompt-text">{m.content}</span>
                      </div>
                    ))}
                  </div>
                )
              ) : (
                <div className="flow-inline-edit">
                  {state.compose.mode === "raw" ? (
                    <textarea
                      className="input"
                      rows={3}
                      value={draftRaw}
                      aria-label="Prompt text"
                      onChange={(e) => setDraftRaw(e.target.value)}
                    />
                  ) : (
                    <div className="col" style={{ gap: 8 }}>
                      {draftMsgs.map((m, i) => (
                        <div key={i} className="col" style={{ gap: 4 }}>
                          <span className="pill" style={{ justifySelf: "start" }}>
                            {m.role}
                          </span>
                          <textarea
                            className="input"
                            rows={2}
                            value={m.content}
                            aria-label={`${m.role} message`}
                            onChange={(e) =>
                              setDraftMsgs((prev) =>
                                prev.map((x, j) => (j === i ? { ...x, content: e.target.value } : x)),
                              )
                            }
                          />
                        </div>
                      ))}
                    </div>
                  )}
                  <div className="row">
                    <button type="button" className="btn sm primary" disabled={busy} onClick={applyPrompt}>
                      Apply
                    </button>
                    <button type="button" className="btn sm ghost" onClick={() => toggleEdit(1)}>
                      Cancel
                    </button>
                  </div>
                </div>
              )}
              <StepMaths step={stepById.text} open={flowDetailed} />
            </div>
          </section>
          ),
          wrap: () => (
            <section
            className={stationClass(2)}
            data-station="2"
            id="flow-step-wrap"
          >
            <span className="flow-num">{numberOf("wrap")}</span>
            <div className="card">
              <div className="card-head">
                <h3>{stepById.wrap.title}</h3>
                <span className="flow-term">
                  Chat template
                  <Info term="chat_template" />
                </span>
                <span className="spacer" />
                <div className="row">
                  {isStale(2) ? <span className="pill warn">Out of date</span> : renderChanges(2)}
                  <Check label="Use chat template" checked={useChatChecked} onChange={toggleChatTemplate} />
                </div>
              </div>

              {isFirstStale(2) && (
                <div className="flow-rerun">
                  <button type="button" className="btn primary" disabled={rerunning} onClick={handleRerun}>
                    {rerunning ? "Rerunning…" : "Rerun from here"}
                  </button>
                  <span className="faint">Your change hasn&apos;t been run yet. These results are from before it.</span>
                </div>
              )}

              {!useChatChecked ? (
                <p className="flow-analogy">
                  Off, so the model sees plain text and simply continues it. <i>Like handing someone half a sentence.</i>
                </p>
              ) : (
                <>
                  <StepIntro id="wrap" />
                  {!isStale(2) && <TurnsVisual turns={parseTurns(state.tokens)} />}
                  <details open={isStale(2)}>
                    <summary className="faint">See it as one text, exactly as the model gets it</summary>
                    <div className="flow-rendered">
                      {renderTemplateText(isStale(2) ? flow.compose.rendered : state.text)}
                    </div>
                  </details>
                </>
              )}
              <StepMaths step={stepById.wrap} open={flowDetailed} />
            </div>
          </section>
          ),
          split: () => (
            <section
            className={stationClass(3)}
            data-station="3"
            id="flow-step-split"
          >
            <span className="flow-num">{numberOf("split")}</span>
            <div className="card">
              <div className="card-head">
                <h3>{stepById.split.title}</h3>
                <span className="flow-term">
                  Tokens
                  <Info term="token" />
                </span>
                <span className="spacer" />
                <div className="row">
                  <span className="faint">
                    Context: {nPromptTokens} from your prompt · {nGenTokens} generated
                  </span>
                  {isStale(3) ? <span className="pill warn">Out of date</span> : renderChanges(3)}
                  {!isStale(3) && (
                    <button
                      type="button"
                      className="btn sm ghost"
                      disabled={busy}
                      onClick={() => toggleEdit(3)}
                    >
                      {openEdit[3] ? "Close ▴" : "Change ▾"}
                    </button>
                  )}
                </div>
              </div>
              <StepIntro id="split" />

              {isFirstStale(3) && (
                <div className="flow-rerun">
                  <button type="button" className="btn primary" disabled={rerunning} onClick={handleRerun}>
                    {rerunning ? "Rerunning…" : "Rerun from here"}
                  </button>
                  <span className="faint">Your change hasn&apos;t been run yet. These results are from before it.</span>
                </div>
              )}

              <div className="flow-tok-list">
                {displayTokens.map((t) => {
                  const keyUid = t.uid ?? t.i;
                  const cls = [
                    "flow-tok",
                    selTokUid === keyUid ? "sel" : "",
                    t.special ? "special" : "",
                    t.hidden ? "hidden" : "",
                  ]
                    .filter(Boolean)
                    .join(" ");
                  return (
                    <button
                      key={`${keyUid}-${t.id}`}
                      type="button"
                      className={cls}
                      title={`#${t.i} · id ${t.id}${t.hidden ? " · hidden" : ""}`}
                      onClick={() => {
                        setSelTokUid(keyUid);
                        setOpenEdit((p) => ({ ...p, 3: true }));
                        setReplacingTok(false);
                      }}
                    >
                      <span className="chip-tok">{vis(t.text)}</span>
                      <small className="detail-only">{t.id}</small>
                    </button>
                  );
                })}
              </div>

              {openEdit[3] && !isStale(3) && (
                <div className="flow-inline-edit">
                  {activeTok ? (
                    <>
                      <div className="row">
                        <span className="faint">Token #{activeTok.i}</span>
                        <span className="chip-tok">{vis(activeTok.text)}</span>
                        <span className="faint num">id {activeTok.id}</span>
                        <Info term="token_id" />
                        <span className="spacer" />
                        <button
                          type="button"
                          className="btn sm"
                          disabled={busy}
                          onClick={() => setReplacingTok((v) => !v)}
                        >
                          Replace…
                        </button>
                        <button
                          type="button"
                          className={`btn sm${activeTok.hidden ? " active-toggle" : ""}`}
                          disabled={busy}
                          onClick={() =>
                            hideToken(activeTok.uid ?? activeTok.i, activeTok.i, activeTok.hidden, activeTok.text)
                          }
                        >
                          {activeTok.hidden ? "Unhide" : "Hide"}
                        </button>
                        <Info term="hide_token" />
                        <button
                          type="button"
                          className="btn sm danger"
                          disabled={busy || displayTokens.length <= 1}
                          onClick={() =>
                            deleteToken(activeTok.uid ?? activeTok.i, activeTok.i, activeTok.id, activeTok.text)
                          }
                        >
                          Delete
                        </button>
                      </div>
                      {activeTok.i === displayTokens.length - 1 && (
                        <p className="faint">
                          Note: hiding the last token has no effect on its own prediction (a token always sees itself).
                          {displayTokens.length > 1
                            ? ` Try hiding an earlier token like “${displayTokens[displayTokens.length - 2].text}” instead.`
                            : ""}
                        </p>
                      )}
                      {replacingTok && (
                        <TokenPicker
                          placeholder="replace with… (word or #id)"
                          onPick={(id) =>
                            replaceToken(activeTok.uid ?? activeTok.i, activeTok.i, activeTok.id, id, activeTok.text)
                          }
                        />
                      )}
                    </>
                  ) : (
                    <span className="faint">Click any token chip above to replace, hide, or delete it.</span>
                  )}
                </div>
              )}
              <StepMaths step={stepById.split} open={flowDetailed} />
            </div>
          </section>
          ),
          lookup: () => (
            <section
            className={stationClass(4)}
            data-station="4"
            id="flow-step-lookup"
          >
            <span className="flow-num">{numberOf("lookup")}</span>
            <div className="card">
              <div className="card-head">
                <h3>{stepById.lookup.title}</h3>
                <span className="flow-term">
                  Embeddings
                  <Info term="embedding" />
                </span>
                <span className="spacer" />
                <div className="row">
                  {isStale(4) ? <span className="pill warn">Out of date</span> : renderChanges(4)}
                  {!isStale(4) && (
                    <button
                      type="button"
                      className="btn sm ghost"
                      disabled={busy}
                      onClick={() => toggleEdit(4)}
                    >
                      {openEdit[4] ? "Close ▴" : "Change ▾"}
                    </button>
                  )}
                </div>
              </div>
              <StepIntro id="lookup" />

              {isFirstStale(4) && (
                <div className="flow-rerun">
                  <button type="button" className="btn primary" disabled={rerunning} onClick={handleRerun}>
                    {rerunning ? "Rerunning…" : "Rerun from here"}
                  </button>
                  <span className="faint">Your change hasn&apos;t been run yet. These results are from before it.</span>
                </div>
              )}

              {rerunning && isStale(4) ? (
                <Skeleton kind="bars" rows={4} />
              ) : (
                embStrips && (
                  <div className="col" style={{ gap: 5 }}>
                    {flow.tokens.length > visibleEmbIndices.length && (
                      <span className="faint">
                        Showing the last {visibleEmbIndices.length} of {flow.tokens.length} tokens. Click a strip to select it for blending.
                      </span>
                    )}
                    {visibleEmbIndices.map((ti, rowIdx) => {
                      const tok = flow.tokens[ti];
                      const vals = Array.from(embStrips.data.slice(ti * 48, ti * 48 + 48));
                      const maxAbs = Math.max(...vals.map(Math.abs), 1e-6);
                      const isLast = ti === flow.pos;
                      const isSelected = ti === embTargetIdx;
                      return (
                        <div
                          key={ti}
                          data-token-index={ti}
                          className={`flow-vec-row${isSelected ? " sel" : ""}`}
                          onClick={() => {
                            setSelEmbIdx(ti);
                          }}
                          title={`#${ti} ${vis(tok.text)} · size ${fmt(flow.embeddings.norms[ti], 2)}`}
                        >
                          <span className="chip-tok" style={{ justifySelf: "end", maxWidth: "100%", overflow: "hidden", textOverflow: "ellipsis" }}>
                            {vis(tok.text)}
                          </span>
                          <div
                            className="flow-vec"
                            style={{ height: isLast ? 20 : 16 } as React.CSSProperties}
                          >
                            {vals.map((v, j) => (
                              <span
                                key={j}
                                style={{ height: "100%", background: css("div", 0.5 + v / maxAbs / 2) }}
                              />
                            ))}
                          </div>
                          <span className="faint num detail-only" style={{ textAlign: "right" }}>
                            {fmt(flow.embeddings.norms[ti], 1)}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                )
              )}

              <p className="faint detail-only">
                {dModel > 48 ? `Each strip has 48 bars, and each bar averages about ${Math.round(dModel / 48)} of the ${dModel} numbers.` : `Each strip spreads the ${dModel} numbers over 48 bars.`} Blue is negative, orange positive.
              </p>

              {openEdit[4] && !isStale(4) && (
                <div className="flow-inline-edit">
                  <div className="row" style={{ alignItems: "end" }}>
                    <div style={{ flex: 1, minWidth: "min(180px, 100%)" }}>
                      <Slider
                        label="Noise on all embeddings (σ)"
                        info="noise"
                        compact
                        value={noiseStd}
                        min={0}
                        max={2}
                        step={0.05}
                        onChange={setNoiseStd}
                      />
                    </div>
                    <button type="button" className="btn sm primary" disabled={busy} onClick={addEmbNoise}>
                      Add noise
                    </button>
                  </div>
                  <div className="divider" />
                  <div className="col" style={{ gap: 6 }}>
                    <span className="label label-row">
                      Blend another token into #{embTargetIdx}{" "}
                      <span className="chip-tok">{vis(flow.tokens[embTargetIdx]?.text ?? "")}</span>
                      <Info term="soft_token" />
                    </span>
                    <TokenPicker placeholder="pick a token to blend in…" onPick={setMixTok} />
                    {mixTok !== null && (
                      <div className="row" style={{ alignItems: "end" }}>
                        <span className="pill">#{mixTok}</span>
                        <div style={{ flex: 1, minWidth: "min(160px, 100%)" }}>
                          <Slider
                            label="Blend strength (α)"
                            compact
                            value={mixAlpha}
                            min={0}
                            max={1}
                            step={0.05}
                            onChange={setMixAlpha}
                          />
                        </div>
                        <button type="button" className="btn sm primary" disabled={busy} onClick={addEmbBlend}>
                          Blend
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              )}
              <StepMaths step={stepById.lookup} open={flowDetailed} />
            </div>
          </section>
          ),
          repeat: () => (
            <StationLayers
            flow={flow}
            isStale={isStale(5)}
            isFirstStale={isFirstStale(5)}
            onRerun={handleRerun}
            rerunning={rerunning}
            busy={busy}
            changes={changes[5] ?? []}
            onEdit={(ch) => markEdited(5, ch)}
            onUndo={(id) => handleUndo(5, id)}
            runMuted={runMuted}
            withEditLock={withEditLock}
          />
          ),
          probs: () => (
            <section
            className={stationClass(6)}
            data-station="6"
            id="flow-step-probs"
          >
            <span className="flow-num">{numberOf("probs")}</span>
            <div className="card">
              <div className="card-head">
                <h3>{stepById.probs.title}</h3>
                <span className="flow-term">
                  Logits → probabilities
                  <Info term="logits" />
                </span>
                <span className="spacer" />
                <div className="row">
                  {isStale(6) ? (
                    <span className="pill warn">Out of date</span>
                  ) : (
                    <>
                      {showStation6Diff && <span className="pill ok">Rerun done</span>}
                      {renderChanges(6)}
                    </>
                  )}
                  {!isStale(6) && (
                    <button
                      type="button"
                      className="btn sm ghost"
                      disabled={busy}
                      onClick={() => toggleEdit(6)}
                    >
                      {openEdit[6] ? "Close ▴" : "Change ▾"}
                    </button>
                  )}
                </div>
              </div>
              <StepIntro id="probs" />

              {isFirstStale(6) && (
                <div className="flow-rerun">
                  <button type="button" className="btn primary" disabled={rerunning} onClick={handleRerun}>
                    {rerunning ? "Rerunning…" : "Rerun from here"}
                  </button>
                  <span className="faint">Your change hasn&apos;t been run yet. These results are from before it.</span>
                </div>
              )}

              {rerunning && isStale(6) ? (
                <Skeleton kind="bars" rows={5} />
              ) : (
                <>
                  {preview.stages[0] && (
                    <ChanceLine
                      slices={lineOf(preview.stages[0])}
                      hot={flow.top[0]?.id}
                      tall
                      label="Each candidate's share of 100% before sampling settings"
                    />
                  )}
                  <div className="col" style={{ gap: 4 }}>
                    {station6Top.map((r) => {
                      const prevP = beforeTopMap.get(r.id);
                      const badge = biasBadges.get(r.id);
                      const barVal = Math.max(0, Math.min(1, r.p));
                      return (
                        <div
                          key={r.id}
                          className={`flow-prob${selLogitId === r.id ? " chosen" : ""}`}
                        >
                          <button
                            type="button"
                            className="lbl-btn"
                            title={`#${r.id} · click to ban, boost, or pick`}
                            onClick={() => {
                              setSelLogitId(r.id);
                              setOpenEdit((p) => ({ ...p, 6: true }));
                            }}
                          >
                            {vis(r.text)}
                            {badge && <span className="pill warn" style={{ marginLeft: 6 }}>{badge}</span>}
                          </button>
                          <span className="track">
                            <span
                              className="fill"
                              style={
                                {
                                  display: "block",
                                  "--bar": barVal,
                                } as React.CSSProperties
                              }
                            />
                          </span>
                          <span className="v">
                            {showStation6Diff ? (
                              <>
                                {prevP !== undefined ? `${Math.round(prevP * 100)}%` : "new"} →{" "}
                                <FormattedNumber
                                  value={r.p}
                                  format={(v) => `${Math.round(v * 100)}%`}
                                />
                              </>
                            ) : (
                              <>
                                <FormattedNumber value={r.p} format={(v) => pct(v, 1)} />
                                <span className="detail-only"> · {fmt(r.logit, 1)}</span>
                              </>
                            )}
                          </span>
                        </div>
                      );
                    })}
                  </div>

                  {station6Summary && <p className="flow-say">{station6Summary}</p>}
                </>
              )}

              {openEdit[6] && !isStale(6) && activeLogitTok && (
                <div className="flow-inline-edit">
                  <div className="row">
                    <span className="faint">Selected token</span>
                    <span className="chip-tok">{vis(activeLogitTok.text)}</span>
                    <span className="faint num detail-only">logit {fmt(activeLogitTok.logit, 2)}</span>
                    <span className="spacer" />
                    <button
                      type="button"
                      className="btn sm"
                      disabled={busy}
                      onClick={() => addLogitBias(activeLogitTok.id, activeLogitTok.text, true)}
                    >
                      Ban
                    </button>
                    <button
                      type="button"
                      className="btn sm"
                      disabled={busy}
                      onClick={() => addLogitBias(activeLogitTok.id, activeLogitTok.text, false)}
                    >
                      Boost +5
                    </button>
                    <Info term="logit_bias" />
                    <button
                      type="button"
                      className="btn sm primary"
                      disabled={busy || generationBlocked}
                      onClick={() => pickToken(activeLogitTok.id)}
                    >
                      Pick now
                    </button>
                  </div>
                  <span className="faint">Click any candidate token above to ban, boost, or force it immediately.</span>
                </div>
              )}
              <StepMaths step={stepById.probs} open={flowDetailed} />
            </div>
          </section>
          ),
          dice: () => (
            <StationSampler
            openSignal={samplerOpenSignal}
            flow={flow}
            preview={preview}
            beforePreview={before?.preview ?? null}
            showBeforeAfter={showStation7Diff}
            localCfg={localSampler}
            onDraftChange={handleSamplerDraft}
            onCommitCfg={handleSamplerCommit}
            isStale={isStale(7)}
            isFirstStale={isFirstStale(7)}
            onRerun={handleRerun}
            rerunning={rerunning}
            busy={busy}
          />
          ),
          append: () => (
            <StationResult
            flow={flow}
            chosen={preview.chosen}
            isStale={isStale(8)}
            isFirstStale={isFirstStale(8)}
            onRerun={handleRerun}
            rerunning={rerunning}
            playing={playing}
            generating={generating}
            controlsDisabled={generationBlocked || full}
            onNext={handleNextToken}
            onPlay={handlePlay}
            onStop={handleStop}
          />
          ),
        };
        const momentKind = kindOf(at, layerCount);
        const momentPart = partForMoment(momentKind);
        const activeLayerNum = layerName(flow.layers, journey.slot);
        const openMomentLabel =
          momentKind === "layer" ? `Open layer ${activeLayerNum}`
          : momentKind === "words" ? "Open tokenizer"
          : momentKind === "numbers" ? "Open token IDs"
          : momentKind === "meaning" ? "Open embedding"
          : "Open sampling";

        return (
          <JourneyProvider value={{ ...journey, setSlot: showLayer, setHead: showHead, setNeuron: showNeuron, setWord: showWord }}>
            {flow.fresh && staleFrom === null && (insidePart === null ? walking || momentKind === "layer" || momentKind === "answer" : !azOpen && showsRun(insidePart)) && <FreshNote flow={flow} />}
            {insidePart !== null ? (
              <InsideView
                partId={insidePart}
                azOpen={azOpen}
                targetSection={targetSection}
                returning={returning}
                onClearSection={() => setTargetSection(null)}
                onOpen={openPart}
                onOpenAz={openAz}
                onBackOut={backOut}
                onHome={goHome}
                returnStep={returnStep}
                returnTour={returnTour}
                onReturnToTour={returnToTour}
                weights={modelWeights}
                weightsLoading={weightsLoading}
                promptText={promptText}
                stations={stations}
                acts={flowActs}
              />
            ) : walking ? (
              <WalkPage requested={start.step} reader={reader} acts={flowActs} prompt={promptText}
                write={writePrompt} openPart={openPart} retry={() => void fetchFlow({ keepChanges: true })} />
            ) : (
              <>
                <FlowModes glass openMap={() => openPart("transformer")} />
                <Glass
                  ref={glass}
                  j={journey}
                  at={at}
                  onSettle={handleSettle}
                  prompt={promptText}
                  onWrite={writePrompt}
                  busy={busy || loading}
                  playing={playing}
                  canAdd={flowActs.canAdd}
                  onAdd={handleNextToken}
                  onPlay={handlePlay}
                  onStop={handleStop}
                  narrow={narrowStage}
                  onWritingChange={setWritingText}
                  foot={
                    <>
                      <button type="button" className="g-btn g-btn-map" data-action="open-transformer" onClick={() => openPart("transformer")}>
                        See the transformer: attention, MLP and more
                      </button>
                      <span className="g-foot-links">
                        <button type="button" className="g-btn g-foot-link" data-action="open-moment" onClick={() => openPart(momentPart)}>
                          {openMomentLabel}
                        </button>
                        <button type="button" className="g-btn g-foot-link more" aria-expanded={closer.shown} aria-controls="flow-closer" onClick={() => closer.setShown(!closer.shown)}>
                          <svg width="18" height="18" viewBox="0 0 28 28" aria-hidden="true"><path d="M14 8v12M8 14h12" /></svg>
                          Look closer
                        </button>
                        <button type="button" className="g-btn g-foot-link" aria-expanded={toursShown} onClick={() => setToursShown(!toursShown)}>Tours</button>
                      </span>
                    </>
                  }
                />
                <Details
                  at={at}
                  openPart={openPart}
                  onPickLayer={(slot) => {
                    const stop = slot === null ? 2 : slot + 3;
                    if (document.activeElement?.classList.contains("gd-growth-plot")) chartFocusRef.current = stop;
                    glass.current?.go(stop);
                  }}
                  narrow={narrowStage}
                  writing={writingText}
                />
                {toursShown && <div className="closer c-tours"><TutorialPicker t={tutorial} disabled={!journey} /></div>}
                {closer.shown && (
                  <Closer
                    at={at}
                    open={closer.open}
                    setOpen={closer.setOpen}
                    whole={closer.whole}
                    setWhole={closer.setWhole}
                    isStale={stepIsStale}
                    onOpenPart={openPart}
                    render={(id) => stations[id]?.() ?? stepStation(id)}
                  />
                )}
              </>
            )}
          </JourneyProvider>
        );
      })()}
    </div>
  );
}
