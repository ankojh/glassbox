import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, decode } from "../api";
import { generate } from "../gen";
import { FlowChange, useLab } from "../store";
import { Info } from "../components/Info";
import { Narrator } from "../components/Narrator";
import { Check, Empty, ErrorBox, Loading, Skeleton, Slider } from "../components/ui";
import { css, fmt, pct, vis } from "../lib/color";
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
import { JourneyProvider, parseTurns, useJourneyData } from "../flow/journey/data";
import { STEPS, Step, numberOf, stepById } from "../flow/journey/steps";
import { StepIntro, StepMaths, StepStation, TutorialPicker, TutorialPlayer, useTutorial } from "../flow/journey/Tutorials";
import { TurnsVisual } from "../flow/journey/visuals";
import "../flow/journey/journey.css";
import { Closer, useCloser } from "../flow/glass/Closer";
import { Glass, GlassHandle } from "../flow/glass/Glass";
import { kindOf, momentForStep } from "../flow/glass/moments";
import { StationLayers } from "../flow/StationLayers";
import { StationResult, StationSampler } from "../flow/StationSampler";
import { StateWorkbench } from "../state/StateWorkbench";

let nextChangeSeq = 1;
let flowMutedDepth = 0;

async function runMutedFlow<T>(fn: () => Promise<T>): Promise<T> {
  flowMutedDepth += 1;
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
  const playRunRef = useRef<{ id: number; abort: AbortController } | null>(null);
  const playSeqRef = useRef(0);
  const tutorial = useTutorial();
  const glass = useRef<GlassHandle>(null);
  const [at, setAt] = useState(0);
  const closer = useCloser();
  const [toursShown, setToursShown] = useState(false);
  const [samplerOpenSignal, setSamplerOpenSignal] = useState(0);
  // Edit lock to prevent overlapping intervention/context writes
  const editBusyRef = useRef(false);
  const seqRef = useRef(0);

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
      if (useLab.getState().info?.arch?.state?.enabled) {
        setLoading(false);
        setRerunning(false);
        return null;
      }
      const my = ++seqRef.current;
      const requested = useLab.getState();
      const requestedSampler = requested.state?.sampler ? { ...requested.state.sampler } : null;
      const requestedInterventions = (requested.state?.interventions ?? []).map(iv => ({ ...iv }));
      const requestedRev = requested.rev;
      if (opts?.isRerun) setRerunning(true);
      else setLoading(true);
      try {
        const d = await api.get<FlowData>("/flow");
        if (my !== seqRef.current) return null;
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
        if (my === seqRef.current) setError(String(e.message || e));
        return null;
      } finally {
        if (my === seqRef.current) {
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

  // Initial load + refetch on external rev changes
  useEffect(() => {
    if (generating || playRunRef.current || flowMutedDepth > 0) return;
    const liveInfo = useLab.getState().info;
    if (!liveInfo || liveInfo.arch?.state?.enabled) return;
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
    return () => {
      const run = playRunRef.current;
      playRunRef.current = null;
      if (run) run.abort.abort();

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

  // ---------------------------------------------------------------- the glass and what is behind it
  const layerCount = flow && !flow.empty ? flow.layers.length - 1 : 0;
  const { selLayerNum } = flowState;
  /** The glass came to rest: the details below follow it. */
  const handleSettle = (k: number) => {
    setAt(k);
    if (kindOf(k, layerCount) !== "layer" || !journey) return;
    journey.setSlot(k - 3);
    setFlowState({ selLayerNum: flow!.layers[k - 2].layer });
  };
  /** A layer picked inside a step moves the glass as well, so both always show the same layer. */
  const showLayer = (slot: number) => {
    if (kindOf(at, layerCount) === "layer") glass.current?.go(slot + 3);
    journey?.setSlot(slot);
  };
  useEffect(() => {
    if (selLayerNum === null || kindOf(at, layerCount) !== "layer") return;
    const k = (flow?.layers.findIndex((l) => l.layer === selLayerNum) ?? -1) + 2;
    if (k > 2 && k !== at) glass.current?.go(k);
    // Only a new choice of layer moves the glass; the glass moving is handled above.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selLayerNum]);

  /** Leave the tutorial and open the controls that go with one of its steps. */
  const showControls = (step: Step) => {
    const station = step.station ?? ({ map: 5, heads: 5, filter: 7 } as Record<string, number>)[step.id];
    const id = STEPS.find((s) => s.station === station)?.id ?? step.id;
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
    if (run) run.abort.abort();
    setPlaying(false);
    api.post("/stop").catch(() => {});
  };

  const handlePlay = async () => {
    if (generating || playRunRef.current || editBusyRef.current || !canGenerate()) return;
    const myId = ++playSeqRef.current;
    const ac = new AbortController();
    playRunRef.current = { id: myId, abort: ac };
    setPlaying(true);
    setFlowState({ before: null, staleFrom: null });
    try {
      for (let step = 0; step < 40; step++) {
        if (ac.signal.aborted || playRunRef.current?.id !== myId) break;
        const r = await runMuted(() => generate(1, false));
        if (ac.signal.aborted || playRunRef.current?.id !== myId) break;
        await fetchFlow({ keepChanges: true });
        if (ac.signal.aborted || playRunRef.current?.id !== myId) break;
        setFlowState({ before: null, staleFrom: null });
        const lastId = useLab.getState().lastStep?.chosen?.id;
        const eos = useLab.getState().info?.eos;
        if (r.count === 0 || lastId === eos || lastId === 0) break;
        await sleepAbortable(400, ac.signal);
      }
    } finally {
      if (playRunRef.current?.id === myId) {
        playRunRef.current = null;
        setPlaying(false);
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
      await runMuted(() => useLab.getState().act("/compose", nextCompose));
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
            The legacy token-flow walkthrough is unavailable for selective state-space / hybrid models. Use the recurrent state-space workbench below for recurrence, state edits, stepping, gradients and replay.
          </p>
        </div>
        <StateWorkbench />
      </div>
    );
  }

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
    <div className={rootCls}>
      {(loading || rerunning || samplerPending > 0 || !matchesServerCfg(localSampler, flowSamplerCfg ?? undefined)) && (
        <div className="row flow-controls" role="status">
          <Loading on={loading || rerunning} label={rerunning ? "Running your change…" : "Reading your text…"} />
          {!loading && !rerunning && <span className="faint">Waiting for the confirmed sampler result…</span>}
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

      <ErrorBox error={error} />

      {!state && <Loading on kind="bars" rows={4} label="connecting to the backend…" />}

      {state && flow?.empty && (
        <Empty>
          Your context is empty. Open the context panel on the left to enter a prompt and start the flow.
        </Empty>
      )}

      {state && journey && tutorial.open && (
        <JourneyProvider value={journey}>
          <TutorialPlayer
            t={{ ...tutorial, open: tutorial.open }}
            detailed={flowDetailed}
            onTry={showControls}
            actions={(step) => (step.id === "append" || step.id === "loop") && (
              <>
                <button type="button" className="btn primary" disabled={generating || playing || editBusy || generationBlocked} onClick={handleNextToken}>
                  Add the word
                </button>
                {step.id === "loop" && (playing
                  ? <button type="button" className="btn" onClick={handleStop}>Stop</button>
                  : <button type="button" className="btn" disabled={generating || editBusy || generationBlocked} onClick={handlePlay}>Keep going ▶</button>)}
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
                Each strip averages the {dModel} numbers in groups of 12. Blue is negative, orange positive.
              </p>

              {openEdit[4] && !isStale(4) && (
                <div className="flow-inline-edit">
                  <div className="row" style={{ alignItems: "end" }}>
                    <div style={{ flex: 1, minWidth: 180 }}>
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
                        <div style={{ flex: 1, minWidth: 160 }}>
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
            controlsDisabled={generationBlocked}
            onNext={handleNextToken}
            onPlay={handlePlay}
            onStop={handleStop}
          />
          ),
        };
        return (
          <JourneyProvider value={{ ...journey, setSlot: showLayer }}>
            <Glass
              ref={glass}
              j={journey}
              at={at}
              onSettle={handleSettle}
              prompt={promptText}
              onWrite={writePrompt}
              busy={busy || loading}
              playing={playing}
              canAdd={!(generating || playing || editBusy || generationBlocked)}
              onAdd={handleNextToken}
              onPlay={handlePlay}
              onStop={handleStop}
              foot={
                <>
                  <button type="button" className="g-btn more" aria-expanded={closer.shown} aria-controls="flow-closer" onClick={() => closer.setShown(!closer.shown)}>
                    <svg width="28" height="28" viewBox="0 0 28 28" aria-hidden="true"><path d="M14 8v12M8 14h12" /></svg>
                    Look closer
                  </button>
                  <button type="button" className="g-btn" aria-expanded={toursShown} onClick={() => setToursShown(!toursShown)}>Tours</button>
                </>
              }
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
                render={(id) => stations[id]?.() ?? stepStation(id)}
              />
            )}
          </JourneyProvider>
        );
      })()}
    </div>
  );
}
