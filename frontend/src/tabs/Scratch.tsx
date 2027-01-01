import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError } from "../api";
import { syncAfterModelChange, useBuild } from "../builder/build";
import { saveStep, walkHash } from "../flow/walk/plan";
import { LossChart } from "../scratch/LossChart";
import {
  canStartOwnText,
  cleanOutputText,
  earlierPoints,
  ownTextProblem,
  plainScratchError,
  SAMPLE_PROMPT,
  shouldAutoUse,
  sizeNote,
  splitStart,
  TRY_CHIPS,
  useScratch,
  whenLabel,
  wholeSeconds,
  type ScratchOverview,
  type ScratchPoint,
  type ScratchRun,
  type ScratchSizeId,
  type TextChoice,
  type WriteResult,
} from "../scratch/scratch";
import "../scratch/scratch.css";
import { Fold, Page } from "../shell/Page";
import { openSection } from "../shell/sections";
import { useLab } from "../store";

const FALLBACK_MIN = 2000;
const FALLBACK_MAX = 2_000_000;

function formatCount(n: number): string {
  return Math.round(n).toLocaleString("en-US");
}

function MarkedText({ text, start, className = "ty-text" }: { text: string; start: string; className?: string }) {
  const { head, tail } = splitStart(text, start);
  return (
    <p className={className}>
      {head && <b>{head}</b>}
      {tail}
    </p>
  );
}

export function Scratch() {
  const info = useLab((s) => s.info);
  const setTab = useLab((s) => s.setTab);

  const {
    textId, ownText, sizeId, choosing, knownRunId, knownRunHadModel, runGone, autoUsedIds,
    tryStart, tryOutput, autoWroteForModel, markAutoUsed,
  } = useScratch();

  const [overview, setOverview] = useState<ScratchOverview | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [switchError, setSwitchError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [writeBusy, setWriteBusy] = useState(false);
  const [lookRounds, setLookRounds] = useState<number | null>(null);
  const [announcement, setAnnouncement] = useState("");
  const [focusTick, setFocusTick] = useState(0);
  const headingRef = useRef<HTMLHeadingElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const lastStatusRef = useRef<string | null>(null);
  const mountedRef = useRef(true);
  const switchingRef = useRef(false);

  const run: ScratchRun | null = overview?.run ?? null;
  const activeModel = overview?.active ?? info?.model ?? null;
  const activeModelId = activeModel?.loaded ? String(activeModel.model_id || "") : "";
  const activeModelName = activeModel?.loaded
    ? String(activeModel.provenance?.name || activeModel.builder?.name || activeModel.name || activeModel.model_id || "")
    : "";
  const activeIsScratchTrained = !!(
    activeModel?.loaded &&
    (activeModel.local_training?.source === "scratch_training" ||
      (activeModel.provenance?.source === "scratch_training" && activeModel.provenance?.trained) ||
      (activeModel.builder?.source === "scratch_training" && activeModel.builder?.trained))
  );
  const defaultModel = overview?.default_model ?? null;
  const chooseBackTarget =
    !run && activeIsScratchTrained && defaultModel && defaultModel.id !== activeModelId ? defaultModel : null;
  const minChars = overview?.own_text_limits?.min_chars ?? FALLBACK_MIN;
  const maxChars = overview?.own_text_limits?.max_chars ?? FALLBACK_MAX;

  const announce = useCallback((msg: string) => {
    setAnnouncement(msg);
  }, []);

  const moveToTopHeading = useCallback(() => {
    setFocusTick((t) => t + 1);
  }, []);

  useEffect(() => {
    if (focusTick === 0) return;
    const main = document.querySelector(".main");
    if (main) main.scrollTop = 0;
    window.scrollTo(0, 0);
    headingRef.current?.focus({ preventScroll: true });
  }, [focusTick]);

  const rememberRun = useCallback((r: ScratchRun | null | undefined) => {
    if (!r) return;
    const st = useScratch.getState();
    useScratch.setState({
      knownRunId: r.run_id,
      knownRunHadModel: st.knownRunHadModel || !!r.model_id,
      runGone: false,
    });
  }, []);

  const applyOverview = useCallback((data: ScratchOverview) => {
    if (!mountedRef.current) return;
    const st = useScratch.getState();
    if (!data.run && st.knownRunId) {
      useScratch.setState({ runGone: true, knownRunId: null, choosing: false });
    } else if (data.run) {
      rememberRun(data.run);
    }
    setOverview(data);
    setLoadError(null);
  }, [rememberRun]);

  const fetchOverview = useCallback(async () => {
    try {
      const data = await api.get<ScratchOverview>("/scratch");
      applyOverview(data);
      return data;
    } catch (e) {
      if (!mountedRef.current) return null;
      if (e instanceof ApiError && e.status === 404 && useScratch.getState().knownRunId) {
        useScratch.setState({ runGone: true, knownRunId: null });
        setOverview((cur) => (cur ? { ...cur, run: null } : cur));
      } else {
        setLoadError(plainScratchError(e, "Could not reach Glassbox right now. Check your connection and try again."));
      }
      return null;
    }
  }, [applyOverview]);

  useEffect(() => {
    mountedRef.current = true;
    void fetchOverview();
    return () => {
      mountedRef.current = false;
    };
  }, [fetchOverview]);

  // Poll once a second only while training and the tab is visible.
  useEffect(() => {
    if (!run || run.status !== "training") return;
    let timer = 0;
    let stopped = false;

    const tick = async () => {
      if (stopped || document.visibilityState !== "visible") return;
      await fetchOverview();
      if (!stopped && document.visibilityState === "visible") {
        timer = window.setTimeout(tick, 1000);
      }
    };

    const onVis = () => {
      window.clearTimeout(timer);
      if (document.visibilityState === "visible" && !stopped) {
        void tick();
      }
    };

    timer = window.setTimeout(tick, 1000);
    document.addEventListener("visibilitychange", onVis);
    return () => {
      stopped = true;
      window.clearTimeout(timer);
      document.removeEventListener("visibilitychange", onVis);
    };
  }, [run?.run_id, run?.status, fetchOverview]);

  // Announce meaningful state changes only, never each 1-second poll.
  useEffect(() => {
    if (!run) {
      lastStatusRef.current = null;
      return;
    }
    const key = `${run.run_id}:${run.status}:${run.model_id ?? ""}`;
    if (lastStatusRef.current === null) {
      lastStatusRef.current = key;
      return;
    }
    if (lastStatusRef.current === key) return;
    lastStatusRef.current = key;
    if (run.status === "training") announce("Training started.");
    else if (run.status === "paused") announce("Training paused.");
    else if (run.status === "finished") {
      announce(run.stopped_early ? "Training stopped and saved. Your model is ready." : "Your model is ready.");
    } else if (run.status === "failed") {
      announce(
        run.model_id
          ? "The extra minute failed. Your earlier model still works."
          : "Training stopped because something went wrong.",
      );
    }
  }, [run?.run_id, run?.status, run?.model_id, run?.stopped_early, announce]);

  const useTrainedModel = useCallback(
    async (targetRun: ScratchRun, { auto = false }: { auto?: boolean } = {}) => {
      if (!targetRun.model_id || switchingRef.current) return false;
      switchingRef.current = true;
      if (auto) markAutoUsed(targetRun.model_id);
      setSwitchError(null);
      try {
        const freshInfo = await api.get<any>("/info");
        const lab = useLab.getState();
        lab.syncModelRevision(freshInfo?.model_revision ?? freshInfo?.model?.model_revision, freshInfo?.model?.model_id ?? freshInfo?.model_id);
        lab.set({ info: freshInfo });
        const expected = Number(freshInfo?.model_revision ?? freshInfo?.model?.model_revision ?? 0);
        const res = await api.post<any>("/scratch/use", {
          expected_model_revision: expected,
        });
        const savedPrev = res.run?.previous_model ?? null;
        if (savedPrev) {
          useBuild.setState({ previous: { id: savedPrev.id, name: savedPrev.name } });
        }
        await syncAfterModelChange(Number(res.model_revision), res.model_id);
        // Replace the chat prompt with the plain start from "Try it" so the new model sees text it understands.
        const prompt = useScratch.getState().tryStart.trim() || SAMPLE_PROMPT;
        try {
          await useLab.getState().act("/compose", { mode: "raw", raw: prompt });
        } catch {}
        if (!mountedRef.current) return true;
        rememberRun(res.run);
        setOverview((cur) => (cur ? { ...cur, run: res.run ?? cur.run, active: res.active ?? cur.active, model_revision: res.model_revision ?? cur.model_revision } : cur));
        announce("Glassbox now uses your model.");
        return true;
      } catch (e) {
        if (!mountedRef.current) return false;
        setSwitchError(
          plainScratchError(
            e,
            "Could not switch Glassbox to your model right now. Your model is still saved and you can try again.",
          ),
        );
        return false;
      } finally {
        switchingRef.current = false;
      }
    },
    [markAutoUsed, announce, rememberRun],
  );

  // Switch automatically once when a run finishes. Going back to SmolLM2 does not switch again.
  useEffect(() => {
    if (choosing || !run) return;
    if (!shouldAutoUse(run, new Set(autoUsedIds))) return;
    void useTrainedModel(run, { auto: true });
  }, [run?.run_id, run?.status, run?.model_id, run?.used, choosing, autoUsedIds, useTrainedModel]);

  const runWrite = useCallback(
    async (startText: string, forModelId?: string | null) => {
      if (writeBusy) return;
      setWriteBusy(true);
      setActionError(null);
      try {
        const res = await api.post<WriteResult>("/scratch/write", { start: startText });
        if (!mountedRef.current) return;
        useScratch.setState({
          tryOutput: { ...res, continuation: cleanOutputText(res.continuation), text: cleanOutputText(res.text) },
          ...(forModelId ? { autoWroteForModel: forModelId } : {}),
        });
      } catch (e) {
        if (!mountedRef.current) return;
        setActionError(plainScratchError(e, "Could not write text right now. Try again in a moment."));
      } finally {
        if (mountedRef.current) setWriteBusy(false);
      }
    },
    [writeBusy],
  );

  // Pre-fill "Try it" once with a real continuation when a newly saved model is ready.
  useEffect(() => {
    if (choosing || !run || !run.model_id) return;
    if (run.status !== "finished" && run.status !== "failed") return;
    if (autoWroteForModel === run.model_id) return;
    useScratch.setState({ autoWroteForModel: run.model_id });
    void runWrite(tryStart, run.model_id);
  }, [run?.model_id, run?.status, choosing, autoWroteForModel, tryStart, runWrite]);

  const startTraining = async () => {
    if (busy) return;
    if (textId === "own" && !canStartOwnText(ownText, minChars, maxChars)) return;
    setBusy(true);
    setActionError(null);
    setSwitchError(null);
    setLookRounds(null);
    try {
      const res = await api.post<{ ok: boolean; run: ScratchRun; model_revision: number; active: any }>("/scratch/start", {
        text: textId,
        own_text: textId === "own" ? ownText : undefined,
        size: sizeId,
      });
      useScratch.setState({
        choosing: false,
        runGone: false,
        knownRunId: res.run.run_id,
        knownRunHadModel: !!res.run.model_id,
        tryOutput: null,
        autoWroteForModel: null,
      });
      setOverview((cur) => (cur ? { ...cur, run: res.run, active: res.active, model_revision: res.model_revision } : cur));
      moveToTopHeading();
      announce("Training started.");
    } catch (e) {
      setActionError(plainScratchError(e, "Could not start training right now. Please try again."));
    } finally {
      setBusy(false);
    }
  };

  const pauseOrResume = async () => {
    if (!run || busy) return;
    setBusy(true);
    setActionError(null);
    try {
      const path = run.status === "training" ? "/scratch/pause" : "/scratch/resume";
      const res = await api.post<{ ok: boolean; run: ScratchRun }>(path);
      rememberRun(res.run);
      setOverview((cur) => (cur ? { ...cur, run: res.run } : cur));
      announce(res.run.status === "paused" ? "Training paused." : "Training continued.");
    } catch (e) {
      setActionError(plainScratchError(e, "Could not change training right now. Please try again."));
    } finally {
      setBusy(false);
    }
  };

  const stopAndKeep = async () => {
    if (!run || busy) return;
    setBusy(true);
    setActionError(null);
    setLookRounds(null);
    try {
      const res = await api.post<{ ok: boolean; run: ScratchRun }>("/scratch/stop");
      rememberRun(res.run);
      setOverview((cur) => (cur ? { ...cur, run: res.run } : cur));
      moveToTopHeading();
      announce("Training stopped and saved. Your model is ready.");
    } catch (e) {
      setActionError(plainScratchError(e, "Could not stop training right now. Please try again."));
    } finally {
      setBusy(false);
    }
  };

  const trainMore = async () => {
    if (!run || busy) return;
    setBusy(true);
    setActionError(null);
    setSwitchError(null);
    setLookRounds(null);
    try {
      const res = await api.post<{ ok: boolean; run: ScratchRun }>("/scratch/more");
      useScratch.setState({ choosing: false, runGone: false, tryOutput: null, autoWroteForModel: null });
      rememberRun(res.run);
      setOverview((cur) => (cur ? { ...cur, run: res.run } : cur));
      moveToTopHeading();
      announce("Training one more minute.");
    } catch (e) {
      setActionError(plainScratchError(e, "Could not train another minute right now. Please try again."));
    } finally {
      setBusy(false);
    }
  };

  const backTarget = run?.previous_model ? { id: run.previous_model.id, name: run.previous_model.name } : null;

  const goBackToModel = async (target: { id: string; name: string }, restoreCompose: Record<string, any> | null | undefined) => {
    if (busy) return;
    setBusy(true);
    setSwitchError(null);
    try {
      const freshInfo = await api.get<any>("/info");
      const lab = useLab.getState();
      lab.syncModelRevision(freshInfo?.model_revision ?? freshInfo?.model?.model_revision, freshInfo?.model?.model_id ?? freshInfo?.model_id);
      lab.set({ info: freshInfo });
      const expected = Number(freshInfo?.model_revision ?? freshInfo?.model?.model_revision ?? 0);
      const res = await api.post<any>("/model/swap", {
        model_id: target.id,
        expected_model_revision: expected,
        swap_id: `ty-${Date.now().toString(36)}`,
      });
      await syncAfterModelChange(Number(res.model_revision), target.id);
      if (restoreCompose) {
        try {
          await useLab.getState().act("/compose", restoreCompose);
        } catch {}
      }
      const prevName = target.name;
      useBuild.setState({ previous: null });
      setOverview((cur) => (cur ? { ...cur, active: res.active ?? cur.active, model_revision: res.model_revision ?? cur.model_revision } : cur));
      announce(`${prevName} is loaded again.`);
    } catch (e) {
      setSwitchError(
        plainScratchError(e, `Could not load ${target.name}. Your current model is still loaded.`),
      );
    } finally {
      setBusy(false);
    }
  };

  const goBackToPrevious = () => {
    if (!backTarget) return Promise.resolve();
    return goBackToModel(backTarget, run?.previous_compose);
  };

  const openFlowWithModel = async () => {
    if (!run || !run.model_id || busy) return;
    setBusy(true);
    setActionError(null);
    setSwitchError(null);
    try {
      if (activeModelId !== run.model_id) {
        const ok = await useTrainedModel(run);
        if (!ok) return;
      }
      const prompt = tryStart.trim() || SAMPLE_PROMPT;
      await useLab.getState().act("/compose", { mode: "raw", raw: prompt });
      saveStep("job");
      window.location.hash = walkHash("job");
      setTab("flow");
    } catch (e) {
      setActionError(plainScratchError(e, "Could not open Flow with that text. Please try again."));
    } finally {
      setBusy(false);
    }
  };

  const onChooseFile = async (file: File | undefined) => {
    if (!file) return;
    const maxBytes = maxChars * 4;
    if (file.size > maxBytes) {
      const mb = (file.size / (1024 * 1024)).toFixed(1);
      setActionError(`That file is too large (${mb} MB). Choose a text file with at most ${formatCount(maxChars)} characters.`);
      return;
    }
    try {
      const text = await file.text();
      useScratch.setState({ ownText: text, textId: "own" });
      setActionError(null);
    } catch {
      setActionError("Could not read that file. Try pasting your text instead.");
    }
  };

  const folds = (
    <>
      <Fold id="scratch-how" hint="guess the next letter, check, adjust, repeat">
        <p>
          The model reads a piece of the text and guesses each next letter. Glassbox checks the guesses and changes
          every number in the model a little, so that the right letters get a higher chance. Then it does this again
          with another piece.
        </p>
      </Fold>
      <Fold id="scratch-more-settings" hint="opens Model builder and the detailed training page">
        <p>
          Use Model builder to pick every layer, width and rule yourself, or open the detailed Training page to watch
          each small update one at a time.
        </p>
        <div className="ty-links">
          <button type="button" className="btn" onClick={() => setTab("builder")}>Open Model builder</button>
          <button type="button" className="btn" onClick={() => setTab("training")}>Open Training</button>
        </div>
      </Fold>
    </>
  );

  const startAgain = () => {
    setActionError(null);
    setSwitchError(null);
    setLookRounds(null);
    useScratch.setState({ choosing: true, runGone: false });
    moveToTopHeading();
  };

  const liveRegion = (
    <div className="sr-only" role="status" aria-live="polite" aria-atomic="true">
      {announcement}
    </div>
  );

  // Choose state (also shown before first load finishes, when no run exists, or after "Start again").
  const showChoose = choosing || !run;
  const readyTexts = overview?.texts ?? [
    { id: "grimm" as const, title: "Grimms\u2019 fairy tales", letters: 515968, extract: "" },
    { id: "alice" as const, title: "Alice in Wonderland", letters: 142673, extract: "" },
  ];
  const sizes = overview?.sizes ?? [
    { id: "small" as const, label: "Small", params: 26816, layers: 2, width: 32, heads: 4, kv_heads: 2 },
    { id: "medium" as const, label: "Medium", params: 164480, layers: 4, width: 64, heads: 4, kv_heads: 2 },
    { id: "large" as const, label: "Large", params: 919296, layers: 6, width: 128, heads: 8, kv_heads: 4 },
  ];
  const selectedText = readyTexts.find((t) => t.id === textId) ?? null;
  const ownErr = textId === "own" ? ownTextProblem(ownText, minChars, maxChars) : null;
  const trainDisabled = busy || !overview || (textId === "own" && !canStartOwnText(ownText, minChars, maxChars));

  if (showChoose) {
    const trainNote = activeModelName
      ? `Takes about 1 minute, and you can stop at any time. Your model then takes the place of ${activeModelName}. You can switch back later.`
      : "Takes about 1 minute, and you can stop at any time. Your model then becomes the model Glassbox uses.";
    return (
      <>
        {liveRegion}
        <Page
          tab="scratch"
          heading="Train your own model"
          headingRef={headingRef}
          sentence="Start from random numbers and watch a tiny model learn to write."
          picture={
            <div className="col ty-card" aria-label="Choose what to train">
              {chooseBackTarget && (
                <div className="ty-note" role="status" data-testid="scratch-choose-back">
                  <span>
                    Glassbox now uses your model {activeModelName}.{" "}
                    <button
                      type="button"
                      className="link-btn"
                      data-testid="scratch-choose-back-btn"
                      disabled={busy}
                      onClick={() => void goBackToModel(chooseBackTarget, null)}
                    >
                      Go back to {chooseBackTarget.name}
                    </button>
                  </span>
                </div>
              )}
              {switchError && (
                <div className="ty-alert" role="alert" data-testid="scratch-switch-error">
                  <span>{switchError}</span>
                </div>
              )}
              {runGone && (
                <div className="ty-note" role="status" data-testid="scratch-gone">
                  <span>
                    That training run is gone. {knownRunHadModel ? "Any model that finished is still under Models you have made. " : ""}
                    You can start a new one below.
                  </span>
                  {knownRunHadModel && (
                    <button type="button" className="btn sm" onClick={() => openSection("builder-saved")}>
                      Models you have made
                    </button>
                  )}
                </div>
              )}
              {loadError && (
                <div className="ty-alert" role="alert" data-testid="scratch-load-error">
                  <span>{loadError}</span>
                  <button type="button" className="btn sm" onClick={() => void fetchOverview()}>Try again</button>
                </div>
              )}
              {actionError && (
                <div className="ty-alert" role="alert" data-testid="scratch-action-error">
                  <span>{actionError}</span>
                </div>
              )}
              <fieldset className="ty-set">
                <legend>What should it read?</legend>
                <div className="ty-opts">
                  {readyTexts.map((t) => (
                    <label key={t.id} className="ty-opt">
                      <input
                        type="radio"
                        name="scratch-text"
                        value={t.id}
                        checked={textId === t.id}
                        onChange={() => useScratch.setState({ textId: t.id as TextChoice })}
                      />
                      <span>
                        <strong>{t.title}</strong>
                        <small>{formatCount(t.letters)} letters</small>
                      </span>
                    </label>
                  ))}
                  <label className="ty-opt">
                    <input
                      type="radio"
                      name="scratch-text"
                      value="own"
                      checked={textId === "own"}
                      onChange={() => useScratch.setState({ textId: "own" })}
                    />
                    <span>
                      <strong>Your own text</strong>
                      <small>Paste it or choose a file</small>
                    </span>
                  </label>
                </div>
                {textId !== "own" && selectedText?.extract && (
                  <blockquote className="ty-ex">{selectedText.extract}</blockquote>
                )}
                {textId === "own" && (
                  <div className="ty-own">
                    <textarea
                      className="input"
                      rows={4}
                      aria-label="Your own text"
                      placeholder="Paste your text here"
                      value={ownText}
                      onChange={(e) => useScratch.setState({ ownText: e.target.value })}
                    />
                    <div className="row" style={{ gap: 10, flexWrap: "wrap" }}>
                      <input
                        ref={fileRef}
                        type="file"
                        accept=".txt,.md,.text,text/plain"
                        hidden
                        onChange={(e) => {
                          void onChooseFile(e.target.files?.[0]);
                          e.target.value = "";
                        }}
                      />
                      <button type="button" className="btn" onClick={() => fileRef.current?.click()}>
                        Choose a file
                      </button>
                      {ownErr ? (
                        <span className="ty-own-err" role="alert" data-testid="scratch-own-error">{ownErr}</span>
                      ) : (
                        <span className="small muted">
                          {ownText.trim().length > 0
                            ? `${formatCount(ownText.trim().length)} characters ready.`
                            : `The more text, the better. Use at least ${formatCount(minChars)} characters.`}
                        </span>
                      )}
                    </div>
                  </div>
                )}
              </fieldset>
              <fieldset className="ty-set">
                <legend>How big should it be?</legend>
                <div className="ty-opts">
                  {sizes.map((s) => (
                    <label key={s.id} className="ty-opt">
                      <input
                        type="radio"
                        name="scratch-size"
                        value={s.id}
                        checked={sizeId === s.id}
                        onChange={() => useScratch.setState({ sizeId: s.id as ScratchSizeId })}
                      />
                      <span>
                        <strong>{s.label}</strong>
                        <small>{formatCount(s.params)} numbers, {s.layers} layers{sizeNote(s.id)}</small>
                      </span>
                    </label>
                  ))}
                </div>
              </fieldset>
            </div>
          }
          next={
            <div className="ty-go" style={{ width: "100%" }}>
              <button
                type="button"
                className="btn primary"
                data-testid="scratch-train-btn"
                disabled={trainDisabled}
                onClick={() => void startTraining()}
              >
                {busy ? "Starting…" : "Train"}
              </button>
              <p className="small muted">{trainNote}</p>
            </div>
          }
        >
          {folds}
        </Page>
      </>
    );
  }

  const points = run.points;
  const latestPoint: ScratchPoint | null = points.length ? points[points.length - 1] : null;
  const shownPoint: ScratchPoint | null =
    (lookRounds !== null ? points.find((p) => p.rounds === lookRounds) : null) ?? latestPoint;
  const earlier = earlierPoints(points, latestPoint, 4);
  const progressPct = Math.min(100, Math.max(0, (run.seconds_done / Math.max(1, run.seconds_total)) * 100));
  const secNow = Math.floor(run.seconds_done);

  const textInSentence = run.text.id === "own" ? "your own text" : run.text.title;

  // Training / Paused state.
  if (run.status === "training" || run.status === "paused") {
    const isTraining = run.status === "training";
    return (
      <>
        {liveRegion}
        <Page
          tab="scratch"
          heading={isTraining ? "Training your model" : "Training paused"}
          headingRef={headingRef}
          sentence={`${run.size.label}, reading ${textInSentence}`}
          picture={
            <div className="col ty-card" aria-label="Training">
              {loadError && (
                <div className="ty-alert" role="alert">
                  <span>{loadError}</span>
                  <button type="button" className="btn sm" onClick={() => void fetchOverview()}>Try again</button>
                </div>
              )}
              {actionError && (
                <div className="ty-alert" role="alert">
                  <span>{actionError}</span>
                </div>
              )}
              <div className="ty-prog">
                <div className="ty-h">
                  <span>
                    <strong className="num">{secNow}</strong> of {run.seconds_total} seconds
                  </span>
                  <span className="muted">
                    <span className="num">{formatCount(run.rounds)}</span> rounds of guess and adjust
                  </span>
                </div>
                <div className="ty-bar" aria-hidden="true">
                  <i style={{ width: `${progressPct}%` }} />
                </div>
                <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
                  <button
                    type="button"
                    className="btn"
                    data-testid="scratch-pause-btn"
                    disabled={busy}
                    onClick={() => void pauseOrResume()}
                  >
                    {isTraining ? "Pause" : "Continue"}
                  </button>
                  <button
                    type="button"
                    className="btn"
                    data-testid="scratch-stop-btn"
                    disabled={busy}
                    onClick={() => void stopAndKeep()}
                  >
                    Stop and keep it
                  </button>
                </div>
              </div>
              <div className="ty-two">
                <section className="ty-now">
                  <div className="ty-h">
                    <h2>What it writes now</h2>
                    <span className="muted">{shownPoint ? whenLabel(shownPoint.s) : "getting ready"}</span>
                  </div>
                  <MarkedText
                    text={shownPoint?.text ?? SAMPLE_PROMPT}
                    start={SAMPLE_PROMPT}
                    className="ty-text"
                  />
                  <p className="small muted">It always starts from “{SAMPLE_PROMPT}”, so you can compare.</p>
                </section>
                <LossChart
                  points={points}
                  selected={shownPoint}
                  totalSeconds={run.seconds_total}
                  isTraining={isTraining}
                  onSelect={(p) => setLookRounds(p.rounds)}
                  onLeave={() => setLookRounds(null)}
                />
              </div>
              {earlier.length > 0 && (
                <section className="ty-before">
                  <h2>What it wrote earlier</h2>
                  <ol className="ty-early" aria-label="What it wrote earlier">
                    {earlier.map((p) => (
                      <li key={p.rounds}>
                        <span className="num">{wholeSeconds(p.s)} s</span>
                        <MarkedText text={p.text} start={SAMPLE_PROMPT} className="" />
                      </li>
                    ))}
                  </ol>
                </section>
              )}
            </div>
          }
          next={null}
        >
          {folds}
        </Page>
      </>
    );
  }

  // Failed first minute (no saved model to offer).
  if (run.status === "failed" && !run.model_id) {
    return (
      <>
        {liveRegion}
        <Page
          tab="scratch"
          heading="Training stopped"
          headingRef={headingRef}
          sentence={plainScratchError(run.error, "Something went wrong while training. No broken model was kept.")}
          picture={
            <div className="col ty-card" aria-label="Training stopped">
              <div className="ty-alert" role="alert" data-testid="scratch-failed">
                <span>{plainScratchError(run.error, "Training stopped because the numbers stopped being valid. Try starting again or using a smaller size.")}</span>
              </div>
              {points.length > 0 && (
                <div className="ty-two">
                  <section className="ty-now">
                    <div className="ty-h">
                      <h2>Look back</h2>
                      <span className="muted">{shownPoint ? whenLabel(shownPoint.s) : ""}</span>
                    </div>
                    <MarkedText text={shownPoint?.text ?? SAMPLE_PROMPT} start={SAMPLE_PROMPT} className="ty-text sm" />
                    <p className="small muted">Drag along the chart to see what it wrote before stopping.</p>
                  </section>
                  <LossChart
                    points={points}
                    selected={shownPoint}
                    totalSeconds={run.seconds_total}
                    isTraining={false}
                    onSelect={(p) => setLookRounds(p.rounds)}
                    onLeave={() => {}}
                  />
                </div>
              )}
            </div>
          }
          next={
            <div className="row ty-end">
              <button type="button" className="btn primary" onClick={startAgain}>Start again</button>
            </div>
          }
        >
          {folds}
        </Page>
      </>
    );
  }

  // Finished OR failed extra minute where the earlier model still works.
  const extraFailed = run.status === "failed" && !!run.model_id;
  const usingThisModel = !!run.model_id && activeModelId === run.model_id;
  const tryText = tryOutput ? tryOutput.text : "";
  const secsDone = wholeSeconds(run.seconds_done);
  const readyMadeFull = run.text.id !== "own" && !run.stopped_early && secsDone >= 30;
  const heading = extraFailed ? "The extra minute failed" : "Your model is ready";
  const sentence = extraFailed
    ? "The extra minute stopped, and your earlier model still works."
    : readyMadeFull
      ? `It learned words and short phrases in ${secsDone} seconds on ${textInSentence}. It still makes many mistakes, and its stories make little sense.`
      : `Trained for ${secsDone} second${secsDone === 1 ? "" : "s"} on ${textInSentence}${run.stopped_early ? " and saved" : ""}. It still makes many mistakes.`;

  return (
    <>
      {liveRegion}
      <Page
        tab="scratch"
        heading={heading}
        headingRef={headingRef}
        sentence={sentence}
        picture={
          <div className="col ty-card" aria-label="Your model">
            {extraFailed && (
              <div className="ty-alert" role="alert" data-testid="scratch-extra-failed">
                <span>
                  {plainScratchError(run.error, "The extra minute failed.")} Your earlier model still works and is
                  still saved.
                </span>
              </div>
            )}
            {loadError && (
              <div className="ty-alert" role="alert">
                <span>{loadError}</span>
                <button type="button" className="btn sm" onClick={() => void fetchOverview()}>Try again</button>
              </div>
            )}
            {switchError && (
              <div className="ty-alert" role="alert" data-testid="scratch-switch-error">
                <span>{switchError}</span>
                {!usingThisModel && (
                  <button type="button" className="btn sm" onClick={() => void useTrainedModel(run)}>Try again</button>
                )}
              </div>
            )}
            {actionError && (
              <div className="ty-alert" role="alert">
                <span>{actionError}</span>
              </div>
            )}
            <section className="ty-try">
              <h2>Try it</h2>
              <div className="ty-in">
                <input
                  className="input"
                  aria-label="Start of the text"
                  value={tryStart}
                  onChange={(e) => useScratch.setState({ tryStart: e.target.value })}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") void runWrite(tryStart);
                  }}
                />
                <button
                  type="button"
                  className="btn primary"
                  data-testid="scratch-write-btn"
                  disabled={writeBusy}
                  onClick={() => void runWrite(tryStart)}
                >
                  {writeBusy ? "Writing…" : "Write"}
                </button>
              </div>
              <div className="row ty-chips">
                {TRY_CHIPS.map((chip) => (
                  <button
                    key={chip}
                    type="button"
                    className={`btn sm${tryStart.trim() === chip ? " on" : ""}`}
                    onClick={() => {
                      useScratch.setState({ tryStart: chip });
                      void runWrite(chip);
                    }}
                  >
                    {chip}
                  </button>
                ))}
              </div>
              <MarkedText
                text={tryText || (writeBusy ? `${tryStart} …` : tryStart)}
                start={tryOutput?.start ?? tryStart}
                className="ty-text"
              />
            </section>
            <div className="ty-two">
              <section className="ty-now">
                <div className="ty-h">
                  <h2>Look back</h2>
                  <span className="muted">{shownPoint ? whenLabel(shownPoint.s) : ""}</span>
                </div>
                <MarkedText
                  text={shownPoint?.text ?? SAMPLE_PROMPT}
                  start={SAMPLE_PROMPT}
                  className="ty-text sm"
                />
                <p className="small muted">Drag along the chart to see what it wrote at each moment.</p>
              </section>
              <LossChart
                points={points}
                selected={shownPoint}
                totalSeconds={run.seconds_total}
                isTraining={false}
                onSelect={(p) => setLookRounds(p.rounds)}
                onLeave={() => {}}
              />
            </div>
          </div>
        }
        next={
          <div className="col" style={{ gap: 10, width: "100%" }}>
            <div className="row ty-end">
              <button
                type="button"
                className="btn primary"
                data-testid="scratch-flow-btn"
                disabled={busy}
                onClick={() => void openFlowWithModel()}
              >
                See how it works, step by step
              </button>
              {!extraFailed && (
                <button
                  type="button"
                  className="btn"
                  data-testid="scratch-more-btn"
                  disabled={busy}
                  onClick={() => void trainMore()}
                >
                  Train 1 more minute
                </button>
              )}
              <button type="button" className="btn" data-testid="scratch-again-btn" onClick={startAgain}>
                Start again
              </button>
            </div>
            <p className="ty-foot">
              {usingThisModel ? (
                <>
                  <span>Glassbox now uses your model on every page.</span>
                  {backTarget && (
                    <button
                      type="button"
                      className="link-btn"
                      data-testid="scratch-back-btn"
                      disabled={busy}
                      onClick={() => void goBackToPrevious()}
                    >
                      Go back to {backTarget.name}
                    </button>
                  )}
                </>
              ) : (
                <>
                  <span>{activeModelName ? `Glassbox currently uses ${activeModelName}.` : "Glassbox is not using your model yet."}</span>
                  <button
                    type="button"
                    className="link-btn"
                    data-testid="scratch-use-btn"
                    disabled={busy}
                    onClick={() => void useTrainedModel(run)}
                  >
                    Use your model
                  </button>
                </>
              )}
            </p>
          </div>
        }
      >
        {folds}
      </Page>
    </>
  );
}
