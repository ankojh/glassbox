import React, { useEffect, useLayoutEffect, useMemo, useRef, lazy, Suspense } from "react";
import { api, onTrouble, troubleOf, watchPageLifecycle } from "./api";
import { useLab, TabId } from "./store";
import { ContextPanel } from "./panels/ContextPanel";
import { ModelPicker } from "./model/ModelPicker";
import { Flow } from "./tabs/Flow";
import { startFromHash } from "./flow/walk/plan";
import { FLOW_HOME, isAzHash, parseFlowHash } from "./flow/glass/parts";
import { Debug } from "./tabs/Debug";
import { refreshStatus as refreshControlStatus, returnLive, stopRun } from "./debug/controller";
import { Overview } from "./tabs/Overview";
import { Tokens } from "./tabs/Tokens";
import { Attention } from "./tabs/Attention";
import { Mlp } from "./tabs/Mlp";
import { Residual } from "./tabs/Residual";
import { Cache } from "./tabs/Cache";
import { Sampling } from "./tabs/Sampling";
import { Weights } from "./tabs/Weights";
import { Surgery } from "./tabs/Surgery";
import { Training } from "./tabs/Training";
import { Scratch } from "./tabs/Scratch";
import { SCRATCH_HASH } from "./scratch/scratch";
import { Experiments } from "./tabs/Experiments";
import { Learn } from "./tabs/Learn";
import { Builder } from "./tabs/Builder";
import { TourIndex, TourPanel } from "./tour/Tour";
import { restoreLessonBaseline, savedWorkspace } from "./tour/actions";
import { Skeleton } from "./components/ui";
import { useLayout } from "./layout/store";
import { panelFolded, useNarrow, usePhone } from "./layout/narrow";
import { useLessonsSync } from "./lessons/LessonUi";
import { SectionJump } from "./shell/SectionNavigation";
import { ConnectionTrouble, Opening } from "./shell/Connection";
import { DebugBanner } from "./shell/DebugBanner";
import { focusOn } from "./shell/followSection";
import { DESTINATIONS } from "./shell/sections";
import { useUi } from "./shell/store";
import { ownInput } from "./lib/ownText";
import { NavMenu, type NavItem } from "./shell/NavMenu";
import { Resizer } from "./shell/Resizer";
import { CommandPalette } from "./shell/CommandPalette";
import { LayoutDialog } from "./shell/LayoutDialog";
import { ShortcutsDialog } from "./shell/ShortcutsDialog";
import { ResetWeightsDialog } from "./weights/ResetWeights";
import { cancelWeightReset, useWeightReset } from "./weights/reset";

const Embeddings = lazy(() => import("./tabs/Embeddings"));

type MenuItem = NavItem<TabId>;

/** One description of each page, shared by the menus and command search. */
const menuItems = (ids: TabId[]): MenuItem[] =>
  DESTINATIONS.filter((d) => ids.includes(d.id)).map((d) => ({ id: d.id, label: d.title, desc: d.desc }));
const START: MenuItem = { id: "flow", label: "New here? Start with Flow", desc: "It follows one prediction from start to end, with your own text", pointer: true };
const EXPLORE_ITEMS = [START, ...menuItems(["overview", "tokens", "embeddings", "attention", "mlp", "residual", "sampling", "cache"])];
const TINKER_ITEMS = menuItems(["weights", "surgery", "scratch", "training", "builder", "experiments"]);
/** A phone has room for one menu, so it holds every page that has no button of its own. */
const inGroup = (group: string, items: MenuItem[]) => items.map((i) => ({ ...i, group }));
const PHONE_ITEMS = [
  START,
  ...inGroup("Explore: how the model works, in order", EXPLORE_ITEMS.slice(1)),
  ...inGroup("Tinker: change it and see", TINKER_ITEMS),
  ...inGroup("More ways in", menuItems(["debug", "tour"])),
];

/** Tabs that read the session as soon as they open. Until it arrives they wait. */
const READS_SESSION = new Set<TabId>(["tokens", "cache", "sampling", "surgery", "experiments"]);

/** Tabs that are mostly words. They can be read while the server does not answer. */
const JUST_WORDS = new Set<TabId>(["learn", "tour"]);

/** Tabs whose picks (a neuron, a tensor, a cache cell) only mean something on the model they were made on. */
const READS_MODEL = new Set<TabId>(["embeddings", "attention", "mlp", "residual", "cache", "weights"]);

/** Header actions that move into one menu when the header is narrow. */
type MoreId = "layout" | "shortcuts" | "theme";

/** The words the prompt bar shows: what the reader last wrote. */
const promptLine = (text: string) => text.replace(/\s+/g, " ").trim().slice(0, 160);

/** Ends the Debug run from another page. The banner with the button goes away, so the keyboard goes to the page's title. */
async function endRun() {
  returnLive();
  if (!(await stopRun())) useUi.getState().setNotice("The run did not stop. Open Debug to see why.");
  else focusOn(document.querySelector<HTMLElement>(".main h1"));
}

/**
 * Opening another tab starts at its heading. This sits before the page, so its effect runs first: a page that restores
 * its place, and every later jump to a step, a term or a section, still has the last word.
 */
function StartAtHeading({ tab }: { tab: TabId }) {
  const last = useRef(tab);
  useLayoutEffect(() => {
    if (last.current === tab) return;
    last.current = tab;
    document.querySelector(".main")?.scrollTo({ top: 0, left: 0, behavior: "instant" });
  }, [tab]);
  return null;
}

export default function App() {
  const {
    tab, setTab, refresh, set, theme, trouble, generating, error, lastStep,
    state, railCollapsed, setRailCollapsed, debug, info,
  } = useLab();
  const modelUnloaded = !!info && (info.model_state === "unloaded" || info.model?.loaded === false);
  // Nothing arrived yet and nothing answers: the reason takes the place of a page that could only stay empty.
  const shut = !!trouble && !state && !modelUnloaded && !JUST_WORDS.has(tab);
  const layout = useLayout((s) => s.config);
  const updateLayout = useLayout((s) => s.update);
  const paletteOpen = useUi((s) => s.paletteOpen);
  const layoutOpen = useUi((s) => s.layoutOpen);
  const shortcutsOpen = useUi((s) => s.shortcutsOpen);
  const notice = useUi((s) => s.notice);
  const setNotice = useUi((s) => s.setNotice);
  useLessonsSync();

  const narrow = useNarrow(), phone = usePhone();
  const isCollapsed = panelFolded(railCollapsed, tab, narrow);
  const tokenCount = state?.tokens.length ?? 0;
  const prompt = useMemo(() => promptLine(state ? ownInput(state).text : ""), [state]);

  // Once opened, the panel is only hidden when folded, so a half-written prompt is not lost.
  const panelOpened = useRef(false);
  if (!isCollapsed) panelOpened.current = true;
  // The wide panel has a different button open and folded. Focus moves to the one that takes over.
  const sideRef = useRef<HTMLElement>(null);
  const moveFocus = useRef(false);
  const foldPanel = (folded: boolean) => {
    moveFocus.current = true;
    setRailCollapsed(tab, folded);
  };
  useEffect(() => {
    if (!moveFocus.current) return;
    moveFocus.current = false;
    const toggles = sideRef.current?.querySelectorAll<HTMLElement>("[data-panel-toggle]") ?? [];
    [...toggles].find((el) => el.offsetParent !== null)?.focus();
  }, [isCollapsed]);
  const debugActive =
    !!debug.snapshot &&
    ["ready", "running", "pause_requested", "paused"].includes(debug.snapshot.state) &&
    !debug.snapshot.closed;

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem("lab-theme", theme); } catch {}
  }, [theme]);

  const isFlowAddress = () => {
    const { hash } = window.location;
    return hash && (startFromHash(hash) || parseFlowHash(hash) || isAzHash(hash));
  };

  // Open Flow or Train your own whenever their hash link is loaded or navigated to.
  useEffect(() => {
    const syncHashTab = () => {
      if (window.location.hash === SCRATCH_HASH) {
        if (useLab.getState().tab !== "scratch") useLab.getState().setTab("scratch");
      } else if (isFlowAddress() && useLab.getState().tab !== "flow") {
        useLab.getState().setTab("flow");
      }
    };
    syncHashTab();
    window.addEventListener("hashchange", syncHashTab);
    window.addEventListener("popstate", syncHashTab);
    return () => {
      window.removeEventListener("hashchange", syncHashTab);
      window.removeEventListener("popstate", syncHashTab);
    };
  }, []);

  // Keep #train-your-own in sync with the tab, and clear page hashes when leaving them.
  const prevTabRef = useRef<TabId>(tab);
  useEffect(() => {
    const prev = prevTabRef.current;
    if (tab === "scratch" && window.location.hash !== SCRATCH_HASH) {
      window.history.pushState(null, "", SCRATCH_HASH);
    } else if (prev === "flow" && tab !== "flow" && isFlowAddress()) {
      window.history.pushState(null, "", `${window.location.pathname}${window.location.search}`);
    } else if (prev === "scratch" && tab !== "scratch" && window.location.hash === SCRATCH_HASH) {
      window.history.pushState(null, "", `${window.location.pathname}${window.location.search}`);
    }
    prevTabRef.current = tab;
  }, [tab]);

  // Global keyboard shortcuts: command search, shortcut list and Escape baseline restore.
  // On window, so everything on the page has had its chance to use the key first.
  useEffect(() => {
    const isTypingTarget = (t: EventTarget | null) => {
      const el = t as HTMLElement | null;
      if (!el) return false;
      const tag = el.tagName;
      if (tag === "INPUT") return !["checkbox", "radio", "range", "button"].includes((el as HTMLInputElement).type);
      return tag === "TEXTAREA" || tag === "SELECT" || el.isContentEditable === true;
    };
    const onKey = (e: KeyboardEvent) => {
      const ui = useUi.getState();
      if ((e.ctrlKey || e.metaKey) && !e.altKey && e.key.toLowerCase() === "k") {
        e.preventDefault();
        if (!cancelWeightReset()) return;
        ui.setLayoutOpen(false);
        ui.setShortcutsOpen(false);
        ui.setPaletteOpen(true);
        return;
      }
      if (e.key === "?" && !e.ctrlKey && !e.metaKey && !e.altKey && !isTypingTarget(e.target)) {
        const openDialog = ui.paletteOpen || ui.layoutOpen || ui.shortcutsOpen || useWeightReset.getState().open;
        if (!openDialog) {
          e.preventDefault();
          ui.setShortcutsOpen(true);
        }
        return;
      }
      // Held keys, and Escape used by a field, a chart selection or a Flow part, never end a lesson.
      if (e.key === "Escape" && !e.repeat && !e.isComposing && !e.defaultPrevented && !isTypingTarget(e.target)) {
        if (useLab.getState().lesson !== null && savedWorkspace()) {
          e.preventDefault();
          void restoreLessonBaseline();
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    if (!notice) return;
    const t = window.setTimeout(() => setNotice(null), Math.max(6000, notice.length * 70));
    return () => window.clearTimeout(t);
  }, [notice, setNotice]);

  // A Debug run changes the text of the session. Every other page reads it again when it opens (this never generates).
  useEffect(() => {
    const run = debug.snapshot?.session_revision, shown = useLab.getState().state?.revision;
    if (tab !== "debug" && run !== undefined && shown !== undefined && (tab === "flow" ? run !== shown : run > shown)) refresh();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tab]);

  // While another tab is showing and a debug control is active, check status
  // once its local lease deadline passes so the active banner clears if the
  // server expired/discarded the control (no polling while the lease is live).
  useEffect(() => {
    if (tab === "debug" || !debugActive || !debug.snapshot) return;
    const deadline = debug.leaseSyncedAt + (debug.snapshot.lease?.remaining_ms ?? 0) + 350;
    const handle = window.setTimeout(() => {
      void refreshControlStatus({ quiet: true, reason: "Lease check while away" });
    }, Math.max(50, deadline - Date.now()));
    return () => window.clearTimeout(handle);
  }, [tab, debugActive, debug.leaseSyncedAt, debug.snapshot?.lease?.remaining_ms, debug.snapshot?.cursor]);

  const openFlow = async () => {
    if (tab === "flow") window.dispatchEvent(new Event(FLOW_HOME));
    const st = useLab.getState();
    if (st.debug.snapshot && st.debug.snapshot.session_revision !== st.state?.revision) {
      try { await st.refresh(); } catch {}
    }
    setTab("flow");
  };

  const askNow = useRef<() => Promise<void>>(async () => {});
  useEffect(() => {
    const applyBackendInfo = (nextInfo: any) => {
      const st = useLab.getState();
      const prev = st.modelRevision;
      const nextRev = nextInfo?.model_revision ?? nextInfo?.model?.model_revision;
      st.syncModelRevision(nextRev, nextInfo?.model?.model_id ?? nextInfo?.model_id);
      st.set({ info: nextInfo });
      if (prev > 0 && nextRev !== undefined && Number(nextRev) !== prev) {
        // The workspace model revision changed elsewhere; refresh state/trace UI.
        void st.refresh();
      }
    };
    // One question at a time, whoever asks. Nothing is well again before both answers arrive.
    let asking: Promise<void> | null = null;
    const ask = (first = false) => asking ??= (async () => {
      const opened = first ? refresh() : null;
      try {
        applyBackendInfo(await api.get("/info"));
        if (!first && useLab.getState().trouble) await refresh();
      } catch (e) {
        await opened;
        set({ trouble: troubleOf(e) });
      }
    })().finally(() => { asking = null; });
    askNow.current = () => ask();
    void ask(true);
    api.get("/last_step").then((d) => d.step && set({ lastStep: d.step, genLog: d.log })).catch(() => {});
    const forget = onTrouble((found) => set({ trouble: found }));
    // Ask now and then, and more often while nothing answers, so the page opens soon after it can.
    let h = 0, left = false;
    const later = () => {
      window.clearTimeout(h);
      h = window.setTimeout(async () => {
        await ask();
        if (!left) later();
      }, useLab.getState().trouble ? 5000 : 15000);
    };
    const hurry = useLab.subscribe((s, was) => {
      if (s.trouble && !was.trouble) later();
    });
    const stopPage = watchPageLifecycle(() => { void askNow.current(); });
    later();
    return () => { left = true; window.clearTimeout(h); hurry(); forget(); stopPage(); };
  }, []);

  // State can report a new model before its description is refetched; don't wait for the next poll.
  const modelRevision = useLab((s) => s.modelRevision);
  useEffect(() => {
    const { info: known } = useLab.getState();
    const described = known?.model_revision ?? known?.model?.model_revision;
    if (!known || !modelRevision || Number(described) === modelRevision) return;
    api.get("/info").then((next) => {
      if (Number(next?.model_revision ?? next?.model?.model_revision) === useLab.getState().modelRevision) set({ info: next });
    }).catch(() => {});
  }, [modelRevision, set]);

  const view = {
    flow: <Flow />,
    debug: <Debug />,
    overview: <Overview />,
    tokens: <Tokens />,
    embeddings: <Suspense fallback={<Skeleton kind="three" />}><Embeddings /></Suspense>,
    attention: <Attention />,
    mlp: <Mlp />,
    residual: <Residual />,
    cache: <Cache />,
    sampling: <Sampling />,
    weights: <Weights />,
    surgery: <Surgery />,
    builder: <Builder />,
    scratch: <Scratch />,
    training: <Training />,
    experiments: <Experiments />,
    learn: <Learn />,
    tour: <TourIndex />,
  }[tab];

  const moreItems: NavItem<MoreId>[] = [
    { id: "layout", label: "Layout", desc: "Text size, panel positions and saved layouts", testId: "open-layout" },
    { id: "shortcuts", label: "Keyboard shortcuts", desc: "Keys you can use anywhere", testId: "open-shortcuts" },
    { id: "theme", label: theme === "dark" ? "Light theme" : "Dark theme", desc: "Change the colours of the whole app" },
  ];
  const openMore = (id: MoreId) => {
    if (id === "layout") useUi.getState().setLayoutOpen(true);
    else if (id === "shortcuts") useUi.getState().setShortcutsOpen(true);
    else set({ theme: theme === "dark" ? "light" : "dark" });
  };
  const go = (id: TabId) => { if (id === "flow") void openFlow(); else setTab(id); };
  const nav = (
    <nav className="nav" aria-label="Sections">
      <button type="button" className={`nav-btn${tab === "flow" ? " on" : ""}`} onClick={() => void openFlow()}>
        Flow
      </button>
      {!phone && <button
        type="button"
        className={`nav-btn nav-debug-btn${tab === "debug" ? " on" : ""}`}
        onClick={() => setTab("debug")}
        title={DESTINATIONS.find((d) => d.id === "debug")!.desc}
      >
        Debug
        {debugActive && <span className="dbg-nav-dot" aria-hidden="true" />}
      </button>}
      {!phone && <NavMenu label="Explore" items={EXPLORE_ITEMS} activeTab={tab} onSelect={go} />}
      {!phone && <NavMenu label="Tinker" items={TINKER_ITEMS} activeTab={tab} onSelect={go} />}
      <button type="button" className={`nav-btn${tab === "learn" ? " on" : ""}`} onClick={() => setTab("learn")}>
        Learn
      </button>
      {phone && <NavMenu label="Pages" items={PHONE_ITEMS} activeTab={tab} onSelect={go} />}
    </nav>
  );
  const tools = (
    <div className="topright">
      {info?.model?.untrained && (
        <span className="pill warn" data-testid="topbar-untrained-pill" title="Randomly initialized from scratch; no training performed">
          untrained
        </span>
      )}
      {lastStep && <span className="num wide-only">{lastStep.ms_forward.toFixed(0)} ms/token</span>}
      <button type="button" className="btn sm ghost" data-testid="open-command-search" onClick={() => useUi.getState().setPaletteOpen(true)} title="Command search (Ctrl/⌘ K)">
        Search {!narrow && <kbd className="kbd">Ctrl K</kbd>}
      </button>
      {!narrow && (
        <>
          <button type="button" className="btn sm ghost" data-testid="open-layout" onClick={() => useUi.getState().setLayoutOpen(true)} title="Layout presets, dock, resize and saved selections">
            Layout
          </button>
          <button type="button" className="btn sm ghost" data-testid="open-shortcuts" onClick={() => useUi.getState().setShortcutsOpen(true)} title="Keyboard shortcuts (?)">
            Shortcuts
          </button>
        </>
      )}
      {!phone && (
        <button type="button" className={`btn sm ${tab === "tour" ? "primary" : ""}`} onClick={() => setTab("tour")}>
          Guided tour
        </button>
      )}
      {narrow ? (
        <NavMenu label="More" items={moreItems} onSelect={openMore} triggerClass="btn sm ghost" />
      ) : (
        <button
          type="button"
          className="btn sm ghost"
          onClick={() => set({ theme: theme === "dark" ? "light" : "dark" })}
          aria-label="Toggle theme"
        >
          {theme === "dark" ? "Light" : "Dark"}
        </button>
      )}
    </div>
  );

  return (
    <div
      className={`app layout-preset-${layout.preset} layout-dock-${layout.dock} layout-tour-${layout.tourDock}${layout.compact ? " layout-compact" : ""}`}
      style={{ "--ui-scale": layout.fontScale, "--side-w": `${layout.sideWidth}px`, "--tour-w": `${layout.tourWidth}px`, "--tour-h": `${layout.tourHeight}px` } as React.CSSProperties}
    >
      <header className="topbar">
        <div className="brand">
          <span className={`brand-dot ${trouble ? "off" : generating ? "busy" : ""}`} title={trouble ? "Glassbox does not answer right now" : "Glassbox is connected"} />
          <span title={info?.model?.loaded ? `${info.model.name || info.model.model_id} · model revision ${info.model_revision ?? info.model?.model_revision ?? ""} (local Python)` : "no model loaded · choose a local checkpoint"} className="brand-name">glassbox</span>
        </div>
        {nav}
        {tools}
      </header>
      {notice && (
        <div className="shell-notice" role="status" aria-live="polite">
          <span>{notice}</span>
          <button type="button" className="btn sm ghost" onClick={() => setNotice(null)}>dismiss</button>
        </div>
      )}
      <div className="work-area">
        <div className={`body${isCollapsed ? " collapsed" : ""}`}>
          <aside ref={sideRef} className="side" aria-label={isCollapsed ? "Your text (closed)" : "Your text"}>
            {modelUnloaded ? (
              <div className="side-body" style={{ padding: 12 }}>
                <p className="muted small">
                  No model is loaded, so there is nothing to write to yet. Pick one in the list on the page to carry on.
                  Your saved records and files are still here.
                </p>
              </div>
            ) : (
              <>
                {narrow && (
                  <button
                    type="button"
                    className="context-bar"
                    data-panel-toggle
                    aria-label={`${isCollapsed ? "Open Your text" : "Close Your text"}. ${tokenCount} tokens${prompt ? `. Prompt: ${prompt}` : ""}`}
                    onClick={() => foldPanel(!isCollapsed)}
                  >
                    <span className="context-bar-name">Your text</span>
                    <span className="rail-count">{tokenCount} {tokenCount === 1 ? "token" : "tokens"}</span>
                    <span className="context-bar-prompt">{prompt}</span>
                    <span className={`nav-caret${isCollapsed ? "" : " up"}`} aria-hidden="true">▾</span>
                  </button>
                )}
                {!narrow && isCollapsed && (
                  <div className="rail">
                    <button
                      type="button"
                      className="btn sm ghost"
                      data-panel-toggle
                      aria-label="Open Your text"
                      title="Open Your text"
                      onClick={() => foldPanel(false)}
                    >
                      »
                    </button>
                    <span className="rail-count">{tokenCount}</span>
                    <span className="rail-vert">Your text · tokens</span>
                  </div>
                )}
                {panelOpened.current && (
                  <div className="side-body" hidden={isCollapsed}>
                    <ContextPanel onCollapse={narrow ? undefined : () => foldPanel(true)} />
                  </div>
                )}
              </>
            )}
          </aside>
          {!isCollapsed && !narrow && (
            <Resizer
              orientation={layout.dock === "bottom" ? "horizontal" : "vertical"}
              label={`Resize the “Your text” panel (${layout.dock} dock)`}
              value={layout.sideWidth}
              min={layout.dock === "bottom" ? 160 : 240}
              max={layout.dock === "bottom" ? 480 : 620}
              sign={layout.dock === "left" ? 1 : -1}
              onChange={(v) => updateLayout({ sideWidth: Math.round(v) })}
            />
          )}
          <main className="main">
            <div className="main-inner">
              <StartAtHeading tab={tab} />
              {error && (
                <div className="error row">
                  <span style={{ flex: 1 }}>{error}</span>
                  <button type="button" className="btn sm ghost" onClick={() => set({ error: null })}>dismiss</button>
                </div>
              )}
              {tab !== "debug" && debugActive && debug.snapshot && <DebugBanner snapshot={debug.snapshot} open={() => setTab("debug")} stop={() => void endRun()} />}
              {trouble && <ConnectionTrouble trouble={trouble} page={shut} retry={() => askNow.current()} />}
              {shut ? null : modelUnloaded && tab !== "builder" && tab !== "scratch" ? (
                <div className="tab-stage">
                  <div className="tab-head">
                    <div className="row">
                      <h1>No model loaded</h1>
                      <span className="spacer" />
                      <button type="button" className="btn primary" data-testid="open-builder-from-empty" onClick={() => setTab("builder")}>Build a model from scratch</button>
                    </div>
                    <p className="sub">Every page needs a model to look inside. Pick one below to load it, or make a tiny one of your own in the model builder. Your saved records and files are still here.</p>
                  </div>
                  <ModelPicker />
                </div>
              ) : (
                <div key={READS_MODEL.has(tab) ? `${tab}@${modelRevision}` : tab} className="tab-stage">
                  {!state && READS_SESSION.has(tab) ? <Opening tab={tab} /> : view}
                </div>
              )}
              <SectionJump />
            </div>
          </main>
        </div>
        <TourPanel />
      </div>
      <CommandPalette />
      <LayoutDialog />
      <ShortcutsDialog />
      <ResetWeightsDialog />
    </div>
  );
}
