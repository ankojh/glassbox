import React, { useEffect, useLayoutEffect, useRef, lazy, Suspense } from "react";
import { api } from "./api";
import { useLab, TabId } from "./store";
import { ContextPanel } from "./panels/ContextPanel";
import { ModelPicker } from "./model/ModelPicker";
import { Flow } from "./tabs/Flow";
import { startFromHash } from "./flow/walk/plan";
import { FLOW_HOME, isAzHash, parseFlowHash } from "./flow/glass/parts";
import { Debug } from "./tabs/Debug";
import { refreshStatus as refreshControlStatus } from "./debug/controller";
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
import { useUi } from "./shell/store";
import { NavMenu, type NavItem } from "./shell/NavMenu";
import { Resizer } from "./shell/Resizer";
import { CommandPalette } from "./shell/CommandPalette";
import { LayoutDialog } from "./shell/LayoutDialog";
import { ShortcutsDialog } from "./shell/ShortcutsDialog";
import { ResetWeightsDialog } from "./weights/ResetWeights";
import { cancelWeightReset, useWeightReset } from "./weights/reset";

const Embeddings = lazy(() => import("./tabs/Embeddings"));

type MenuItem = NavItem<TabId>;

const EXPLORE_ITEMS: MenuItem[] = [
  { id: "overview", label: "Overview", desc: "Architecture map, model stats, and 3D skyline" },
  { id: "tokens", label: "Tokens", desc: "How text splits into token pieces and IDs" },
  { id: "embeddings", label: "Embeddings", desc: "The meaning vectors tokens start as" },
  { id: "attention", label: "Attention", desc: "Which earlier words each word looks at" },
  { id: "mlp", label: "MLP", desc: "Per-token neurons that store and transform facts" },
  { id: "residual", label: "Residual", desc: "Watch each token’s guess evolve layer by layer" },
  { id: "cache", label: "KV cache", desc: "Short-term memory of keys and values read so far" },
  { id: "sampling", label: "Sampling", desc: "Temperature, top-k, top-p, and how words are picked" },
];

const TINKER_ITEMS: MenuItem[] = [
  { id: "weights", label: "Weights", desc: "Inspect and edit the model’s learned matrices" },
  { id: "surgery", label: "Surgery", desc: "Toggle norms, positions, causal mask, or layer order" },
  { id: "builder", label: "Model builder", desc: "Create, initialize, save and reload a tiny model from scratch" },
  { id: "training", label: "Training", desc: "Run live gradient steps and watch loss drop" },
  { id: "experiments", label: "Experiments", desc: "Compare edits, patch activations, and attribute tokens" },
];

/** Tabs that read the session as soon as they open. Until it arrives they wait. */
const READS_SESSION = new Set<TabId>(["tokens", "cache", "sampling", "surgery", "experiments"]);

/** Tabs whose picks (a neuron, a tensor, a cache cell) only mean something on the model they were made on. */
const READS_MODEL = new Set<TabId>(["embeddings", "attention", "mlp", "residual", "cache", "weights"]);

/** Header actions that move into one menu when the header is narrow. */
type MoreId = "layout" | "shortcuts" | "theme";

/** The words the prompt bar shows: what the reader last wrote. */
function promptLine(compose: { mode: string; raw: string; messages: { role: string; content: string }[] } | undefined): string {
  if (!compose) return "";
  const text = compose.mode === "chat" ? compose.messages.filter((m) => m.role === "user").at(-1)?.content : compose.raw;
  return (text ?? "").replace(/\s+/g, " ").trim().slice(0, 160);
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
    tab, setTab, refresh, set, theme, online, generating, error, lastStep,
    state, railCollapsed, setRailCollapsed, debug, info,
  } = useLab();
  const modelUnloaded = !!info && (info.model_state === "unloaded" || info.model?.loaded === false);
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
  const prompt = promptLine(state?.compose);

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

  // Open the Flow tab whenever a `#flow/...` part link is loaded or navigated to from another tab.
  useEffect(() => {
    const syncHashTab = () => {
      if (isFlowAddress() && useLab.getState().tab !== "flow") {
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

  // Leaving Flow for another tab clears any `#flow/...` hash via pushState so Back returns to that part.
  const prevTabRef = useRef<TabId>(tab);
  useEffect(() => {
    if (prevTabRef.current === "flow" && tab !== "flow" && isFlowAddress()) {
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

  // If we land on the manual v1 Flow after using Debug, make sure v1 reads
  // fresh committed server state (never generates).
  useEffect(() => {
    if (tab === "flow" && debug.snapshot && debug.snapshot.session_revision !== useLab.getState().state?.revision) {
      refresh();
    }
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
    void refresh();
    api.get("/info").then(applyBackendInfo).catch(() => set({ online: false }));
    api.get("/last_step").then((d) => d.step && set({ lastStep: d.step, genLog: d.log })).catch(() => {});
    const h = setInterval(() => {
      api.get("/info").then((nextInfo) => {
        applyBackendInfo(nextInfo);
        if (!useLab.getState().online) void refresh();
      }).catch(() => set({ online: false }));
    }, 15000);
    return () => clearInterval(h);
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
  // On a phone the tools share the first line with the name, and Tab follows what the eye sees.
  const nav = (
    <nav key="nav" className="nav" aria-label="Sections">
      <button type="button" className={`nav-btn${tab === "flow" ? " on" : ""}`} onClick={() => void openFlow()}>
        Flow
      </button>
      <button
        type="button"
        className={`nav-btn nav-debug-btn${tab === "debug" ? " on" : ""}`}
        onClick={() => setTab("debug")}
        title="Manual live debugger: step real server operations beside the Flow guide"
      >
        Debug
        {debugActive && <span className="dbg-nav-dot" aria-hidden="true" />}
      </button>
      <NavMenu label="Explore" items={EXPLORE_ITEMS} activeTab={tab} onSelect={setTab} />
      <NavMenu label="Tinker" items={TINKER_ITEMS} activeTab={tab} onSelect={setTab} />
      <button type="button" className={`nav-btn${tab === "learn" ? " on" : ""}`} onClick={() => setTab("learn")}>
        Learn
      </button>
    </nav>
  );
  const tools = (
    <div key="tools" className="topright">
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
      <button type="button" className={`btn sm ${tab === "tour" ? "primary" : ""}`} onClick={() => setTab("tour")}>
        Guided tour
      </button>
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
          <span className={`brand-dot ${!online ? "off" : generating ? "busy" : ""}`} title={online ? "backend connected" : "backend offline"} />
          <span title={info?.model?.loaded ? `${info.model.name || info.model.model_id} · model revision ${info.model_revision ?? info.model?.model_revision ?? ""} (local Python)` : "no model loaded · choose a local checkpoint"}>glassbox</span>
        </div>
        {phone ? [tools, nav] : [nav, tools]}
      </header>
      {notice && (
        <div className="shell-notice" role="status" aria-live="polite">
          <span>{notice}</span>
          <button type="button" className="btn sm ghost" onClick={() => setNotice(null)}>dismiss</button>
        </div>
      )}
      <div className="work-area">
        <div className={`body${isCollapsed ? " collapsed" : ""}`}>
          <aside ref={sideRef} className="side" aria-label={isCollapsed ? "Context (collapsed)" : "Context and generation"}>
            {modelUnloaded ? (
              <div className="side-body" style={{ padding: 12 }}>
                <p className="muted small">
                  No model is loaded in this private tab workspace. Live model/session/cache memory is released; saved
                  notebook records and files remain durable here. Choose a compatible local checkpoint in the model
                  picker to resume.
                </p>
              </div>
            ) : (
              <>
                {narrow && (
                  <button
                    type="button"
                    className="context-bar"
                    data-panel-toggle
                    aria-label={`${isCollapsed ? "Open the context panel" : "Collapse context panel"}. ${tokenCount} tokens${prompt ? `. Prompt: ${prompt}` : ""}`}
                    onClick={() => foldPanel(!isCollapsed)}
                  >
                    <span className="context-bar-name">Context</span>
                    <span className="rail-count">{tokenCount} tokens</span>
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
                      aria-label="Open the context panel"
                      title="Open the context panel"
                      onClick={() => foldPanel(false)}
                    >
                      »
                    </button>
                    <span className="rail-count">{tokenCount}</span>
                    <span className="rail-vert">Context · tokens</span>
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
              label={`Resize context panel (${layout.dock} dock)`}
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
              {tab !== "debug" && debugActive && debug.snapshot && (
                <div className="dbg-elsewhere-banner" role="status">
                  <span className={`pill ${debug.snapshot.state === "paused" ? "accent" : "warn"}`}>
                    Debug control {debug.snapshot.state.replaceAll("_", " ")}
                  </span>
                  <span>
                    A manual Debug control owns the live session at revision {debug.snapshot.revision} · cursor{" "}
                    <span className="mono">{debug.snapshot.cursor}</span>. v1 edits and generation stay blocked until you
                    stop it, close it, or its lease expires; read-only views keep working.
                  </span>
                  <button type="button" className="btn sm" onClick={() => setTab("debug")}>
                    Open Debug
                  </button>
                </div>
              )}
              {!online && <div className="error">The backend isn't reachable. Start it with <code>./run.sh</code>.</div>}
              {modelUnloaded && tab !== "builder" ? (
                <div className="tab-stage">
                  <div className="tab-head">
                    <div className="row">
                      <h1>No model loaded</h1>
                      <span className="spacer" />
                      <button type="button" className="btn primary" data-testid="open-builder-from-empty" onClick={() => setTab("builder")}>Build a model from scratch</button>
                    </div>
                    <p className="sub">This workspace is running no live model. Pick a compatible local checkpoint below to load one at the next model revision, or open the model builder to create and save a new tiny CPU model from scratch. Durable owner records and files are preserved.</p>
                  </div>
                  <ModelPicker />
                </div>
              ) : (
                <div key={READS_MODEL.has(tab) ? `${tab}@${modelRevision}` : tab} className="tab-stage">
                  {!state && READS_SESSION.has(tab) ? <Skeleton kind="three" /> : view}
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
