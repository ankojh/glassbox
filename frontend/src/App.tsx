import React, { useEffect, useRef, useState, lazy, Suspense } from "react";
import { api } from "./api";
import { useLab, TabId } from "./store";
import { ContextPanel } from "./panels/ContextPanel";
import { Flow } from "./tabs/Flow";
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
import { TourIndex, TourPanel } from "./tour/Tour";
import { Skeleton } from "./components/ui";

const Embeddings = lazy(() => import("./tabs/Embeddings"));

type MenuItem = { id: TabId; label: string; desc: string };

const EXPLORE_ITEMS: MenuItem[] = [
  { id: "overview", label: "Overview", desc: "Architecture map, model stats, and 3D skyline" },
  { id: "tokens", label: "Tokens", desc: "How text splits into token pieces and IDs" },
  { id: "embeddings", label: "Embeddings", desc: "The 576-number meaning vectors tokens start as" },
  { id: "attention", label: "Attention", desc: "Which earlier words each word looks at" },
  { id: "mlp", label: "MLP", desc: "Per-token neurons that store and transform facts" },
  { id: "residual", label: "Residual", desc: "Watch each token’s guess evolve layer by layer" },
  { id: "cache", label: "KV cache", desc: "Short-term memory of keys and values read so far" },
  { id: "sampling", label: "Sampling", desc: "Temperature, top-k, top-p, and how words are picked" },
];

const TINKER_ITEMS: MenuItem[] = [
  { id: "weights", label: "Weights", desc: "Inspect and edit the model’s learned matrices" },
  { id: "surgery", label: "Surgery", desc: "Toggle norms, RoPE, causal mask, or layer order" },
  { id: "training", label: "Training", desc: "Run live gradient steps and watch loss drop" },
  { id: "experiments", label: "Experiments", desc: "Compare edits, patch activations, and attribute tokens" },
];

function NavMenu({
  label,
  items,
  activeTab,
  onSelect,
}: {
  label: string;
  items: MenuItem[];
  activeTab: TabId;
  onSelect: (id: TabId) => void;
}) {
  const [open, setOpen] = useState(false);
  const wrapRef = useRef<HTMLDivElement>(null);
  const btnRef = useRef<HTMLButtonElement>(null);
  const itemRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const focusIndexRef = useRef<number | null>(null);

  const activeItem = items.find((i) => i.id === activeTab);
  const menuId = `nav-menu-${label.toLowerCase()}`;

  useEffect(() => {
    if (!open) return;
    const idx = focusIndexRef.current;
    if (idx !== null) {
      focusIndexRef.current = null;
      itemRefs.current[idx]?.focus();
    }
    const onDown = (e: MouseEvent) => {
      if (!wrapRef.current?.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        setOpen(false);
        btnRef.current?.focus();
      }
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  const openAndFocus = (idx: number) => {
    focusIndexRef.current = idx;
    setOpen(true);
  };

  const onTriggerKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowDown" || e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      if (!open) {
        const cur = items.findIndex((i) => i.id === activeTab);
        openAndFocus(cur >= 0 ? cur : 0);
      } else {
        setOpen(false);
      }
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      openAndFocus(items.length - 1);
    }
  };

  const onMenuKeyDown = (e: React.KeyboardEvent, idx: number) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      itemRefs.current[(idx + 1) % items.length]?.focus();
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      itemRefs.current[(idx - 1 + items.length) % items.length]?.focus();
    } else if (e.key === "Home") {
      e.preventDefault();
      itemRefs.current[0]?.focus();
    } else if (e.key === "End") {
      e.preventDefault();
      itemRefs.current[items.length - 1]?.focus();
    } else if (e.key === "Tab") {
      setOpen(false);
    }
  };

  return (
    <div className="nav-menu-wrap" ref={wrapRef}>
      <button
        ref={btnRef}
        type="button"
        className={`nav-btn nav-drop${activeItem ? " on" : ""}${open ? " open" : ""}`}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-controls={open ? menuId : undefined}
        onClick={() => setOpen((v) => !v)}
        onKeyDown={onTriggerKeyDown}
      >
        <span>{activeItem ? `${label} · ${activeItem.label}` : label}</span>
        <span className="nav-caret" aria-hidden="true">▾</span>
      </button>
      {open && (
        <div id={menuId} className="nav-dropdown" role="menu" aria-label={label}>
          {items.map((item, idx) => (
            <button
              key={item.id}
              ref={(el) => { itemRefs.current[idx] = el; }}
              type="button"
              role="menuitem"
              className={`nav-dd-item${item.id === activeTab ? " on" : ""}`}
              onClick={() => {
                onSelect(item.id);
                setOpen(false);
                btnRef.current?.focus();
              }}
              onKeyDown={(e) => onMenuKeyDown(e, idx)}
            >
              <span className="nav-dd-title">{item.label}</span>
              <span className="nav-dd-desc">{item.desc}</span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

export default function App() {
  const {
    tab, setTab, refresh, set, theme, online, generating, error, lastStep,
    state, railCollapsed, setRailCollapsed,
  } = useLab();

  const isCollapsed = railCollapsed[tab] ?? (tab === "flow");
  const tokenCount = state?.tokens.length ?? 0;

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem("lab-theme", theme); } catch {}
  }, [theme]);

  useEffect(() => {
    refresh();
    api.get("/info").then((info) => set({ info })).catch(() => set({ online: false }));
    api.get("/last_step").then((d) => d.step && set({ lastStep: d.step, genLog: d.log })).catch(() => {});
    const h = setInterval(() => {
      api.get("/info").then(() => { if (!useLab.getState().online) refresh(); }).catch(() => set({ online: false }));
    }, 15000);
    return () => clearInterval(h);
  }, []);

  const view = {
    flow: <Flow />,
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
    training: <Training />,
    experiments: <Experiments />,
    learn: <Learn />,
    tour: <TourIndex />,
  }[tab];

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className={`brand-dot ${!online ? "off" : generating ? "busy" : ""}`} title={online ? "backend connected" : "backend offline"} />
          <span title="SmolLM2-135M-Instruct running locally">glassbox</span>
        </div>
        <nav className="nav" aria-label="Sections">
          <button type="button" className={`nav-btn${tab === "flow" ? " on" : ""}`} onClick={() => setTab("flow")}>
            Flow
          </button>
          <NavMenu label="Explore" items={EXPLORE_ITEMS} activeTab={tab} onSelect={setTab} />
          <NavMenu label="Tinker" items={TINKER_ITEMS} activeTab={tab} onSelect={setTab} />
          <button type="button" className={`nav-btn${tab === "learn" ? " on" : ""}`} onClick={() => setTab("learn")}>
            Learn
          </button>
        </nav>
        <div className="topright">
          {lastStep && <span className="num wide-only">{lastStep.ms_forward.toFixed(0)} ms/token</span>}
          <button type="button" className={`btn sm ${tab === "tour" ? "primary" : ""}`} onClick={() => setTab("tour")}>
            Guided tour
          </button>
          <button
            type="button"
            className="btn sm ghost"
            onClick={() => set({ theme: theme === "dark" ? "light" : "dark" })}
            aria-label="Toggle theme"
          >
            {theme === "dark" ? "Light" : "Dark"}
          </button>
        </div>
      </header>
      <div className={`body${isCollapsed ? " collapsed" : ""}`}>
        <aside className="side" aria-label={isCollapsed ? "Context (collapsed)" : "Context and generation"}>
          {isCollapsed ? (
            <div className="rail">
              <button
                type="button"
                className="btn sm ghost"
                aria-label="Open the context panel"
                title="Open the context panel"
                onClick={() => setRailCollapsed(tab, false)}
              >
                »
              </button>
              <span className="rail-count">{tokenCount}</span>
              <span className="rail-vert">Context · tokens</span>
            </div>
          ) : (
            <div className="side-body">
              <ContextPanel onCollapse={() => setRailCollapsed(tab, true)} />
            </div>
          )}
        </aside>
        <main className="main">
          <div className="main-inner">
            {error && (
              <div className="error row">
                <span style={{ flex: 1 }}>{error}</span>
                <button type="button" className="btn sm ghost" onClick={() => set({ error: null })}>dismiss</button>
              </div>
            )}
            {!online && <div className="error">The backend isn't reachable. Start it with <code>./run.sh</code>.</div>}
            <div key={tab} className="tab-stage">
              {view}
            </div>
          </div>
        </main>
      </div>
      <TourPanel />
    </div>
  );
}
