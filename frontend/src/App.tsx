import { useEffect, lazy, Suspense } from "react";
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

const Embeddings = lazy(() => import("./tabs/Embeddings"));

const NAV: { group: string; tabs: { id: TabId; label: string }[] }[] = [
  { group: "", tabs: [{ id: "flow", label: "Flow" }, { id: "overview", label: "Overview" }] },
  { group: "Input", tabs: [{ id: "tokens", label: "Tokens" }, { id: "embeddings", label: "Embeddings" }] },
  { group: "Inside", tabs: [{ id: "attention", label: "Attention" }, { id: "mlp", label: "MLP" }, { id: "residual", label: "Residual" }, { id: "cache", label: "KV cache" }] },
  { group: "Output", tabs: [{ id: "sampling", label: "Sampling" }] },
  { group: "Model", tabs: [{ id: "weights", label: "Weights" }, { id: "surgery", label: "Surgery" }, { id: "training", label: "Training" }] },
  { group: "Lab", tabs: [{ id: "experiments", label: "Experiments" }, { id: "learn", label: "Learn" }] },
];

export default function App() {
  const { tab, setTab, refresh, set, theme, online, generating, error, lastStep } = useLab();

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
    flow: <Flow />, overview: <Overview />, tokens: <Tokens />, embeddings: <Suspense fallback={<div className="faint">loading 3D…</div>}><Embeddings /></Suspense>,
    attention: <Attention />, mlp: <Mlp />, residual: <Residual />, cache: <Cache />, sampling: <Sampling />,
    weights: <Weights />, surgery: <Surgery />, training: <Training />, experiments: <Experiments />, learn: <Learn />, tour: <TourIndex />,
  }[tab];

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className={`brand-dot ${!online ? "off" : generating ? "busy" : ""}`} title={online ? "backend connected" : "backend offline"} />
          <span title="SmolLM2-135M-Instruct running on the Mac Mini">LLM Lab</span>
        </div>
        <nav className="nav" aria-label="Sections">
          {NAV.map((g) => (
            <div className="nav-group" key={g.group}>
              {g.group && <span className="nav-label">{g.group}</span>}
              {g.tabs.map((t) => (
                <button key={t.id} className={tab === t.id ? "on" : ""} onClick={() => setTab(t.id)}>{t.label}</button>
              ))}
            </div>
          ))}
        </nav>
        <div className="topright">
          {lastStep && <span className="num wide-only">{lastStep.ms_forward.toFixed(0)} ms/token</span>}
          <button className={`btn sm ${tab === "tour" ? "primary" : ""}`} onClick={() => setTab("tour")}>Guided tour</button>
          <button className="btn sm ghost" onClick={() => set({ theme: theme === "dark" ? "light" : "dark" })} aria-label="Toggle theme">{theme === "dark" ? "Light" : "Dark"}</button>
        </div>
      </header>
      <div className="body">
        <aside className="side" aria-label="Context and generation">
          <ContextPanel />
        </aside>
        <main className="main">
          <div className="main-inner">
            {error && (
              <div className="error row">
                <span style={{ flex: 1 }}>{error}</span>
                <button className="btn sm ghost" onClick={() => set({ error: null })}>dismiss</button>
              </div>
            )}
            {!online && <div className="error">The backend on the Mac Mini isn't reachable. Start it with <code>./run.sh</code>.</div>}
            {view}
          </div>
        </main>
      </div>
      <TourPanel />
    </div>
  );
}
