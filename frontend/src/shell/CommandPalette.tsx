import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { flushSync } from "react-dom";
import { useLab } from "../store";
import { useLessons } from "../lessons/store";
import { useLayout } from "../layout/store";
import { GLOSSARY } from "../glossary";
import { LESSONS } from "../tour/lessons";
import { openLesson, restoreLessonBaseline } from "../tour/actions";
import {
  PARTS_TREE,
  TERMS,
  defaultLayerSlot,
  isFeatureUsed,
  partById,
  partToHash,
  type Part,
  type Term,
} from "../flow/glass/parts";
import { scorePart, scoreTerm, whereLabel } from "../flow/glass/search";
import { useModelShape } from "../model/shape";
import { openSection, sectionBlocked, SECTIONS } from "./sections";
import { useUi } from "./store";
import { DialogShell, useDialogFocus } from "./Resizer";

type Item = {
  id: string;
  group: "Parts" | "Tabs" | "Sections" | "Lessons" | "Operations" | "Glossary" | "Layout" | "Actions";
  title: string;
  desc: string;
  keywords?: string;
  part?: Part;
  term?: Term;
  run: () => void | Promise<void>;
};

const TAB_ITEMS: { id: string; title: string; desc: string }[] = [
  { id: "flow", title: "Flow", desc: "Step by step from your text to the next word, with guided tutorials" },
  { id: "debug", title: "Debug", desc: "Step through one real operation at a time" },
  { id: "overview", title: "Overview", desc: "Architecture map, model stats and 3D skyline" },
  { id: "tokens", title: "Tokens", desc: "Tokenizer playground and BPE merges" },
  { id: "embeddings", title: "Embeddings", desc: "Token vectors, neighbours and soft tokens" },
  { id: "attention", title: "Attention", desc: "Attention patterns, heads and ablations" },
  { id: "mlp", title: "MLP", desc: "Neurons and sparse activations" },
  { id: "residual", title: "Residual", desc: "Logit lens, steering and direct attribution" },
  { id: "cache", title: "KV cache", desc: "Cache memory, ghosts and stale entries" },
  { id: "sampling", title: "Sampling", desc: "Sampler stages, probabilities and draws" },
  { id: "weights", title: "Weights", desc: "Inspect, edit and quantize weight matrices" },
  { id: "surgery", title: "Surgery", desc: "Toggle norms, RoPE and layer order" },
  { id: "builder", title: "Model builder", desc: "Create a tiny CPU model from scratch" },
  { id: "training", title: "Training", desc: "Gradient steps, optimizer and evaluation" },
  { id: "experiments", title: "Experiments", desc: "Compare, patch, attribute and inspect features" },
  { id: "learn", title: "Learn", desc: "Searchable operations, glossary and misconceptions" },
  { id: "tour", title: "Guided tour", desc: "All hands-on lessons" },
];

const FALLBACK_OPS: { id: string; title: string; desc: string }[] = [
  { id: "prompt_to_next_token", title: "Prompt to next token", desc: "softmax probability formula with live logits" },
  { id: "change_head", title: "Changing one attention head", desc: "score, softmax and value mixing with head ablation" },
  { id: "find_cache_error", title: "Finding a cache error", desc: "ghost/stale slots, cache bytes and keep policy" },
  { id: "build_tiny_model", title: "Building a tiny model", desc: "tensor shapes, parameter count and preview" },
  { id: "trace_weight_update", title: "Tracing a weight update", desc: "AdamW moment, bias correction and update formula" },
];

function rank(item: Item, q: string): number {
  if (!q) return 1;
  if (item.part) {
    const s = scorePart(item.part, q);
    if (s > 0) return s / 10;
  }
  if (item.term) {
    const s = scoreTerm(item.term, q);
    if (s > 0) return (s + 1) / 10;
  }
  const hay = `${item.title} ${item.desc} ${item.keywords || ""} ${item.group}`.toLowerCase();
  const parts = q.toLowerCase().split(/\s+/).filter(Boolean);
  if (!parts.every((p) => hay.includes(p))) return 0;
  let score = 1;
  const title = item.title.toLowerCase();
  if (title.startsWith(q.toLowerCase())) score += 8;
  if (title.includes(q.toLowerCase())) score += 4;
  if (item.group.toLowerCase().includes(q.toLowerCase())) score += 1;
  return score;
}

function openFlowHash(hash: string) {
  const st = useLab.getState();
  if (st.tab !== "flow") st.setTab("flow");
  if (window.location.hash === hash) {
    window.dispatchEvent(new Event("hashchange"));
  } else {
    window.location.hash = hash;
  }
}

export function CommandPalette() {
  const open = useUi((s) => s.paletteOpen);
  const setOpen = useUi((s) => s.setPaletteOpen);
  const setLayoutOpen = useUi((s) => s.setLayoutOpen);
  const setShortcutsOpen = useUi((s) => s.setShortcutsOpen);
  const setNotice = useUi((s) => s.setNotice);
  const setLearnFocus = useUi((s) => s.setLearnFocus);
  const lessons = useLessons((s) => s.data);
  const arch = useLab((s) => s.info?.arch);
  const { special } = useModelShape();
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const ref = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const close = useCallback(() => setOpen(false), [setOpen]);
  useDialogFocus(open, close, ref);
  useEffect(() => {
    if (open) {
      setQuery("");
      setActive(0);
      inputRef.current?.focus();
    }
  }, [open]);

  const items = useMemo<Item[]>(() => {
    const out: Item[] = [];
    const currentTime = () => useLab.getState().flowState.selLayerTime;
    const currentLayerNum = () => {
      const st = useLab.getState();
      const flowLayers = st.flowState.flow && !st.flowState.flow.empty ? st.flowState.flow.layers : null;
      const nLayers = flowLayers ? Math.max(0, flowLayers.length - 1) : Number(st.info?.arch?.n_layers ?? 0);
      return st.flowState.selLayerNum
        ?? (flowLayers ? flowLayers[defaultLayerSlot(nLayers) + 1]?.layer : undefined)
        ?? defaultLayerSlot(nLayers);
    };
    for (const p of PARTS_TREE) {
      const where = whereLabel(p.id);
      out.push({
        id: `part:${p.id}`,
        group: "Parts",
        title: p.name,
        desc: `${where} · ${p.line}`,
        keywords: `${p.id} ${where} ${(p.synonyms ?? []).join(" ")}`,
        part: p,
        run: () => openFlowHash(partToHash(p.id, currentLayerNum(), null, null, null, currentTime())),
      });
    }
    for (const t of TERMS) {
      const target = partById[t.partId];
      const unused = !isFeatureUsed("feature" in t ? t.feature : undefined, arch);
      out.push({
        id: `part:${t.id}`,
        group: "Parts",
        title: t.name,
        desc: `In ${target.name}${unused ? " (not used by this model)" : ""} · ${t.line}`,
        keywords: `${t.id} ${target.name} ${(t.aliases ?? []).join(" ")}`,
        term: t,
        run: () => openFlowHash(partToHash(t.partId, currentLayerNum())),
      });
    }
    out.push({
      id: "part:a-z",
      group: "Parts",
      title: "A to Z of transformer parts and terms",
      desc: "Every part and term in alphabetical order, with one plain line and a link.",
      keywords: "a to z glossary index directory list parts terms",
      run: () => openFlowHash("#flow/a-z"),
    });
    for (const t of TAB_ITEMS) {
      out.push({
        id: `tab:${t.id}`, group: "Tabs", title: `Open ${t.title}`, desc: t.desc,
        run: () => { useLab.getState().setTab(t.id as any); },
      });
    }
    for (const s of SECTIONS) {
      out.push({
        id: `section:${s.id}`, group: "Sections", title: s.label,
        desc: `Section of ${TAB_ITEMS.find((t) => t.id === s.tab)!.title} · ${s.group}${sectionBlocked(s.id, special) ? " · not for this model" : ""}`,
        keywords: s.words,
        run: () => openSection(s.id),
      });
    }
    LESSONS.forEach((l, i) => {
      out.push({
        id: `lesson:${l.id}`, group: "Lessons", title: l.title,
        desc: `Lesson ${i + 1}/${LESSONS.length} · ${l.tab} · ${l.steps.length} steps · ${l.goal}`,
        keywords: `${l.id} ${l.takeaway}`,
        run: () => { void openLesson(i); },
      });
    });
    const ops = lessons?.operations?.length
      ? lessons.operations.map((o) => ({ id: o.id, title: o.title, desc: o.definition || o.summary || o.formula?.result || "" }))
      : FALLBACK_OPS.map((o) => ({ id: o.id, title: o.title, desc: o.desc }));
    for (const o of ops) {
      out.push({
        id: `op:${o.id}`, group: "Operations", title: o.title, desc: o.desc,
        keywords: `${o.id} formula units shapes definition assumptions misconceptions`,
        run: () => {
          setLearnFocus({ kind: "operation", query: o.title, nonce: Date.now() });
          useLab.getState().setTab("learn");
        },
      });
    }
    for (const [key, entry] of Object.entries(GLOSSARY)) {
      out.push({
        id: `gloss:${key}`, group: "Glossary", title: entry.title, desc: entry.what,
        keywords: `${key} ${entry.why || ""} ${entry.example || ""} ${entry.learn || ""}`,
        run: () => {
          setLearnFocus({ kind: "glossary", query: entry.title, nonce: Date.now() });
          useLab.getState().setTab("learn");
        },
      });
    }
    const layout = useLayout.getState();
    out.push(
      {
        id: "layout:beginner", group: "Layout", title: "Layout: Beginner", desc: "Larger text, comfortable spacing, lesson docked right",
        keywords: "preset panel dock beginner",
        run: () => { layout.applyPreset("beginner"); setNotice("Layout preset: Beginner."); },
      },
      {
        id: "layout:detailed", group: "Layout", title: "Layout: Detailed", desc: "Compact density with all panels visible",
        keywords: "preset panel dock detailed compact",
        run: () => { layout.applyPreset("detailed"); setNotice("Layout preset: Detailed."); },
      },
      {
        id: "layout:custom", group: "Layout", title: "Layout: Custom…", desc: "Open dock, resize, text scale and saved selections",
        keywords: "preset panel dock custom resize saved selection",
        run: () => { setLayoutOpen(true); },
      },
      {
        id: "action:theme", group: "Actions", title: "Toggle light / dark theme", desc: "Switch contrast palette using theme variables",
        keywords: "contrast dark light",
        run: () => { const st = useLab.getState(); st.set({ theme: st.theme === "dark" ? "light" : "dark" }); },
      },
      {
        id: "action:rail", group: "Actions", title: "Collapse / open context panel", desc: "Toggle the context + generation side panel",
        keywords: "dock side rail",
        run: () => { const st = useLab.getState(); st.toggleRail(st.tab); },
      },
      {
        id: "action:shortcuts", group: "Actions", title: "Show keyboard shortcuts", desc: "Discover all shortcuts and focus behaviour",
        keywords: "help keys ? accessibility",
        run: () => { setShortcutsOpen(true); },
      },
      {
        id: "action:baseline", group: "Actions", title: "Restore pre-lesson baseline (Esc)", desc: "Leave the active lesson and restore the saved workspace",
        keywords: "escape reset baseline restore lesson",
        run: () => { void restoreLessonBaseline(); },
      },
      {
        id: "action:reset-tour", group: "Actions", title: "Reset guided tour progress", desc: "Clear local step ticks and lesson data without touching the model",
        keywords: "clear progress",
        run: () => {
          useLab.getState().set({ tourDone: {}, tourData: {} });
          try { localStorage.removeItem("lab-tour"); } catch {}
          setNotice("Guided tour progress reset.");
        },
      },
    );
    return out;
  }, [arch, special, lessons, setNotice, setLayoutOpen, setShortcutsOpen, setLearnFocus]);

  const scoreItems = (list: Item[], q: string): Item[] => {
    const scored = list
      .map((item, idx) => ({ item, idx, s: rank(item, q.trim()) }))
      .filter((x) => x.s > 0);
    if (q.trim()) {
      scored.sort((a, b) => b.s - a.s || a.idx - b.idx);
    }
    return scored.slice(0, 60).map((x) => x.item);
  };

  const results = useMemo(() => scoreItems(items, query), [items, query]);

  useEffect(() => { setActive(0); }, [query]);
  useEffect(() => {
    if (!open) return;
    const el = document.getElementById(`cmd-item-${active}`);
    if (el) el.scrollIntoView({ block: "nearest", behavior: "instant" as ScrollBehavior });
  }, [active, open]);

  const choose = (item: Item | undefined) => {
    if (!item) return;
    // Close first, so focus is back on the opener before the command runs and may move it.
    flushSync(close);
    window.setTimeout(() => { void item.run(); }, 0);
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    const live = scoreItems(items, e.currentTarget.value);
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setActive((i) => (live.length ? (i + 1) % live.length : 0));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setActive((i) => (live.length ? (i - 1 + live.length) % live.length : 0));
    } else if (e.key === "Home") {
      e.preventDefault();
      setActive(0);
    } else if (e.key === "End") {
      e.preventDefault();
      setActive(Math.max(0, live.length - 1));
    } else if (e.key === "Enter") {
      e.preventDefault();
      choose(live[active] || live[0]);
    }
  };

  if (!open) return null;
  const groups: { group: Item["group"]; items: { item: Item; index: number }[] }[] = [];
  results.forEach((item, index) => {
    let g = groups.find((x) => x.group === item.group);
    if (!g) { g = { group: item.group, items: [] }; groups.push(g); }
    g.items.push({ item, index });
  });

  return (
    <DialogShell
      title="Command search"
      subtitle="Search transformer parts, tabs, sections, lessons, operations, glossary terms and layout actions. Arrow keys move, Enter runs, Escape closes."
      onClose={close}
      dialogRef={ref}
      wide
      testId="command-palette"
    >
      <div className="cmd-wrap">
        <label className="sr-only" htmlFor="cmd-input">Search transformer parts, commands, lessons, operations and glossary</label>
        <input
          id="cmd-input"
          ref={inputRef}
          className="input cmd-input"
          role="combobox"
          aria-expanded="true"
          aria-controls="cmd-results"
          aria-activedescendant={results[active] ? `cmd-item-${active}` : undefined}
          aria-autocomplete="list"
          placeholder="Search parts, terms, lessons, tabs… (e.g. logits, RoPE, why does it stop)"
          value={query}
          data-autofocus
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={onKeyDown}
          autoComplete="off"
        />
        <div className="cmd-meta small faint" role="status" aria-live="polite">
          {results.length} result{results.length === 1 ? "" : "s"}
          {query.trim() ? ` for “${query.trim()}”` : " · grouped catalog"}
          <span className="cmd-hint"><kbd className="kbd">↑</kbd><kbd className="kbd">↓</kbd> move · <kbd className="kbd">Enter</kbd> open · <kbd className="kbd">Esc</kbd> close</span>
        </div>
        <div id="cmd-results" className="cmd-results" role="listbox" aria-label="Command results">
          {results.length === 0 && (
            <p className="empty">No matching commands. Try “softmax”, “RoPE”, “why does it stop”, “ghost”, or a lesson title.</p>
          )}
          {groups.map((g) => (
            <div key={g.group} className="cmd-group" role="group" aria-label={g.group}>
              <div className="cmd-group-title">{g.group}</div>
              {g.items.map(({ item, index }) => (
                <button
                  key={item.id}
                  id={`cmd-item-${index}`}
                  type="button"
                  role="option"
                  aria-selected={index === active}
                  className={`cmd-item${index === active ? " active" : ""}`}
                  data-testid="command-item"
                  onMouseEnter={() => setActive(index)}
                  onClick={() => choose(item)}
                >
                  <span className="cmd-item-title">{item.title}</span>
                  <span className="cmd-item-desc">{item.desc}</span>
                </button>
              ))}
            </div>
          ))}
        </div>
      </div>
    </DialogShell>
  );
}
