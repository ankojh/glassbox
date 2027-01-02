import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { flushSync } from "react-dom";
import { useLab } from "../store";
import { useLessons } from "../lessons/store";
import { useLayout } from "../layout/store";
import { GLOSSARY } from "../glossary";
import type { LessonOperation } from "../lessons/api";
import { LESSONS } from "../tour/lessons";
import { openLesson, restoreLessonBaseline } from "../tour/actions";
import {
  PARTS_TREE,
  TERMS,
  defaultLayerSlot,
  isFeatureUsed,
  partById,
  partToHash,
} from "../flow/glass/parts";
import { partEntry, termEntry, whereLabel } from "../flow/glass/search";
import { SHORT_HASH } from "../flow/walk/plan";
import { closestTopics, conceptEntry, glossaryEntry, lessonEntry, operationEntry } from "../lib/catalog";
import { CALLED, rankBy, type SearchEntry } from "../lib/search";
import { CONCEPTS } from "../concepts";
import { useModelShape, type ModelShape } from "../model/shape";
import { DESTINATIONS, openPlace, openSection, pageTitle, placeName, sectionBlocked, SECTIONS, type Section } from "./sections";
import { useUi } from "./store";
import { DialogShell, useDialogFocus } from "./Resizer";

type Item = {
  id: string;
  group: "Parts" | "Tabs" | "Sections" | "Topics" | "Lessons" | "Operations" | "Glossary" | "Layout" | "Actions";
  title: string;
  desc: string;
  find: SearchEntry;
  run: () => void | Promise<void>;
};

const FALLBACK_OPS: { id: string; title: string; desc: string }[] = [
  { id: "prompt_to_next_token", title: "Prompt to next token", desc: "softmax probability formula with live logits" },
  { id: "change_head", title: "Changing one attention head", desc: "score, softmax and value mixing with head ablation" },
  { id: "find_cache_error", title: "Finding a cache error", desc: "ghost/stale slots, cache bytes and keep policy" },
  { id: "build_tiny_model", title: "Building a tiny model", desc: "tensor shapes, parameter count and preview" },
  { id: "trace_weight_update", title: "Tracing a weight update", desc: "AdamW moment, bias correction and update formula" },
];

/** What opens a page or a tool comes before a text about it when it goes by the name that was typed. */
const OPENS_TOOL: Partial<Record<Item["group"], number>> = { Tabs: 32, Sections: 31, Topics: 30 };

/** The results for a query, best first, with the results of one group next to each other. */
export function searchItems(items: readonly Item[], query: string): Item[] {
  const best = rankBy(items, (i) => i.find, query, (i, score) => (score >= CALLED ? OPENS_TOOL[i.group] ?? 0 : 0)).slice(0, 60).map((x) => x.item);
  return [...new Set(best.map((i) => i.group))].flatMap((g) => best.filter((i) => i.group === g));
}

/** What to offer when nothing matches: Learn, and the topics that come closest. */
export function closestItems(items: readonly Item[], query: string): Item[] {
  const ids = ["tab:learn", ...closestTopics(query).map((c) => `topic:${c.id}`)];
  return ids.flatMap((id) => items.find((i) => i.id === id) ?? []);
}

/** The list to show, and whether it holds answers or only the closest topics. */
function answers(items: readonly Item[], query: string): { list: Item[]; found: boolean } {
  const list = searchItems(items, query);
  return list.length ? { list, found: true } : { list: closestItems(items, query), found: false };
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

/** Everything command search can find. */
export function commandItems(arch: any, special: ModelShape["special"], operations?: readonly LessonOperation[]): Item[] {
  const { setLayoutOpen, setShortcutsOpen, setNotice, setLearnFocus } = useUi.getState();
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
      find: partEntry(p),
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
      find: termEntry(t),
      run: () => openFlowHash(partToHash(t.partId, currentLayerNum())),
    });
  }
  out.push({
    id: "part:a-z",
    group: "Parts",
    title: "A to Z of transformer parts and terms",
    desc: "Every part and term in alphabetical order, with one plain line and a link.",
    find: { names: ["A to Z"], aliases: ["glossary index", "directory", "list of parts and terms"] },
    run: () => openFlowHash("#flow/a-z"),
  });
  out.push({
    id: "flow:short",
    group: "Tabs",
    title: "Open Flow: Short walk (12 stops)",
    desc: "Twelve stops around the 3D world, from your text to the next token.",
    find: { names: ["Short walk", "12-stop walk"], aliases: ["short walk", "12 stops", "3D walk", "quick walk"] },
    run: () => openFlowHash(SHORT_HASH),
  });
  for (const t of DESTINATIONS) {
    out.push({
      id: `tab:${t.id}`, group: "Tabs", title: `Open ${t.title}`, desc: t.desc,
      find: { names: [t.title, `Open ${t.title}`], body: `${t.desc} ${t.words ?? ""}` },
      run: () => openPlace({ tab: t.id }),
    });
  }
  for (const s of SECTIONS as readonly Section[]) {
    out.push({
      id: `section:${s.id}`, group: "Sections", title: s.label,
      desc: `Section of ${pageTitle(s.tab)} · ${s.group}${sectionBlocked(s.id, special) ? " · not for this model" : ""}`,
      find: { names: [s.label, ...(s.names ?? [])], aliases: [s.words] },
      run: () => openSection(s.id),
    });
  }
  for (const c of CONCEPTS) {
    out.push({
      id: `topic:${c.id}`, group: "Topics", title: c.title, desc: `Go to ${placeName(c)} · ${c.body}`,
      find: conceptEntry(c), run: () => openPlace(c),
    });
  }
  LESSONS.forEach((l, i) => {
    out.push({
      id: `lesson:${l.id}`, group: "Lessons", title: l.title,
      desc: `Lesson ${i + 1}/${LESSONS.length} · ${l.tab} · ${l.steps.length} steps · ${l.goal}`,
      find: lessonEntry(l),
      run: () => { void openLesson(i); },
    });
  });
  const ops: { id: string; title: string; desc: string; find: SearchEntry }[] = operations?.length
    ? operations.map((o) => ({ id: o.id, title: o.title, desc: o.definition || o.summary || o.formula?.result || "", find: operationEntry(o) }))
    : FALLBACK_OPS.map((o) => ({ ...o, find: { names: [o.title, o.id], body: o.desc } }));
  for (const o of ops) {
    out.push({
      id: `op:${o.id}`, group: "Operations", title: o.title, desc: o.desc,
      find: o.find,
      run: () => {
        setLearnFocus({ kind: "operation", query: o.title, id: `op-${o.id}`, nonce: Date.now() });
        useLab.getState().setTab("learn");
      },
    });
  }
  for (const [key, entry] of Object.entries(GLOSSARY)) {
    out.push({
      id: `gloss:${key}`, group: "Glossary", title: entry.title, desc: entry.what,
      find: glossaryEntry([key, entry]),
      run: () => {
        setLearnFocus({ kind: "glossary", query: entry.title, id: `gloss-${key}`, nonce: Date.now() });
        useLab.getState().setTab("learn");
      },
    });
  }
  const layout = useLayout.getState();
  out.push(
    {
      id: "layout:beginner", group: "Layout", title: "Layout: Beginner", desc: "Larger text, comfortable spacing, lesson docked right",
      find: { names: ["Layout: Beginner"], aliases: ["preset panel dock beginner"] },
      run: () => { layout.applyPreset("beginner"); setNotice("Layout preset: Beginner."); },
    },
    {
      id: "layout:detailed", group: "Layout", title: "Layout: Detailed", desc: "Compact density with all panels visible",
      find: { names: ["Layout: Detailed"], aliases: ["preset panel dock detailed compact"] },
      run: () => { layout.applyPreset("detailed"); setNotice("Layout preset: Detailed."); },
    },
    {
      id: "layout:custom", group: "Layout", title: "Layout: Custom…", desc: "Open dock, resize, text scale and saved selections",
      find: { names: ["Layout: Custom…"], aliases: ["preset panel dock custom resize saved selection"] },
      run: () => { setLayoutOpen(true); },
    },
    {
      id: "action:theme", group: "Actions", title: "Toggle light / dark theme", desc: "Switch contrast palette using theme variables",
      find: { names: ["Toggle light / dark theme"], aliases: ["contrast dark light"] },
      run: () => { const st = useLab.getState(); st.set({ theme: st.theme === "dark" ? "light" : "dark" }); },
    },
    {
      id: "action:rail", group: "Actions", title: "Open or close Your text", desc: "Your text, Generate and the tokens, beside the page",
      find: { names: ["Open or close Your text"], aliases: ["prompt panel", "collapse / open context panel", "context generation dock side rail toggle"] },
      run: () => { const st = useLab.getState(); st.toggleRail(st.tab); },
    },
    {
      id: "action:shortcuts", group: "Actions", title: "Show keyboard shortcuts", desc: "Discover all shortcuts and focus behaviour",
      find: { names: ["Show keyboard shortcuts"], aliases: ["help keys ? accessibility"] },
      run: () => { setShortcutsOpen(true); },
    },
    {
      id: "action:baseline", group: "Actions", title: "Restore my workspace (Esc)", desc: "Leave the lesson and get back the text, edits and settings you had before it",
      find: { names: ["Restore my workspace (Esc)", "Restore pre-lesson baseline (Esc)"], aliases: ["escape reset baseline restore lesson"] },
      run: () => { void restoreLessonBaseline(); },
    },
    {
      id: "action:reset-tour", group: "Actions", title: "Reset guided tour progress", desc: "Clear local step ticks and lesson data without touching the model",
      find: { names: ["Reset guided tour progress"], aliases: ["clear progress"] },
      run: () => {
        useLab.getState().set({ tourDone: {}, tourData: {} });
        try { localStorage.removeItem("lab-tour"); } catch {}
        setNotice("Guided tour progress reset.");
      },
    },
  );
  return out;
}

export function CommandPalette() {
  const open = useUi((s) => s.paletteOpen);
  const setOpen = useUi((s) => s.setPaletteOpen);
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

  const items = useMemo(() => commandItems(arch, special, lessons?.operations), [arch, special, lessons]);

  const { list: results, found } = useMemo(() => answers(items, query), [items, query]);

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
    const live = answers(items, e.currentTarget.value).list;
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
  const groups: { group: Item["group"] | "Closest topics"; items: { item: Item; index: number }[] }[] = [];
  results.forEach((item, index) => {
    const group = found ? item.group : "Closest topics";
    let g = groups.find((x) => x.group === group);
    if (!g) { g = { group, items: [] }; groups.push(g); }
    g.items.push({ item, index });
  });

  return (
    <DialogShell
      title="Command search"
      subtitle="Ask a question in your own words, or type the name of a page, a topic, a lesson, a part of the model or a term. Arrow keys move, Enter opens, Escape closes."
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
          placeholder="Ask in your own words, or type a name (e.g. why does it make things up, softmax, RAG)"
          value={query}
          data-autofocus
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={onKeyDown}
          autoComplete="off"
        />
        <div className="cmd-meta small faint" role="status" aria-live="polite">
          {!found ? `Nothing matches “${query.trim()}”. Learn or one of these topics may help, or try a shorter word.` : (
            <>{results.length} result{results.length === 1 ? "" : "s"}{query.trim() ? ` for “${query.trim()}”` : " · grouped catalog"}</>
          )}
          <span className="cmd-hint"><kbd className="kbd">↑</kbd><kbd className="kbd">↓</kbd> move · <kbd className="kbd">Enter</kbd> open · <kbd className="kbd">Esc</kbd> close</span>
        </div>
        <div id="cmd-results" className="cmd-results" role="listbox" aria-label="Command results">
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
