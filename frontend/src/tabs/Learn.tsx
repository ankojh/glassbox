import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import { CONCEPTS, type Concept } from "../concepts";
import { GLOSSARY } from "../glossary";
import { searchLearn, type LearnKind } from "../lib/catalog";
import { openPlace, pageTitle, placeName } from "../shell/sections";
import { useLab, type TabId } from "../store";
import { Card, TabHead } from "../components/ui";
import { Info } from "../components/Info";
import { useLessons } from "../lessons/store";
import { ChallengeBox, OpMath } from "../lessons/LessonUi";
import { LESSONS } from "../tour/lessons";
import { openLesson, useLessonWait } from "../tour/actions";
import { useUi } from "../shell/store";
import { WALK_HASH, savedStep, walkHash } from "../flow/walk/plan";

type Filter = "all" | "operations" | "glossary" | "concepts" | "lessons";
const FILTERS: { v: Filter; l: string }[] = [
  { v: "all", l: "All" },
  { v: "operations", l: "Operations" },
  { v: "glossary", l: "Glossary" },
  { v: "concepts", l: "Concepts" },
  { v: "lessons", l: "Lessons" },
];

/** Shown when nothing matches, as searches that lead somewhere. */
const TRY_THESE = ["RAG", "distillation", "mixture of experts", "top-p", "LoRA", "KV cache"];

export function Learn() {
  const setTab = useLab((s) => s.setTab);
  const lessonsData = useLessons((s) => s.data);
  const lessonError = useLessons((s) => s.error);
  const learnFocus = useUi((s) => s.learnFocus);
  const [q, setQ] = useState("");
  const [filter, setFilter] = useState<Filter>("all");
  const wait = useLessonWait();
  const searchRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!learnFocus) return;
    setFilter(learnFocus.kind === "operation" ? "operations" : learnFocus.kind === "glossary" ? "glossary" : learnFocus.kind === "concept" ? "concepts" : "all");
    setQ(learnFocus.query);
    const t = window.setTimeout(() => {
      const id = learnFocus.kind === "operation" ? "learn-operations" : learnFocus.kind === "glossary" ? "learn-glossary" : "learn-concepts";
      const el = document.getElementById(id);
      if (el) el.scrollIntoView({ block: "start", behavior: "instant" as ScrollBehavior });
      searchRef.current?.focus({ preventScroll: true });
      // Used once: opening Learn later from the header starts at its heading, with nothing filtered.
      useUi.getState().setLearnFocus(null);
    }, 30);
    return () => window.clearTimeout(t);
  }, [learnFocus?.nonce]);

  const found = useMemo(() => searchLearn(q, lessonsData?.operations || []), [lessonsData, q]);
  const ops = found.operations.map((x) => ({ op: x.item }));
  const glossEntries = found.glossary.map((x) => ({ key: x.item[0], entry: x.item[1], about: CONCEPTS.find((c) => c.id === x.item[1].learn) }));
  const concepts = found.concepts.map((x) => x.item);
  const lessonHits = found.lessons.map((x) => x.item);
  const conceptGroups = Array.from(new Set(concepts.map((c) => c.group)));
  const searching = q.trim() !== "";

  // While searching in everything, kinds without a match are left out instead of listed as empty.
  const show = (f: LearnKind) => filter === f || (filter === "all" && (!searching || found[f].length > 0));
  const resultCount =
    (show("operations") ? ops.length : 0) +
    (show("glossary") ? glossEntries.length : 0) +
    (show("concepts") ? concepts.length : 0) +
    (show("lessons") ? lessonHits.length : 0);
  const at = savedStep(), started = at !== null && at !== "job";

  const tool = (c: Concept) => c.tab === "learn" ? null : (
    <button type="button" className="btn sm ghost" data-testid={`learn-open-${c.id}`} onClick={() => openPlace(c)}>Open {placeName(c)} →</button>
  );
  const sections: Record<LearnKind, React.ReactNode> = {
    operations: (
      <section id="learn-operations" className="learn-section" aria-label="Operations">
        <div className="learn-section-head">
          <h2>Operations ({ops.length})</h2>
          <span className="small faint">Worked examples with the formula, the units and common mistakes. Each one says whether its numbers come from the loaded model, a preview or a fixed example.</span>
        </div>
        {!lessonsData ? <p className="empty">Working out the examples…</p> : (
          <div className="learn-ops">
            {ops.map(({ op }) => (
              <Card
                key={op.id}
                title={<>{op.title} <Info term={op.id === "prompt_to_next_token" ? "softmax" : op.id === "change_head" ? "attention" : op.id === "find_cache_error" ? "kv_cache" : op.id === "build_tiny_model" ? "parameter" : "adam"} /></>}
                hint={[pageTitle(op.tab as TabId), op.units].filter(Boolean).join(" · ")}
                actions={<button type="button" className="btn sm" onClick={() => setTab(op.tab as TabId)}>Open {pageTitle(op.tab as TabId)} →</button>}
              >
                <div id={`op-${op.id}`} tabIndex={-1} className="learn-op-body">
                  <OpMath opId={op.id} />
                  {op.challenge && (
                    <div className="learn-challenge-wrap">
                      <div className="label-row"><span className="label">Exercise you can check</span><Info term="challenge_check" /></div>
                      <ChallengeBox challengeId={op.challenge.id} />
                    </div>
                  )}
                </div>
              </Card>
            ))}
          </div>
        )}
      </section>
    ),
    lessons: (
      <section id="learn-lessons" className="learn-section" aria-label="Guided lessons">
        <div className="learn-section-head">
          <h2>Guided lessons ({lessonHits.length}/{LESSONS.length})</h2>
          <span className="small faint">A lesson saves a copy of your work first, and Escape brings it back. If a step does not fit the loaded model, it says why and you can skip it.</span>
        </div>
        <div className="grid2">
          {lessonHits.map(({ l, i }) => (
            <Card key={l.id} title={l.title} hint={`${pageTitle(l.tab)} · ${l.steps.length} steps · ~${l.minutes} min`}
              actions={<button type="button" className="btn sm primary" disabled={wait !== null} data-testid={`learn-start-lesson-${l.id}`} onClick={() => void openLesson(i)}>Start lesson</button>}>
              <p className="small muted">{l.goal}</p>
              <p className="small faint">{l.takeaway}</p>
            </Card>
          ))}
        </div>
      </section>
    ),
    glossary: (
      <section id="learn-glossary" className="learn-section" aria-label="Glossary">
        <div className="learn-section-head">
          <h2>Glossary ({glossEntries.length}/{Object.keys(GLOSSARY).length})</h2>
          <span className="small faint">Terms and controls used in the app: what they are and why they matter. For a setting, also what turning it up or down does.</span>
        </div>
        <div className="gloss-grid">
          {glossEntries.map(({ key, entry, about }) => (
            <details key={key} id={`gloss-${key}`} className="gloss-entry" data-testid={`gloss-entry-${key}`}>
              <summary>
                <b>{entry.title}</b> <span className="mono faint">{key}</span>
              </summary>
              <div className="gloss-body">
                <p>{entry.what}</p>
                {entry.up && <p><b>Turn it up:</b> {entry.up}</p>}
                {entry.down && <p><b>Turn it down:</b> {entry.down}</p>}
                {entry.why && <p><b>Why it matters:</b> {entry.why}</p>}
                {entry.example && <p><b>Example:</b> {entry.example}</p>}
                  {about && tool(about)}
              </div>
            </details>
          ))}
        </div>
      </section>
    ),
    concepts: (
      <section id="learn-concepts" className="learn-section" aria-label="Concepts">
        <div className="learn-section-head">
          <h2>Concepts ({concepts.length}/{CONCEPTS.length})</h2>
          <span className="small faint">Short explanations in the order a token meets them, most with a link to a page where you can try them.</span>
        </div>
        <div className="grid2">
          {conceptGroups.map((g) => {
            const cs = concepts.filter((c) => c.group === g);
            if (!cs.length) return null;
            return (
              <Card key={g} title={g}>
                <div>
                  {cs.map((c) => (
                    <div key={c.id} id={`concept-${c.id}`} className="concept" tabIndex={-1}>
                      <h4>
                        {c.title}
                        {tool(c)}
                      </h4>
                      <p className="muted">{c.body}</p>
                      {c.try && <p className="small"><b>Try:</b> {c.try}</p>}
                      {c.limit && <p className="small"><b>Limits:</b> {c.limit}</p>}
                    </div>
                  ))}
                </div>
              </Card>
            );
          })}
        </div>
      </section>
    ),
  };

  return (
    <>
      <TabHead
        title="Learn"
        sub="Start at the beginning, or look up a term, an idea or a formula. Many entries link to a page where you can try them."
        info="operation_search"
      >
        <span className="row" style={{ gap: 6 }}>
          <button type="button" className="btn sm ghost" onClick={() => useUi.getState().setPaletteOpen(true)} aria-label="Open command search">
            Search commands <kbd className="kbd">Ctrl K</kbd>
          </button>
          <button type="button" className="btn sm ghost" onClick={() => useUi.getState().setLayoutOpen(true)}>Layout <Info term="layout_presets" /></button>
        </span>
      </TabHead>

      <Card title="New to this? Start here">
        <p style={{ marginTop: 0 }}>A language model does one job: it guesses the next token, a small piece of text such as a word, part of a word or punctuation. Follow one guess from your own text to the answer, one picture at a time.</p>
        <div className="row learn-starts" style={{ gap: 8, flexWrap: "wrap" }}>
          <a className="btn primary" data-testid="learn-walk" href={walkHash("job")}>Start from the beginning</a>
          {started && <a className="btn" data-testid="learn-resume" href={WALK_HASH}>Continue where you left off</a>}
          <button type="button" className="btn" data-testid="learn-start" onClick={() => { window.location.hash = "#flow/transformer"; }}>See the transformer map</button>
          <button type="button" className="btn" onClick={() => { window.location.hash = "#flow/attention"; }}>What is attention?</button>
          <button type="button" className="btn" data-testid="learn-tour" onClick={() => setTab("tour")}>Hands-on lessons</button>
        </div>
      </Card>

      <div className="learn-search-bar">
        <label className="sr-only" htmlFor="learn-search">Search operations, glossary, concepts and lessons</label>
        <input
          id="learn-search"
          ref={searchRef}
          className="input learn-search"
          placeholder="Search for a term, idea, formula or lesson…"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          aria-label="Search operations, glossary, concepts and lessons"
        />
        <div className="learn-filters" role="group" aria-label="Filter catalog">
          {FILTERS.map((f) => (
            <button
              key={f.v}
              type="button"
              className={`btn sm ${filter === f.v ? "primary" : ""}`}
              aria-pressed={filter === f.v}
              data-testid={`learn-filter-${f.v}`}
              onClick={() => setFilter(f.v)}
            >
              {f.l}
            </button>
          ))}
        </div>
        <div className="row small faint" role="status" aria-live="polite" data-testid="learn-result-count">
          <span>{resultCount} match{resultCount === 1 ? "" : "es"}{q.trim() ? ` for “${q.trim()}”` : ""}</span>
          <span>· the loaded model is at revision {lessonsData?.model_revision ?? "—"}</span>
        </div>
      </div>

      {lessonError && <div className="error">Lesson backend error: {lessonError}</div>}

      {(searching ? found.order : (["operations", "lessons", "glossary", "concepts"] as LearnKind[]))
        .filter(show).map((k) => <Fragment key={k}>{sections[k]}</Fragment>)}

      {resultCount === 0 && searching && (lessonsData || lessonError) && (
        <div className="empty learn-empty" data-testid="learn-empty">
          <p>{filter === "all"
            ? `Nothing in Learn matches “${q.trim()}”. Try a shorter word or one of these.`
            : `Nothing under ${FILTERS.find((f) => f.v === filter)!.l} matches “${q.trim()}”.`}</p>
          <div className="row">
            {filter !== "all" && <button type="button" className="btn sm" onClick={() => setFilter("all")}>Search everything</button>}
            {filter === "all" && TRY_THESE.map((t) => <button key={t} type="button" className="btn sm" onClick={() => setQ(t)}>{t}</button>)}
            <button type="button" className="btn sm ghost" onClick={() => { setQ(""); searchRef.current?.focus(); }}>Clear the search</button>
          </div>
        </div>
      )}
    </>
  );
}
