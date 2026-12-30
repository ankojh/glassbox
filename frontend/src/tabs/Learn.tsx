import { useEffect, useMemo, useRef, useState } from "react";
import { CONCEPTS } from "../concepts";
import { GLOSSARY } from "../glossary";
import { useLab } from "../store";
import { Card, TabHead } from "../components/ui";
import { Info } from "../components/Info";
import { useLessons } from "../lessons/store";
import { ChallengeBox, OpMath } from "../lessons/LessonUi";
import { LESSONS } from "../tour/lessons";
import { openLesson, useLessonWait } from "../tour/actions";
import { useUi } from "../shell/store";

type Filter = "all" | "operations" | "glossary" | "concepts" | "lessons";
const FILTERS: { v: Filter; l: string }[] = [
  { v: "all", l: "All" },
  { v: "operations", l: "Operations" },
  { v: "glossary", l: "Glossary" },
  { v: "concepts", l: "Concepts" },
  { v: "lessons", l: "Lessons" },
];

function includesAll(hay: string, q: string): boolean {
  const query = q.trim().toLowerCase();
  if (!query) return true;
  const h = hay.toLowerCase();
  return query.split(/\s+/).every((part) => h.includes(part));
}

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

  const ops = useMemo(() => {
    const list = lessonsData?.operations || [];
    return list.map((o) => ({
      op: o,
      hay: [
        o.title, o.summary, o.definition, o.units, o.keywords?.join(" ") || "",
        ...(o.shapes || []).map((s) => `${s.name} ${s.shape}`),
        o.formula?.expression || "", o.formula?.substituted || "", o.formula?.result || "",
        ...(o.formula?.steps || []).map((s) => `${s.label} ${s.expression} ${s.substituted}`),
        ...(o.assumptions || []), ...(o.misconceptions || []),
        o.challenge?.title || "", o.challenge?.prompt || "",
        JSON.stringify(o.live_rows || []),
      ].join(" "),
    })).filter((x) => includesAll(x.hay, q));
  }, [lessonsData, q]);

  const glossEntries = useMemo(() => {
    return Object.entries(GLOSSARY)
      .map(([key, e]) => ({
        key, entry: e,
        hay: [key, e.title, e.what, e.why || "", e.example || "", e.up || "", e.down || "", e.learn || ""].join(" "),
      }))
      .filter((x) => includesAll(x.hay, q));
  }, [q]);

  const concepts = useMemo(() => {
    return CONCEPTS.filter((c) => includesAll(`${c.id} ${c.title} ${c.group} ${c.body} ${c.try || ""}`, q));
  }, [q]);
  const conceptGroups = Array.from(new Set(concepts.map((c) => c.group)));

  const lessonHits = useMemo(() => {
    return LESSONS.map((l, i) => ({ l, i })).filter(({ l }) => includesAll(`${l.id} ${l.title} ${l.goal} ${l.takeaway} ${l.tab}`, q));
  }, [q]);

  const show = (f: Filter) => filter === "all" || filter === f;
  const resultCount =
    (show("operations") ? ops.length : 0) +
    (show("glossary") ? glossEntries.length : 0) +
    (show("concepts") ? concepts.length : 0) +
    (show("lessons") ? lessonHits.length : 0);
  const totalSteps = LESSONS.reduce((a, l) => a + l.steps.length, 0);

  return (
    <>
      <TabHead
        title="Learn"
        sub={`Search ${lessonsData?.operations?.length ?? 5} computed operations, ${Object.keys(GLOSSARY).length} glossary entries, ${CONCEPTS.length} concepts and ${LESSONS.length} guided lessons (${totalSteps} steps). Operations include units, shapes, definitions, formulas with actual substituted numbers, assumptions, misconceptions and resettable computed challenges.`}
        analogy="A field guide plus a worked-equations lab notebook: every idea links straight to where you can try it, and you control the pace."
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
        <p style={{ marginTop: 0 }}>See the transformer, attention and the MLP at work on your own words, one picture at a time.</p>
        <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
          <button type="button" className="btn primary" data-testid="learn-start" onClick={() => { window.location.hash = "#flow/transformer"; }}>See the transformer</button>
          <button type="button" className="btn" onClick={() => { window.location.hash = "#flow/attention"; }}>What is attention?</button>
        </div>
      </Card>

      <div className="learn-search-bar">
        <label className="sr-only" htmlFor="learn-search">Search operations, glossary, concepts and lessons</label>
        <input
          id="learn-search"
          ref={searchRef}
          className="input learn-search"
          placeholder="Search operations, units, shapes, formulas, assumptions, misconceptions, glossary, concepts, lessons…"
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
          <span>· operations are computed in Python and bound to model revision {lessonsData?.model_revision ?? "—"}</span>
          <span>· formulas stay visible as text (2D equivalent of every 3D view)</span>
        </div>
      </div>

      {lessonError && <div className="error">Lesson backend error: {lessonError}</div>}

      {show("operations") && (
        <section id="learn-operations" className="learn-section" aria-label="Operations">
          <div className="learn-section-head">
            <h2>Operations ({ops.length})</h2>
            <span className="small faint">Actual substituted numbers · units · shapes · assumptions · misconceptions · resettable computed challenges</span>
          </div>
          {ops.length === 0 ? (
            <p className="empty">{lessonsData ? "No operations match this search." : "Loading computed operations from Python…"}</p>
          ) : (
            <div className="learn-ops">
              {ops.map(({ op }) => (
                <Card
                  key={op.id}
                  title={<>{op.title} <Info term={op.id === "prompt_to_next_token" ? "softmax" : op.id === "change_head" ? "attention" : op.id === "find_cache_error" ? "kv_cache" : op.id === "build_tiny_model" ? "parameter" : "adam"} /></>}
                  hint={`${op.tab} · ${op.units || ""}`}
                  actions={<button type="button" className="btn sm" onClick={() => setTab(op.tab as any)}>open {op.tab} →</button>}
                >
                  <div id={`op-${op.id}`} tabIndex={-1} className="learn-op-body">
                    <OpMath opId={op.id} />
                    {op.challenge && (
                      <div className="learn-challenge-wrap">
                        <div className="label-row"><span className="label">Resettable challenge</span><Info term="challenge_check" /></div>
                        <ChallengeBox challengeId={op.challenge.id} />
                      </div>
                    )}
                  </div>
                </Card>
              ))}
            </div>
          )}
        </section>
      )}

      {show("lessons") && (
        <section id="learn-lessons" className="learn-section" aria-label="Guided lessons">
          <div className="learn-section-head">
            <h2>Guided lessons ({lessonHits.length}/{LESSONS.length})</h2>
            <span className="small faint">Each lesson captures a restorable baseline; Escape restores it. Unsupported steps can be skipped with a reason.</span>
          </div>
          <div className="grid2">
            {lessonHits.map(({ l, i }) => (
              <Card key={l.id} title={l.title} hint={`${l.tab} · ${l.steps.length} steps · ~${l.minutes} min`}
                actions={<button type="button" className="btn sm primary" disabled={wait !== null} data-testid={`learn-start-lesson-${l.id}`} onClick={() => void openLesson(i)}>Start lesson</button>}>
                <p className="small muted">{l.goal}</p>
                <p className="small faint">{l.takeaway}</p>
              </Card>
            ))}
            {lessonHits.length === 0 && <p className="empty">No lessons match this search.</p>}
          </div>
        </section>
      )}

      {show("glossary") && (
        <section id="learn-glossary" className="learn-section" aria-label="Glossary">
          <div className="learn-section-head">
            <h2>Glossary ({glossEntries.length}/{Object.keys(GLOSSARY).length})</h2>
            <span className="small faint">Definitions, controls, examples and why it matters — including evaluation NLL, bits per byte, calibration, policy gradient, reward head and evaluation.</span>
          </div>
          <div className="gloss-grid">
            {glossEntries.map(({ key, entry }) => (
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
                </div>
              </details>
            ))}
          </div>
          {glossEntries.length === 0 && <p className="empty">No glossary entries match this search.</p>}
        </section>
      )}

      {show("concepts") && (
        <section id="learn-concepts" className="learn-section" aria-label="Concepts">
          <div className="learn-section-head">
            <h2>Concepts ({concepts.length}/{CONCEPTS.length})</h2>
            <span className="small faint">Short explanations in the order a token meets them, each linked to a tab where you can try it.</span>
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
                          <button type="button" className="btn sm ghost" onClick={() => setTab(c.tab)}>open {c.tab} →</button>
                        </h4>
                        <p className="muted">{c.body}</p>
                        {c.try && <p className="small"><b>Try:</b> {c.try}</p>}
                      </div>
                    ))}
                  </div>
                </Card>
              );
            })}
          </div>
          {concepts.length === 0 && <p className="empty">No concepts match this search.</p>}
        </section>
      )}

      {resultCount === 0 && filter !== "all" && <p className="empty">Nothing matched in this section. Switch to “All” or clear the search.</p>}
    </>
  );
}
