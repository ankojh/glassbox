import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import { CONCEPTS, LEARN_GROUPS, type Concept } from "../concepts";
import { LEARN_STORIES, LearnStoryCard } from "../learn/stories";
import { GLOSSARY } from "../glossary";
import { searchLearn, type LearnKind } from "../lib/catalog";
import { openPlace, pageTitle, placeName } from "../shell/sections";
import { useLab, type TabId } from "../store";
import { Card, TabHead } from "../components/ui";
import { Info } from "../components/Info";
import { reveal } from "../lib/reveal";
import { useLessons } from "../lessons/store";
import { sourceOf } from "../lessons/source";
import { ChallengeBox, OpMath } from "../lessons/LessonUi";
import { LESSONS } from "../tour/lessons";
import { openLesson, useLessonWait } from "../tour/actions";
import { useUi } from "../shell/store";
import { SHORT_HASH, WALK_HASH, savedStep, walkHash } from "../flow/walk/plan";
import { LearnPath } from "./LearnPath";

type Filter = "all" | "operations" | "glossary" | "concepts" | "lessons";
const FILTERS: { v: Filter; l: string }[] = [
  { v: "all", l: "All" },
  { v: "operations", l: "Operations" },
  { v: "glossary", l: "Glossary" },
  { v: "concepts", l: "Concepts" },
  { v: "lessons", l: "Lessons" },
];

/** Shown when nothing matches, as searches that lead somewhere. */
const TRY_THESE = ["why does it make things up", "how is an AI made", "RAG", "top-p", "LoRA", "KV cache"];
const BEGINNER_PATH = ["llm", "makes-things-up", "how-made", "what-it-knows", "examples", "safety"] as const;

export function Learn() {
  const setTab = useLab((s) => s.setTab);
  const lessonsData = useLessons((s) => s.data);
  const lessonError = useLessons((s) => s.error);
  const trouble = useLab((s) => s.trouble);
  const learnFocus = useUi((s) => s.learnFocus);
  const [q, setQ] = useState("");
  const [filter, setFilter] = useState<Filter>("all");
  const wait = useLessonWait();
  const searchRef = useRef<HTMLInputElement>(null);
  /** The item a link asked for. `waiting` once the search field has the focus until the examples arrive. */
  const [target, setTarget] = useState<{ id?: string; section: string; waiting: boolean } | null>(null);

  useEffect(() => {
    if (!learnFocus) return;
    setFilter(learnFocus.kind === "operation" ? "operations" : learnFocus.kind === "glossary" ? "glossary" : learnFocus.kind === "concept" ? "concepts" : "all");
    setQ(learnFocus.query);
    setTarget({ id: learnFocus.id, section: learnFocus.kind === "operation" ? "learn-operations" : learnFocus.kind === "glossary" ? "learn-glossary" : "learn-concepts", waiting: false });
    // Used once: opening Learn later from the header starts at its heading, with nothing filtered.
    useUi.getState().setLearnFocus(null);
  }, [learnFocus?.nonce]);

  useEffect(() => {
    if (!target) return;
    const t = window.setTimeout(() => {
      // While the examples were loading the reader may have moved on. Then the page stays where they are.
      if (target.waiting && document.activeElement !== searchRef.current) return setTarget(null);
      if (target.id && reveal(target.id)) return setTarget(null);
      if (target.waiting) return;
      document.getElementById(target.section)?.scrollIntoView({ block: "start", behavior: "instant" as ScrollBehavior });
      searchRef.current?.focus({ preventScroll: true });
      setTarget(target.id && !lessonsData ? { ...target, waiting: true } : null);
    }, 30);
    return () => window.clearTimeout(t);
  }, [target, lessonsData]);
  const search = (text: string) => { setTarget(null); setQ(text); };
  const pick = (f: Filter) => { setTarget(null); setFilter(f); };

  const found = useMemo(() => searchLearn(q, lessonsData?.operations || []), [lessonsData, q]);
  const ops = found.operations.map((x) => x.item);
  // Examples that do not match are hidden and kept, so an answer typed into an exercise is still there afterwards.
  const everyOp = [...ops, ...(lessonsData?.operations || []).filter((o) => !ops.includes(o))];
  const glossEntries = found.glossary.map((x) => ({ key: x.item[0], entry: x.item[1], about: CONCEPTS.find((c) => c.id === x.item[1].learn) }));
  const concepts = found.concepts.map((x) => x.item);
  const lessonHits = found.lessons.map((x) => x.item);
  const conceptGroups = LEARN_GROUPS.filter((g) => concepts.some((c) => c.group === g));
  const searching = q.trim() !== "";
  const jumpConcept = (id: string) => {
    setFilter("all");
    setQ("");
    setTarget({ id: `concept-${id}`, section: "learn-concepts", waiting: false });
  };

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
      <section id="learn-operations" className="learn-section" aria-label="Operations" hidden={!show("operations")}>
        <div className="learn-section-head">
          <h2>Operations ({ops.length})</h2>
          <span className="small faint">Worked examples. Open one for its formula, steps and an exercise. Each one says whether its numbers come from the loaded model, a preview or a fixed example.</span>
        </div>
        {!lessonsData ? <p className="empty">Working out the examples…</p> : (
          <div className="learn-ops">
            {everyOp.map((op) => {
              const passed = lessonsData.challenges.find((c) => c.id === op.challenge?.id)?.status === "passed";
              return (
                <details key={op.id} id={`op-${op.id}`} className="learn-op" hidden={!ops.includes(op)} data-testid={`learn-op-${op.id}`}>
                  <summary>
                    <h3>{op.title}</h3>
                    <span className="learn-op-tags">
                      {op.support?.supported === false ? <span className="pill danger">not for this model</span> : <span className="pill">{sourceOf(op)?.label ?? "worked example"}</span>}
                      {op.challenge && <span className="pill">{passed ? "✓ exercise passed" : "exercise"}</span>}
                    </span>
                    {op.summary && <span className="learn-op-sum">{op.summary}</span>}
                  </summary>
                  <div className="learn-op-body">
                    <div className="row">
                      <button type="button" className="btn sm" onClick={() => setTab(op.tab as TabId)}>Open {pageTitle(op.tab as TabId)} →</button>
                      <Info term={op.id === "prompt_to_next_token" ? "softmax" : op.id === "change_head" ? "attention" : op.id === "find_cache_error" ? "kv_cache" : op.id === "build_tiny_model" ? "parameter" : "adam"} />
                    </div>
                    <OpMath opId={op.id} folds />
                    {op.challenge && (
                      <details className="op-fold learn-exercise" data-testid={`learn-exercise-${op.id}`}>
                        <summary>Exercise: {op.challenge.title}</summary>
                        <div className="learn-challenge-wrap">
                          <div className="label-row"><span className="label">Exercise you can check</span><Info term="challenge_check" /></div>
                          <ChallengeBox challengeId={op.challenge.id} />
                        </div>
                      </details>
                    )}
                  </div>
                </details>
              );
            })}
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
              actions={<button type="button" className="btn sm" disabled={wait !== null} data-testid={`learn-start-lesson-${l.id}`} onClick={() => void openLesson(i)}>Start lesson</button>}>
              <p className="small muted"><b>What it teaches:</b> {l.teaches}</p>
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
          <span className="small faint">Short explanations in five groups, from how it predicts to how it runs. Most link to a page where you can try them.</span>
        </div>
        <div className="learn-groups">
          {conceptGroups.map((g, gi) => {
            const cs = concepts.filter((c) => c.group === g);
            if (!cs.length) return null;
            const first = cs.filter((c) => !c.sub);
            const more = cs.filter((c) => c.sub);
            const subNames = Array.from(new Set(more.map((c) => c.sub!)));
            const renderConcept = (c: Concept) => {
              const story = LEARN_STORIES[c.id];
              if (story) {
                return (
                  <div key={c.id} id={`concept-${c.id}`} className="concept is-story" tabIndex={-1}>
                    <LearnStoryCard story={story} title={c.title} onJumpConcept={jumpConcept} />
                  </div>
                );
              }
              return (
                <div key={c.id} id={`concept-${c.id}`} className="concept" tabIndex={-1}>
                  <h4>
                    {c.title}
                    {tool(c)}
                  </h4>
                  <p className="muted">{c.body}</p>
                  {c.try && <p className="small"><b>Try:</b> {c.try}</p>}
                  {c.limit && <p className="small"><b>Limits:</b> {c.limit}</p>}
                </div>
              );
            };
            return (
              <Card key={g} title={<><span className="num faint">{gi + 1}.</span> {g}</>} hint={`${cs.length} ${cs.length === 1 ? "topic" : "topics"}`}>
                {first.length > 0 && (
                  <div className="learn-first-list">
                    {first.map(renderConcept)}
                  </div>
                )}
                {more.length > 0 && (
                  <details className="learn-more-group" open={searching || !first.length}>
                    <summary>More about this ({more.length})</summary>
                    <div className="learn-more-body">
                      {subNames.map((sub) => (
                        <div key={sub} className="learn-subgroup">
                          <h3 className="learn-subhead">{sub}</h3>
                          {more.filter((c) => c.sub === sub).map(renderConcept)}
                        </div>
                      ))}
                    </div>
                  </details>
                )}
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
        sub="A language model guesses the next token, a small piece of text such as a word, part of a word, a single letter or punctuation."
        info="operation_search"
      />

      <section className="card learn-start" aria-label="Start here">
        <LearnPath />
        <div className="learn-starts">
          <a className="btn primary" data-testid="learn-walk" href={walkHash("job")}>Start from the beginning</a>
          {started && <a className="btn" data-testid="learn-resume" href={WALK_HASH}>Continue where you left off</a>}
          <span className="learn-more">
            <a data-testid="learn-short" href={SHORT_HASH}>Short walk (12 stops)</a>
            <a data-testid="learn-start" href="#flow/transformer">Transformer map (3D)</a>
            <button type="button" className="link-btn" data-testid="learn-tour" onClick={() => setTab("tour")}>Hands-on lessons</button>
          </span>
        </div>
        <div className="learn-reading-path" aria-label="Suggested reading path for a beginner">
          <span className="small faint">Suggested path:</span>
          {BEGINNER_PATH.map((id, i) => {
            const c = CONCEPTS.find((x) => x.id === id);
            if (!c) return null;
            return (
              <Fragment key={id}>
                {i > 0 && <span className="faint" aria-hidden="true">→</span>}
                <button type="button" className="link-btn small" onClick={() => jumpConcept(id)}>{c.title}</button>
              </Fragment>
            );
          })}
        </div>
      </section>

      <div className="learn-search-bar">
        <label className="sr-only" htmlFor="learn-search">Search operations, glossary, concepts and lessons</label>
        <input
          id="learn-search"
          ref={searchRef}
          className="input learn-search"
          placeholder="Search for a term, idea, formula or lesson…"
          value={q}
          onChange={(e) => search(e.target.value)}
          aria-label="Search operations, glossary, concepts and lessons"
        />
        <div className="learn-filters" role="group" aria-label="Filter catalog">
          {FILTERS.map((f) => (
            <button
              key={f.v}
              type="button"
              className={`btn sm ${filter === f.v ? "active-toggle" : ""}`}
              aria-pressed={filter === f.v}
              data-testid={`learn-filter-${f.v}`}
              onClick={() => pick(f.v)}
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

      {lessonError && !trouble && <div className="error">The lessons could not be read. {lessonError}</div>}

      {(searching ? found.order : (["operations", "lessons", "glossary", "concepts"] as LearnKind[]))
        .filter((k) => show(k) || (k === "operations" && lessonsData)).map((k) => <Fragment key={k}>{sections[k]}</Fragment>)}

      {resultCount === 0 && searching && (lessonsData || lessonError) && (
        <div className="empty learn-empty" data-testid="learn-empty">
          <p>{filter === "all"
            ? `Nothing in Learn matches “${q.trim()}”. Try a shorter word or one of these.`
            : `Nothing under ${FILTERS.find((f) => f.v === filter)!.l} matches “${q.trim()}”.`}</p>
          <div className="row">
            {filter !== "all" && <button type="button" className="btn sm" onClick={() => pick("all")}>Search everything</button>}
            {filter === "all" && TRY_THESE.map((t) => <button key={t} type="button" className="btn sm" onClick={() => search(t)}>{t}</button>)}
            <button type="button" className="btn sm ghost" onClick={() => { search(""); searchRef.current?.focus(); }}>Clear the search</button>
          </div>
        </div>
      )}
    </>
  );
}
