/**
 * The one frame every step of the walk shares. How to give a step the frame:
 *
 * 1. List what the step has today: facts, numbers, controls, links. All of it must still be reachable.
 * 2. In its view (numbers.tsx, problem.tsx…), set `lead: true` and name `fold`, the question that "Why it is needed"
 *    and "What happens" answer. The Next button then stands right after the picture, with every fold below it.
 * 3. Build `picture` from these parts, in this order:
 *    - the picture: the reader's own run, flat, nothing above it. With title and button it has to fit 390 × 844.
 *      That leaves about 420 px for the picture and three lines of text.
 *    - `<Line>`: the one plain sentence under it. The need first, then the technical name in bold.
 *    - controls that change the picture, if the step has any besides the picture itself.
 *    - `<Key>`: only for colours the picture does not already name. In plain words.
 *    - `<Extra title="…">`: a closed fold for a second way to look or something to try. 3D goes here, as "See it in 3D".
 *      Its content is made when it is first opened and then stays, so a scene costs nothing until someone wants it.
 * 4. Put scales, counts, positions, tensor names and formulas in `exact`, which becomes "The exact numbers".
 * 5. A flat step goes in WALK_FLAT_STEPS in scripts/check-flow.mjs, or in WALK_FOLDED_3D when 3D waits in a fold.
 *
 * `quiz` and `part` in plan.ts add "Quick check" and "Everything about …". Steps without `lead` keep the older order,
 * with their words above the button. numbers.tsx is the worked example.
 */
import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { partLabel } from "../glass/parts";
import { QuizBox } from "../journey/Tutorials";
import { layerName } from "../layerOrder";
import type { Views, Walk } from "./data";
import { chaptersOf, progressOf, walkHash } from "./plan";
import { quizFor } from "./quizzes";
import { ChapterBand } from "./world/WorldPlaces";

export const Line = ({ children }: { children: ReactNode }) => <p className="w-line" aria-live="polite">{children}</p>;

export type KeyItem = { color: string; label: ReactNode; shape?: "bar" | "dot" | "line" | "hollow" };
export function Key({ items }: { items: (KeyItem | false | null | undefined)[] }) {
  return <ul className="w-legend" aria-label="What the colours mean">
    {items.map((item, i) => item && <li key={i}>
      <i className={`sh-${item.shape ?? "bar"}`} style={item.shape === "hollow" ? { borderColor: item.color } : { background: item.color }} aria-hidden="true" />
      <span>{item.label}</span>
    </li>)}
  </ul>;
}

export function Extra({ title, children }: { title: string; children: ReactNode }) {
  const [seen, setSeen] = useState(false);
  return <details className="w-extra" data-extra-3d={/3D/.test(title) ? "1" : undefined} onToggle={(e) => { if (e.currentTarget.open) setSeen(true); }}>
    <summary>{title}</summary>
    <div>{seen && children}</div>
  </details>;
}

/** Where the reader is, in one line, and one menu with the rest. Shared by every step. */
export function WalkTop({ W, children }: { W: Walk; children: ReactNode }) {
  const { step, steps } = W, n = steps.indexOf(step);
  const menu = useRef<HTMLDetailsElement>(null);
  const [now, where] = progressOf(steps, step).split(" · ");
  const [, chapter, place] = where.match(/^(.*?: )(.*)$/)!;
  useEffect(() => { if (menu.current) menu.current.open = false; }, [step.id]);
  useEffect(() => {
    const away = (e: Event) => {
      const el = menu.current;
      if (!el?.open) return;
      if (e instanceof KeyboardEvent) {
        if (e.key !== "Escape") return;
        if (el.contains(document.activeElement)) el.querySelector("summary")?.focus();
      } else if (el.contains(e.target as Node)) return;
      el.open = false;
    };
    window.addEventListener("pointerdown", away);
    window.addEventListener("keydown", away);
    return () => { window.removeEventListener("pointerdown", away); window.removeEventListener("keydown", away); };
  }, []);
  const chapters = <nav className="w-chapters" aria-label="Chapters">
    {chaptersOf(steps).map(({ id, name, n: i, steps: [first] }) => {
      const active = id === step.ch;
      return <a key={id} href={walkHash(first.id)} aria-current={active ? "step" : undefined}
        aria-label={`Chapter ${i}. ${name}`} title={name}
        className={steps.indexOf(first) < n && !active ? "passed" : ""}>
        <span>{i}</span><b>{name}</b>
      </a>;
    })}
  </nav>;
  return <div className="w-top">
    <p className="w-where" data-testid="walk-progress">
      <b>{now}</b><span className="w-where-place">{" · "}<span className="w-where-chapter">{chapter}</span>{place}</span>
    </p>
    {chapters}
    {/* The same chapters again for a narrow window, where the line has no room for them. Only one of the two shows. */}
    <details className="w-menu" ref={menu}>
      <summary>Menu</summary>
      <div>
        {children}
        {chapters}
        {n > 0 && <a className="w-again" href={walkHash("job")}>Start again</a>}
      </div>
    </details>
    <span className="w-bar" aria-hidden="true"><i style={{ width: `${(100 * (n + 1)) / steps.length}%` }} /></span>
  </div>;
}

export function Step({ W, views }: { W: Walk; views: Views }) {
  const { step, steps } = W;
  const { ch, id, part } = step;
  const view = views[id];
  const chapter = chaptersOf(steps).find((c) => c.id === ch)!;
  const local = chapter.steps, at = local.indexOf(step);
  const n = steps.indexOf(step), back = steps[n - 1], next = steps[n + 1];
  const quiz = step.quiz && quizFor(step.quiz);
  const [lead, rest] = view?.head(W) ?? [id, ""];
  const headline = useRef<HTMLHeadingElement>(null);
  // Only mounting a new step moves the reader. Details, edits and quiz answers
  // can all change the words in the headline without taking focus from a control.
  useLayoutEffect(() => {
    document.querySelector(".main")?.scrollTo({ top: 0, behavior: "instant" });
    headline.current?.focus({ preventScroll: true });
  }, []);
  const aboutLabel = part === "transformer" ? "the transformer"
    : part === "layer" ? "one layer"
    : part === "gate" && !W.j.model.gated ? "the curve"
    : part ? partLabel(part, W.layer) : "";
  const words = view && <>
    <h2>Why it is needed</h2><div>{view.why(W)}</div>
    <h2>What happens</h2><div>{view.what(W)}</div>
  </>;
  const stepsFold = useRef<HTMLDetailsElement>(null);
  useEffect(() => { if (stepsFold.current) stepsFold.current.open = false; }, [id]);
  const copy = <div className="w-copy" key="copy">
    {view && <>
      {view.fold ? <details><summary>{view.fold}</summary><div>{words}</div></details> : words}
      {view.exact && <details><summary>The exact numbers</summary><div>{view.exact(W)}</div></details>}
    </>}
    {quiz && <details><summary>Quick check</summary><QuizBox quiz={quiz} hideLegend /></details>}
    {part && <button className="w-quiet w-about" onClick={() => W.openPart(part)}>Everything about {aboutLabel} ›</button>}
  </div>;
  const actions = <nav className="w-actions" aria-label="Move between steps" key="actions">
    {back && <a href={walkHash(back.id)} className="w-back">Back</a>}
    <a className="w-next" href={walkHash(next?.id ?? "job")}>
      <span>{view?.next(W) ?? (next ? "Next" : "Start again")}</span>
      <span aria-hidden="true">→</span>
    </a>
  </nav>;
  return <article className={"w-step" + (view?.lead ? " lead" : "")}>
    <div className="w-title">
      <h1 ref={headline} tabIndex={-1}>{lead} <span>{rest}</span></h1>
    </div>
    <div className="w-visual">
      <div className="w-sheet">
        {at === 0 && id !== "job" && id !== "every-layer" && id !== "append" && <ChapterBand W={W} />}
        {view ? <view.picture W={W} /> : <p>{id}</p>}
        {id === "up-to-here" && <LayerPicker W={W} />}
      </div>
      <details className="w-steps-fold" ref={stepsFold}>
        <summary>
          <span>{at + 1} of {local.length} in {chapter.name}</span>
          <span className="w-steps-toggle">Steps</span>
        </summary>
        <nav className="w-steps" aria-label={`Steps in ${chapter.name}`}>
          {local.map((s, i) => {
            const v = views[s.id];
            const tech = v?.term(W) ?? s.id;
            const plain = v?.plain?.(W);
            const value = i < at && v?.value?.(W);
            return <a key={s.id} href={walkHash(s.id)} aria-current={i === at ? "step" : undefined}>
              <span>{plain && plain !== tech ? <>{plain} <span className="w-step-tech">· {tech}</span></> : tech}</span>
              {value && <b>{value}</b>}
            </a>;
          })}
        </nav>
      </details>
    </div>
    {view?.lead ? [actions, copy] : [copy, actions]}
  </article>;
}

function LayerPicker({ W }: { W: Walk }) {
  const { slot, head } = W.opened;
  return <details className="w-picker">
    <summary>Open another layer instead</summary>
    <label>Layer <select value={slot} disabled={W.j.locked} onChange={(e) => W.openLayer(+e.target.value, head)}>
      {W.j.flow.layers.slice(1).map((_, i) => <option key={i} value={i}>{layerName(W.j.flow.layers, i)}</option>)}
    </select></label>
    <label>Head <select value={head} disabled={W.j.locked} onChange={(e) => W.openLayer(slot, +e.target.value)}>
      {Array.from({ length: W.j.model.heads }, (_, i) => <option key={i}>{i}</option>)}
    </select></label>
    {W.custom && <button className="w-quiet" onClick={W.resetLayer}>Use the clearest look</button>}
  </details>;
}
