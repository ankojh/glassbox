/**
 * The one frame every page shares. How to give a page the frame:
 *
 * 1. List what the page has today: facts, numbers, controls, links, test ids. All of it must still be reachable.
 * 2. Return `<Page tab sentence picture next>` with folds inside. `tabs/Tokens.tsx` is the worked example.
 *    - `sentence`: one plain sentence. Explain a term where it is first used, and put the technical name after it.
 *    - `picture`: one picture of the reader's own run. It has to fit a 390 × 844 screen together with `next`.
 *    - `next`: one primary button, the thing to do now. A second, quieter button is fine while it is being done.
 *    - `about` and `analogy`: the longer description and the comparison the page had. They become the last fold.
 * 3. Put everything else in `<Fold id="…">`, and add each id to SECTIONS (sections.ts) in the order of the page. The
 *    label there is the fold's title: a question or a task a beginner knows. `names` holds the technical names, so
 *    search still finds them. `hint` is the technical name or a few words, shown beside the title.
 * 4. Add the page to TAB_FILES in tests/sections.test.mjs.
 *
 * What a fold does by itself:
 * - `openSection(id)` opens it, scrolls to it and focuses its title. Search, Learn topics (`section:` in concepts.ts)
 *   and lesson steps (`section:` in tour/lessons.tsx) all go through that, so nothing else needs to be wired up.
 * - Another fold inside it is found too, once its id is listed in `holds`. With a fold in a fold,
 *   list the innermost id in the `holds` of both.
 * - Its content is made when it is first opened and then stays, so what was typed, chosen or computed is kept.
 */
import { useEffect, useRef, useState, type ReactNode, type RefObject } from "react";
import { Info } from "../components/Info";
import { partById } from "../flow/glass/parts";
import { walkHash, type StepId } from "../flow/walk/plan";
import { useLab, type TabId } from "../store";
import { SectionNote } from "./SectionNavigation";
import { pageTitle, sectionById, type SectionId } from "./sections";

const FLOW_PLACE: Partial<Record<TabId, { part: string; step: StepId; label: string }>> = {
  attention: { part: "attention", step: "query", label: "Inside every layer, first half." },
  mlp: { part: "mlp", step: "think", label: "Inside every layer, second half." },
  residual: { part: "stream", step: "notes", label: "The running notes carried through every layer." },
  embeddings: { part: "embedding", step: "row", label: "Near the start, turning token IDs into lists of numbers." },
  cache: { part: "cache", step: "memory", label: "Inside every layer, saving past keys and values." },
  sampling: { part: "sampling", step: "settings", label: "At the end, turning scores into the next token." },
};

export function Page({ tab, info, heading, headingRef, sentence, picture, next, about, analogy, children }: {
  tab: TabId; info?: string; heading?: ReactNode; headingRef?: RefObject<HTMLHeadingElement | null>; sentence: ReactNode; picture: ReactNode; next: ReactNode; children?: ReactNode;
  /** What the page is for in a little more detail, and what it is like. Both go in the last fold. */
  about?: ReactNode; analogy?: ReactNode;
}) {
  const place = FLOW_PLACE[tab];
  const partLine = place ? (partById[place.part as keyof typeof partById]?.line ?? place.label) : null;
  const openFlow = (e: React.MouseEvent, step: StepId) => {
    e.preventDefault();
    window.location.hash = walkHash(step);
    useLab.getState().setTab("flow");
  };
  return (
    <>
      <div className="tab-head">
        <h1 ref={headingRef} tabIndex={headingRef ? -1 : undefined} className="title-with-info">{heading ?? pageTitle(tab)}{info && <Info term={info} />}</h1>
        <p className="page-sentence">{sentence}</p>
        {place && (
          <p className="page-where faint" title={partLine ?? undefined}>
            {place.label}{" "}
            <a href={walkHash(place.step)} onClick={(e) => openFlow(e, place.step)}>
              See it explained in Flow ›
            </a>
          </p>
        )}
      </div>
      <section className="card page-first" aria-label={`${pageTitle(tab)}: the picture`}>
        {picture}
        <div className="row page-next">{next}</div>
      </section>
      <div className="page-folds" data-sections-of={tab}>
        <SectionNote tab={tab} />
        {children}
        {(about || analogy) && (
          <Fold title="What is this page for?" hint="in more words, with a comparison">
            {about && <p>{about}</p>}
            {analogy && <p>Analogy: <i>{analogy}</i></p>}
          </Fold>
        )}
      </div>
    </>
  );
}

/** Give a fold on a page the `id` of its section. One outside the pages, as in the Prompt panel, has its own `title`. */
type FoldProps = {
  hint?: ReactNode;
  /** Sections inside this fold, which cannot be found before it was opened once. */
  holds?: readonly SectionId[];
  /** Opens the fold whenever this becomes true. The reader can still close it. */
  openWhen?: boolean;
  children: ReactNode;
} & ({ id: SectionId; title?: undefined } | { title: string; id?: undefined });

export function Fold({ id, title, hint, holds, openWhen = false, children }: FoldProps) {
  const ref = useRef<HTMLDetailsElement>(null);
  const [startsOpen] = useState(openWhen);
  const [seen, setSeen] = useState(openWhen);
  useEffect(() => { if (openWhen && ref.current) ref.current.open = true; }, [openWhen]);
  return (
    <details ref={ref} className="fold" open={startsOpen} data-section={id} data-holds={holds?.join(" ")}
      onToggle={(e) => { if (e.currentTarget.open) setSeen(true); }}>
      <summary>
        <h2>{id ? sectionById(id).label : title}</h2>
        {hint && <span className="fold-hint">{hint}</span>}
      </summary>
      <div className="fold-body">{seen && children}</div>
    </details>
  );
}
