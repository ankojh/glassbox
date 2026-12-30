import React, { useEffect, useRef } from "react";
import { useModelShape } from "../model/shape";
import type { TabId } from "../store";
import { focusOn, followSection } from "./followSection";
import { openSection, sectionBlocked, sectionById, sectionsOf, type SectionId } from "./sections";
import { useUi } from "./store";

/** Marks where a section starts, so `openSection` can find it. */
export function Section({ id, children }: { id: SectionId; children: React.ReactNode }) {
  return <div className="section-stop" data-section={id}>{children}</div>;
}

/** The short list of tasks under a long tab's heading. */
export function SectionList({ tab, title }: { tab: TabId; title: string }) {
  const { special } = useModelShape();
  const note = useUi((s) => s.sectionNote);
  const why = note && sectionById(note).tab === tab ? sectionBlocked(note, special) : null;
  const nav = useRef<HTMLElement>(null), noteRef = useRef<HTMLParagraphElement>(null);
  // Coming from elsewhere, the explanation takes the focus. A button pressed in this list keeps it.
  useEffect(() => {
    if (!why || nav.current?.contains(document.activeElement)) return;
    focusOn(noteRef.current);
    nav.current?.scrollIntoView({ block: "nearest", behavior: "instant" });
  }, [why]);
  useEffect(() => () => useUi.setState({ sectionNote: null }), []);
  const sections = sectionsOf(tab);
  const groups = [...new Set(sections.map((s) => s.group))];
  return (
    <nav ref={nav} className="section-list" aria-label={`${title} sections`} data-sections-of={tab}>
      {groups.map((group) => (
        <div key={group} className="section-group" role="group" aria-label={group}>
          <span className="label" aria-hidden="true">{group}</span>
          <div className="section-links">
            {sections.filter((s) => s.group === group).map((s) => (
              <button key={s.id} type="button" className="btn sm" data-go={s.id} onClick={() => openSection(s.id)}>
                {s.label}{sectionBlocked(s.id, special) && <span className="faint">not for this model</span>}
              </button>
            ))}
          </div>
        </div>
      ))}
      <p ref={noteRef} className={why ? "section-note" : "sr-only"} role="status">{why}</p>
    </nav>
  );
}

/** Carries out `openSection` once the page it asks for is there. */
export function SectionJump() {
  const target = useUi((s) => s.sectionTarget);
  useEffect(() => {
    if (!target) return;
    return followSection(target.id, () => { if (useUi.getState().sectionTarget === target) useUi.setState({ sectionTarget: null }); });
  }, [target]);
  return null;
}
