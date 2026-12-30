import { useEffect, useRef } from "react";
import { useModelShape } from "../model/shape";
import type { TabId } from "../store";
import { focusOn, followSection } from "./followSection";
import { sectionBlocked, sectionById } from "./sections";
import { useUi } from "./store";

/** Says why a section that was asked for is left out for the loaded model. Coming from elsewhere, it takes the focus. */
export function SectionNote({ tab }: { tab: TabId }) {
  const { special } = useModelShape();
  const note = useUi((s) => s.sectionNote);
  const why = note && sectionById(note).tab === tab ? sectionBlocked(note, special) : null;
  const ref = useRef<HTMLParagraphElement>(null);
  useEffect(() => {
    if (!why) return;
    focusOn(ref.current);
    ref.current?.scrollIntoView({ block: "nearest", behavior: "instant" });
  }, [why]);
  useEffect(() => () => useUi.setState({ sectionNote: null }), []);
  return <p ref={ref} className={why ? "section-note" : "sr-only"} role="status">{why}</p>;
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
