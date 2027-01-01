import { modelShape, sameModel } from "../model/shape";
import { useLab } from "../store";
import { sectionBlocked, sectionById, type SectionId } from "./sections";
import { useUi } from "./store";

/** Things a reader does that end the jump: from then on the page is theirs. */
const INPUT = ["wheel", "touchstart", "pointerdown", "keydown"] as const;

/**
 * Brings a section's heading to the top of the page and gives it the focus. The tools above it load at their own pace
 * and change height, so it keeps the heading in place until the reader does something, or for 15 seconds.
 * Returns a function that ends it early; `done` is called when it ends by itself.
 */
export function followSection(id: SectionId, done: () => void): () => void {
  const section = sectionById(id);
  const main = document.querySelector<HTMLElement>(".main");
  if (!main) { done(); return () => {}; }
  let heading: HTMLElement | null = null, frame = 0, top = 0, height = 0;

  const stop = () => {
    cancelAnimationFrame(frame);
    window.clearTimeout(timer);
    grown.disconnect();
    changed.disconnect();
    main.removeEventListener("scroll", onScroll);
    INPUT.forEach((e) => window.removeEventListener(e, finish, true));
  };
  const finish = () => { stop(); done(); };
  const say = (text: string) => { finish(); useUi.getState().setNotice(text); };

  const look = () => {
    const { tab, info, state } = useLab.getState();
    if (tab !== section.tab) return finish();
    const box = main.querySelector<HTMLElement>(`[data-section="${id}"]`);
    if (!box) {
      // It is inside a fold that was never opened. Opening it makes its content, and this looks again.
      // With one fold in another, the inner one appears when the outer one opens, and is opened then.
      const fold = `[data-holds~="${id}"]`, shut = main.querySelector<HTMLDetailsElement>(`${fold}:not([open])`);
      if (shut) shut.open = true;
      if (shut || main.querySelector(fold)) return;
      const h1 = main.querySelector<HTMLElement>("h1");
      if (info?.model_state === "unloaded" || info?.model?.loaded === false) {
        if (section.tab === "builder" || section.tab === "scratch") return; // Pages that work without a model. Still loading.
        say(`${section.label} needs a model. Load one here, then open it again.`);
        return focusOn(h1);
      }
      const list = main.querySelector(`[data-sections-of="${section.tab}"]`);
      const why = sectionBlocked(id, modelShape(sameModel(state, info) ? info : null).special);
      if (!list && why && h1) { say(why); return focusOn(h1); }
      if (!list) return; // The page is still loading.
      if (!why) return say(`${section.label} is not on this page right now.`);
      finish();
      useUi.setState({ sectionNote: id });
      return;
    }
    const now = document.activeElement;
    // A tool can replace its heading when its data arrives. Only then, and only if nothing else has the focus, take it again.
    const title = box.querySelector<HTMLElement>("h2, h3") ?? box;
    const next = title.closest<HTMLElement>("summary") ?? title;
    if (next !== heading) {
      if (heading && now && now !== document.body && now !== heading) return finish();
      heading = next;
      focusOn(heading);
    }
    box.scrollIntoView({ block: "start", behavior: "instant" });
    top = main.scrollTop;
    height = main.scrollHeight;
  };
  const soon = () => { cancelAnimationFrame(frame); frame = requestAnimationFrame(look); };
  // Scrolling without a key or pointer, as a screen reader does, ends it too. While tools load and change height, the
  // browser scrolls by itself, and the section is put back in place right after.
  const onScroll = () => {
    if (heading && main.scrollHeight === height && Math.abs(main.scrollTop - top) > 40) finish();
  };

  const grown = new ResizeObserver(soon), changed = new MutationObserver(soon);
  const timer = window.setTimeout(() => {
    if (heading) finish();
    else say(`${section.label} has not opened, because the page is still loading. Try again in a moment.`);
  }, 15000);
  main.addEventListener("scroll", onScroll);
  INPUT.forEach((e) => window.addEventListener(e, finish, true));
  if (main.firstElementChild) grown.observe(main.firstElementChild);
  changed.observe(main, { childList: true, subtree: true });
  look();
  return stop;
}

/** Opens every closed fold around an element, so it can be seen and focused. */
export function openAround(el: HTMLElement) {
  for (let fold = el.closest<HTMLDetailsElement>("details:not([open])"); fold; fold = fold.closest<HTMLDetailsElement>("details:not([open])")) fold.open = true;
}

/** Headings do not take the focus by themselves, and nothing in a closed fold does. */
export function focusOn(el: HTMLElement | null) {
  if (!el) return;
  openAround(el);
  if (!el.hasAttribute("tabindex") && el.tagName !== "SUMMARY") el.tabIndex = -1;
  el.focus({ preventScroll: true });
}
