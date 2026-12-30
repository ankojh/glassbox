import { useSyncExternalStore } from "react";

/** Widths where the layout changes, the same ones the style sheets use. */
const at = (width: number) => {
  const query = () => (typeof window === "undefined" || !window.matchMedia ? null : window.matchMedia(`(max-width: ${width}px)`));
  return {
    now: () => query()?.matches ?? false,
    watch: (changed: () => void) => {
      const q = query();
      q?.addEventListener("change", changed);
      return () => q?.removeEventListener("change", changed);
    },
  };
};
const narrow = at(900), phone = at(700);

/** The context panel sits above the page instead of beside it. */
export const isNarrow = narrow.now;
export const useNarrow = () => useSyncExternalStore(narrow.watch, narrow.now, () => false);
/** The header takes two lines. */
export const usePhone = () => useSyncExternalStore(phone.watch, phone.now, () => false);

/**
 * Whether the context panel is folded away on a tab. What the reader chose for the tab always wins. Without a choice it
 * is folded on Flow, which shows the prompt itself, and on narrow screens, where it would push the page out of view.
 */
export function panelFolded(choices: Record<string, boolean>, tab: string, isNarrowNow: boolean): boolean {
  return choices[tab] ?? (isNarrowNow || tab === "flow");
}
