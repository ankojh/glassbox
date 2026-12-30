import { create } from "zustand";
import type { SectionId } from "./sections";

type UiStore = {
  paletteOpen: boolean;
  layoutOpen: boolean;
  shortcutsOpen: boolean;
  notice: string | null;
  lessonActionBusy: string | null;
  /** What to look up in Learn. `id` is the element to open and focus. Without it the search field gets the focus. */
  learnFocus: { kind: "operation" | "glossary" | "concept" | "all"; query: string; id?: string; nonce: number } | null;
  /** The section being opened, until its heading is in place. */
  sectionTarget: { id: SectionId } | null;
  /** A section that was asked for but is left out for the loaded model. */
  sectionNote: SectionId | null;
  setPaletteOpen: (v: boolean) => void;
  setLayoutOpen: (v: boolean) => void;
  setShortcutsOpen: (v: boolean) => void;
  setNotice: (v: string | null) => void;
  setLessonActionBusy: (v: string | null) => void;
  setLearnFocus: (v: UiStore["learnFocus"]) => void;
};

export const useUi = create<UiStore>((set) => ({
  paletteOpen: false,
  layoutOpen: false,
  shortcutsOpen: false,
  notice: null,
  lessonActionBusy: null,
  learnFocus: null,
  sectionTarget: null,
  sectionNote: null,
  setPaletteOpen: (v) => set({ paletteOpen: v }),
  setLayoutOpen: (v) => set({ layoutOpen: v }),
  setShortcutsOpen: (v) => set({ shortcutsOpen: v }),
  setNotice: (v) => set({ notice: v }),
  setLessonActionBusy: (v) => set({ lessonActionBusy: v }),
  setLearnFocus: (v) => set({ learnFocus: v }),
}));
