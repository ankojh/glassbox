import { create } from "zustand";

type UiStore = {
  paletteOpen: boolean;
  layoutOpen: boolean;
  shortcutsOpen: boolean;
  notice: string | null;
  lessonActionBusy: string | null;
  learnFocus: { kind: "operation" | "glossary" | "concept" | "all"; query: string; nonce: number } | null;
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
  setPaletteOpen: (v) => set({ paletteOpen: v }),
  setLayoutOpen: (v) => set({ layoutOpen: v }),
  setShortcutsOpen: (v) => set({ shortcutsOpen: v }),
  setNotice: (v) => set({ notice: v }),
  setLessonActionBusy: (v) => set({ lessonActionBusy: v }),
  setLearnFocus: (v) => set({ learnFocus: v }),
}));
