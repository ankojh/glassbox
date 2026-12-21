import { useLab } from "../store";
import { useLessons } from "../lessons/store";
import { LESSONS } from "./lessons";
import { useUi } from "../shell/store";

export async function openLesson(index: number): Promise<boolean> {
  const l = LESSONS[index];
  if (!l) return false;
  const st = useLab.getState();
  st.set({ lesson: index, tourOpen: true });
  st.setTab(l.tab);
  try {
    await useLessons.getState().start(l.id);
    return true;
  } catch {
    return false;
  }
}

export async function restoreLessonBaseline(): Promise<boolean> {
  const st = useLab.getState();
  try {
    const data = await useLessons.getState().escape();
    st.set({ lesson: null, tourOpen: true });
    useUi.getState().setNotice(
      data?.baseline ? "Restored the pre-lesson workspace baseline and left the lesson." : "Restored the pre-lesson baseline.",
    );
    return true;
  } catch {
    st.set({ lesson: null });
    return false;
  }
}

export function lessonIdFor(index: number): string | null {
  return LESSONS[index]?.id || null;
}
