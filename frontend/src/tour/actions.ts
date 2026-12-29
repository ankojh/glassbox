import { currentWorkspaceToken } from "../api";
import { useLab } from "../store";
import { errText, useLessons } from "../lessons/store";
import { LESSONS } from "./lessons";
import { useUi } from "../shell/store";

/** The copy of this workspace saved before the lesson, or null when there is none to go back to. */
export function savedWorkspace() {
  const data = useLessons.getState().data;
  if (!data?.baseline?.active) return null;
  // After a server restart this page gets a new workspace; the copy belonged to the old one.
  return data.workspace_id === currentWorkspaceToken() ? data.baseline : null;
}

/** Why no lesson action may begin right now, or null when one may. */
export function lessonWait(): string | null {
  const { change, busy } = useLessons.getState();
  if (change && !change.error) return change.kind === "start" ? "Saving your workspace…" : "Restoring your workspace…";
  if (busy || useUi.getState().lessonActionBusy) return "Wait for the current lesson step to finish.";
  // The server would add the remaining tokens to whatever it has just saved or restored.
  if (useLab.getState().generating) return "Wait for the text being written, or stop it first.";
  return null;
}

/** `lessonWait`, kept current for a component. */
export function useLessonWait(): string | null {
  useLessons((s) => s.change);
  useLessons((s) => s.busy);
  useUi((s) => s.lessonActionBusy);
  useLab((s) => s.generating);
  return lessonWait();
}

function blocked(): boolean {
  const wait = lessonWait();
  const { change } = useLessons.getState();
  // The lesson panel already shows a change in progress.
  if (wait && (!change || change.error)) useUi.getState().setNotice(wait);
  return wait !== null;
}

/**
 * What the server holds after a failed request, or null when it need not or cannot be asked.
 * A lost answer may hide work that was done, and a conflict may mean the saved copy is gone.
 */
async function askServer(e: any) {
  return !e?.status || e.status === 409 ? useLessons.getState().fetch() : null;
}

/** Open a lesson once the server holds a copy of the workspace to go back to. */
export async function openLesson(index: number): Promise<boolean> {
  const l = LESSONS[index];
  if (!l || blocked()) return false;
  const st = useLab.getState();
  useLessons.setState({ change: { kind: "start", lesson: index, error: null } });
  st.set({ tourOpen: true });
  let error = "The server did not confirm the saved copy.";
  let rejected = false;
  try {
    await useLessons.getState().start(l.id);
  } catch (e) {
    error = errText(e);
    // Starting the lesson that is already open can be refused too, so what the server holds is not enough.
    rejected = (await askServer(e)) === null || !!(e as any)?.status;
  }
  if (rejected || !savedWorkspace() || useLessons.getState().data?.active_lesson !== l.id) {
    useLessons.setState({ change: { kind: "start", lesson: index, error } });
    return false;
  }
  useLessons.setState({ change: null });
  st.set({ lesson: index });
  st.setTab(l.tab);
  return true;
}

/** Restore the workspace saved before the lesson, and close the lesson only once that has worked. */
export async function restoreLessonBaseline(): Promise<boolean> {
  if (blocked()) return false;
  const st = useLab.getState();
  const lesson = st.lesson;
  useLessons.setState({ change: { kind: "leave", lesson, error: null } });
  try {
    await useLessons.getState().escape();
  } catch (e) {
    const now = await askServer(e);
    const last = now?.events?.filter((ev) => ev.kind !== "error").at(-1);
    if (!now || now.baseline || last?.code !== "escape") {
      // With no copy left on the server, trying again cannot work; the panel offers other ways on.
      const gone = now !== null && !now.baseline;
      useLessons.setState({ change: gone ? null : { kind: "leave", lesson, error: errText(e) } });
      if (gone && lesson === null) useUi.getState().setNotice("There is no saved workspace to restore.");
      st.set({ tourOpen: true });
      return false;
    }
    // The restore did happen and only its answer was lost.
    await st.refresh();
  }
  useLessons.setState({ change: null });
  st.set({ lesson: null, tourOpen: true });
  useUi.getState().setNotice("Restored the workspace you had before the lesson.");
  return true;
}

/** Close a lesson that has no saved copy to restore. The workspace stays as it is. */
export function leaveWithoutRestoring() {
  if (blocked() || savedWorkspace()) return;
  useLessons.setState({ change: null });
  useLab.getState().set({ lesson: null, tourOpen: true });
}

export function lessonIdFor(index: number): string | null {
  return LESSONS[index]?.id || null;
}
