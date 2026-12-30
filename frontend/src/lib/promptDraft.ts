import { useEffect, useMemo, useState } from "react";
import { create } from "zustand";
import { troubleOf } from "../api";
import { useLab, type LabState } from "../store";
import { ownInput } from "./ownText";

type Compose = LabState["compose"];
/** `from` is the place of the live message it was made of. A message added here has none. */
type DraftMessage = Compose["messages"][number] & { from?: number };
export type DraftPrompt = Omit<Compose, "messages"> & { messages: DraftMessage[] };

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
const changed = <T>(before: T, edited: T, live: T): T => (same(before, edited) ? live : edited);

export const startDraft = (live: Compose): DraftPrompt => ({ ...live, messages: live.messages.map((m, from) => ({ ...m, from })) });
/** The draft as it is sent. */
export const sendable = (c: DraftPrompt): Compose => ({ ...c, messages: c.messages.map(({ from, ...m }) => m) });

/** The draft on top of a prompt that was changed elsewhere: fields edited here stay, and everything else follows the live prompt. */
export function rebaseDraft(before: Compose, edited: DraftPrompt, live: Compose): DraftPrompt {
  const now = startDraft(live).messages;
  const kept = edited.messages.flatMap((m): DraftMessage[] => {
    if (m.from === undefined) return [];
    const was = before.messages[m.from], next = now[m.from];
    if (!next) return was.role === m.role && was.content === m.content ? [] : [{ ...m, from: undefined }];
    return [{ ...next, role: changed(was.role, m.role, next.role), content: changed(was.content, m.content, next.content) }];
  });
  return {
    ...live,
    mode: changed(before.mode, edited.mode, live.mode),
    raw: changed(before.raw, edited.raw, live.raw),
    template: changed(before.template, edited.template, live.template),
    messages: [...kept, ...now.slice(before.messages.length), ...edited.messages.filter((m) => m.from === undefined)],
  };
}

const samePrompt = (a: Compose, b: Compose) =>
  a.mode === b.mode && (a.mode === "raw" ? a.raw === b.raw : same(a.messages, b.messages) && same(a.template, b.template));

const usePromptSend = create<{ pending: boolean }>(() => ({ pending: false }));

/** Why the text cannot be changed right now, in a few words. */
export const waitReason = (generating: boolean, pending: boolean) =>
  generating ? "Wait until the model stops writing." : pending ? "Sending…" : null;

export function usePromptWait(): string | null {
  const generating = useLab((s) => s.generating), pending = usePromptSend((s) => s.pending);
  return waitReason(generating, pending);
}

/**
 * The one way to send new text. It does nothing, and returns false, while the model writes or another text is on its
 * way: that would change what the run is writing.
 */
export async function sendText(path: "/compose" | "/context", body: object | ((state: LabState) => object)): Promise<boolean> {
  const { state, generating, act, refresh, setError } = useLab.getState();
  if (!state || waitReason(generating, usePromptSend.getState().pending)) return false;
  usePromptSend.setState({ pending: true });
  const sent = typeof body === "function" ? body(state) : body;
  try {
    await act(path, sent);
    return true;
  } catch (e) {
    if (troubleOf(e) !== "unreachable") throw e;
    // No answer came, but the text may have arrived.
    await refresh();
    const now = useLab.getState().state;
    if (!now || now.revision === state.revision || (path === "/compose" && !samePrompt(now.compose, sent as Compose))) throw e;
    setError(null);
    return true;
  } finally {
    usePromptSend.setState({ pending: false });
  }
}

/** The reader's words with their tokens, and the prompt to edit. See ownInput. */
export function useOwnInput() {
  const state = useLab((s) => s.state)!, template = useLab((s) => s.info?.template);
  return useMemo(() => ownInput(state, template), [state, template]);
}

export type Draft = {
  c: DraftPrompt; setC: (c: DraftPrompt) => void; dirty: boolean;
  /** False when it could not be sent. The reason shows at the top of the page, and the draft stays. */
  apply: () => Promise<boolean>; discard: () => void;
};

/** What the reader is writing in the Prompt panel. The text box and the roles below it change the same draft. */
export function useDraft(): Draft {
  const live = useOwnInput().compose, kept = JSON.stringify(live);
  const generating = useLab((s) => s.generating);
  const [draft, setDraft] = useState(() => ({ base: live, c: startDraft(live), sending: false }));
  const { base, c, sending } = draft;
  useEffect(() => {
    // A run only adds to the text. Changes made elsewhere meanwhile are taken in when it is over, and the same goes for a send.
    if (!generating && !sending) setDraft((d) => ({ ...d, base: live, c: rebaseDraft(d.base, d.c, live) }));
  }, [kept, generating, sending]);
  const renumber = (d: DraftPrompt, from: (old: number | undefined, i: number) => number | undefined) =>
    ({ ...d, messages: d.messages.map((m, i) => ({ ...m, from: from(m.from, i) })) });
  const apply = async () => {
    const sent = sendable(c), places = c.messages.map((m) => m.from);
    let done = false, begun = false;
    try {
      done = await sendText("/compose", () => {
        begun = true;
        // From here on the draft is a change of what was sent, so typing goes on while the answer is on its way.
        setDraft((d) => ({ base: sent, c: renumber(d.c, (_, i) => i), sending: true }));
        return sent;
      });
    } catch { /* The reason shows at the top of the page. */ }
    if (begun) setDraft((d) => (done ? { ...d, sending: false } : { base, c: renumber(d.c, (from) => (from === undefined ? from : places[from])), sending: false }));
    return done;
  };
  return {
    c, setC: (next) => setDraft((d) => ({ ...d, c: next })), dirty: !samePrompt(sendable(c), live), apply,
    discard: () => setDraft((d) => ({ ...d, base: live, c: startDraft(live) })),
  };
}
