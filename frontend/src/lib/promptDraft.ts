import { useEffect, useMemo, useState } from "react";
import { create } from "zustand";
import { currentWorkspaceToken, troubleOf } from "../api";
import { useLab, type LabState } from "../store";
import { ownInput } from "./ownText";

type Compose = LabState["compose"];
/** `from` is the place of the live message it was made of. A message added here has none. */
type DraftMessage = Compose["messages"][number] & { from?: number };
export type DraftPrompt = Omit<Compose, "messages"> & { messages: DraftMessage[] };

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
const changed = <T>(before: T, edited: T, live: T): T => (same(before, edited) ? live : edited);

export const startDraft = (live: Compose): DraftPrompt => ({ ...live, messages: live.messages.map((m, from) => ({ ...m, from })) });
/** The draft as it is sent. Only the last message can go on, so one before it is ended. */
export const sendable = (c: DraftPrompt): Compose =>
  ({ ...c, messages: c.messages.map(({ from, open, ...m }, i, all) => ({ ...m, ...(open && i === all.length - 1 && { open }) })) });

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

/** A draft with the live prompt it changes. After a send, `base` is what was sent, and `before` how to take that back. */
export type DraftState = { base: Compose; c: DraftPrompt; sending: boolean; before?: { base: Compose; places: (number | undefined)[] } };
export const freshDraft = (live: Compose): DraftState => ({ base: live, c: startDraft(live), sending: false });

const renumber = (c: DraftPrompt, from: (old: number | undefined, i: number) => number | undefined): DraftPrompt =>
  ({ ...c, messages: c.messages.map((m, i) => ({ ...m, from: from(m.from, i) })) });

/** The draft as a change of what is being sent, so typing goes on while the answer is on its way. */
export const beginSend = (d: DraftState, sent: Compose): DraftState => {
  const { base, c } = takeBack(d);
  return { base: sent, c: renumber(c, (_, i) => i), sending: true, before: { base, places: c.messages.map((m) => m.from) } };
};
export const takeBack = ({ before, ...d }: DraftState): DraftState =>
  before ? { ...d, base: before.base, c: renumber(d.c, (from) => (from === undefined ? from : before.places[from])), sending: false } : d;

/** The draft after a new look at the live prompt. While nobody knows whether a send arrived, the live prompt decides it. */
export function settleDraft(d: DraftState, live: Compose): DraftState {
  if (d.before && !samePrompt(live, d.base)) {
    if (samePrompt(live, d.before.base)) return d;
    d = takeBack(d);
  }
  return { base: live, c: rebaseDraft(d.base, d.c, live), sending: false };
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
  const { state, generating, act, refresh, setError } = useLab.getState(), workspace = currentWorkspaceToken();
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
    const now = useLab.getState().state, { op, text } = sent as { op?: string; text?: string };
    if (!now || now.revision === state.revision || workspace !== currentWorkspaceToken()) throw e;
    if (path === "/compose" && !samePrompt(now.compose, sent as Compose)) throw e;
    if (op === "reply" && now.compose.messages.at(-1)?.content !== text) throw e;
    setError(null);
    return true;
  } finally {
    usePromptSend.setState({ pending: false });
  }
}

/** The reader's words with their tokens, and the prompt to edit. See ownInput. */
export function useOwnInput() {
  const state = useLab((s) => s.state)!;
  return useMemo(() => ownInput(state), [state]);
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
  const [draft, setDraft] = useState(() => freshDraft(live));
  const { c, sending } = draft;
  useEffect(() => {
    // A run only adds to the text. Changes made elsewhere meanwhile are taken in when it is over, and the same goes for a send.
    if (!generating && !sending) setDraft((d) => settleDraft(d, live));
  }, [kept, generating, sending]);
  const apply = async () => {
    const sent = sendable(c);
    try {
      const done = await sendText("/compose", () => { setDraft((d) => beginSend(d, sent)); return sent; });
      if (done) setDraft((d) => ({ ...d, sending: false, before: undefined }));
      return done;
    } catch (e) {
      // The reason shows at the top of the page. Without an answer the text may still arrive.
      setDraft((d) => (troubleOf(e) === "unreachable" ? { ...d, sending: false } : takeBack(d)));
      return false;
    }
  };
  return {
    c, setC: (next) => setDraft((d) => ({ ...d, c: next })), dirty: !samePrompt(sendable(c), live), apply,
    discard: () => setDraft((d) => (d.sending ? { ...d, c: startDraft(d.base) } : freshDraft(live))),
  };
}
