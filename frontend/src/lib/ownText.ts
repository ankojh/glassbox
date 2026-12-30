import type { LabState } from "../store";

type Compose = LabState["compose"];

/** The words the reader wrote: the last user message of a chat, or the whole raw text. */
export function ownText(c: Compose | undefined): string {
  if (!c) return "";
  return (c.mode === "chat" ? c.messages.filter((m) => m.role === "user").at(-1)?.content : c.raw) ?? "";
}

/** The same prompt with other words. The rest of a chat stays as it is. */
export function withOwnText(c: Compose, text: string): Compose {
  if (c.mode !== "chat") return { ...c, raw: text };
  const at = c.messages.map((m) => m.role).lastIndexOf("user");
  if (at < 0) return { ...c, messages: [...c.messages, { role: "user", content: text }] };
  return { ...c, messages: c.messages.map((m, i) => (i === at ? { ...m, content: text } : m)) };
}

/**
 * The reader's own words, their tokens and the prompt to edit. The server says whether the saved prompt is still what the
 * model reads, and which messages there are after tokens were changed by hand. `byHand` means that it cannot tell.
 * `around` counts the tokens that are not words of any message.
 * What the model wrote after the prompt plays no part, so nothing here changes while it writes.
 */
export function ownInput({ compose, tokens, prompt }: Pick<LabState, "compose" | "tokens" | "prompt">) {
  const own = tokens.slice(0, prompt.length);
  const whole = { text: prompt.text, tokens: own, around: 0, byHand: false, compose };
  if (!own.length || (prompt.holds && !prompt.own)) return whole;
  if (compose.mode !== "chat") return { ...whole, compose: { ...compose, raw: prompt.text } };
  if (!prompt.holds && !prompt.messages) return { ...whole, byHand: true };
  // Words that are sent as the user's end that message, also when its end was cut off.
  const now = prompt.holds ? compose : { ...compose, messages: prompt.messages!.map(({ open, ...m }) => ({ ...m, ...(open && m.role !== "user" && { open }) })) };
  return { ...whole, compose: now, ...(prompt.own && { text: ownText(now), tokens: own.slice(...prompt.own), around: prompt.marks }) };
}

/** Said beside the text whenever `byHand` is true. */
export const BY_HAND = "This text was changed by hand and can’t be split into messages any more. The text you can edit is an earlier one.";
