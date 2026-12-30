import type { LabState } from "../store";

type Compose = LabState["compose"];
type Template = {
  start?: string; after_role?: string; end?: string; after_end?: string;
  default_system?: string; kind?: string;
};
type Turn = { role: string; content: string; open: boolean; from: number; to: number };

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

/** The turns in a chat that was changed by hand. Null when its markers are not all there. */
function readTurns(text: string, { start, after_role: afterRole, end, after_end: afterEnd = "", kind }: Template): Turn[] | null {
  if (!start || !afterRole || !end || kind === "mistral_instruct") return null;
  const turns: Turn[] = [];
  let at = 0;
  while (at < text.length) {
    if (!text.startsWith(start, at)) return null;
    const roleEnd = text.indexOf(afterRole, at + start.length);
    if (roleEnd < 0) return text === start ? [] : null;
    const role = text.slice(at + start.length, roleEnd);
    if (!["user", "assistant", "system"].includes(role)) return null;
    const from = roleEnd + afterRole.length;
    const endAt = text.indexOf(end, from);
    const open = endAt < 0, to = open ? text.length : endAt;
    turns.push({ role, content: text.slice(from, to), open, from, to });
    at = open ? to : to + end.length;
    if (afterEnd && text.startsWith(afterEnd, at)) at += afterEnd.length;
    while (text[at] === "\n" && !text.startsWith(start, at)) at++;
  }
  return turns;
}

/**
 * The reader's own words, their tokens and the prompt to edit. The server says whether the saved prompt is still what the
 * model reads. Only when tokens were changed one by one is the chat read back from them; `byHand` means that this failed,
 * and the saved messages are the ones to edit. `around` counts the tokens that are not words of any message.
 * What the model wrote after the prompt plays no part, so nothing here changes while it writes.
 */
export function ownInput({ compose, tokens, prompt }: Pick<LabState, "compose" | "tokens" | "prompt">, fallback?: Template | null) {
  const own = tokens.slice(0, prompt.length);
  const whole = { text: prompt.text, tokens: own, around: 0, byHand: false, compose };
  if (!own.length) return whole;
  if (compose.mode !== "chat") return prompt.holds ? whole : { ...whole, compose: { ...compose, raw: prompt.text } };
  if (prompt.holds) return prompt.own ? { ...whole, text: ownText(compose), tokens: own.slice(...prompt.own), around: prompt.marks } : whole;

  const template: Template = { ...fallback, ...compose.template };
  const turns = readTurns(prompt.text, template), cut = readTurns(own.map((t) => t.text).join(""), template);
  if (!turns || !cut || turns.length !== cut.length || turns.some((turn, i) => turn.role !== cut[i].role)) return { ...whole, byHand: true };
  let end = 0;
  const ends = own.map((t) => (end += t.text.length));
  const inside = cut.map(({ from, to }) => own.filter((t, i) => ends[i] > from && ends[i] - t.text.length < to));
  const last = turns.map((turn) => turn.role).lastIndexOf("user");
  const messages = turns
    .filter((turn) => turn.role !== "assistant" || !turn.open || turn.content)
    // Words that are sent as the user's end that message, also when its end was cut off.
    .map(({ role, content, open }) => ({ role, content, ...(open && role === "assistant" && { open }) }));
  if (messages[0]?.role === "system" && messages[0].content === template.default_system && compose.messages[0]?.role !== "system") messages.shift();
  return { ...whole, text: turns[last]?.content ?? "", tokens: inside[last] ?? [], around: own.length - new Set(inside.flat()).size, compose: { ...compose, messages } };
}

/** Said beside the text whenever `byHand` is true. */
export const BY_HAND = "This text was changed by hand, token by token. Typing starts from the messages you sent last.";
