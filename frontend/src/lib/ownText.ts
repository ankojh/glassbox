import type { LabState, Token } from "../store";

type Compose = LabState["compose"];
type Template = {
  start?: string; after_role?: string; end?: string; after_end?: string;
  generation_prompt?: boolean; default_system?: string; kind?: string;
};
type Message = Compose["messages"][number] & { open?: boolean };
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

/** Read the delimiters in the current text, including turns added without updating the saved compose form. */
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
    // Reply as user can append a separator to a reply that already ended.
    while (text[at] === "\n" && !text.startsWith(start, at)) at++;
  }
  return turns;
}

const joinTokens = (tokens: readonly Token[]) => tokens.map((t) => t.text).join("");

/** The start of `text` that these first tokens hold. A token can hold a part of a character, shown as \uFFFD, so go by the text around it. */
function textOf(text: string, own: readonly Token[], rest: readonly Token[]): string {
  if (!rest.length) return text;
  const written = joinTokens(own), after = joinTokens(rest).split(/\uFFFD+/).find(Boolean);
  let at = 0;
  for (const part of written.split(/\uFFFD+/)) {
    const found = text.indexOf(part, at);
    if (found < 0) return written;
    at = found + part.length;
  }
  if (!written.endsWith("\uFFFD")) return text.slice(0, at);
  const next = after ? text.indexOf(after, at) : -1;
  return next < 0 ? text : text.slice(0, next);
}

/** Whether the saved messages are still all there is, for a chat format whose turns cannot be read back. */
function stillSaved(messages: readonly Message[], prompt: string): boolean {
  let at = 0, glue = "";
  for (const { content } of messages) {
    const found = prompt.indexOf(content, at);
    if (found < 0) return false;
    glue += `${prompt.slice(at, found)} `;
    at = found + content.length;
  }
  return /^(\s|:|user|assistant|system|<\/?s>|\[\/?INST\])*$/.test(glue + prompt.slice(at));
}

const generated = (tokens: readonly Token[]) => tokens.length > 0 && tokens.every((t) => t.src === "gen");

/**
 * The reader's own words, their tokens and the prompt to edit, all read from the live context. The saved prompt alone is
 * not enough: "Reply as user" and token edits change the context without it.
 * `around` counts the tokens that are not words of any message.
 */
export function ownInput({ compose, tokens, text }: Pick<LabState, "compose" | "tokens" | "text">, fallback?: Template | null) {
  if (!tokens.length) return { text: "", tokens, around: 0, compose };
  // What the model wrote at the end is not part of the prompt.
  let n = tokens.length;
  while (n > 0 && tokens[n - 1].src === "gen") n--;
  const own = tokens.slice(0, n), prompt = textOf(text, own, tokens.slice(n));
  if (compose.mode !== "chat") return { text: prompt, tokens: own, around: 0, compose: { ...compose, raw: prompt } };

  const template: Template = { ...fallback, ...compose.template };
  const turns = readTurns(text, template), cut = readTurns(joinTokens(tokens), template);
  if (turns && cut && turns.length === cut.length && turns.every((turn, i) => turn.role === cut[i].role)) {
    let end = 0;
    const ends = tokens.map((t) => (end += t.text.length));
    const inside = cut.map(({ from, to }) => tokens.filter((t, i) => ends[i] > from && ends[i] - t.text.length < to));
    const last = turns.map((turn, i) => turn.role === "user" && !generated(inside[i])).lastIndexOf(true);
    const messages = turns
      // An answer to the last message goes when that message changes. Earlier answers are part of the chat.
      .filter((turn, i) => i <= last || !(generated(inside[i]) || (turn.open && !turn.content)))
      // Words that are sent as the user's end that message, also when its end was cut off.
      .map(({ role, content, open }) => ({ role, content, ...(open && role === "assistant" && { open }) }));
    if (messages[0]?.role === "system" && messages[0].content === template.default_system && compose.messages[0]?.role !== "system") messages.shift();
    const words = new Set(inside.flat());
    return { text: turns[last]?.content ?? "", tokens: inside[last] ?? [], around: own.filter((t) => !words.has(t)).length, compose: { ...compose, messages } };
  }
  // No turns to read. The whole prompt is shown, and edited as raw text once it is no longer what was saved.
  return { text: prompt, tokens: own, around: 0, compose: stillSaved(compose.messages, prompt) ? compose : { ...compose, mode: "raw" as const, raw: prompt } };
}
