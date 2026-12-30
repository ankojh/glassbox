import type { LabState, Token } from "../store";

type Compose = LabState["compose"];
type Template = { start?: string; after_role?: string; end?: string } | null | undefined;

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

/** The tokens of the reader's latest words, without the markers a chat puts around them. All of the prompt if they can't be told apart. */
export function ownTokens(tokens: readonly Token[], c: Compose, template: Template): Token[] {
  const prompt = tokens.filter((t) => t.src !== "gen");
  if (c.mode !== "chat") return prompt;
  const opens = `${template?.start ?? ""}user${template?.after_role ?? ""}`, end = (template?.end ?? "").trim();
  let before = "", from = -1;
  tokens.forEach((t, i) => {
    if (t.src !== "gen" && before.endsWith(opens)) from = i;
    before += t.text;
  });
  if (from < 0 || !end) return prompt;
  const length = tokens.slice(from).findIndex((t) => t.text.trim() === end);
  return length > 0 ? tokens.slice(from, from + length) : prompt;
}
