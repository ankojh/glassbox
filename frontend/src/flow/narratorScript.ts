import { vis } from "../lib/color";
import type { FlowData } from "./samplerPreview";

export function tokenCaption(text: string) {
  const explanation =
    text.trim() === "" ? (text.includes("\n") ? " (a line break)" : " (whitespace)") : "";
  return vis(text) + explanation;
}

/** Use the same contributing layer for both narration and the teaching diagram. */
export function attentionLayer(flow: FlowData) {
  return [...flow.layers]
    .reverse()
    .find((layer) => layer.layer >= 0 && (layer.attn_norm ?? 0) > 1e-8);
}

export function buildAttentionCaption(flow: FlowData): string {
  const layer = attentionLayer(flow);
  if (!layer)
    return "No layer currently adds attention information: attention is disabled or its output is zero. No information flows back in this step.";
  const followed = tokenCaption(flow.tokens[flow.pos]?.text ?? "");
  const earlier = layer.attends
    .filter((a) => a.i !== flow.pos && a.w > 0)
    .sort((a, b) => b.w - a.w);
  const marker = earlier.find((a) => flow.tokens[a.i]?.special || /^<\|.*\|>$/.test(a.text));
  const first = earlier.find((a) => a.i === 0);
  const separate = marker ?? (first && first.w > 0.3 ? first : undefined);
  const targets = earlier.filter((a) => a !== separate).slice(0, 2);
  const names = targets
    .map((a) => `“${tokenCaption(a.text)}” (${Math.round(a.w * 100)}%)`)
    .join(" and ");
  const prefix = `At layer ${layer.layer}, “${followed}”`;
  if (separate) {
    const kind = marker ? "chat marker" : "first token";
    return `${prefix} gives the ${kind} “${tokenCaption(separate.text)}” ${Math.round(separate.w * 100)}% of its attention. Such tokens can be attention resting spots, but the weight alone does not establish their role here.${names ? ` Among earlier text, it looks mostly at ${names}.` : " There are no other earlier targets in this row."}`;
  }
  if (names)
    return `${prefix} looks back mostly at ${names}. Earlier words help shape the prediction.`;
  const self = layer.attends.find((a) => a.i === flow.pos);
  return `${prefix} has no earlier targets in the returned top-five list${self ? `; self-attention is ${Math.round(self.w * 100)}%` : "; its self-attention weight is not included"}.`;
}
