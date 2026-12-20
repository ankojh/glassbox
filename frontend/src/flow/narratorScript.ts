import { vis } from "../lib/color";
import type { LabState } from "../store";
import type { FlowData, SamplerPreview } from "./samplerPreview";

export function tokenCaption(text: string) {
  const explanation =
    text.trim() === "" ? (text.includes("\n") ? " (a line break)" : " (whitespace)") : "";
  return vis(text) + explanation;
}

export type LayerSubCaption = {
  /** Index inside flow.layers */
  cellIndex: number;
  layer: number;
  text: string;
};

export type NarratorScript = {
  /** 8 captions, index 0..7 corresponding to stations 1..8 */
  stations: string[];
  /** At most 4 live sub-captions computed from flow.layers during Station 5 */
  layerCues: LayerSubCaption[];
};

function clipText(s: string, max = 60): string {
  const clean = s.replace(/\s+/g, " ").trim();
  if (clean.length <= max) return clean;
  return `${clean.slice(0, max - 1).trimEnd()}…`;
}

function promptTextOf(flow: FlowData, state: LabState | null): string {
  if (state?.compose) {
    if (state.compose.mode === "raw") return state.compose.raw || "(empty)";
    const msgs = state.compose.messages ?? [];
    const lastUser = [...msgs].reverse().find((m) => m.role === "user" && m.content.trim());
    if (lastUser) return lastUser.content;
    const anyMsg = msgs.find((m) => m.content.trim());
    return anyMsg?.content ?? "(empty)";
  }
  return flow.compose.rendered || "(empty)";
}

const NUMBER_WORDS: Record<number, string> = {
  1: "One",
  2: "Two",
  3: "Three",
  4: "Four",
  5: "Five",
  6: "Six",
  8: "Eight",
  10: "Ten",
  12: "Twelve",
  16: "Sixteen",
  20: "Twenty",
  24: "Twenty-four",
  30: "Thirty",
  32: "Thirty-two",
};

/**
 * Compute up to 4 truthful, live sub-captions for Station 5 from flow.layers:
 * 1. First numbered layer: "Layer {n}: a first, rough guess, “{g0}”."
 * 2. Up to 2 intermediate switches to a new guess: "Layer {n}: the guess switches to “{g}”."
 * 3. First layer where final top-1 takes the lead for good:
 *    "Layer {n}: “{final}” takes the lead." (or "…at the very last layer." if last).
 */
export function computeLayerCues(flow: FlowData): LayerSubCaption[] {
  const numbered: { cellIndex: number; layer: number; id: number; text: string }[] = [];
  flow.layers.forEach((l, idx) => {
    if (l.layer >= 0) {
      numbered.push({ cellIndex: idx, layer: l.layer, id: l.guess.id, text: l.guess.text });
    }
  });
  if (numbered.length === 0) return [];

  const first = numbered[0];
  const last = numbered[numbered.length - 1];

  // Find first index where final top-1 becomes top-1 for good
  let leadPos = numbered.length - 1;
  while (leadPos > 0 && numbered[leadPos - 1].id === last.id) {
    leadPos--;
  }

  const cues: LayerSubCaption[] = [
    {
      cellIndex: first.cellIndex,
      layer: first.layer,
      text: `Layer ${first.layer}: a first, rough guess, “${tokenCaption(first.text)}”.`,
    },
  ];

  // Collect distinct switches between first and leadPos (exclusive)
  const switches: typeof numbered = [];
  const seenIds = new Set<number>([first.id, last.id]);
  let prevId = first.id;
  for (let k = 1; k < leadPos; k++) {
    const cur = numbered[k];
    if (cur.id !== prevId && !seenIds.has(cur.id)) {
      switches.push(cur);
      seenIds.add(cur.id);
    }
    prevId = cur.id;
  }

  // Pick at most 2 intermediate switches, spread across the stack
  const maxSwitches = leadPos > 0 ? 2 : 0;
  let pickedSwitches: typeof numbered = [];
  if (switches.length <= maxSwitches) {
    pickedSwitches = switches;
  } else if (maxSwitches === 2) {
    // Prefer a middle switch and the latest switch before the final answer
    const midIdx = Math.min(switches.length - 2, Math.max(1, Math.floor(switches.length / 2)));
    pickedSwitches = [switches[midIdx], switches[switches.length - 1]];
  }

  for (const sw of pickedSwitches) {
    cues.push({
      cellIndex: sw.cellIndex,
      layer: sw.layer,
      text: `Layer ${sw.layer}: the guess switches to “${tokenCaption(sw.text)}”.`,
    });
  }

  if (leadPos > 0) {
    const lead = numbered[leadPos];
    const isVeryLast = leadPos === numbered.length - 1;
    cues.push({
      cellIndex: lead.cellIndex,
      layer: lead.layer,
      text: isVeryLast
        ? `Layer ${lead.layer}: “${tokenCaption(lead.text)}” takes the lead, at the very last layer.`
        : `Layer ${lead.layer}: “${tokenCaption(lead.text)}” takes the lead.`,
    });
  }

  return cues.slice(0, 4);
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

export function buildNarratorScript(
  flow: FlowData,
  state: LabState | null,
  preview: SamplerPreview,
  opts: { dModel: number; vocab: number },
): NarratorScript {
  const promptSnippet = clipText(promptTextOf(flow, state), 60);
  const templateUsed = flow.compose.template_used;
  const T = flow.tokens.length;
  const nLayers = flow.layers.filter((l) => l.layer >= 0).length;
  const layerWord = NUMBER_WORDS[nLayers] ?? String(nLayers);
  const top1 = flow.top[0];
  const chosen = preview.chosen ?? preview.rows[0];
  const top0 = preview.rows[0];

  const s1 = `You wrote “${promptSnippet}”.`;
  const s2 = templateUsed
    ? "It’s wrapped in the chat format, so the model knows it’s the assistant’s turn to reply."
    : "No chat template, so the text goes in exactly as written and the model simply continues it.";
  const s3 = `The text is cut into ${T} ${T === 1 ? "piece" : "pieces"} called tokens. The model only ever sees their id numbers.`;
  const s4 = `Each token becomes a list of ${opts.dModel} numbers: its starting meaning.`;
  const s5 = `${layerWord} ${nLayers === 1 ? "layer passes" : "layers pass"} the numbers along, refining them. Watch the guess change.`;
  const s6 = top1
    ? `Every one of the ${opts.vocab.toLocaleString()} tokens it knows gets a score. “${tokenCaption(top1.text)}” leads with ${Math.round(top1.p * 100)}%.`
    : `Every one of the ${opts.vocab.toLocaleString()} tokens it knows gets a score.`;
  const s7 = preview.greedy
    ? "Greedy mode: no dice, the top token always wins."
    : `The sampler reshapes the odds, keeps ${preview.approximate ? "~" : ""}${preview.alive.toLocaleString()} ${preview.alive === 1 ? "token" : "tokens"}, and rolls a weighted dice…`;

  let s8 =
    "The chosen token is added to the text and remembered, and everything runs again for the next word.";
  if (chosen) {
    if (preview.greedy) {
      s8 = `Greedy mode picked “${tokenCaption(chosen.text)}” (${Math.round(chosen.p * 100)}%). It’s added to the text and remembered, and everything runs again for the next word.`;
    } else if (preview.approximate || preview.u === null) {
      const likely = top0 ?? chosen;
      s8 = `Next token will most likely pick “${tokenCaption(likely.text)}” (${Math.round(likely.p * 100)}%). It’s added to the text and remembered, and everything runs again for the next word.`;
    } else {
      s8 = `The dice landed on “${tokenCaption(chosen.text)}” (${Math.round(chosen.p * 100)}%). It’s added to the text and remembered, and everything runs again for the next word.`;
    }
  }

  return {
    stations: [s1, s2, s3, s4, s5, s6, s7, s8],
    layerCues: computeLayerCues(flow),
  };
}
