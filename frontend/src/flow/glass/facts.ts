import { decode } from "../../api";
import type { Journey } from "../journey/data";
import { visible } from "../journey/parts";
import { chance } from "../samplerPreview";
import { afterSettings, ownStopChance } from "./out";
import { answerOf, hiddenAs, isPart, kindOf, percent, piecesOf, strongestLook } from "./moments";

const q = (text: string) => (isPart(text) ? "part of a character" : `“${visible(text.replace(/^ (?=\S)/, ""))}”`);

/** Three plain numbers for the moment on the glass. */
export function factsOf(j: Journey, k: number): [string, string][] {
  const { pieces, unseen } = piecesOf(j.flow, j.turns, false, visible);
  const total = j.flow.tokens.length, last = [...pieces].reverse().find((p) => /\p{L}{2,}/u.test(p.label)) ?? pieces[pieces.length - 1];
  switch (kindOf(k, j.nLayers)) {
    case "words": return [
      [String(total), `${total === 1 ? "token goes" : "tokens go"} into the model altogether.`],
      [String(unseen), unseen ? "of them are hidden from the glass. They mark who is speaking, and carry any earlier messages." : "are hidden. The model sees exactly what is on the glass."],
      [String(j.written), j.written ? "of them were written by the model itself." : "were written by the model so far."],
    ];
    case "numbers": return [
      [j.vocab.toLocaleString(), "tokens are in the model’s dictionary. Each has its own number."],
      [last ? last.id.toLocaleString() : "–", last ? `is the number for ${q(last.label)}. It is the same in every text.` : "No token to show."],
      [String(j.flow.pos), "is the place of the last token. Counting starts at 0."],
    ];
    case "meaning": return [
      [j.dim.toLocaleString(), "numbers describe each token."],
      ["48", `bars are drawn for each one on the glass. Every bar averages about ${Math.round(j.dim / 48)} of those numbers.`],
      [String(j.nLayers), `${j.nLayers === 1 ? "layer" : "layers"} will now adjust these patterns, one after another.`],
    ];
    case "layer": {
      const slot = k - 3, layer = j.flow.layers[slot + 1], looks = j.flow.looks, w = decode(looks?.w)?.data;
      const best = w && pieces.length ? strongestLook(slot, total, pieces, { at: (s, i) => w[s * total + i] ?? 0, head: (s, i) => looks?.head[s]?.[i] ?? null }) : null;
      const mlp = j.inside && j.inside.slot === slot && j.inside.mlp.kind !== "other" ? j.inside.mlp : null;
      const busy = mlp && typeof mlp.busy === "number" && Number.isFinite(mlp.busy) ? mlp.busy : looks?.busy[slot];
      const width = mlp && typeof mlp.width === "number" && Number.isFinite(mlp.width) ? mlp.width : looks?.width;
      const next = layer.top.slice(1);
      return [
        best ? [`${percent(best.shown.w)} on ${q(j.flow.tokens[best.shown.i].text)}`, `is what head ${best.shown.head} gives it. No other of the ${looks!.heads} heads here looks harder at a token on the glass.${best.beyond ? ` Head ${best.beyond.head} gives even more, ${percent(best.beyond.w)}, to ${q(j.flow.tokens[best.beyond.i].text)}, ${hiddenAs(j.flow, j.turns, best.beyond.i)}.` : ""}`] : ["–", "There is no attention data for this layer."],
        busy != null && width ? [`${busy.toLocaleString()} neurons`, `clearly respond, of the ${width.toLocaleString()} in this layer.`] : ["–", "There is no neuron data for this layer."],
        [`${percent(layer.guess.p)} sure`, `that the next token is ${q(layer.guess.text)}, if it had to stop here.${next.length ? ` Next in line: ${next.map((t) => q(t.text)).join(", then ")}.` : ""}`],
      ];
    }
    default: {
      if (j.flow.finished) return [
        [String(j.written), `${j.written === 1 ? "token was" : "tokens were"} written by the model for this reply.`],
        [String(total), "tokens are in the text now, including the end marker."],
        ["0", "more tokens will be added."],
      ];
      const a = answerOf(j), after = afterSettings(j);
      return [
        a ? [a.p === null ? "Rare" : percent(a.p), a.p === null
          ? `is all that can be said for ${q(a.text)}. It is not among the model’s ${j.flow.logits.ids.length} likeliest tokens.`
          : `is the chance the model gave ${q(a.text)}${a.favourite ? ", its favourite" : a.steered ? ", before the settings" : ""}.`] : ["–", "No token is left to pick."],
        [j.preview.alive.toLocaleString(), `${j.preview.alive === 1 ? "token is" : "tokens are"} left in the draw after the settings.`],
        j.flow.end ? [chance(ownStopChance(j.flow)), `is the model’s own chance of stopping here.${after ? ` After the settings it is ${after}.` : ""}${j.ignoreEnd ? " The settings carry on past it." : ""}`] : ["–", "This model has no end marker."],
      ];
    }
  }
}
