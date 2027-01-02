import { percent } from "../../glass/moments";
import { endState } from "../../glass/out";
import { layerName } from "../../layerOrder";
import type { Walk } from "../data";
import type { ShortStopId } from "../plan";
import type { WorldData } from "../world/worldData";

export type StopCopy = {
  title: string;
  line: string;
  /** Two or three concise real numbers from the current run. */
  stats: string[];
};

const fmtInt = (n: number) => (Number.isFinite(n) ? n.toLocaleString("en") : "–");

function lastLabel(W: Walk): string {
  const raw = W.j.flow.tokens[W.pos]?.text ?? "";
  if (/^\r?\n$/.test(raw)) return "the last token (↵, a line break)";
  if (/^ +$/.test(raw)) return "the last token (a space)";
  return `the last token (${W.me})`;
}

function topGuess(data: WorldData, slot: number) {
  return data.guesses[Math.max(0, Math.min(data.guesses.length - 1, slot + 1))] ?? { text: "·", p: 0, layerLabel: "–" };
}

/**
 * Plain, honest titles, sentences, and real numbers for each stop of the short walk.
 * Every claim reads from the loaded model and run, never hardcoding SmolLM2 sizes or layer numbers.
 */
export function shortCopyFor(stopId: ShortStopId, W: Walk, data: WorldData): StopCopy {
  const layers = W.layers;
  const focus = data.focusSlot;
  const focusLabel = W.layer;
  const lastIdx = Math.max(0, layers - 1);
  const lastName = layerName(W.j.flow.layers, lastIdx);
  const g0 = topGuess(data, -1);
  const gFocus = topGuess(data, focus);
  const gTop = topGuess(data, lastIdx);
  const topCand = data.top[0];
  const picked = data.picked ?? topCand;
  const headCount = W.j.model.heads;
  const isEnd = endState(W.j) === "closed";
  const isFull = W.j.full !== null;
  const bestTok = W.best ? data.tokens.find((t) => t.i === W.best!.i) : null;
  const bestWord = bestTok?.text ?? (W.bestName ? W.bestName.replace(/^[“"]|[”"]$/g, "") : null);

  switch (stopId) {
    case "job":
      return {
        title: "One job: guess the next token.",
        line: "A token is a small piece of text, often a word. Everything that follows fills this one empty place.",
        stats: [
          `${fmtInt(W.T)} ${W.T === 1 ? "token" : "tokens"} in your text`,
          `${fmtInt(W.vocab)} possible next tokens`,
        ],
      };

    case "tokens":
      return {
        title: "Your text is cut into tokens.",
        line: W.has.byteOnly
          ? "This model reads one byte at a time, in this exact order."
          : "The model never sees letters as a whole sentence. It sees these pieces, in this order.",
        stats: [
          `${fmtInt(W.T)} ${W.T === 1 ? "token" : "tokens"} total`,
          ...(data.countLabel ? [`Showing ${data.countLabel} in 3D`] : []),
          W.has.chat ? "Chat format" : "Plain text",
        ],
      };

    case "numbers":
      return {
        title: "Each token becomes a list of numbers.",
        line: `Each list has ${fmtInt(W.dim)} numbers (its embedding), drawn here as ${Math.min(24, W.dim)} bars. Tokens used in similar ways get similar lists.`,
        stats: [
          `${fmtInt(W.dim)} numbers per token`,
          `${fmtInt(W.vocab)} rows in table`,
        ],
      };

    case "alone":
      return {
        title: "The last token has to guess.",
        line: `It is ${lastLabel(W)}. On its own it knows nothing about the rest of your text, so its guess is “${g0.text}” at ${percent(g0.p)}.`,
        stats: [
          `Guess now: “${g0.text}”`,
          percent(g0.p),
        ],
      };

    case "layers":
      return {
        title: `So the tokens go up through ${fmtInt(layers)} ${layers === 1 ? "layer" : "layers"}.`,
        line: layers === 1
          ? "One layer does one round of reading and thinking."
          : `Each layer is one round of reading and thinking. Here we pause at layer ${focusLabel}.`,
        stats: [
          `${fmtInt(layers)} ${layers === 1 ? "layer" : "layers"}`,
          `Stopped at layer ${focusLabel}`,
          `Guess: “${gFocus.text}” · ${percent(gFocus.p)}`,
        ],
      };

    case "look": {
      const share = W.best ? percent(W.best.w) : null;
      return {
        title: "It looks back at the other tokens.",
        line: !W.has.attention
          ? "This run has no attention data to draw."
          : W.T <= 1
            ? "There is only one token, so it can only look at itself. This is called attention."
            : bestWord && share
              ? `The thicker the line, the more it takes. At layer ${focusLabel}, ${share} goes to “${bestWord}”. This is called attention.`
              : `The thicker the line, the more it takes from each earlier token. This is called attention.`,
        stats: [
          `Layer ${focusLabel}`,
          `${fmtInt(headCount)} ${headCount === 1 ? "head" : "heads"}`,
          ...(share ? [`Top share: ${share}`] : []),
        ],
      };
    }

    case "add":
      return {
        title: "What it found is added to its own list.",
        line: "The old numbers stay. The new ones are added on top, so nothing learned earlier is thrown away.",
        stats: [
          `${fmtInt(headCount)} ${headCount === 1 ? "head joined" : "heads joined"}`,
          `${fmtInt(W.dim)} numbers kept`,
        ],
      };

    case "think":
      if (data.experts) {
        return {
          title: "Then it picks experts to think.",
          line: `Instead of one bank of neurons, this layer routes the last token to ${data.experts.topK ?? "a few"} of ${fmtInt(data.experts.count)} experts.`,
          stats: [
            `${fmtInt(data.experts.count)} experts`,
            ...(data.experts.topK ? [`${data.experts.topK} active`] : []),
          ],
        };
      }
      return {
        title: "Then it thinks, alone.",
        line: data.neurons
          ? `${fmtInt(data.neurons.width)} small detectors (neurons) check the last token’s list. ${data.neurons.busy !== null ? `${fmtInt(data.neurons.busy)} respond clearly, and ` : ""}their result is added too. This part is the MLP.`
          : "Small detectors (neurons) check the last token’s list and add their result too. This part is the MLP.",
        stats: [
          ...(data.neurons ? [`${fmtInt(data.neurons.width)} neurons`] : []),
          ...(data.neurons?.busy !== null && data.neurons?.busy !== undefined ? [`${fmtInt(data.neurons.busy)} active`] : []),
          `Layer ${focusLabel}`,
        ],
      };

    case "every": {
      const midNote = layers > 2 && focus !== lastIdx
        ? `At layer ${focusLabel} it guesses “${gFocus.text}” (${percent(gFocus.p)}), then “${gTop.text}” (${percent(gTop.p)}) at layer ${lastName}.`
        : `At the top layer (${lastName}) it guesses “${gTop.text}” (${percent(gTop.p)}).`;
      return {
        title: layers === 1 ? "One round of both moves." : `The same two moves, ${fmtInt(layers)} times.`,
        line: midNote,
        stats: [
          `Start: “${g0.text}” · ${percent(g0.p)}`,
          `Top: “${gTop.text}” · ${percent(gTop.p)}`,
        ],
      };
    }

    case "compare":
      return {
        title: "The finished list is compared with every token.",
        line: topCand
          ? `All ${fmtInt(W.vocab)} tokens the model knows get a chance. “${topCand.text}” gets ${percent(topCand.p)}.`
          : `All ${fmtInt(W.vocab)} tokens the model knows get a chance.`,
        stats: [
          `${fmtInt(W.vocab)} tokens scored`,
          ...(topCand ? [`Top: “${topCand.text}” · ${percent(topCand.p)}`] : []),
        ],
      };

    case "pick": {
      const alive = W.j.preview.alive;
      const pickLine = picked
        ? W.j.preview.greedy
          ? `Your settings always take the highest chance, so “${picked.text}” is picked.`
          : alive === 1
            ? `With your current settings, only “${picked.text}” is left.`
            : `Your settings decide how much luck is allowed. From ${fmtInt(alive)} left, “${picked.text}” is picked.`
        : "Your settings decide how much luck is allowed when picking the next token.";
      return {
        title: "One token is picked.",
        line: pickLine,
        stats: [
          ...(picked ? [`Picked: “${picked.text}”`] : []),
          `${fmtInt(alive)} ${alive === 1 ? "option" : "options"} left`,
        ],
      };
    }

    case "again":
      return {
        title: "It joins your text, and it all starts again.",
        line: isEnd
          ? "The reply is finished because the model wrote an end marker."
          : isFull
            ? `The text is full (${fmtInt(W.j.full!)} places). Nothing else can be added.`
            : "One new token per round, until the model writes an end marker or reaches the limit.",
        stats: [
          `${fmtInt(W.j.written)} ${W.j.written === 1 ? "token" : "tokens"} added`,
          ...(picked && !isEnd && !isFull ? [`Next: “${picked.text}”`] : []),
        ],
      };
  }
}
