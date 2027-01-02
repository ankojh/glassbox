import { type ReactNode } from "react";
import { Info } from "../../../components/Info";
import { percent } from "../../glass/moments";
import { endState } from "../../glass/out";
import { isBreak } from "../../glass/partShared";
import { layerName } from "../../layerOrder";
import { layerZeroText, type Walk } from "../data";
import type { ShortStopId } from "../plan";
import type { WorldData } from "../world/worldData";

export type StopCopy = {
  title: string;
  line: ReactNode;
  /** Up to two concise real numbers that add something the sentence does not say. */
  stats: string[];
};

const fmtInt = (n: number) => (Number.isFinite(n) ? n.toLocaleString("en") : "–");
const capFirst = (s: string) => (s ? s[0].toUpperCase() + s.slice(1) : s);

function guessNoun(raw: string): string {
  if (isBreak(raw) || raw === "↵") return "a line break";
  if (/^ +$/.test(raw)) return "a space";
  if (raw === "\uFFFD") return "a raw byte";
  return `“${raw.replace(/^ (?=\S)/, "")}”`;
}

function sameNoun(raw: string): string {
  if (isBreak(raw) || raw === "↵") return "another line break";
  if (/^ +$/.test(raw)) return "another space";
  if (raw === "\uFFFD") return "the same raw byte";
  return `“${raw.replace(/^ (?=\S)/, "")}”`;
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
  const gTop = topGuess(data, lastIdx);
  const topCand = data.top[0];
  const picked = data.picked ?? topCand;
  const isEnd = endState(W.j) === "closed";
  const isFull = W.j.full !== null;
  const bestTok = W.best ? data.tokens.find((t) => t.i === W.best!.i) : null;
  const bestWord = bestTok?.text ?? (W.bestName ? W.bestName.replace(/^[“"]|[”"]$/g, "") : null);
  const lastTok = W.j.flow.tokens[W.pos];
  const lastTokRaw = lastTok?.text ?? "";
  const g0Raw = W.j.flow.layers[0]?.guess;
  const gTopRaw = W.j.flow.layers[Math.min(W.j.flow.layers.length - 1, lastIdx + 1)]?.guess?.text ?? gTop.text;
  const topCandRaw = W.j.flow.top[0]?.text ?? topCand?.text ?? "";
  const pickedRaw = W.answer?.text ?? topCandRaw;
  const g0Same = lastTok && g0Raw && typeof lastTok.id === "number" && typeof g0Raw.id === "number"
    ? g0Raw.id === lastTok.id
    : g0.text === lastTokRaw || (g0.text === "↵" && isBreak(lastTokRaw));
  const g0DiffLabel = guessNoun(g0Raw?.text ?? g0.text);
  const g0RepeatLabel = sameNoun(g0Raw?.text ?? g0.text);
  const gTopLabel = guessNoun(gTopRaw);
  const topCandLabel = guessNoun(topCandRaw);
  const pickedLabel = guessNoun(pickedRaw);

  switch (stopId) {
    case "job":
      return {
        title: "One job: guess the next token.",
        line: <>A <Info term="token">token</Info> is a small piece of text, often a word. Everything that follows fills this one empty place.</>,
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
        ],
      };

    case "numbers":
      return {
        title: "Each token becomes a list of numbers.",
        line: <>Each list has {fmtInt(W.dim)} numbers (its <Info term="embedding">embedding</Info>), drawn here as {Math.min(24, W.dim)} bars. Tokens used in similar ways get similar lists.</>,
        stats: [],
      };

    case "alone":
      return {
        title: "The last token has to guess.",
        line: g0Same && g0.p >= 0.99
          ? `On its own, ${W.last} knows nothing about the rest of your text. With nothing else to go on, it can only repeat itself: it is ${percent(g0.p)} sure of ${g0RepeatLabel}.`
          : g0Same
            ? `On its own, ${W.last} knows nothing about the rest of your text, so its best guess is to repeat itself: ${g0RepeatLabel} at ${percent(g0.p)}.`
            : `On its own, ${W.last} knows nothing about the rest of your text. With nothing else to go on, it can only guess from that one token: ${g0DiffLabel} at ${percent(g0.p)}.`,
        stats: [],
      };

    case "layers":
      return {
        title: `So the tokens go up through ${fmtInt(layers)} ${layers === 1 ? "layer" : "layers"}.`,
        line: layers === 1
          ? <>One <Info term="layer">layer</Info> does one round of reading and thinking. {layerZeroText(W)}</>
          : <>Each <Info term="layer">layer</Info> is one round of reading and thinking. Here we pause at layer {focusLabel}. {layerZeroText(W)}</>,
        stats: [],
      };

    case "look": {
      const share = W.best ? percent(W.best.w) : null;
      return {
        title: W.has.attention && W.T <= 1 ? "It can only look at itself." : "It looks back at the other tokens.",
        line: !W.has.attention
          ? "This run has no attention data to draw."
          : W.T <= 1
            ? <>There is only one token, so it can only look at itself. This is called <Info term="attention">attention</Info>.</>
            : bestWord && share
              ? <>The thicker the line, the more it takes. At layer {focusLabel}, {share} goes to “{bestWord}”. This is called <Info term="attention">attention</Info>.</>
              : <>The thicker the line, the more it takes from each earlier token. This is called <Info term="attention">attention</Info>.</>,
        stats: [],
      };
    }

    case "add":
      return {
        title: "What it found is added to its own list.",
        line: "The old numbers stay. The new ones are added on top, so nothing learned earlier is thrown away.",
        stats: [
          `${fmtInt(W.dim)} numbers kept`,
        ],
      };

    case "think":
      if (data.experts) {
        return {
          title: "Then it picks experts to think.",
          line: `Instead of one bank of neurons, this layer routes ${W.last} to ${data.experts.topK ?? "a few"} of ${fmtInt(data.experts.count)} experts.`,
          stats: [],
        };
      }
      return {
        title: "Then it thinks, alone.",
        line: data.neurons
          ? <>{fmtInt(data.neurons.width)} small detectors (<Info term="neuron">neurons</Info>) check {W.last}’s list. {data.neurons.busy !== null ? `${fmtInt(data.neurons.busy)} respond clearly, and ` : ""}their result is added too. This part is the <Info term="mlp">MLP</Info>.</>
          : <>Small detectors (<Info term="neuron">neurons</Info>) check {W.last}’s list and add their result too. This part is the <Info term="mlp">MLP</Info>.</>,
        stats: [],
      };

    case "every": {
      const startWord = g0Same ? "itself" : g0DiffLabel;
      const changeNote = `It starts by guessing ${startWord} (${percent(g0.p)}) and finishes with ${gTopLabel} (${percent(gTop.p)}) at layer ${lastName}.`;
      return {
        title: layers === 1 ? "One round of both moves." : `The same two moves, ${fmtInt(layers)} times.`,
        line: changeNote,
        stats: [],
      };
    }

    case "compare":
      return {
        title: "The finished list is compared with every token.",
        line: topCand
          ? `All ${fmtInt(W.vocab)} tokens the model knows get a chance. ${capFirst(topCandLabel)} leads at ${percent(topCand.p)}.`
          : `All ${fmtInt(W.vocab)} tokens the model knows get a chance.`,
        stats: [],
      };

    case "pick": {
      const alive = W.j.preview.alive;
      const pickLine = picked
        ? W.j.preview.greedy
          ? `Your settings always take the highest chance, so ${pickedLabel} is picked.`
          : alive === 1
            ? `With your current settings, only ${pickedLabel} is left.`
            : `Your settings decide how much luck is allowed. From ${fmtInt(alive)} left, ${pickedLabel} is picked.`
        : "Your settings decide how much luck is allowed when picking the next token.";
      return {
        title: "One token is picked.",
        line: pickLine,
        stats: [],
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
          ...(picked && !isEnd && !isFull ? [`Next: ${pickedLabel}`] : []),
        ],
      };
  }
}
