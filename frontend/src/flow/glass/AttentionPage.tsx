import React from "react";
import { decode } from "../../api";
import { fmt } from "../../lib/color";
import type { Enc } from "../../api";
import { percent } from "./moments";
import { childrenOf, type PartId } from "./parts";
import { BidiStrip, SeeAlsoSection, ShapesSection, UpBars, quotedWord, shapesForPart } from "./partShared";
import {
  Asker, AttnBar, EditedNote, handsOnOther, LitWords, PartLink, Say, Sec, ToolLink, Waiting,
  numberWord, topLook, useAttention, useDetail, wordPlaces, type AttnPageProps,
} from "./attnShared";
import type { InsideData } from "../journey/data";
import { whyBlocked } from "./MaskPage";

const full = Math.PI * 2;

/** A few dials turned for the asking token's place. */
function MiniDials({ d }: { d: InsideData }) {
  const all = d.rope.speeds ?? [];
  const some = [0, 0.125, 0.25, 0.5].map((f) => all[Math.floor(f * all.length)]);
  return (
    <span className="fi-m">
      <svg className="fa-mini" viewBox="0 0 184 44" preserveAspectRatio="xMinYMid meet" role="img" aria-label={`Four dials turned for place ${d.rope.position}`}>
        {some.map((s, i) => {
          const a = (s * d.rope.position) % full;
          return (
            <g key={i} transform={`translate(${22 + i * 46} 22)`}>
              <circle r="19" fill="none" stroke="var(--fi-line)" strokeWidth="1.6" />
              <line x2={Math.sin(a) * 15} y2={-Math.cos(a) * 15} stroke="var(--fi-ink)" strokeWidth="2.6" strokeLinecap="round" />
            </g>
          );
        })}
      </svg>
    </span>
  );
}

/** The triangle in small: rows ask, columns are looked at. */
function MiniGrid({ n, on, label }: { n: number; on: (r: number, c: number) => number | null; label: string }) {
  return (
    <span className="fi-m">
      <svg className="fa-mini" viewBox={`0 0 ${n * 6} ${n * 6}`} preserveAspectRatio="xMinYMid meet" role="img" aria-label={label}>
        {Array.from({ length: n * n }, (_, k) => {
          const r = Math.floor(k / n), c = k % n, v = on(r, c);
          return v === null
            ? <rect key={k} x={c * 6 + 0.9} y={r * 6 + 0.9} width="4.2" height="4.2" rx="1" fill="none" stroke="var(--fi-line)" strokeWidth=".5" opacity=".8" />
            : <rect key={k} x={c * 6 + 0.5} y={r * 6 + 0.5} width="5" height="5" rx="1.2" fill={v < 0 ? "var(--fi-ink)" : "var(--fi-spark)"} opacity={v < 0 ? 1 : 0.1 + 0.9 * Math.sqrt(v)} />;
        })}
      </svg>
    </span>
  );
}

export const maskCell = (d: InsideData, r: number, c: number) => shut(d, r, c) ? null : -1;

const shut = (d: InsideData, r: number, c: number) => whyBlocked(d.mask, r, c, (i) => d.query.keys[i]?.position ?? i) !== null;

function MapTile({ d, from }: { d: InsideData; from: number }) {
  const T = d.query.keys.length, size = Math.min(8, T), start = Math.max(0, Math.min(from, T - size));
  const { data } = useDetail<{ pattern: Enc }>("/attention", { slot: d.slot, head: d.head, start, size });
  const a = decode(data?.pattern);
  if (!a) return <span className="fi-m fi-m-placeholder" aria-hidden="true"><span className="fi-m-calm" /></span>;
  return <MiniGrid n={size} on={(r, c) => (shut(d, start + r, start + c) && !a.data[r * size + c] ? null : a.data[r * size + c])} label={`Head ${d.head}’s shares among ${size} of your tokens`} />;
}

/** Attention: your words lit by where one head looks, then the nine steps as tiles. */
export function AttentionPage({ onOpen, weights, stations }: AttnPageProps & { stations: Record<string, () => React.ReactNode> }) {
  const { j, d, arch, layerNum } = useAttention();
  const places = wordPlaces(j).slice(-40);
  const kids = childrenOf("attention");
  const shapes = shapesForPart("attention", j, arch, weights);
  const best = d ? topLook(d.query.keys) : undefined;
  const outside = best && !places.includes(best.i);
  const head = d?.heads.find((h) => h.head === d.head);
  const most = d ? d.heads.reduce((a, b) => ((b.out_norm ?? 0) > (a.out_norm ?? 0) ? b : a), d.heads[0]) : null;

  // Bars over the reader's words, so the tiles show the same words as the line above them.
  const keys = d ? d.query.keys.filter((k) => places.includes(k.i) || k === best).slice(-14) : [];
  const lowest = Math.min(0, ...keys.filter((k) => k.allowed).map((k) => k.score));
  const hot = best ? keys.indexOf(best) : -1;

  const tile = (id: PartId): { name?: string; line: string; art: React.ReactNode } => {
    const wait = <span className="fi-m fi-m-placeholder" aria-hidden="true"><span className="fi-m-calm" /></span>;
    const n = d?.dims.heads ?? Number(arch?.n_heads ?? 0);
    switch (id) {
      case "qkv": return { line: "Ask, label, offer", art: d ? <BidiStrip values={d.query.q.slice(0, 32)} label="Part of the query list" /> : wait };
      case "position": return {
        name: "Position",
        line: d && !d.rope.enabled ? (arch?.supports_rope === false ? "Learned positions at the start" : "Switched off in this layer") : "Turned by place in the text",
        art: d ? (d.rope.enabled ? <MiniDials d={d} /> : <span className="fi-m fi-m-off">not used here</span>) : wait,
      };
      case "scores": return { line: "Query meets every key", art: d ? <UpBars values={keys.map((k) => (k.allowed ? k.score - lowest : 0))} hotIndex={hot} label="Scores of your words" /> : wait };
      case "mask": return {
        line: d?.mask.window ? "Only nearby places" : d?.mask.causal ? "No looking ahead" : d?.mask.hidden.length ? "Some tokens are hidden" : "Looking both ways",
        art: d ? <MiniGrid n={Math.min(8, d.query.keys.length)} on={(r, c) => maskCell(d, r, c)} label="Filled squares show which tokens each row can read" /> : wait,
      };
      case "softmax": return { line: "Scores become shares", art: d ? <UpBars values={keys.map((k) => k.w)} hotIndex={hot} label="Shares of your words" /> : wait };
      case "sum": return { line: d && handsOnOther(d) ? (d.query.used_norm < 1e-6 ? "Your edit removes the result" : "Your edit changes the result") : best ? `Take ${percent(best.w)} of ${quotedWord(best.text)}` : "Take a share of each", art: d ? <BidiStrip values={d.query.used.slice(0, 32)} color="var(--fi-spark)" label="Part of the blended list" /> : wait };
      case "heads": return { line: n === 1 ? "One search" : `${numberWord(n)} searches at once`, art: d ? <UpBars values={d.heads.map((h) => h.out_norm ?? h.top.w)} hotIndex={d.heads.findIndex((h) => h.head === d.head)} label="How much each head writes" /> : wait };
      case "map": return { line: "Who looks at whom", art: d ? <MapTile d={d} from={places[0] ?? 0} /> : wait };
      default: return { line: "Joined, mixed, sent on", art: d ? <BidiStrip values={d.output.strip} color="var(--fi-spark)" label="The finished update" /> : wait };
    }
  };

  return (
    <>
      <div className="fi-picture">
        <AttnBar />
        {d && <EditedNote d={d} />}
        <LitWords
          places={places.includes(j.flow.pos) ? places : [...places, j.flow.pos]}
          asking={j.flow.pos}
          share={(i) => d?.query.keys[i]?.w ?? 0}
          label={d ? `Your words, lit by how much head ${d.head} looks at them` : "Your words"}
        />
        {d && best ? (
          <Say>
            {d.heads.length === 1
              ? <>Attention is a search, called a head, and this layer has one.</>
              : <>Attention runs {numberWord(d.heads.length).toLowerCase()} searches side by side, called heads, and head {d.head} is one of them.</>}{" "}
            The next token is being chosen, so <Asker j={j} mid /> underlined above, is asking:{" "}
            head {d.head} {outside ? <>looks mostly outside your words, at {quotedWord(best.text)}: <b>{percent(best.w)}</b> of its attention.</>
              : <>gives {quotedWord(best.text)} <b>{percent(best.w)}</b> of its attention.</>}
          </Say>
        ) : <Waiting what="attention" />}
      </div>

      <div className="fi-grid fa-tiles">
        {kids.map((child, n) => {
          const t = tile(child.id);
          return (
            <button key={child.id} type="button" className="fi-tile" data-part={child.id} onClick={() => onOpen(child.id)}>
              <b><span><i className="fa-n">{n + 1}</i>{t.name ?? child.name}</span></b>
              <small>{t.line}</small>
              {t.art}
            </button>
          );
        })}
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open>
          <p>
            Attention is the only place where tokens exchange information. Every token looks back over the text, decides what
            fits, and copies some of it into its own list of numbers. Everything else in the model works on each token alone.
          </p>
          <p>
            A <strong>head</strong> is one such search. This layer runs {d?.dims.heads ?? arch?.n_heads ?? "several"} of them side by side. {d && d.dims.heads > 1 && j.nLayers > 1 && <>Layer {layerNum} and head {d.head} are only the ones shown now: pick any other at the top.</>}
          </p>
        </Sec>
        {d && best && head && (
          <Sec t="In your text">
            <p>
              In layer {layerNum}, head {d.head} looks from {quotedWord(j.last.text)} back over {d.query.keys.length} tokens. The strongest
              look is at {quotedWord(best.text)}, at place {best.i}, with {percent(best.w)} of the attention.
              {head.out_norm !== null && <> Head {d.head} then writes a list of strength {fmt(head.out_norm, 1)}{most?.head === d.head ? `, the most of all ${d.dims.heads} heads` : most ? `; head ${most.head} writes the most here, ${fmt(most.out_norm ?? 0, 1)}` : ""}. Strength is one number for a whole list: the bigger its numbers, the stronger it is.</>}
            </p>
            <p>
              Only the last token’s look decides the next token directly. All the others looked back in the same way when they were
              read: the <button type="button" className="fi-link-btn" onClick={() => onOpen("map")}>attention map</button> shows every one of them.
            </p>
          </Sec>
        )}
        <Sec t="The exact maths">
          <p>
            <code>attention = softmax(Q · K<sup>T</sup> ÷ √d + mask) · V</code>, then the heads are joined and multiplied by one
            last table. Here d is {d?.dims.head_dim ?? arch?.d_head ?? "the numbers per head"}, the length of one query. The nine
            tiles are this one line, a piece at a time.
          </p>
        </Sec>
        {shapes && <ShapesSection shapes={shapes} />}
        <Sec t="Common mix-up">
          <p>
            A high share is not proof that a token mattered. Heads with nothing to do often park their attention on the very first
            token, and what a head finds can be cancelled by another one later.
          </p>
        </Sec>
        <Sec t="Change it">
          <p>Switch attention off in a layer, or skip layers, and run the text again to see what it was worth.</p>
          {stations.repeat && <div className="fi-change">{stations.repeat()}</div>}
          <div className="fi-links"><ToolLink tab="surgery">Tinker: Surgery</ToolLink><PartLink to="layer" onOpen={onOpen}>Layer {layerNum}</PartLink></div>
        </Sec>
        <SeeAlsoSection partId="attention" onOpen={onOpen} />
      </div>
    </>
  );
}
