import React, { useEffect, useMemo, useState } from "react";
import { fmt, pct } from "../../lib/color";
import { useLab } from "../../store";
import type { TokenData } from "../journey/data";
import { stepById } from "../journey/steps";
import { PartLink, Say, Sec, StepTail, ToolLink, signed, useDetail, type AttnPageProps } from "./attnShared";
import { isPart } from "./moments";
import { BidiStrip, cleanWord, isByteOnly, quotedWord } from "./partShared";
import { WordBar, chipText, many, useCuts, useRow, useText, type StationMap } from "./wayShared";
import { fmtCompactLearned } from "./weights";

/** The table, with one row lifted out and drawn large. */
function Table({ row }: { row: TokenData }) {
  const y = 12 + (row.id / Math.max(1, row.vocab - 1)) * 76;
  return (
    <div className="fw-table">
      <div className="fw-slab" aria-hidden="true">
        {y > 22 && <span className="first">row 0</span>}{y < 78 && <span className="last">row {(row.vocab - 1).toLocaleString()}</span>}
        <i style={{ top: `${y}%` }} />
        <b style={{ top: `${y}%` }}>row {row.id.toLocaleString()}</b>
      </div>
      <svg className="fw-lift" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><polygon points={`18,${(y * 150) / 190} 82,${(y * 150) / 190} 100,100 0,100`} /></svg>
      <div className="fw-row">
        <BidiStrip values={row.strip} color="var(--fi-spark)" label={`Row ${row.id}: the ${row.dim} numbers for ${cleanWord(row.text)}, averaged into ${row.strip.length} bars`} />
        <p>{row.sample.slice(0, 5).map((x, i) => <span key={i}>{signed(x, 2)}</span>)}<span>… {row.dim.toLocaleString()} in all</span></p>
      </div>
    </div>
  );
}

/** Words that are used in the same places. A pair from the reader's own text is taken when there is one. */
const PAIRS = [["short", "long"], ["hot", "cold"], ["good", "bad"], ["small", "large"], ["black", "white"], ["left", "right"], ["day", "night"]];
function Opposites({ texts, onHop }: { texts: string[]; onHop: (id: number, text: string) => void }) {
  const have = new Set(texts.map((t) => t.trim().toLowerCase()));
  const mine = PAIRS.find((p) => p.some((w) => have.has(w))), pair = mine ?? PAIRS[1];
  const [a, b] = have.has(pair[1]) && !have.has(pair[0]) ? [pair[1], pair[0]] : pair;
  const cuts = useCuts([` ${a}`]), ids = cuts?.get(` ${a}`)?.ids;
  const id = ids?.length === 1 ? ids[0] : null;
  const { data } = useDetail<TokenData>("/flow/token", { id }, id !== null);
  const at = data?.neighbors.findIndex((n) => n.text.trim().toLowerCase() === b) ?? -1;
  return (
    <>
      <p>
        Closeness here means “used in the same places”, not “means the same”. You can say “a {a} one” and “a {b} one”, so in training text the two words stand in the same kind of sentences,
        and their rows ended up pointing in similar directions.
      </p>
      {data && at >= 0 && (
        <p>
          In this model “{cleanWord(data.neighbors[at].text)}” is number {at + 1} on the list of rows closest to “{a}”{mine ? ", a word from your text" : ""}, at {data.neighbors[at].sim.toFixed(2)}.
        </p>
      )}
      {id !== null && <div className="fi-links"><button type="button" className="fi-pill-link" onClick={() => onHop(id, ` ${a}`)}>Look at the row for “{a}”</button></div>}
    </>
  );
}

export function EmbeddingPage({ onOpen, weights, stations }: AttnPageProps & { stations: StationMap }) {
  const t = useText();
  const { j, arch } = t;
  const tok = j.flow.tokens[j.tokIdx];
  const [hops, setHops] = useState<{ id: number; text: string }[]>([]);
  // Another word or another text starts from its own row again.
  useEffect(() => setHops([]), [j.tokIdx, j.flow]);
  const hop = hops[hops.length - 1] ?? null;
  const info = useLab((s) => s.info);
  const own = useRow(j);
  const { data: hopped, error } = useDetail<TokenData>("/flow/token", { id: hop?.id ?? 0 }, hop !== null);
  const row = hop ? hopped : own;
  const go = (id: number, text: string) => setHops((h) => (id === tok.id ? [] : [...h, { id, text }]));
  const name = quotedWord(row?.text ?? hop?.text ?? tok.text);
  const lookup = stepById.lookup, near = stepById.neighbours;
  const tied = arch?.tied_embeddings === true, separate = arch?.tied_embeddings === false;
  const learnedPlaces = arch?.position_scheme === "learned_absolute_table";
  const places = j.flow.tokens.filter((x) => x.id === tok.id).map((x) => x.i);
  // What really enters the first layer. It is the row itself, unless an edit or a place list was added to it.
  const size = j.flow.embeddings.norms[j.tokIdx];
  const changed = own && !learnedPlaces && Math.abs(size - own.norm) > 0.01 * Math.max(1, own.norm);
  const top = row?.neighbors[0];
  const texts = useMemo(() => t.mine.map((i) => j.flow.tokens[i].text), [t, j.flow]);
  const total = weights?.embedding ?? j.vocab * j.dim;
  const toTop = (e: React.MouseEvent) => (e.currentTarget.closest(".fi-sheet") as HTMLElement | null)?.scrollIntoView({ block: "start", behavior: "instant" as ScrollBehavior });

  return (
    <>
      <div className="fi-picture">
        <WordBar />
        {changed && !hop && <div className="fi-layer-notice" role="status"><p>One of your edits changed this list after it was looked up, so what enters the first layer is no longer the row itself.</p></div>}
        {hop && (
          <div className="fi-layer-notice" role="status">
            <p>You hopped to the row for {quotedWord(hop.text)}, which is not the token you are following.</p>
            <div className="fi-links">
              <button type="button" className="fi-pill-link" onClick={() => setHops([])}>Back to {quotedWord(tok.text)}</button>
              {hops.length > 1 && <button type="button" className="fi-pill-link" onClick={() => setHops(hops.slice(0, -1))}>One step back</button>}
            </div>
          </div>
        )}
        {row ? (
          <>
            <div className="fi-eq fw-eq" aria-label={`${cleanWord(row.text)}, number ${row.id}, becomes ${row.dim} numbers`}>
              <span className="fw-from">{name}<small>the token</small></span>
              <span className="fw-to"><u>→</u><span>{row.id.toLocaleString()}<small>its number</small></span></span>
              <span className="fw-to"><u>→</u><span className="fw-num">{row.dim.toLocaleString()} numbers<small>its row in the table</small></span></span>
            </div>
            <Table row={row} />
            <Say>The model keeps a table with a row of learned numbers for every token it knows. Number {row.id.toLocaleString()} picks this row, called the <b>embedding</b>: what the token means to the model at the start.</Say>
          </>
        ) : <p className="fa-say" role="status">{j.locked ? "Rerun your change first, then the row can be shown." : error ?? j.detailError ?? "Looking up the row…"}</p>}
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open><p>{lookup.plain as React.ReactNode}</p></Sec>
        {own && (
          <Sec t="In your text">
            <p>
              {quotedWord(tok.text)} is number {tok.id.toLocaleString()}, so it takes row {tok.id.toLocaleString()}: {own.dim.toLocaleString()} numbers. As a whole this list has strength {fmt(own.norm, 2)}. Strength is one number for a whole list: the bigger its numbers, the stronger it is.
              {places.length > 1 && <> It occurs {places.length} times in your text and gets the very same row each time.</>}
            </p>
            <p>All {many(t.total, "token")} are looked up at once, each on its own. No token knows about any other yet.</p>
          </Sec>
        )}
        <Sec t="Which rows are closest?">
          {row ? (
            <>
              <p>{near.plain as React.ReactNode} These are the rows closest to {name}, out of {row.vocab.toLocaleString()}. Press one to hop there.</p>
              <div className="fa-rows fw-near" role="group" aria-label={`Rows closest to ${cleanWord(row.text)}`}>
                {row.neighbors.map((n) => (
                  <button key={n.id} type="button" disabled={j.locked} onClick={(e) => { go(n.id, n.text); toTop(e); }}>
                    <b>{chipText(n.text)}</b>
                    <span className="fa-track"><i style={{ width: `${Math.max(0, Math.min(1, n.sim)) * 100}%` }} /></span>
                    <em>{n.sim.toFixed(2)}</em>
                  </button>
                ))}
              </div>
              <p>
                {isByteOnly(info)
                  ? "1.00 would be exactly the same direction, and 0 no relation at all. A dot · is a space token. Uppercase and lowercase letters each have their own row."
                  : "1.00 would be exactly the same direction, and 0 no relation at all. A dot · is a space in front: the same word with a capital or without a space has a row of its own, and usually lands close by."}
              </p>
              {(isPart(row.text) || j.flow.tokens.some((x) => x.id === row.id && x.special)) && <p>Markers and parts of characters have odd neighbours, because they are not words with a meaning.</p>}
            </>
          ) : <p>Looking up the row…</p>}
        </Sec>
        <Sec t="Why are opposites close?"><Opposites texts={texts} onHop={(id, text) => { go(id, text); document.querySelector(".fi-sheet")?.scrollIntoView({ block: "start" }); }} /></Sec>
        <Sec t="Does the row know where the token stands?">
          <p>No. {quotedWord(tok.text)} gets the same row at the start of a text and at the end, so from the rows alone “dog bites man” and “man bites dog” would look alike.</p>
          {learnedPlaces ? <p>This model adds a second learned list right here, one for each place. The sum of both goes into the first layer, so the strength there, {fmt(size, 2)}, differs from that of the row.</p>
            : arch?.supports_rope !== false ? <p>The place comes in later, inside attention, where each token’s lists are turned by where it stands. <PartLink to="position" onOpen={onOpen}>Position</PartLink></p>
            : <p>This model does not add the place here.</p>}
        </Sec>
        <Sec t="Is this table used again?">
          {tied ? <p>Yes. This model uses the same table at the very end, the other way round: its last list is compared with every row, and the best fit is the likeliest next token. This is called <strong>tied embeddings</strong>, and it saves {fmtCompactLearned(total)} learned numbers.</p>
            : separate ? <p>No. This model has a second table of the same size for the end, where its last list is compared with one row for every possible next token.</p>
            : <p>At the very end a table like this one is used the other way round, to compare the model’s last list with every possible next token.</p>}
          <div className="fi-links"><PartLink to="unembedding" onOpen={onOpen}>Unembedding</PartLink></div>
        </Sec>
        <Sec t="The exact maths">
          {row && <p><code>x = E[{row.id}] = [{row.sample.map((v) => signed(v, 3)).join(", ")}, …]</code></p>}
          <p>{typeof lookup.maths === "function" ? lookup.maths(j) : lookup.maths}</p>
          {weights && <p>That is {pct(weights.embedding / weights.total, 0)} of the model’s {fmtCompactLearned(weights.total)} learned numbers. Each bar in the picture is the average of {Math.round((row?.dim ?? j.dim) / (row?.strip.length ?? 48))} neighbouring ones.</p>}
          <p>{near.maths as React.ReactNode}</p>
          {row && top && (
            <p>For {name} and {quotedWord(top.text)}{cleanWord(top.text) === cleanWord(row.text) ? " (the same letters, another token)" : ""}: <code>{signed(top.dot, 3)} ÷ ({row.norm.toFixed(3)} × {top.norm.toFixed(3)}) = {top.sim.toFixed(2)}</code></p>
          )}
        </Sec>
        <StepTail
          partId="embedding" onOpen={onOpen} weights={weights} mixup={<p>{lookup.mixup}</p>}
          change={<>
            <p>Add noise to the lists, or blend another token into one, then run it again.</p>
            <div className="fi-change">{stations.lookup?.()}</div>
            <div className="fi-links"><ToolLink tab="embeddings">Explore: Embeddings</ToolLink><ToolLink tab="weights">Tinker: Weights</ToolLink></div>
          </>}
          quiz={near.quiz}
        />
      </div>
    </>
  );
}
