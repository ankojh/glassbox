import React, { useState } from "react";
import { useApi, useLab } from "../../store";
import { stepById } from "../journey/steps";
import { PartLink, Say, Sec, StepTail, ToolLink, type AttnPageProps } from "./attnShared";
import { isPart } from "./moments";
import { isByteOnly, quotedWord } from "./partShared";
import { bytesOf, bytesOfPiece, formsOf, joined, rareChars, wholeText } from "./way";
import { Chips, PartChip, Replay, Ring, Signs, WordBar, many, useBpe, useCuts, useText, useWord, type StationMap, type TextInfo } from "./wayShared";

const ids = (list: number[]) => list.map((x) => x.toLocaleString()).join(", ");

/** Byte-pair encoding for the followed word, or for any word typed in. */
function Together({ t }: { t: TextInfo }) {
  const { j } = t;
  const { data: w, error } = useWord(j);
  const tok = j.flow.tokens[j.tokIdx];
  const [other, setOther] = useState<string | null>(null);
  const [typed, setTyped] = useState("");
  const { data: cut, error: cutError } = useBpe(other);
  const { data: spaced } = useBpe(other && !/^\s|\s$/.test(other) ? ` ${other}` : null);
  const own = w?.steps && w.scope === "word" ? quotedWord(joined(j.flow.tokens.slice(w.from, w.to + 1))) : quotedWord(tok.text);
  const choices = ["assistant", "tokenization"].filter((x) => `“${x}”` !== own);
  const pick = (x: string | null) => { setOther(x); if (x !== typed) setTyped(""); };
  const words = cut?.words ?? [];
  const oneMore = spaced && words.length === 1 && spaced.words.length === 1 ? spaced.words[0] : null;
  const plain = words[0]?.steps[words[0].steps.length - 1].parts.length;
  const raw = (other === null ? w?.steps ?? [] : words.slice(0, 4).flatMap((x) => x.steps)).some((s) => s.parts.some((p) => wholeText(bytesOfPiece(p) ?? []) === null));
  const after = oneMore?.steps[oneMore.steps.length - 1].parts;

  return (
    <>
      <p>
        The tokenizer first cuts the text at spaces, digits and punctuation. Then it builds each stretch up from its smallest parts: look at every pair of neighbours, join the pair
        whose rule was learned first, and repeat until no rule fits. This is <strong>byte-pair encoding</strong>, or BPE.
      </p>
      <div className="fi-links" role="group" aria-label="Which word to put together">
        <button type="button" className="fi-pill-link fw-pick" aria-pressed={other === null} onClick={() => pick(null)}>{own}</button>
        {choices.map((c) => <button key={c} type="button" className="fi-pill-link fw-pick" aria-pressed={other === c} onClick={() => pick(c)}>“{c}”</button>)}
        <input className="fw-any" value={typed} maxLength={28} placeholder="or type a word" aria-label="Any word to put together" onChange={(e) => { setTyped(e.target.value); setOther(e.target.value || null); }} />
      </div>
      {other === null ? (
        w?.special ? <p>{quotedWord(tok.text)} is a chat marker. Markers skip all this: each is one token from the start. Pick a word above.</p>
        : w?.steps ? (
          <>
            {w.scope === "piece" && <p>The stretch around it is long, so here is only the token you are following.</p>}
            {!w.made && <p>The tokens in your text are not cut this way: {j.written ? "the model wrote them one by one, or you changed them" : "you changed them"}. This is how the tokenizer would cut the same letters.</p>}
            <Replay key={j.tokIdx} steps={w.steps} />
          </>
        ) : <p role="status">{error ? `Could not load the steps: ${error}` : w ? "The steps of this model’s tokenizer cannot be replayed here." : "Loading the steps…"}</p>
      ) : (
        <>
          {words.slice(0, 4).map((x, i) => <Replay key={`${other}${i}`} steps={x.steps} />)}
          {words.length > 1 && <p>{words.length > 4 ? `The first 4 of ${words.length} stretches are shown. ` : ""}The tokenizer cut this into {words.length} stretches first, and tokens never reach across them.</p>}
          {after && plain && after.length !== plain && (
            <p>With a space in front it goes another way and ends as {many(after.length, "token")}: {after.map((p, i) => <PartChip key={i} piece={p} />)}. Inside a sentence there is nearly always a space.</p>
          )}
          {!cut && <p role="status">{cutError ? `Could not cut this: ${cutError}` : "Cutting…"}</p>}
        </>
      )}
      <p>
        {raw && "A dotted box holds bytes that do not make a letter yet. "}The number on the right is the <strong>rank</strong> of the rule: rank 0 was learned first, from the most common pair in the training text.
        {w ? ` There are ${w.n_merges.toLocaleString()} rules.` : ""}
      </p>
    </>
  );
}

/** “ocean”, “Ocean” and the same with a space in front. */
function SameWord({ word }: { word: string }) {
  const forms = formsOf(word), cuts = useCuts(forms);
  if (!cuts) return <p role="status">Cutting…</p>;
  const rows = forms.filter((f) => cuts.has(f));
  return (
    <>
      <p>To you it is one word. A capital letter or a space in front can change its tokens and their numbers:</p>
      <div className="fw-forms">
        {rows.map((f) => (
          <div key={f} className={f === word ? "on" : ""}>
            <span>{cuts.get(f)!.parts.map((p, i) => <PartChip key={i} piece={p} />)}</span>
            <em>{ids(cuts.get(f)!.ids)}</em>
          </div>
        ))}
      </div>
      <p>The model has to learn that they mean the same. The embedding page shows how close it got.</p>
    </>
  );
}

function Spelling() {
  const { data } = useBpe(" strawberry");
  const w = data?.words[0], parts = w?.steps[w.steps.length - 1].parts;
  return (
    <>
      <p>
        Ask a model how many r’s are in “strawberry” and it may stumble. It receives token IDs, not the spelling.
        {w && parts && w.ids.every((x) => x !== null) && <> Inside a sentence, all it gets for “strawberry” is {parts.length === 1 ? "one number" : `${parts.length} numbers`}: <strong>{ids(w.ids as number[])}</strong>.</>}
      </p>
      <p>It can still learn how words are spelled, from texts that spell them out. But it has to remember it, where you can simply look.</p>
    </>
  );
}

/** Characters outside plain English, from the reader's own text when there are any. */
function OtherScripts({ t }: { t: TextInfo }) {
  const own = rareChars(joined(t.mine.map((i) => t.j.flow.tokens[i])));
  const list = ["a", ...(own.length ? own : ["é", "न", "海", "😀"])], cuts = useCuts(list);
  return (
    <>
      <p>
        A computer stores text as <strong>bytes</strong>, small numbers from 0 to 255. An English letter is one byte; other letters and emoji take two to four.
        Common ones have often been joined into one token. Rare ones stay in several, each only <strong>part of a character</strong>, shown as <Ring />.
      </p>
      {cuts ? (
        <div className="fw-scripts" role="table" aria-label="Characters, their bytes and their tokens">
          <div role="row" className="head"><span role="columnheader">Character</span><span role="columnheader">Its bytes</span><span role="columnheader">Tokens</span></div>
          {list.filter((c) => cuts.has(c)).map((c) => (
            <div key={c} role="row">
              <b role="cell">{c}</b><span role="cell">{[...new TextEncoder().encode(c)].join(" ")}</span><em role="cell">{cuts.get(c)!.ids.length}</em>
            </div>
          ))}
        </div>
      ) : <p role="status">Cutting…</p>}
      <p>So the same sentence can cost far more tokens in one language than in another, depending on what the tokenizer was trained on.{own.length ? " These characters are from your own text, each cut on its own; a space in front can change the count." : ""}</p>
    </>
  );
}

type Profile = { vocab_size: number; merges: number; vocabulary: { special: number; byte_level_single_byte_pieces: number } };

export function TokenizerPage({ onOpen, weights, stations }: AttnPageProps & { stations: StationMap }) {
  const t = useText();
  const { j } = t;
  const step = stepById.split;
  const info = useLab((s) => s.info);
  const special = info?.special as Record<string, number> | undefined;
  const { data: profile } = useApi<Profile>("/text/profile");
  const byteOnly = isByteOnly(info) || profile?.merges === 0;
  const { data: w } = useWord(j);
  const tok = j.flow.tokens[j.tokIdx], bytes = bytesOf(tok);
  const shownTexts = (t.mine.length && t.mine.includes(j.tokIdx) ? t.mine : t.origins.map((_, i) => i)).map((i) => j.flow.tokens[i].text);
  const pieces = many(t.mine.length, "token");
  const mates = w && w.scope === "word" && w.to > w.from ? w : null;
  const marks = Object.entries(special ?? {}).sort((a, b) => a[1] - b[1]);
  const v = profile?.vocabulary;
  const adds = v && profile && v.byte_level_single_byte_pieces + profile.merges + v.special === profile.vocab_size;

  return (
    <>
      <div className="fi-picture">
        <WordBar />
        <Chips places={t.mine} extra={j.turns ? ", with the markers" : ""} all={false} mates={mates ? [mates.from, mates.to] : undefined} />
        <Signs texts={shownTexts} byteOnly={byteOnly} />
        <Say>
          {byteOnly
            ? <>Each box is one <b>token</b>: a single byte (usually one letter, space or punctuation mark) with a number of its own.</>
            : <>Each box is one <b>token</b>: a piece of text the model has a number for. A word may be one token or several, depending on the tokenizer.</>}
        </Say>
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open>
          <p>
            {byteOnly
              ? "This model reads one byte at a time instead of joining letters into words. Every ordinary letter, space and punctuation mark is its own token, from a fixed set of 256 bytes."
              : (step.plain as React.ReactNode)}
          </p>
        </Sec>
        <Sec t="In your text">
          <p>
            Your {many(t.wordCount, "word")} became {pieces}.{t.wordCount !== t.mine.length && (byteOnly ? " Each letter, space and mark is its own token." : " Punctuation, line breaks and parts of words count as well.")}
            {t.total > t.mine.length && <> With the markers{t.system ? ", the system message" : ""} and everything else in the chat it is {t.total.toLocaleString()}.</>}
          </p>
          <p>
            {isPart(tok.text) ? "The token you are following is only part of a character" : <>You are following {quotedWord(tok.text)}</>}: {many(bytes.length, "byte")} of text
            ({bytes.slice(0, 12).join(" ")}{bytes.length > 12 ? " …" : ""}) in one token{/^ \S/.test(tok.text) && bytes.length > 1 ? "; the first one, 32, is the space" : ""}.
            {mates && !byteOnly && <> Its word was cut into {many(mates.to - mates.from + 1, "token")}.</>}
          </p>
        </Sec>
        <Sec t="How a word is put together">
          {byteOnly
            ? <p>This model has no merge rules (byte-pair encoding is not used). Every byte stays separate, so there are no joining steps to replay.</p>
            : <Together t={t} />}
        </Sec>
        {!byteOnly && formsOf(tok.text).length > 1 && <Sec t={`Is ${quotedWord(tok.text)} always the same token?`}><SameWord key={tok.text} word={tok.text} /></Sec>}
        <Sec t="Why is spelling hard for a model?">
          {byteOnly
            ? <p>Unlike larger models that bundle letters into longer tokens, this tiny model receives every letter one by one. So it can see the spelling directly, though it needs more tokens to read the same sentence.</p>
            : <Spelling />}
        </Sec>
        <Sec t="Emoji and other scripts"><OtherScripts t={t} /></Sec>
        {marks.length > 0 && (
          <Sec t="Tokens that are never cut">
            <p>This model has {many(marks.length, "special token")}, such as the chat markers. They skip the steps above: each is one token with a number of its own, so the model cannot mistake it for ordinary words.</p>
            <div className="fw-specials">{marks.map(([name, id]) => <span key={name}><code>{name}</code> {id.toLocaleString()}</span>)}</div>
          </Sec>
        )}
        <Sec t="The exact maths">
          {byteOnly ? (
            <p>This model skips byte-pair encoding completely: it uses the 256 raw byte values (0–255) directly, plus any special tokens.</p>
          ) : (
            <>
              <p>{step.maths as React.ReactNode}</p>
              <p>As a rule: while any neighbours <code>(a, b)</code> have a rule, join the pair with the lowest rank everywhere in the stretch.</p>
            </>
          )}
          {profile && v && (
            <p>
              {adds ? <>{v.byte_level_single_byte_pieces.toLocaleString()} single bytes{byteOnly ? "" : <> + {profile.merges.toLocaleString()} rules, each making one new token,</>} + {v.special.toLocaleString()} special tokens = <strong>{profile.vocab_size.toLocaleString()}</strong> tokens in the dictionary.</>
                : <>{byteOnly ? "No merge rules" : `${profile.merges.toLocaleString()} rules`}, and {profile.vocab_size.toLocaleString()} tokens in the dictionary.</>}
            </p>
          )}
        </Sec>
        <StepTail
          partId="tokenizer" onOpen={onOpen} weights={weights}
          mixup={
            byteOnly
              ? <p>Larger models usually group common letter pairs into longer tokens to read faster. This tiny model skips that and reads single bytes directly.</p>
              : <p>Tokens aren’t words or syllables. Nobody chose where to cut; most longer tokens are simply chunks that were frequent in the text the tokenizer was trained on.</p>
          }
          quiz={step.quiz}
          change={<>
            <p>Press a token to replace, hide or delete it. Later parts are out of date until you run it again.</p>
            <div className="fi-change">{stations.split?.()}</div>
            <div className="fi-links"><ToolLink tab="tokens">Explore: Tokens</ToolLink><ToolLink tab="training">Train a tokenizer of your own</ToolLink><PartLink to="prompt" onOpen={onOpen}>Change your words</PartLink></div>
          </>}
        />
      </div>
    </>
  );
}
