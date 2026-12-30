import { useEffect, useState } from "react";
import { api, decode, staleDetail } from "../../api";
import { percent } from "../glass/moments";
import { cleanWord, namedWord, quotedWord } from "../glass/partShared";
import { bytesOfPiece, joined, originsOf, tally, wholeText, windowAround } from "../glass/way";
import { chipText, many, Shortened, useBpe, useRow, useText } from "../glass/wayShared";
import { visible } from "../journey/parts";
import { BidiStrip, Slider, Switch, Waiting, WordPicker } from "./kit";
import type { Walk, Views } from "./data";
import { fmtSigned } from "./math";
import { SignedSeries3D } from "./scene";
import "./numbers.css";

import { EmbeddingSlice3D, NotesPicture, SpacePicture } from "./numbers3d";

const num = (n: number) => n.toLocaleString();
const short = (x: number) => fmtSigned(x, 4);
const chosen = ({ j }: Walk) => j.flow.tokens[j.tokIdx];
const chance = (p: number) => (p > 0 && p < 0.01 ? Number((100 * p).toPrecision(2)) + "%" : percent(p));
const formatPieces = (pieces: number[], max = 6) => {
  const labels = pieces.map((n) => `#${n}`);
  return labels.length <= max ? labels.join(", ") : `${labels.slice(0, max).join(", ")}, … (+${labels.length - max} more)`;
};

const tail = (text: string, max: number) => {
  const all = Array.from(text);
  return all.length > max ? "…" + all.slice(-max).join("") : text;
};

/** The text ends in an empty slot, and the slot opens into the tokens that could fill it. */
function Job({ W }: { W: Walk }) {
  const [draft, setDraft] = useState<string | null>(null);
  const { flow } = W.j;
  const top = flow.top.slice(0, 5);
  const prompt = W.prompt || joined(flow.tokens);
  // The slot follows the last token, so generated text stands between it and the prompt. Plain text runs straight on;
  // a chat reply is a new turn. Without a prompt, the tokens above already hold everything.
  const reply = W.prompt && W.j.written ? joined(flow.tokens.slice(-W.j.written)) : "";
  return (
    <div className="w-job">
      {draft !== null ? (
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (!draft.trim() || W.acts.busy) return;
            W.write(draft);
            setDraft(null);
          }}
        >
          <textarea
            autoFocus
            aria-label="Your text"
            rows={3}
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Escape") {
                e.stopPropagation();
                setDraft(null);
              }
            }}
          />
          <div>
            <button type="button" className="w-quiet" onClick={() => setDraft(null)}>
              Cancel
            </button>
            <button className="w-button" disabled={W.acts.busy || !draft.trim()}>
              Try this text
            </button>
          </div>
        </form>
      ) : (
        <>
          <div className="w-job-label">
            Your text
            <button className="w-quiet" disabled={W.acts.busy} onClick={() => setDraft(W.prompt)}>
              Write your own
            </button>
          </div>
          <div className="w-job-now">
            <p className="w-job-text" dir="auto">
              {tail(prompt, reply ? 60 : 100)}
              {reply && <span className="w-job-reply">{(W.has.chat ? "\n" : "") + tail(reply, 60)}</span>}{" "}
              <span className="w-job-gap" role="img" aria-label="next token goes here">
                next token
              </span>
            </p>
          </div>
        </>
      )}
      <div className={"w-job-next" + (draft === null ? " joined" : "")}>
        <div className="w-job-label">
          {W.j.written ? "Next in the reply" : "What could come next?"}
          <span>Chance</span>
        </div>
        <ol>
          {top.map((t) => (
            <li key={t.id}>
              <b>{cleanWord(t.text)}</b>
              <div>
                <span>
                  <i style={{ width: t.p * 100 + "%" }} />
                </span>
                <strong>{chance(t.p)}</strong>
              </div>
            </li>
          ))}
        </ol>
        <p className="w-job-yet">Only chances. The slot is still empty.</p>
      </div>
      <p className="w-job-token">
        <b>Token</b>: a word, part of a word or punctuation.
      </p>
    </div>
  );
}

function Speakers({ W }: { W: Walk }) {
  const [all, setAll] = useState(false);
  const { turns, flow } = W.j;
  if (!turns) return null;
  const cut = turns.some((t) => t.content.length > 260);
  const c = tally(originsOf(flow, turns));
  return (
    <div className="wn-turns">
      <div className="wn-badges">
        <span className="wn-badge on">Template wraps {many(turns.length, "turn")}</span>
        {c.frame > 0 && <span className="wn-badge">{num(c.frame)} marker &amp; break tokens</span>}
        {c.system > 0 && <span className="wn-badge">{num(c.system)} instruction tokens</span>}
      </div>
      {turns.map((t) => (
        <div key={t.from} className={t.closed ? "" : "open"}>
          <div>
            {flow.tokens[t.from] && <code>{visible(flow.tokens[t.from].text)}</code>}
            <b>{t.role}</b>
            <span>
              {t.role === "user"
                ? "you"
                : t.role === "system"
                  ? "instructions"
                  : t.role === "assistant"
                    ? "the model"
                    : null}
            </span>
          </div>
          <p dir="auto">
            {!all && t.content.length > 260 ? <Shortened text={t.content} /> : t.content}
            {!t.closed && (
              <em>
                {t.content ? " … still open" : "The next token goes here"}
                <i />
              </em>
            )}
          </p>
          {t.closed && flow.tokens[t.to] && <code>{visible(flow.tokens[t.to].text)}</code>}
        </div>
      ))}
      {cut && (
        <button className="w-quiet" aria-expanded={all} onClick={() => setAll(!all)}>
          {all ? "Show less" : "Show the whole text"}
        </button>
      )}
    </div>
  );
}

function Trial({ W }: { W: Walk }) {
  const [word, setWord] = useState("");
  const { data, error } = useBpe(word || null);
  const parts = data?.words.flatMap((w) => w.steps[w.steps.length - 1].parts);
  return (
    <div className="wn-trial">
      <label>
        Try a rare word
        <input
          value={word}
          maxLength={40}
          disabled={W.j.locked}
          placeholder="e.g. bioluminescence"
          onChange={(e) => setWord(e.target.value)}
        />
      </label>
      {word && (
        <div className="wn-chips" role="status">
          {parts ? (
            <>
              {parts.map((piece, i) => {
                const bytes = bytesOfPiece(piece);
                const text = bytes && wholeText(bytes);
                return <span key={i}>{text == null ? "part of a character" : visible(text)}</span>;
              })}
              <small>{many(parts.length, "token")}</small>
            </>
          ) : error ? (
            "Couldn’t split this word."
          ) : (
            "Splitting…"
          )}
        </div>
      )}
    </div>
  );
}

function Pieces({ W }: { W: Walk }) {
  const { mine, words, wordCount } = useText();
  const [mode, setMode] = useState<"letters" | "words" | "pieces">("pieces");
  const [all, setAll] = useState(false);
  const origins = originsOf(W.j.flow, W.j.turns);
  const c = tally(origins);
  const tokens = mine.map((i) => W.j.flow.tokens[i]);
  const parts =
    mode === "letters"
      ? Array.from(joined(tokens), visible)
      : mode === "words"
        ? words.filter((w) => w.pick !== null).map((w) => w.text)
        : tokens.map((t) => chipText(t.text));
  const label =
    mode === "letters"
      ? many(parts.length, "character")
      : mode === "words"
        ? many(wordCount, "word")
        : many(parts.length, "token");
  const limit = mode === "letters" ? 60 : 16;
  const hiddenTotal = c.frame + c.system;
  const selInMine = mine.indexOf(W.j.tokIdx);
  const [winA, winB] =
    !all && mode === "pieces" && selInMine >= 0 && parts.length > limit
      ? windowAround(parts.length, selInMine, limit)
      : [0, all ? parts.length : Math.min(parts.length, limit)];
  const hiddenBadge =
    c.system > 0 ? `+ ${num(hiddenTotal)} template/system` : `+ ${num(hiddenTotal)} template/special`;
  return (
    <div className="wn-pieces">
      <Switch
        label="How to divide your text"
        value={mode}
        onChange={setMode}
        options={[
          { value: "letters", label: "Letters" },
          { value: "words", label: "Words" },
          { value: "pieces", label: "Tokens" },
        ]}
      />
      <div>
        <div className="wn-badges">
          <p className="wn-title" aria-live="polite">
            {label} <span>in your {W.has.chat ? "message" : "text"}</span>
          </p>
          {hiddenTotal > 0 && <span className="wn-badge">{hiddenBadge}</span>}
          {selInMine < 0 && (
            <span className="wn-badge on">
              Inspecting #{W.j.tokIdx + 1} {W.name(W.j.tokIdx)} (template/special)
            </span>
          )}
        </div>
        <div className={"wn-chips " + mode}>
          {winA > 0 && <span className="wn-more">…</span>}
          {parts.slice(winA, winB).map((text, offset) => {
            const i = winA + offset;
            const tokI = mode === "pieces" ? mine[i] : undefined;
            const isSel = tokI !== undefined && tokI === W.j.tokIdx;
            if (mode === "pieces" && tokI !== undefined) {
              return (
                <button
                  key={tokI}
                  type="button"
                  disabled={W.j.locked}
                  aria-pressed={isSel}
                  className={isSel ? "picked" : undefined}
                  onClick={() => W.j.setTokIdx(tokI)}
                >
                  {text}
                </button>
              );
            }
            return (
              <span key={i} className={mode === "words" && !/[\p{L}\p{N}]/u.test(text) ? "sign" : ""}>
                {text}
              </span>
            );
          })}
          {winB < parts.length && <span className="wn-more">…</span>}
          {parts.length > limit && (
            <button className="w-quiet" aria-expanded={all} onClick={() => setAll(!all)}>
              {all ? "Show less" : "Show all"}
            </button>
          )}
        </div>
        <p className="w-note">
          {mode === "words"
            ? "Punctuation doesn’t count as a word."
            : mode === "letters"
              ? "Every character counts, even a space (·)."
              : "Tap a token to track it into IDs and embeddings. A dot (·) marks a space. A line break looks like ↵."}
        </p>
      </div>
      <Trial W={W} />
    </div>
  );
}

function Breakdown({ W }: { W: Walk }) {
  const c = tally(originsOf(W.j.flow, W.j.turns));
  const parts = [
    [c.you, "from you"],
    [c.text, "in the text"],
    [c.system, "in the instructions"],
    [c.frame, W.has.chat ? "for names, markers and line breaks" : "special markers"],
    [c.model, "in the reply"],
  ] as const;
  return (
    <>
      {parts
        .filter(([n]) => n)
        .map(([n, title]) => (
          <p key={title}>
            {num(n)} {title}
          </p>
        ))}
      <p>
        {parts
          .filter(([n]) => n)
          .map(([n]) => num(n))
          .join(" + ")}{" "}
        = {many(W.T, "token")} in all.
      </p>
    </>
  );
}

function Pick({ W }: { W: Walk }) {
  return W.T > 1 ? (
    <fieldset className="wn-picker-lock" disabled={W.j.locked}>
      <WordPicker
        W={W}
        selected={W.j.tokIdx}
        onPick={(i) => {
          if (!W.j.locked) W.j.setTokIdx(i);
        }}
      />
    </fieldset>
  ) : null;
}

function Ids({ W }: { W: Walk }) {
  const { mine } = useText();
  const { tokIdx, flow, locked, setTokIdx } = W.j;
  const own = mine.includes(tokIdx);
  const ids = own ? mine : flow.tokens.map((t) => t.i);
  const [a, b] = windowAround(ids.length, Math.max(0, ids.indexOf(tokIdx)), 12);
  const sel = chosen(W);
  const matches = flow.tokens.filter((t) => t.id === sel.id).map((t) => t.i + 1);
  return (
    <div className="wn-ids">
      <div className="wn-badges">
        <span className="wn-badge on">Inspecting #{tokIdx + 1} · ID {num(sel.id)}</span>
        {tokIdx !== W.pos && <span className="wn-badge ask">Asking token: #{W.pos + 1} {W.me}</span>}
        {matches.length > 1 && (
          <span className="wn-badge">Same ID at tokens {formatPieces(matches)}</span>
        )}
      </div>
      <p className="w-note">{ids.length > 1 ? "Choose a token to follow its number" : "Your token and its number"}</p>
      <div className="wn-chips">
        {a > 0 && <span className="wn-more">…</span>}
        {ids.slice(a, b).map((i) => {
          const sameId = flow.tokens[i].id === sel.id && i !== tokIdx;
          return (
            <button
              key={i}
              disabled={locked}
              className={sameId ? "same-id" : undefined}
              aria-pressed={i === tokIdx}
              onClick={() => setTokIdx(i)}
            >
              {chipText(flow.tokens[i].text)}
              <small>
                #{i + 1} · {num(flow.tokens[i].id)}
              </small>
            </button>
          );
        })}
        {b < ids.length && <span className="wn-more">…</span>}
      </div>
      <div className="wn-pair" aria-live="polite">
        <b>{chipText(sel.text)}</b> → <b>{num(sel.id)}</b>
      </div>
      <p className="w-note">
        A space (·) is part of the token, so it counts when looking up the number.{" "}
        {matches.length > 1
          ? `Repeated tokens share the exact same ID (${num(sel.id)}) even at different positions.`
          : "IDs are fixed across the whole dictionary."}
      </p>
      {b - a < W.T && <Pick W={W} />}
    </div>
  );
}

function Neighbours({ W }: { W: Walk }) {
  const d = W.space;
  if (!d) return null;
  const matches = W.j.flow.tokens.filter((t) => t.id === d.id).map((t) => t.i + 1);
  const group = (label: string, sub: string, rows: typeof d.near) => (
    <div>
      <b>{label}</b>
      <span className="w-note">{sub}</span>
      {rows.length === 0 && <p className="w-note">None in this dictionary range.</p>}
      {rows.map((p) => {
        const delta = p.id - d.id;
        const v = Math.max(-1, Math.min(1, p.alike));
        return (
          <div key={p.id} className="wn-other">
            <div>
              <span>{chipText(p.text)}</span>
              <small>
                ID {num(p.id)} (Δ{delta >= 0 ? `+${delta}` : `−${Math.abs(delta)}`})
              </small>
            </div>
            <div>
              <i>
                <i
                  style={{
                    width: Math.abs(v) * 50 + "%",
                    left: Math.min(1, 1 + v) * 50 + "%",
                  }}
                />
              </i>
              <span>{fmtSigned(p.alike, 2)}</span>
            </div>
          </div>
        );
      })}
    </div>
  );
  return (
    <>
      <div className="wn-badges">
        <p className="wn-title">
          {chipText(d.text)} <span>· ID {num(d.id)}</span>
        </p>
        {d.i !== W.pos && <span className="wn-badge ask">Asking token: #{W.pos + 1} {W.me}</span>}
        {matches.length > 1 && <span className="wn-badge">Same ID at tokens {formatPieces(matches)}</span>}
      </div>
      <div className="wn-compare">
        {group("Nearby IDs", "Adjacent dictionary numbers", d.beside)}
        {group("Similar embeddings", "Closest real vectors", d.near)}
      </div>
      <p className="w-note">
        Bars show exact cosine similarity to {W.name(d.i)} on one scale (−1 left, 0 middle, +1 right). Dictionary neighbours rarely share meaning.
      </p>
      <Pick W={W} />
    </>
  );
}

function Row({ W }: { W: Walk }) {
  const row = useRow(W.j);
  if (!row) return W.error ? null : <Waiting forWhat="the table row" />;
  const rows = [...(W.space?.beside ?? []), row].sort((a, b) => a.id - b.id);
  const hasEmbeddings = Boolean(decode(W.j.flow.embeddings.strips));
  return (
    <div className="wn-row-wrap">
      {hasEmbeddings ? (
        <EmbeddingSlice3D W={W} />
      ) : (
        <div className="wn-table">
          <div className="w-note">
            <span>ID</span>
            <span>Token</span>
            <span>{num(row.dim)} numbers</span>
          </div>
          {rows.map((r) => (
            <div key={r.id} className={r === row ? "wn-out" : ""}>
              <span>{num(r.id)}</span>
              <b>{chipText(r.text)}</b>
              {r === row ? (
                <BidiStrip
                  values={row.strip}
                  label={"Averages across the row for " + W.name(W.j.tokIdx)}
                  color="var(--fi-link)"
                />
              ) : (
                <span aria-hidden="true" className="wn-rule" />
              )}
            </div>
          ))}
        </div>
      )}
      <div className="wn-row-sample">
        <p className="w-note">
          ID <b>{num(row.id)}</b> ({chipText(row.text)}) starts with (raw values before grouping):
        </p>
        <div className="wn-digits">
          {row.sample.slice(0, 4).map((v, i) => (
            <span key={i}>{short(v)}</span>
          ))}
          {row.dim > 4 && "…"}
        </div>
      </div>
      <Pick W={W} />
    </div>
  );
}

type PlaceRow = {
  position: number;
  token_id: number;
  token_index: number;
  token_values: { value: number }[];
  position_values: { value: number }[];
  combined_values: { value: number }[];
};

type PlaceTokenMeta = {
  index: number;
  position: number;
  position_source?: string;
  override_present?: boolean;
};

function Places({ W }: { W: Walk }) {
  const { flow, tokIdx, locked } = W.j;
  const [got, setGot] = useState<{ flow: typeof flow; i: number; row: PlaceRow | null; meta: PlaceTokenMeta | null }>();
  const [k, setK] = useState(0);
  useEffect(() => {
    if (locked) return;
    let live = true;
    api
      .post<{ embeddings: PlaceRow; tokens?: PlaceTokenMeta[]; session_revision: number }>(
        "/positions/table",
        { token: tokIdx },
        { version: flow.version },
      )
      .then(({ embeddings: row, tokens, session_revision }) => {
        if (live) {
          const valid =
            session_revision === flow.version.revision &&
            row?.token_id === flow.tokens[tokIdx].id &&
            row.token_index === tokIdx;
          const meta = valid ? tokens?.find((t) => t.index === tokIdx) ?? null : null;
          setGot({ flow, i: tokIdx, row: valid ? row : null, meta });
        }
      })
      .catch((e) => {
        if (live && !staleDetail(e)) setGot({ flow, i: tokIdx, row: null, meta: null });
      });
    return () => {
      live = false;
    };
  }, [flow, tokIdx, locked]);
  if (got?.flow !== flow || got.i !== tokIdx) {
    return locked ? (
      <p className="w-note" role="status">
        Rerun your change to load the position addition for this token.
      </p>
    ) : (
      <Waiting forWhat="the list for this token" />
    );
  }
  const row = got.row;
  if (!row) return <p role="status">Couldn’t load the numbers for this token.</p>;
  const piece = row.token_values.map((x) => x.value);
  const place = row.position_values.map((x) => x.value);
  const sum = row.combined_values.map((x) => x.value);
  const i = Math.min(k, sum.length - 1);
  const matches = flow.tokens.filter((t) => t.id === row.token_id).map((t) => t.i + 1);
  const isCustomPos = got.meta?.position_source === "live_custom_position" || Boolean(got.meta?.override_present);
  const posTag = isCustomPos ? `${row.position} (custom)` : String(row.position);
  return (
    <div className="wn-places">
      <div className="wn-badges">
        <p className="wn-title">
          #{tokIdx + 1} {W.name(tokIdx)} <span>· position index {posTag}</span>
        </p>
        {tokIdx !== W.pos && <span className="wn-badge ask">Asking token: #{W.pos + 1} {W.me}</span>}
        {matches.length > 1 && (
          <span className="wn-badge">ID {num(row.token_id)} repeats at tokens {formatPieces(matches)}</span>
        )}
      </div>
      <SignedSeries3D
        label={`Position addition for token #${tokIdx + 1} ${W.name(tokIdx)}, position index ${posTag}`}
        selected={i}
        onSelect={setK}
        maxCols={24}
        unit="embedding"
        rows={[
          { label: "Token row", values: piece },
          { label: `+ Pos index ${row.position}`, values: place },
          { label: "= Sum", values: sum },
        ]}
        note={`Same token ID (${num(row.token_id)}) always has the same Token row. Token #${tokIdx + 1} uses position index ${posTag}. Token numbers start at 1. The model normally counts from 0.${sum.length < W.dim ? ` Showing the first ${sum.length} of ${num(W.dim)} exact numbers.` : ""}`}
      />
      <p className="wn-sum">
        #{i + 1}: {short(piece[i])} + ({short(place[i])}) ≈ <b>{short(sum[i])}</b>
      </p>
      <fieldset className="wn-picker-lock" disabled={locked}>
        <Slider
          label={"Number in the list"}
          value={i}
          max={Math.max(0, sum.length - 1)}
          onChange={setK}
          format={(n) => n + 1 + (sum.length < W.dim ? " of the first " : " of ") + sum.length}
        />
      </fieldset>
      <Pick W={W} />
    </div>
  );
}

function RowNumbers({ W }: { W: Walk }) {
  const row = useRow(W.j);
  return (
    <>
      <p>Table size = tokens × numbers per token.</p>
      <p>
        {num(W.vocab)} × {num(W.dim)} = {num(W.vocab * W.dim)} numbers to learn.
      </p>
      {row && (
        <p>
          Row {num(row.id)} starts with {row.sample.map(short).join(", ")}. Each bar in the picture averages a stretch of
          this row. Positive values go up, negative ones down.
        </p>
      )}
    </>
  );
}

function Similarity({ W }: { W: Walk }) {
  const row = useRow(W.j);
  const own = W.j.flow.tokens[W.j.tokIdx]?.text.trim().toLowerCase();
  const other =
    row?.neighbors.find((n) => W.space?.near.some((p) => p.text === n.text)) ??
    row?.neighbors.find((n) => n.text.trim().toLowerCase() !== own) ??
    row?.neighbors[0];
  return (
    <>
      <p>
        How alike are two lists? Multiply matching numbers and add the products. Divide by the lengths of both lists. This
        measures how closely they point in the same direction, called <b>cosine similarity</b>.
      </p>
      {row && other && (
        <p>
          For {W.name(W.j.tokIdx)} and {quotedWord(other.text)}, {short(other.dot)} ÷ ({short(row.norm)} ×{" "}
          {short(other.norm)}) ≈ {short(other.sim)}.
        </p>
      )}
      <p>The picture skips repeated spellings and some endings so you can see more kinds of tokens.</p>
    </>
  );
}

export const views: Views = {
  job: {
    term: () => "The task",
    head: () => ["One job.", "Guess the next token."],
    fold: "Why one token at a time?",
    why: () =>
      "A token is a small piece of text: a word, part of a word, punctuation or a space. The model builds a reply one token at a time, using each new one to guess the next.",
    what: ({ j: { flow } }) => (
      <>
        The model gives <b>{namedWord(flow.top[0].text)}</b> the highest chance, <b>{chance(flow.top[0].p)}</b>. Follow
        your text from the first letter to see where that number comes from.
      </>
    ),
    next: (W) => (W.has.chat ? "How does it know who is speaking?" : "How does text go in?"),
    value: (W) => chance(W.j.flow.top[0].p),
    picture: Job,
    exact: ({ j: { flow }, vocab }) => (
      <>
        <p>Chance in percent = probability × 100.</p>
        <p>
          For {namedWord(flow.top[0].text)}, {flow.top[0].p.toPrecision(5)} × 100 ≈{" "}
          {Number((100 * flow.top[0].p).toPrecision(5))}%.
        </p>
        <p>These are the model’s chances across {num(vocab)} possible tokens, before your sampling settings.</p>
      </>
    ),
  },
  speakers: {
    term: () => "Chat template",
    head: () => ["Who is speaking?", "The app marks it in the text."],
    why: () => "The model sees one long text. Without the chat bubbles, how can it tell your words from its own?",
    what: ({ j }) => {
      const last = j.turns?.at(-1);
      return (
        <>
          The app marks each turn with the speaker’s name. This pattern is the <b>chat template</b>.{" "}
          {last?.closed ? (
            "The last turn already has an end marker, so it’s complete."
          ) : (
            <>
              The <b>{last?.role}</b> turn has no end marker yet. That’s the cue to{" "}
              {last?.content ? "keep writing" : "begin the reply"}.
            </>
          )}
        </>
      );
    },
    next: () => "How is this long text broken up?",
    value: ({ j }) => j.turns && many(j.turns.length, "turn"),
    picture: Speakers,
    exact: ({ j }) => (
      <>
        <p>
          {many(j.turns?.length ?? 0, "start marker")} and {many(j.turns?.filter((t) => t.closed).length ?? 0, "end marker")}.
          Here’s the full text, with ↵ for each line break.
        </p>
        <p className="wn-full">{joined(j.flow.tokens).replaceAll("\n", "↵\n")}</p>
      </>
    ),
  },
  pieces: {
    term: () => "Tokens",
    head: () => ["Small pieces.", "One word can take several."],
    why: () => "Spelling out every letter takes a lot of steps. But a list of whole words would miss new names and typos.",
    what: (W) => {
      const c = tally(originsOf(W.j.flow, W.j.turns));
      return (
        <>
          A word can stay whole or split into smaller pieces, depending on the tokenizer. Each piece is a <b>token</b>, and
          punctuation counts too. Many tokenizers learn where to split with byte-pair encoding, or <b>BPE</b>.{" "}
          {W.has.chat ? (
            <>
              Of the <b>{num(W.T)}</b> tokens in this chat, <b>{num(c.you)}</b> come from you. The rest include the marks
              around each turn.
            </>
          ) : (
            <>
              The model reads <b>{many(W.T, "token")}</b> in all.
            </>
          )}
        </>
      );
    },
    next: () => "How do you calculate with a piece of text?",
    value: (W) => many(W.T, "token"),
    picture: Pieces,
    exact: (W) => <Breakdown W={W} />,
  },
  ids: {
    term: () => "Token IDs",
    head: () => ["A number for each token.", "Now we can look it up."],
    why: (W) => (
      <>
        The model works by adding and multiplying. How could it multiply a piece of text like{" "}
        {namedWord(chosen(W).text)}?
      </>
    ),
    what: (W) => (
      <>
        Each token has a fixed number in the model’s dictionary, its <b>token ID</b>. Here{" "}
        <b>{chipText(chosen(W).text)}</b> is always number <b>{num(chosen(W).id)}</b>.
      </>
    ),
    next: (W) => "What does " + num(chosen(W).id) + " tell us about " + W.name(W.j.tokIdx) + "?",
    value: (W) => num(chosen(W).id),
    picture: Ids,
    exact: (W) => (
      <>
        <p>
          Each of the {num(W.vocab)} dictionary entries has a number from 0 to {num(W.vocab - 1)}.
        </p>
        <p>
          In reading order, {many(W.T, "token")} → {many(W.T, "number")}.
        </p>
        <p>{W.j.flow.tokens.map((t) => t.id).join(" · ")}</p>
      </>
    ),
  },
  "only-a-place": {
    term: () => "Why IDs fall short",
    head: () => ["It’s just a place", "in a dictionary."],
    why: (W) => {
      const d = W.space;
      const neighbours = d?.beside.filter((p) => Math.abs(p.id - d.id) === 1) ?? [];
      return (
        <>
          If closeness in number meant closeness in meaning, {W.name(W.j.tokIdx)} would be most like{" "}
          {neighbours.length ? neighbours.map((p) => quotedWord(p.text)).join(" and ") : "the entries next to it"}.
          Dictionary order makes no such promise.
        </>
      );
    },
    what: (W) => (
      <>
        Words can be alike in many ways. We need numbers that can put tokens used in similar ways close together.
        {W.space?.near[0] && (
          <>
            {" "}
            Compare the bars for the nearby IDs with the one for <b>{quotedWord(W.space.near[0].text)}</b>.
          </>
        )}
      </>
    ),
    next: () => "What kind of numbers would do that?",
    value: (W) => (W.space?.near[0] ? quotedWord(W.space.near[0].text) : null),
    picture: Neighbours,
    exact: (W) => <Similarity W={W} />,
  },
  row: {
    term: () => "Embedding",
    head: (W) => [num(W.dim) + " numbers", "for each token."],
    why: () =>
      "One ID gives a token an address. A whole list of numbers gives the model room to describe it in many ways at once.",
    what: (W) => (
      <>
        ID <b>{num(chosen(W).id)}</b> picks one row in a table. That list is the <b>embedding</b> for{" "}
        {W.name(W.j.tokIdx)}. Training set these numbers, nudging them a little after each guess to fit its text better. They stay fixed while the model writes.
      </>
    ),
    next: () => "How can a list of numbers mean anything?",
    value: (W) => many(W.dim, "number"),
    picture: Row,
    exact: (W) => <RowNumbers W={W} />,
  },
  space: {
    term: () => "Meaning as a place",
    head: () => ["A map of tokens.", "Similar lists sit close together."],
    why: (W) => (
      <>
        Two numbers can mark a place on a map. With <b>{num(W.dim)}</b> numbers the map has more directions, but we can
        still measure how close two tokens are.
      </>
    ),
    what: (W) =>
      W.space && (
        <>
          {W.space.near.length > 0 && (
            <>
              Among the neighbours of <b>{W.name(W.j.tokIdx)}</b>{" "}
              {W.space.near.length > 1 ? "are" : "is"}{" "}
              {W.space.near
                .slice(0, 2)
                .map((p) => quotedWord(p.text))
                .join(" and ")}
              .{" "}
            </>
          )}
          Squeezing this map into three directions keeps <b>{percent(W.space.kept)}</b> of the variation. Treat distances
          here as a rough guide.
        </>
      ),
    next: (W) =>
      W.has.learnedPlaces
        ? "How does the model keep track of order?"
        : W.has.several
          ? "And the other tokens?"
          : "Where does this list go?",
    value: (W) => (W.space ? percent(W.space.kept) + " kept" : null),
    picture: ({ W }) => <SpacePicture W={W} />,
    exact: (W) => (
      <>
        <Similarity W={W} />
        {W.space && (
          <p>
            We give all {many(W.space.points.length, "list")} the same length and centre them. We keep the three directions
            with the most spread. This is principal component analysis (PCA). Spread kept ÷ total spread ≈{" "}
            {short(W.space.kept)}.
          </p>
        )}
      </>
    ),
  },
  places: {
    term: () => "Learned positions",
    head: () => ["Order matters.", "Each place adds a list of its own."],
    why: (W) => (
      <>Move {W.name(W.j.tokIdx)} to another place and its row stays the same. How can the model tell where it stands?</>
    ),
    what: (W) => (
      <>
        This model keeps a second table, with <b>{many(W.dim, "number")}</b> for each position index (often starting at
        0, or custom). It adds that row to the token’s row, number by number. This extra list is a{" "}
        <b>position embedding</b>.
      </>
    ),
    next: () => "Where does the sum go?",
    value: (W) => many(W.T, "place"),
    picture: Places,
    exact: (W) => (
      <>
        <p>Starting list = row for the ID + row for the model’s position index. Position indexes can start at 0 or use custom values, so token #1 is often position index 0. Move the slider to see the addition for one number at a time.</p>
        <p>
          {many(W.T, "token")} × {many(W.dim, "number")} = {many(W.T * W.dim, "addition")}.
        </p>
      </>
    ),
  },
  notes: {
    term: () => "Residual stream",
    head: () => ["Every token carries a list.", "Think of it as its notes."],
    why: (W) => (
      <>
        The model needs somewhere to keep what it learns about {W.has.several ? "each token" : "this token"}.{" "}
        {W.layers > 0 && "Each layer reads the notes and adds to them."} This running record is the{" "}
        <b>residual stream</b>.
      </>
    ),
    what: (W) => (
      <>
        The model learns to guess what follows each token.{" "}
        {W.has.several ? "Only the newest token still has a blank after it." : "Here there’s just one token."} So we’ll
        follow the notes for the very last token, <b>{namedWord(W.j.last.text)}</b>, to see how the next guess is made.
      </>
    ),
    next: (W) => (W.has.attention ? "What does " + W.me + " know right now?" : "Which list makes the guess?"),
    value: (W) => many(W.T, "list"),
    picture: ({ W }) => <NotesPicture W={W} />,
    exact: (W) => (
      <>
        <p>Numbers in the notes = tokens × numbers in each list.</p>
        <p>
          {num(W.T)} × {num(W.dim)} = {many(W.T * W.dim, "number")} at the start. The number of entries stays the same as
          the notes change.
        </p>
      </>
    ),
  },
};
