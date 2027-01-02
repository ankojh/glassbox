import { useEffect, useMemo, useState, type CSSProperties } from "react";
import { Info } from "../../components/Info";
import { api, decode, staleDetail } from "../../api";
import { useLab } from "../../store";
import { percent } from "../glass/moments";
import { cleanWord, isBreak, namedWord, quotedWord } from "../glass/partShared";
import { bytesOfPiece, joined, originsOf, tally, wholeText, windowAround } from "../glass/way";
import { chipText, many, Shortened, useBpe, useRow, useText } from "../glass/wayShared";
import { visible } from "../journey/parts";
import { BidiStrip, Slider, Switch, Waiting, WordPicker } from "./kit";
import { Extra, Key, Line } from "./StepFrame";
import type { Walk, Views } from "./data";
import { fmtSigned, groupVector, sharedAbsScale } from "./math";
import { chaptersOf, clearFromShort, saveMode, shortStopsFor } from "./plan";
import { SignedSeries3D } from "./scene";
import "./numbers.css";

import { EmbeddingSlice3D, NotesPicture, SpacePicture, type SpacePick } from "./numbers3d";

const num = (n: number) => n.toLocaleString();
const short = (x: number) => fmtSigned(x, 4);
const chosen = ({ j }: Walk) => j.flow.tokens[j.tokIdx];
const chance = (p: number) => percent(p);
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
        {W?.has?.byteOnly ? (
          <>
            <b>Token</b>: one letter, space or mark (a single byte).
          </>
        ) : (
          <>
            <b>Token</b>: a word, part of a word or punctuation.
          </>
        )}{" "}
        {W.steps?.length > 0 && (typeof location === "undefined" || !location.hash.startsWith("#flow/short")) && (
          <>
            {" "}
            {W.steps.length} steps across {chaptersOf(W.steps).length} chapters show how this guess is made.{" "}
            <a href="#flow/short" className="w-quiet" onClick={() => { clearFromShort(); saveMode("short"); }}>
              Try the short walk ({shortStopsFor(W.has).length} stops) ›
            </a>
          </>
        )}
      </p>
    </div>
  );
}

function TemplateCount({ j }: { j: Walk["j"] }) {
  const c = tally(originsOf(j.flow, j.turns));
  return (
    <p>
      The template wraps {many(j.turns?.length ?? 0, "turn")}.
      {c.frame > 0 && ` ${many(c.frame, "token")} ${c.frame === 1 ? "is a marker or line break" : "are markers and line breaks"}.`}
      {c.system > 0 && ` ${many(c.system, "token")} ${c.system === 1 ? "belongs" : "belong"} to the instructions.`}
    </p>
  );
}

const LAST_TURNS = 3;
function Speakers({ W }: { W: Walk }) {
  const [all, setAll] = useState(false);
  const { turns, flow } = W.j;
  if (!turns) return null;
  const last = turns.at(-1);
  const shown = all ? turns : turns.slice(-LAST_TURNS);
  const cut = turns.length > LAST_TURNS || turns.some((t) => t.content.length > 110);
  return (
    <>
      <div className={"wn-turns" + (all ? "" : " brief")}>
        {shown.length < turns.length && <p className="w-note">{many(turns.length - shown.length, "earlier turn")} above</p>}
        {shown.map((t) => (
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
      </div>
      <Line>
        The app writes who is speaking into the text itself. This pattern is the <b><Info term="chat_template">chat template</Info></b>.
        {last && !last.closed && " The last turn is still open, so the model writes there."}
      </Line>
      <p className="w-note">Markers like <code>&lt;|im_start|&gt;</code> are added by the app and never shown in a chat.</p>
      {cut && (
        <button className="w-quiet wn-whole" aria-expanded={all} onClick={() => setAll(!all)}>
          {all ? "Show less" : "Show the whole text"}
        </button>
      )}
    </>
  );
}

function Trial({ W }: { W: Walk }) {
  const [word, setWord] = useState("");
  const { data, error } = useBpe(word || null);
  const parts = data?.words.flatMap((w) => w.steps[w.steps.length - 1].parts);
  return (
    <div className="wn-trial">
      <label>
        Your word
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
  const selInMine = mine.indexOf(W.j.tokIdx);
  const [winA, winB] =
    !all && mode === "pieces" && selInMine >= 0 && parts.length > limit
      ? windowAround(parts.length, selInMine, limit)
      : [0, all ? parts.length : Math.min(parts.length, limit)];
  return (
    <>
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
        <p className="wn-title" aria-live="polite">
          {label} <span>in your {W.has.chat ? "message" : "text"}</span>
        </p>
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
      </div>
    </div>
    <Line>
      {mode === "words" ? (
        <>Words are easy to read, but no list holds them all. Punctuation doesn’t count as a word.</>
      ) : mode === "letters" ? (
        <>Every character counts, even a space (·). That makes a long list.</>
      ) : (
        <>Each of these pieces is a <b><Info term="token">token</Info></b>. Tap one to follow it through the next steps. A dot (·) marks a space.</>
      )}
    </Line>
    {selInMine < 0 && (
      <p className="w-note">
        You are following token #{W.j.tokIdx + 1}, {W.name(W.j.tokIdx)}. It is a marker the {W.has.chat ? "chat template" : "model"} added, not part of your {W.has.chat ? "message" : "text"}.
      </p>
    )}
    <Extra title="Try a rare word">
      <Trial W={W} />
    </Extra>
    </>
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
      {c.frame + c.system > 0 && <p>{num(c.frame + c.system)} of them are not in the picture: they come from the {W.has.chat ? "chat template and the instructions" : "special markers"}.</p>}
      <p>In the picture, a dot (·) marks a space and ↵ marks a line break.</p>
    </>
  );
}

function Pick({ W, label }: { W: Walk; label?: string }) {
  return W.T > 1 ? (
    <fieldset className="wn-picker-lock" disabled={W.j.locked}>
      <WordPicker
        W={W}
        label={label}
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
    <>
      <div className="wn-ids">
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
                aria-label={`${chipText(flow.tokens[i].text)}, token ${i + 1}, ID ${num(flow.tokens[i].id)}`}
                onClick={() => setTokIdx(i)}
              >
                {chipText(flow.tokens[i].text)}
                <small>{num(flow.tokens[i].id)}</small>
              </button>
            );
          })}
          {b < ids.length && <span className="wn-more">…</span>}
        </div>
        <div className="wn-pair" aria-live="polite">
          <b>{chipText(sel.text)}</b> → <b>{num(sel.id)}</b>
        </div>
      </div>
      <Line>
        The model’s dictionary gives every token a fixed number, its <b><Info term="token_id">token ID</Info></b>.
        {ids.length > 1 && " Tap a token to follow its number."}
        {ids.slice(a, b).some((i) => isBreak(flow.tokens[i].text)) && " “↵” is a line break."}
      </Line>
      {b - a < W.T && <Pick W={W} />}
      {matches.length > 1 && (
        <Key items={[
          { color: "var(--fi-blue-btn)", label: "The token you follow" },
          { color: "var(--fi-spark)", shape: "hollow", label: "The same token again, so the same number" },
        ]} />
      )}
    </>
  );
}

/** What the chips above the picture used to say. */
function IdFacts({ W }: { W: Walk }) {
  const { tokIdx, flow } = W.j, sel = chosen(W);
  const matches = flow.tokens.filter((t) => t.id === sel.id).map((t) => t.i + 1);
  return (
    <>
      <p>
        You follow token #{tokIdx + 1}, {chipText(sel.text)}, with ID {num(sel.id)}.
        {tokIdx !== W.pos && <> The newest token, which asks for the next one, is #{W.pos + 1} {W.me}.</>}
        {matches.length > 1 && <> The same ID is at tokens {formatPieces(matches)}.</>}
      </p>
      <p>
        A space (·) is part of the token, so it counts when looking up the number.{" "}
        {matches.length > 1
          ? `Repeated tokens share the exact same ID (${num(sel.id)}) even at different positions.`
          : "IDs are fixed across the whole dictionary."}
      </p>
    </>
  );
}

function Neighbours({ W }: { W: Walk }) {
  const d = W.space;
  if (!d) return null;
  const near = d.near[0], beside = [...d.beside].sort((a, b) => b.alike - a.alike)[0];
  const group = (label: string, sub: string, rows: typeof d.near) => (
    <div>
      <b>{label}</b>
      <span className="w-note">{sub}</span>
      {rows.length === 0 && <p className="w-note">None in this dictionary range.</p>}
      {rows.map((p) => {
        const v = Math.max(-1, Math.min(1, p.alike));
        return (
          <div key={p.id} className="wn-other">
            <div>
              <span title={chipText(p.text)}>{chipText(p.text)}</span>
              <small>ID {num(p.id)}</small>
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
      <div className="wn-near">
        <p className="wn-title">
          {chipText(d.text)} <span>· ID {num(d.id)}</span>
        </p>
        <div className="wn-compare">
          {group("Next to it in the dictionary", "Closest numbers", d.beside)}
          {group("Most alike", "Closest lists of numbers", d.near)}
        </div>
      </div>
      <Line>
        Longer bars mean more alike (<b><Info term="cosine_similarity">cosine similarity</Info></b>).{" "}
        {near && beside && near.alike > beside.alike ? (
          <>A close number does not make {quotedWord(beside.text)} as similar to {W.name(d.i)} as {quotedWord(near.text)} is.</>
        ) : (
          <>Neighbours in the dictionary rarely share a meaning.</>
        )}
      </Line>
      <Pick W={W} />
    </>
  );
}

function Row({ W }: { W: Walk }) {
  const row = useRow(W.j);
  if (!row) return W.error ? null : <Waiting forWhat="the table row" />;
  const rows = [...(W.space?.beside ?? []), row].sort((a, b) => a.id - b.id);
  return (
    <>
      <div className="wn-row-wrap">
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
        <div className="wn-row-sample">
          <p className="w-note">Its first numbers</p>
          <div className="wn-digits">
            {row.sample.slice(0, 4).map((v, i) => (
              <span key={i}>{short(v)}</span>
            ))}
            {row.dim > 4 && "…"}
          </div>
        </div>
      </div>
      <Line>
        The number picks one row in a big table. That list is the <b><Info term="embedding">embedding</Info></b> of {W.name(W.j.tokIdx)}.
      </Line>
      <p className="w-note">
        Each bar is a few of its {num(row.dim)} numbers, averaged. Up is above zero, down is below.
      </p>
      <p className="w-note">
        Training set these numbers. The model guessed the next token in lots of text, and after each guess every number moved a tiny bit towards a better one.{" "}
        <button type="button" className="w-quiet" onClick={() => useLab.getState().setTab("scratch")}>
          Train your own model ›
        </button>
      </p>
      <Pick W={W} />
      {Boolean(decode(W.j.flow.embeddings.strips)) && (
        <Extra title="See it in 3D, beside your other tokens">
          <EmbeddingSlice3D W={W} />
        </Extra>
      )}
    </>
  );
}

/** Closer to the middle is more alike: the exact similarity, so the picture has no distance that misleads. */
function SpaceMap({ W, pick, setPick }: { W: Walk; pick?: number; setPick: (id: number) => void }) {
  const d = W.space!;
  const [home, ...others] = d.points;
  const near = d.near.slice(0, 4).map((p) => p.id);
  const named = [
    ...others.filter((p) => near.includes(p.id)),
    ...others.filter((p) => p.own && !near.includes(p.id)).slice(0, 4),
  ];
  // A token picked in 3D gets a name here too.
  const extra = others.find((p) => p.id === pick && !named.includes(p));
  if (extra) named.push(extra);
  const low = Math.min(0.5, ...others.map((p) => p.alike));
  const far = (alike: number) => Math.min(1, (1 - alike) / (1 - low));
  const at = (alike: number, turn: number) => ({
    left: 50 + 43 * far(alike) * Math.cos(turn) + "%",
    top: 50 + 42 * far(alike) * Math.sin(turn) + "%",
  });
  // Names go round evenly, near ones between far ones, so that none covers another.
  const nearOnes = named.filter((p) => near.includes(p.id)), farOnes = named.filter((p) => !near.includes(p.id));
  const round = Array.from({ length: Math.max(nearOnes.length, farOnes.length) }, (_, i) => [nearOnes[i], farOnes[i]]).flat().filter(Boolean);
  const turnOf = (i: number) => (2 * Math.PI * (i + (farOnes.length ? 1 : 0.5))) / Math.max(1, round.length);
  return (
    <div className="wn-map" role="group" aria-label={`How alike other tokens are to ${W.name(d.i)}. The middle is most alike.`}>
      {[0.75, 0.5, 0.25].map((v) => <i key={v} className="ring" style={{ width: 86 * far(v) + "%", height: 84 * far(v) + "%" }} />)}
      {others.filter((p) => !named.includes(p)).map((p) => (
        <i key={p.id} className="dot" style={at(p.alike, Math.atan2(p.at[1] - home.at[1], p.at[0] - home.at[0]))} />
      ))}
      <button type="button" className="home" aria-pressed={pick === undefined || pick === home.id} onClick={() => setPick(home.id)}>{chipText(home.text)}</button>
      {round.map((p, i) => (
        <button key={p.id} type="button" className={(near.includes(p.id) ? "near" : "own") + (Math.sin(turnOf(i)) < -0.1 ? " up" : "")} style={at(p.alike, turnOf(i))}
          aria-pressed={p.id === pick} aria-label={`${chipText(p.text)}, ${fmtSigned(p.alike, 2)} alike`} onClick={() => setPick(p.id)}>
          <i /><span>{chipText(p.text)}</span>
        </button>
      ))}
    </div>
  );
}

function Space({ W }: { W: Walk }) {
  const d = W.space;
  const [pick, setPick] = useState<SpacePick>();
  if (!d?.points.length) return null;
  const picked = pick?.i === d.i ? pick.id : undefined;
  const choose = (id: number) => setPick({ i: d.i, id });
  const active = d.points.find((p) => p.id === picked);
  const near = d.near.slice(0, 2).map((p) => quotedWord(p.text));
  return (
    <>
      <SpaceMap W={W} pick={picked} setPick={choose} />
      <Line>
        {active && active !== d.points[0] ? (
          <><b>{chipText(active.text)}</b> is <b>{fmtSigned(active.alike, 3)}</b> alike to {W.name(d.i)}. The same list would score 1.</>
        ) : (
          <>The closer to the middle, the more alike two lists are.{near.length > 0 && <> {near.join(" and ")} {near.length > 1 ? "sit" : "sits"} closest to <b>{W.name(d.i)}</b>.</>} Tap a token to compare it.</>
        )}
      </Line>
      <Pick W={W} label="Map around" />
      <Key items={[
        { color: "var(--fi-spark)", shape: "dot", label: "Most alike in the dictionary" },
        d.points.some((p, i) => i > 0 && p.own) && { color: "var(--fi-blue)", shape: "dot", label: "Other tokens from your text" },
        { color: "var(--fi-line)", shape: "dot", label: "Other dictionary tokens" },
      ]} />
      <Extra title="See it in 3D">
        <SpacePicture W={W} pick={pick} setPick={setPick} />
      </Extra>
    </>
  );
}

/** One token per line with its own list. The newest one is the list the walk follows. */
function Notes({ W }: { W: Walk }) {
  const { flow } = W.j;
  const lists = useMemo(() => {
    const e = decode(flow.embeddings.placed ?? flow.embeddings.strips);
    return e && W.rows.map(({ i }) => groupVector(e.data.subarray(i * e.shape[1], (i + 1) * e.shape[1]), 32).values);
  }, [flow, W.rows]);
  return (
    <>
      <ul className="wn-lists" aria-label="One list of numbers for each token">
        {W.rows.map(({ i, name }, n) => (
          <li key={i} className={i === W.pos ? "me" : ""}>
            <b>{chipText(flow.tokens[i].text)} <small>#{i + 1}</small></b>
            {lists && <BidiStrip values={lists[n]} label={`The list for ${name}`} color={i === W.pos ? "var(--fi-spark)" : "var(--fi-line)"} />}
          </li>
        ))}
      </ul>
      <Line>
        These lists are the tokens’ notes. {W.layers > 0 && "Each layer adds to them. "}The running record is called the <b><Info term="residual_stream">residual stream</Info></b>.
        {W.rows.some(({ i }) => isBreak(flow.tokens[i].text)) && " “↵” is a line break."}
      </Line>
      <Key items={[
        { color: "var(--fi-spark)", label: W.has.several ? "The newest token. Its notes make the next guess, so we follow them" : "The only token. Its notes make the next guess" },
      ]} />
      <Extra title="See it in 3D">
        <NotesPicture W={W} />
      </Extra>
    </>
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
  const isCustomPos = got.meta?.position_source === "live_custom_position" || Boolean(got.meta?.override_present);
  const posTag = isCustomPos ? `${row.position} (custom)` : String(row.position);
  return (
    <>
      <div className="wn-places">
        <SumRows at={i} rows={[
          { label: `${chipText(flow.tokens[tokIdx].text)}`, values: piece, color: "var(--fi-line)" },
          { label: `+ place ${row.position}`, values: place, color: "var(--fi-spark)" },
          { label: "= its notes", values: sum, color: "var(--fi-link)" },
        ]} />
        <p className="wn-sum">
          #{i + 1}: {short(piece[i])} + ({short(place[i])}) ≈ <b>{short(sum[i])}</b>
        </p>
      </div>
      <Line>
        The same token has the same row everywhere, so its place adds a list of its own: the <b>position embedding</b>.
      </Line>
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
      <Extra title="See it in 3D">
        <p className="w-note">Token #{tokIdx + 1} {W.name(tokIdx)} · position index {posTag}</p>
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
      </Extra>
    </>
  );
}

/** Lists under each other on one scale, with the same number marked in each. */
function SumRows({ rows, at }: { rows: { label: string; values: number[]; color: string }[]; at: number }) {
  const scale = sharedAbsScale(rows.map((r) => r.values));
  return (
    <ul className="wn-lists sum" style={{ "--at": (at + 0.3) / Math.max(1, rows[0].values.length) } as CSSProperties}>
      {rows.map((r) => (
        <li key={r.label}>
          <b>{r.label}</b>
          <BidiStrip values={r.values} scale={scale} color={r.color} label={r.label} />
        </li>
      ))}
    </ul>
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
          Row {num(row.id)} ({chipText(row.text)}) starts with {row.sample.map(short).join(", ")}, the raw values before grouping. Each bar in the picture averages a stretch of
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
    lead: true,
    fold: "Why one token at a time?",
    why: (W) =>
      W?.has?.byteOnly
        ? "This model reads one byte at a time: usually one letter, space or punctuation mark. It builds text one token at a time, using each new one to guess the next."
        : "A token is a small piece of text: a word, part of a word, punctuation or a space. The model builds a reply one token at a time, using each new one to guess the next.",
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
    lead: true,
    fold: "Why does the app mark the speaker?",
    why: () => "The model sees one long text. Without the chat bubbles, how can it tell your words from its own?",
    what: ({ j }) => {
      const last = j.turns?.at(-1);
      return (
        <>
          The app marks each turn with the speaker’s name. This pattern is the <b><Info term="chat_template">chat template</Info></b>.{" "}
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
        <TemplateCount j={j} />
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
    head: (W) => (W?.has?.byteOnly ? ["One byte at a time.", "Each letter is its own token."] : ["Small pieces.", "One word can take several."]),
    lead: true,
    fold: "Why not letters or whole words?",
    why: (W) =>
      W?.has?.byteOnly
        ? "This tiny model skips word-joining rules and uses the 256 raw bytes directly. Every letter, space and mark is always one token, though reading a sentence takes more steps."
        : "Spelling out every letter takes a lot of steps. But a list of whole words would miss new names and typos.",
    what: (W) => {
      const c = tally(originsOf(W.j.flow, W.j.turns));
      return W.has.byteOnly ? (
        <>
          This model has no word-joining rules: each ordinary letter, space and punctuation mark is its own <b><Info term="token">token</Info></b> (one byte).{" "}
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
      ) : (
        <>
          A word can stay whole or split into smaller pieces, depending on the tokenizer. Each piece is a <b><Info term="token">token</Info></b>, and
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
    lead: true,
    fold: "Why turn text into numbers?",
    why: (W) => (
      <>
        The model works by adding and multiplying. How could it multiply a piece of text like{" "}
        {namedWord(chosen(W).text)}?
      </>
    ),
    what: (W) => (
      <>
        Each token has a fixed number in the model’s dictionary, its <b><Info term="token_id">token ID</Info></b>. Here{" "}
        <b>{chipText(chosen(W).text)}</b> is always number <b>{num(chosen(W).id)}</b>.
      </>
    ),
    next: (W) => "What does " + num(chosen(W).id) + " tell us about " + W.name(W.j.tokIdx) + "?",
    picture: Ids,
    exact: (W) => (
      <>
        <IdFacts W={W} />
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
    lead: true,
    fold: "Why isn’t one number enough?",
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
    picture: Neighbours,
    exact: (W) => (
      <>
        <IdFacts W={W} />
        <p>
          Bars show exact cosine similarity to {W.name(W.j.tokIdx)} on one scale (−1 left, 0 middle, +1 right). Δ is how far
          away the ID is. Dictionary neighbours rarely share meaning.
        </p>
        <Similarity W={W} />
      </>
    ),
  },
  row: {
    term: () => "Embedding",
    head: (W) => [num(W.dim) + " numbers", "for each token."],
    lead: true,
    fold: "Why a whole list of numbers?",
    why: () =>
      "One ID gives a token an address. A whole list of numbers gives the model room to describe it in many ways at once.",
    what: (W) => (
      <>
        ID <b>{num(chosen(W).id)}</b> picks one row in a table. That list is the <b><Info term="embedding">embedding</Info></b> for{" "}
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
    lead: true,
    fold: "How can a list be a place on a map?",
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
    picture: Space,
    exact: (W) => (
      <>
        <p>In the flat map, the distance from the middle is 1 − cosine similarity. The direction has no meaning.</p>
        <Similarity W={W} />
        {W.space && (
          <p>
            For the 3D map, we give all {many(W.space.points.length, "list")} the same length and centre them. We keep the three directions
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
    lead: true,
    fold: "Why does a token need its place?",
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
        <IdFacts W={W} />
        <p>
          {many(W.T, "token")} × {many(W.dim, "number")} = {many(W.T * W.dim, "addition")}.
        </p>
      </>
    ),
  },
  notes: {
    term: () => "Residual stream",
    head: () => ["Every token carries a list.", "Think of it as its notes."],
    lead: true,
    fold: "What are the notes for?",
    why: (W) => (
      <>
        The model needs somewhere to keep what it learns about {W.has.several ? "each token" : "this token"}.{" "}
        {W.layers > 0 && "Each layer reads the notes and adds to them."} This running record is the{" "}
        <b><Info term="residual_stream">residual stream</Info></b>.
      </>
    ),
    what: (W) => (
      <>
        The model learns to guess what follows each token.{" "}
        {W.has.several ? "Only the newest token still has a blank after it." : "Here there’s just one token."} So we’ll
        follow the notes for the very last token, <b>{namedWord(W.j.last.text)}</b>, to see how the next guess is made.
      </>
    ),
    next: (W) => (W.has.attention ? `What does ${W.last} know right now?` : "Which list makes the guess?"),
    value: (W) => many(W.T, "list"),
    picture: Notes,
    exact: (W) => (
      <>
        <p>
          The picture shows {num(W.rows.length)} of {many(W.T, "token")}. Each bar averages a few neighbouring numbers of a list, and each
          list has its own scale.{W.j.flow.embeddings.placed ? " The learned position is already added." : ""}
        </p>
        <p>Numbers in the notes = tokens × numbers in each list.</p>
        <p>
          {num(W.T)} × {num(W.dim)} = {many(W.T * W.dim, "number")} at the start. The number of entries stays the same as
          the notes change.
        </p>
      </>
    ),
  },
};
