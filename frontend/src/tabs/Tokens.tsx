import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { api } from "../api";
import { useLab } from "../store";
import { Check, Explain, Field, Num } from "../components/ui";
import { Info } from "../components/Info";
import { vis } from "../lib/color";
import { BY_HAND, ownInput, ownText, withOwnText } from "../lib/ownText";
import { isByteOnly } from "../flow/glass/partShared";
import { sendText, useOwnInput, usePromptWait } from "../lib/promptDraft";
import { some, useModelShape } from "../model/shape";
import { tokDisplay } from "../panels/ContextPanel";
import { Fold, Page } from "../shell/Page";
import { openSection } from "../shell/sections";
import { TextSandboxPanel } from "../text/TextSandboxPanel";

function hueFor(i: number) {
  const hues = [210, 30, 140, 280, 0, 180, 60, 320];
  return `hsl(${hues[i % hues.length]} 70% var(--tok-l))`;
}

function Playground() {
  const [text, setText] = useState("Tokenization splits unbelievably long words, emojis 🧪, code like x+=1 and numbers like 1234567.");
  const [toks, setToks] = useState<any[]>([]);
  const modelRevision = useLab((s) => s.modelRevision);
  const theme = useLab((s) => s.theme);
  const wait = usePromptWait();
  useEffect(() => {
    const h = setTimeout(() => api.post("/tokenize", { text }).then((d) => setToks(d.tokens)), 200);
    return () => clearTimeout(h);
  }, [text, modelRevision]);
  return (
    <>
      <p className="faint">Type anything. This does not change your own text. <Info term="tokenizer" /></p>
      <textarea className="input" rows={3} value={text} onChange={(e) => setText(e.target.value)} aria-label="Text to tokenize" />
      <div className="tokens" style={{ ["--tok-l" as any]: theme === "dark" ? "22%" : "88%" }}>
        {toks.map((t, i) => (
          <span key={i} className="tk" style={{ background: hueFor(i) }} title={`#${t.id} · piece ${t.piece}`}>{tokDisplay(t.text)}</span>
        ))}
      </div>
      <div className="row faint">
        <span>{text.length} characters → <b className="num">{toks.length}</b> tokens ({(text.length / Math.max(1, toks.length)).toFixed(2)} chars per token)</span>
        <span className="spacer" />
        <span role="status">{wait}</span>
        <button className="btn sm" disabled={!!wait} onClick={() => void sendText("/context", { op: "append_text", text }).catch(() => {})}>Append to context</button>
      </div>
      <div className="scroll-x">
        <div className="row num small" style={{ gap: 4, flexWrap: "wrap" }}>
          {toks.map((t, i) => <span key={i} className="chip-tok">{t.id}</span>)}
        </div>
      </div>
    </>
  );
}

function BpeReplay() {
  const [text, setText] = useState("unbelievably");
  const [data, setData] = useState<any>(null);
  const [step, setStep] = useState<Record<number, number>>({});
  useEffect(() => {
    const h = setTimeout(() => api.post("/bpe", { text }).then((d) => { setData(d); setStep({}); }), 200);
    return () => clearTimeout(h);
  }, [text]);
  return (
    <>
      <p className="faint">Byte-pair encoding, step by step <Info term="bpe" />{data ? ` · ${data.n_merges.toLocaleString()} learned merge rules` : ""}</p>
      <div className="row">
        <input className="input" style={{ flex: 1 }} value={text} onChange={(e) => setText(e.target.value)} aria-label="Word to replay" />
        <span className="faint">merge rules <Info term="merge_rule" /></span>
      </div>
      {data?.words.map((w: any, wi: number) => {
        const k = step[wi] ?? w.steps.length - 1;
        const s = w.steps[k];
        return (
          <div key={wi} className="col" style={{ gap: 6 }}>
            <div className="row">
              <span className="chip-tok">{w.word}</span>
              <input type="range" min={0} max={w.steps.length - 1} value={k} onChange={(e) => setStep({ ...step, [wi]: +e.target.value })} aria-label="Merge step" style={{ flex: 1, accentColor: "var(--accent)" }} />
              <span className="faint num">step {k}/{w.steps.length - 1}</span>
            </div>
            <div className="row" style={{ gap: 3 }}>
              {s.parts.map((p: string, i: number) => <span key={i} className="chip-tok" style={{ background: "var(--accent-soft)" }}>{p}</span>)}
              {s.merged && <span className="faint">merged “{s.merged.join("”+“")}” (rule #{s.rank})</span>}
              {k === 0 && <span className="faint">start: one symbol per byte</span>}
            </div>
          </div>
        );
      })}
      <Explain title="How BPE works">
        <p>Start with single bytes. Look at every adjacent pair and merge the one whose rule was learned earliest (the lowest rank). Repeat until no rule applies. The ranks come from how often pairs appeared in the tokenizer's training data, which is why English words merge into whole tokens and rare strings stay fragmented.</p>
      </Explain>
    </>
  );
}

function Vocab() {
  const [q, setQ] = useState("");
  const [start, setStart] = useState(0);
  const [res, setRes] = useState<any[]>([]);
  const wait = usePromptWait();
  const { vocab } = useModelShape();
  const specials = useLab((s) => s.info?.special);
  const special = Object.values(specials ?? {}).map(Number).sort((a, b) => a - b);
  const modelRevision = useLab((s) => s.modelRevision);
  useEffect(() => setStart(0), [modelRevision]);
  useEffect(() => {
    const h = setTimeout(() => {
      const p = q ? api.get("/vocab", { q, limit: 80 }) : api.get("/vocab", { start, limit: 80 });
      p.then((d) => setRes(d.tokens));
    }, 180);
    return () => clearTimeout(h);
  }, [q, start, modelRevision]);
  return (
    <>
      <p className="faint">Vocabulary <Info term="vocabulary" /> · {some(vocab, "tokens")} · click one to append it to the context</p>
      <p className="faint" role="status">{wait}</p>
      <div className="row">
        <input className="input" placeholder="search text or #id" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search vocabulary" style={{ flex: 1 }} />
        {!q && (
          <>
            <button className="btn sm" onClick={() => setStart(Math.max(0, start - 80))}>←</button>
            <span className="faint num">ids {start}–{vocab === null ? start + 79 : Math.min(start + 80, vocab) - 1}</span>
            <button className="btn sm" disabled={vocab !== null && start + 80 >= vocab} onClick={() => setStart(start + 80)}>→</button>
          </>
        )}
      </div>
      <div className="row" style={{ gap: 4 }}>
        {res.map((t) => (
          <button key={t.id} className="btn sm" style={{ fontFamily: "var(--mono)" }} title={`#${t.id} · piece ${t.piece}`} disabled={!!wait}
            onClick={() => void sendText("/context", { op: "insert", ids: [t.id] }).catch(() => {})}>
            {vis(t.text)} <span className="faint">{t.id}</span>
          </button>
        ))}
      </div>
      <p className="faint">
        {special.length > 0
          ? <>This model has {special.length} special {special.length === 1 ? "token" : "tokens"} <Info term="special_tokens" />, {special.length === 1 ? `id ${special[0]}` : `ids ${special[0]} to ${special[special.length - 1]}`}.</>
          : <>This model has no special tokens <Info term="special_tokens" />.</>}{" "}
        When a tokenizer learns merges, lower ids were merged earlier, so they tend to be more common strings.
      </p>
    </>
  );
}

function Template() {
  const state = useLab((s) => s.state)!;
  const info = useLab((s) => s.info);
  const wait = usePromptWait();
  const send = (template: any) => void sendText("/compose", (now) => ({ ...ownInput(now).compose, template })).catch(() => {});
  const [t, setT] = useState<any>(state.compose.template ?? info?.template ?? {});
  useEffect(() => setT(state.compose.template ?? info?.template ?? {}), [info]);
  const upd = (k: string, v: any) => setT({ ...t, [k]: v });
  const show = (s: string) => (s ?? "").replace(/\n/g, "\\n");
  const parse = (s: string) => s.replace(/\\n/g, "\n");
  return (
    <>
      <p className="faint">Chat template <Info term="chat_template" /> · the exact string format the model was fine-tuned on</p>
      <div className="grid3">
        <Field label="message start" info="special_tokens"><input className="input mono" value={show(t.start)} onChange={(e) => upd("start", parse(e.target.value))} /></Field>
        <Field label="message end"><input className="input mono" value={show(t.end)} onChange={(e) => upd("end", parse(e.target.value))} /></Field>
        <Field label="after role" info="role"><input className="input mono" value={show(t.after_role)} onChange={(e) => upd("after_role", parse(e.target.value))} /></Field>
        <Field label="after end"><input className="input mono" value={show(t.after_end)} onChange={(e) => upd("after_end", parse(e.target.value))} /></Field>
      </div>
      <Field label="default system message (used when none is given)"><input className="input" value={t.default_system ?? ""} onChange={(e) => upd("default_system", e.target.value)} /></Field>
      <Check label="add the assistant header at the end (generation prompt)" checked={!!t.generation_prompt} onChange={(v) => upd("generation_prompt", v)} />
      <div className="row">
        <button className="btn primary" disabled={!!wait} onClick={() => send(t)}>Apply template</button>
        <button className="btn" disabled={!!wait} onClick={() => { setT(info?.template); send(info?.template); }}>Restore original</button>
        <span className="faint" role="status">{wait}</span>
      </div>
      <Explain title="Try breaking it">
        <p>Change <code>&lt;|im_start|&gt;</code> to something else, or turn off the generation prompt, and generate. The model was only ever shown conversations in this exact format. Without the familiar markers it falls back to plain text continuation, and it may never produce <code>&lt;|im_end|&gt;</code> to stop.</p>
      </Explain>
    </>
  );
}

function Positions() {
  const state = useLab((s) => s.state)!;
  const act = useLab((s) => s.act);
  const { rope, positions } = useModelShape();
  const [off, setOff] = useState(state.pos_offset);
  // A learned table has a fixed number of rows, so the last token still has to land on one.
  const furthest = rope || positions === null ? null : Math.max(0, positions - Math.max(1, state.tokens.length));
  const offFits = Number.isFinite(off) && (furthest === null || (Number.isInteger(off) && off >= 0 && off <= furthest));
  const [hideFrom, setHideFrom] = useState(0);
  const [hideTo, setHideTo] = useState(5);
  return (
    <>
      <p className="faint">Bulk context edits <Info term="position" /> · positions and attention masking for many tokens at once</p>
      <div className="row">
        <span className="label-row"><span className="label">Shift every position by</span><Info term="custom_position" /></span>
        <Num value={off} onChange={setOff} label="Position offset" {...(furthest === null ? {} : { min: 0, max: furthest })} />
        <button className="btn sm" disabled={!offFits} onClick={() => act("/context", { op: "pos_offset", offset: off })}>Apply</button>
        <button className="btn sm ghost" onClick={() => act("/context", { op: "reset_pos" })}>Reset custom positions</button>
      </div>
      {furthest !== null ? (
        <p className="faint" data-testid="position-limit">This model learned one vector for each of its {positions!.toLocaleString()} positions, so with the text you have now you can shift by 0 to {furthest.toLocaleString()}. Each position has its own vector, so even a small shift changes what the model reads.</p>
      ) : <p className="faint">With RoPE <Info term="rope" /> only distances between tokens should matter, so a uniform shift barely changes the output. Try a shift of 5000 and see whether that holds.</p>}
      <div className="row">
        <span className="label-row"><span className="label">Hide tokens</span><Info term="hide_token" /></span>
        <Num value={hideFrom} onChange={setHideFrom} label="from" />
        <span className="faint">to</span>
        <Num value={hideTo} onChange={setHideTo} label="to" />
        <button className="btn sm" onClick={() => act("/context", { op: "hide", indices: Array.from({ length: Math.max(0, hideTo - hideFrom) }, (_, i) => hideFrom + i), hidden: true })}>Hide</button>
        <button className="btn sm ghost" onClick={() => act("/context", { op: "hide", indices: state.tokens.map((t) => t.i), hidden: false })}>Unhide all</button>
      </div>
      <p className="faint">A hidden token stays in the text, but every attention head is masked from seeing it. Hiding the system prompt is a quick way to test what it was doing.</p>
      <button type="button" className="btn ghost sm" onClick={() => openSection("token-numbers")}>See every token’s position and state</button>
    </>
  );
}

/** Every token the model reads, with nothing left out. */
function AllTokens() {
  const state = useLab((s) => s.state)!;
  return (
    <div className="scroll-x" style={{ maxHeight: 280, overflowY: "auto" }}>
      <table className="t">
        <thead><tr><th>#</th><th>token <Info term="token" /></th><th>id <Info term="token_id" /></th><th>position <Info term="position" /></th><th>source</th><th>state</th></tr></thead>
        <tbody>
          {state.tokens.map((t) => (
            <tr key={t.uid}>
              <td className="num">{t.i}</td>
              <td><span className="chip-tok">{tokDisplay(t.text)}</span></td>
              <td className="num">{t.id}</td>
              <td className="num" style={{ color: t.custom_pos ? "var(--accent)" : undefined }}>{t.pos}</td>
              <td>{t.src}</td>
              <td>{t.hidden ? "hidden " : ""}{t.cached ? (t.stale ? "stale" : "cached") : "pending"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Where it costs a beginner something that the model reads tokens. */
function WhyTokens() {
  const info = useLab((s) => s.info);
  if (isByteOnly(info)) {
    return (
      <>
        <p>This model uses single bytes instead of joining letters into words. Every ordinary letter, space and punctuation mark is its own token, and each has an ID number.</p>
        <p>Like spelling out a sentence one letter at a time. The model can see every letter directly, so counting letters or spelling is simpler — though any sentence takes many more tokens than in a larger model.</p>
        <p>Larger models usually group common letter pairs with byte-pair encoding (BPE) so they read faster with fewer tokens.</p>
      </>
    );
  }
  return (
    <>
      <p>A token can be a word, part of a word, punctuation or a space, and each has an ID number. The tokenizer decides where to cut, often with byte-pair encoding (BPE).</p>
      <p>Like cutting a sentence into building bricks. The model only ever reads and writes those bricks.</p>
      <p>The model receives a list of token IDs like the ones above, not the text itself. A common word may be one token or several, depending on the tokenizer. Spaces can affect the split: a leading space is often part of the token (shown as <code>Ġ</code> in the raw piece), so " cat" and "cat" can become different tokens.</p>
      <p>This explains classic failures: counting letters in a word, spelling backwards and arithmetic on long numbers all need details inside a token, which the model is not given one by one. A tokenizer that uses single bytes does not have this problem, but needs many more tokens.</p>
    </>
  );
}

/** More than this never fits in the first rows. */
const FIRST = 40;

/** The reader's own text on top, and what the tokenizer makes of it below. */
function Cut() {
  const theme = useLab((s) => s.theme);
  const { text, tokens: own, around, byHand } = useOwnInput();
  const list = useRef<HTMLOListElement>(null), toggle = useRef<HTMLButtonElement>(null);
  const [all, setAll] = useState(false), [cutOff, setCutOff] = useState(false);
  useEffect(() => setAll(false), [text]);
  // The first rows are all that is drawn until the reader asks for the rest, so the button below stays on a phone's screen.
  useLayoutEffect(() => {
    const el = list.current;
    if (!el || all) return;
    const look = () => setCutOff(own.length > FIRST || el.scrollHeight > el.clientHeight + 1);
    look();
    const resized = new ResizeObserver(look);
    resized.observe(el);
    return () => resized.disconnect();
  }, [own, all]);
  if (!own.length) return <p className="empty">There is no text to cut yet. Press the button below and type some.</p>;
  return (
    <figure className="cut" style={{ ["--tok-l" as any]: theme === "dark" ? "22%" : "88%" }}>
      <p className="cut-text">{text}</p>
      {byHand && <p className="faint">{BY_HAND}</p>}
      <p className="cut-arrow"><span aria-hidden="true">↓</span> cut into <b>{own.length} {own.length === 1 ? "token" : "tokens"}</b></p>
      <ol ref={list} id="cut-tokens" className={`cut-tokens${all ? "" : " first-rows"}`}>
        {(all ? own : own.slice(0, FIRST)).map((t, i) => (
          <li key={t.uid} style={{ background: hueFor(i) }}><span>{vis(t.text)}</span><small className="num">{t.id}</small></li>
        ))}
      </ol>
      {(all || cutOff) && (
        <button ref={toggle} type="button" className="link-btn cut-all" aria-expanded={all} aria-controls="cut-tokens"
          onClick={() => { setAll(!all); if (all) requestAnimationFrame(() => toggle.current?.scrollIntoView({ block: "nearest" })); }}>
          {all ? "Show only the first tokens" : `Show all ${own.length.toLocaleString()} tokens`}
        </button>
      )}
      <figcaption className="faint">
        Each number is the token’s ID, which is all the model gets. A dot (·) is a space.{" "}
        {own.some((t) => t.text.includes("\uFFFD")) && "A � is only a part of a character: an emoji can take several tokens. "}
        {around > 0 && <button type="button" className="link-btn" onClick={() => openSection("chat-format")}>{around} more {around === 1 ? "token" : "tokens"} mark who is speaking</button>}
      </figcaption>
    </figure>
  );
}

/** The next thing to do. The text is typed right here, so the result shows in the picture above. */
function TypeYourOwn() {
  const now = useOwnInput().compose;
  const wait = usePromptWait();
  const [text, setText] = useState<string | null>(null);
  const start = useRef<HTMLButtonElement>(null), box = useRef<HTMLTextAreaElement>(null), wasOpen = useRef(false);
  const open = text !== null;
  useEffect(() => {
    if (open) { box.current?.focus(); box.current?.select(); }
    else if (wasOpen.current) start.current?.focus();
    wasOpen.current = open;
  }, [open]);
  if (text === null) return <button ref={start} type="button" className="btn primary" onClick={() => setText(ownText(now))}>Type your own text</button>;
  const cut = async () => {
    if (!text.trim()) return;
    try {
      const sent = await sendText("/compose", (state) => withOwnText(ownInput(state).compose, text));
      // Words typed while it was on its way stay, to be sent next.
      if (sent) setText((typed) => (typed === text ? null : typed));
    } catch { /* The reason shows at the top of the page, and the words stay here. */ }
  };
  return (
    <form className="cut-own" onSubmit={(e) => { e.preventDefault(); void cut(); }}>
      <textarea ref={box} className="input" rows={2} value={text} aria-label="Your own text" onChange={(e) => setText(e.target.value)} />
      <div className="row">
        <button type="submit" className="btn primary" disabled={!!wait || !text.trim()}>Cut it into tokens</button>
        <button type="button" className="btn ghost" onClick={() => setText(null)}>Cancel</button>
        <span className="faint" role="status">{wait}</span>
      </div>
    </form>
  );
}

export function Tokens() {
  return (
    <Page
      tab="tokens"
      info="token"
      sentence="Before the model reads your text, it is cut into small parts called tokens, and each one gets a number."
      picture={<Cut />}
      next={<TypeYourOwn />}
    >
      <Fold id="why-tokens" hint="why tokens matter"><WhyTokens /></Fold>
      <Fold id="try-text" hint="tokenizer playground"><Playground /></Fold>
      <Fold id="token-edits" hint="positions and attention mask"><Positions /></Fold>
      <Fold id="bpe" hint="byte-pair encoding (BPE)"><BpeReplay /></Fold>
      <Fold id="chat-format" hint="chat template"><Template /></Fold>
      <Fold id="vocabulary" hint="vocabulary"><Vocab /></Fold>
      <Fold id="token-numbers" hint="number, ID, position, source and state"><AllTokens /></Fold>
      <Fold id="text-tracks" hint="tokenizer tracks & reversible sandbox">
        <p className="faint">raw → rendered → normalized → pre-tokenized → UTF-8 → merges → IDs → decoded <Info term="tokenizer" /></p>
        <TextSandboxPanel />
      </Fold>
    </Page>
  );
}
