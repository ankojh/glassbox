import { useEffect, useState } from "react";
import { api } from "../api";
import { useLab } from "../store";
import { Card, Check, Explain, Field, Num, TabHead } from "../components/ui";
import { Info } from "../components/Info";
import { vis } from "../lib/color";
import { some, useModelShape } from "../model/shape";
import { tokDisplay } from "../panels/ContextPanel";
import { TextSandboxPanel } from "../text/TextSandboxPanel";

function hueFor(i: number) {
  const hues = [210, 30, 140, 280, 0, 180, 60, 320];
  return `hsl(${hues[i % hues.length]} 70% var(--tok-l, 88%))`;
}

function Playground() {
  const [text, setText] = useState("Tokenization splits unbelievably long words, emojis 🧪, code like x+=1 and numbers like 1234567.");
  const [toks, setToks] = useState<any[]>([]);
  const modelRevision = useLab((s) => s.modelRevision);
  const theme = useLab((s) => s.theme);
  const act = useLab((s) => s.act);
  useEffect(() => {
    const h = setTimeout(() => api.post("/tokenize", { text }).then((d) => setToks(d.tokens)), 200);
    return () => clearTimeout(h);
  }, [text, modelRevision]);
  return (
    <Card title="Tokenizer playground" info="tokenizer" hint="type anything">
      <textarea className="input" rows={3} value={text} onChange={(e) => setText(e.target.value)} aria-label="Text to tokenize" />
      <div className="tokens" style={{ ["--tok-l" as any]: theme === "dark" ? "28%" : "88%" }}>
        {toks.map((t, i) => (
          <span key={i} className="tk" style={{ background: hueFor(i) }} title={`#${t.id} · piece ${t.piece}`}>{tokDisplay(t.text)}</span>
        ))}
      </div>
      <div className="row faint">
        <span>{text.length} characters → <b className="num">{toks.length}</b> tokens ({(text.length / Math.max(1, toks.length)).toFixed(2)} chars per token)</span>
        <span className="spacer" />
        <button className="btn sm" onClick={() => act("/context", { op: "append_text", text })}>Append to context</button>
      </div>
      <div className="scroll-x">
        <div className="row num small" style={{ gap: 4, flexWrap: "wrap" }}>
          {toks.map((t, i) => <span key={i} className="chip-tok">{t.id}</span>)}
        </div>
      </div>
      <Explain title="Why tokens matter">
        <p>The model receives a list of token IDs like the ones above, not the text itself. A common word may be one token or several, depending on the tokenizer. Spaces can affect the split: a leading space is often part of the token (shown as <code>Ġ</code> in the raw piece), so " cat" and "cat" can become different tokens.</p>
        <p>This explains classic failures: counting letters in a word, spelling backwards and arithmetic on long numbers all need details inside a token, which the model is not given one by one. A tokenizer that uses single bytes does not have this problem, but needs many more tokens.</p>
      </Explain>
    </Card>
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
    <Card title="Byte-pair encoding, step by step" info="bpe" hint={data ? `${data.n_merges.toLocaleString()} learned merge rules` : ""}>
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
    </Card>
  );
}

function Vocab() {
  const [q, setQ] = useState("");
  const [start, setStart] = useState(0);
  const [res, setRes] = useState<any[]>([]);
  const act = useLab((s) => s.act);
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
    <Card title="Vocabulary" info="vocabulary" hint={`${some(vocab, "tokens")} · click one to append it to the context`}>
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
          <button key={t.id} className="btn sm" style={{ fontFamily: "var(--mono)" }} title={`#${t.id} · piece ${t.piece}`}
            onClick={() => act("/context", { op: "insert", ids: [t.id] })}>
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
    </Card>
  );
}

function Template() {
  const state = useLab((s) => s.state)!;
  const info = useLab((s) => s.info);
  const act = useLab((s) => s.act);
  const [t, setT] = useState<any>(state.compose.template ?? info?.template ?? {});
  useEffect(() => setT(state.compose.template ?? info?.template ?? {}), [info]);
  const upd = (k: string, v: any) => setT({ ...t, [k]: v });
  const show = (s: string) => (s ?? "").replace(/\n/g, "\\n");
  const parse = (s: string) => s.replace(/\\n/g, "\n");
  return (
    <Card title="Chat template" info="chat_template" hint="the exact string format the model was fine-tuned on">
      <div className="grid3">
        <Field label="message start" info="special_tokens"><input className="input mono" value={show(t.start)} onChange={(e) => upd("start", parse(e.target.value))} /></Field>
        <Field label="message end"><input className="input mono" value={show(t.end)} onChange={(e) => upd("end", parse(e.target.value))} /></Field>
        <Field label="after role" info="role"><input className="input mono" value={show(t.after_role)} onChange={(e) => upd("after_role", parse(e.target.value))} /></Field>
        <Field label="after end"><input className="input mono" value={show(t.after_end)} onChange={(e) => upd("after_end", parse(e.target.value))} /></Field>
      </div>
      <Field label="default system message (used when none is given)"><input className="input" value={t.default_system ?? ""} onChange={(e) => upd("default_system", e.target.value)} /></Field>
      <Check label="add the assistant header at the end (generation prompt)" checked={!!t.generation_prompt} onChange={(v) => upd("generation_prompt", v)} />
      <div className="row">
        <button className="btn primary" onClick={() => act("/compose", { ...state.compose, template: t })}>Apply template</button>
        <button className="btn" onClick={() => { setT(info?.template); act("/compose", { ...state.compose, template: info?.template }); }}>Restore original</button>
      </div>
      <Explain title="Try breaking it">
        <p>Change <code>&lt;|im_start|&gt;</code> to something else, or turn off the generation prompt, and generate. The model was only ever shown conversations in this exact format. Without the familiar markers it falls back to plain text continuation, and it may never produce <code>&lt;|im_end|&gt;</code> to stop.</p>
      </Explain>
    </Card>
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
    <Card title="Bulk context edits" info="position" hint="positions and attention masking for many tokens at once">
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
    </Card>
  );
}

export function Tokens() {
  return (
    <>
      <TabHead
        title="Tokens"
        info="token"
        sub="See your text cut into tokens. A token can be a word, part of a word, punctuation or a space, and each has an ID number. The tokenizer decides where to cut, often with byte-pair encoding (BPE). You can also edit the chat format, and move or hide tokens."
        analogy="Like cutting a sentence into building bricks. The model only ever reads and writes those bricks."
      />
      <div className="grid2">
        <Playground />
        <BpeReplay />
      </div>
      <Card title="Tokenizer tracks & reversible sandbox" info="tokenizer" hint="raw → rendered → normalized → pre-tokenized → UTF-8 → merges → IDs → decoded">
        <TextSandboxPanel />
      </Card>
      <div className="grid2">
        <Template />
        <Vocab />
      </div>
      <Positions />
    </>
  );
}
