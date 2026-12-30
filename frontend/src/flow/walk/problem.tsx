import { useState } from "react";
import { percent } from "../glass/moments";
import { cleanWord, namedWord } from "../glass/partShared";
import { layerName } from "../layerOrder";
import type { Walk, Views } from "./data";
import { fmtSigned } from "./math";
import { saysSomething } from "./plan";
import { AlonePicture3D, LayerPlan3D, NeededPicture3D, type LayerOp } from "./problem3d";
import { TowerControls, TowerPicture } from "./tower3d";
import "./problem.css";

// Exact 1.0 (e.g. single-token attention or starting guess) reads "100%", matching TowerPicture/TowerControls and exact maths.
const share = (w: number) => (w === 1 ? "100%" : percent(w));
const isCustomOrder = (W: Walk) => W.j.flow.layers.slice(1).some((l, s) => l.layer !== s);
const hasNorm1 = (W: Walk) => (W.ins ? W.ins.norm1.enabled !== false : W.has.norm);
const hasNorm2 = (W: Walk) => (W.ins ? W.ins.mlp.norm.enabled !== false : W.has.norm);

function Climb({ W }: { W: Walk }) {
  const to = W.opened.slot;
  const [state, setState] = useState({ slot: 0, to });
  const at = state.to !== to ? to : Math.max(0, Math.min(state.slot, to));
  const setSlot = (next: number) => setState({ slot: next, to });
  const props = { W, from: 0, to, at, onPick: setSlot };

  const customOrder = isCustomOrder(W);
  const norm1On = hasNorm1(W);
  const { i, w, head } = W.opened;
  const piece = W.pieces.find((p) => p.i === i);
  const telling = piece && !piece.special && !piece.reply && saysSomething(piece.label) && w >= 0.12;
  const whyPicked = W.custom
    ? "Chosen by you"
    : !W.has.several
      ? "Single token (middle slot)"
      : telling
        ? `Clearest look at ${W.name(i)} (${share(w)})`
        : i === W.pos
          ? "Middle slot (no strong earlier look)"
          : `Strongest look at ${W.name(i)} (${share(w)})`;

  const opensNext = norm1On
    ? `Level (Norm 1) → Attention · Head ${head}`
    : `Attention · Head ${head}`;
  const atLayerName = layerName(W.j.flow.layers, at);

  return (
    <div className="wp-climb-wrap">
      <div className="wp-target-bar" aria-live="polite">
        <div className="wp-target-chip">
          <small>Asking token</small>
          <b>#{W.pos + 1} {W.me}</b>
        </div>
        <div className="wp-target-chip accent">
          <small>{customOrder ? `Target · Slot ${to + 1} of ${W.layers}` : W.layers === 1 ? "Target · Only layer" : "Target layer"}</small>
          <b>Layer {W.layer} · Head {head}</b>
        </div>
        <div className="wp-target-chip">
          <small>Why this layer</small>
          <span>{whyPicked}</span>
        </div>
        <div className="wp-target-chip">
          <small>Opens next</small>
          <span>{opensNext}</span>
        </div>
      </div>
      {customOrder && (
        <p className="w-note wp-order-note">
          Custom layer order active: slots 1–{W.layers} follow actual execution order, not original layer numbers.
        </p>
      )}
      <TowerPicture {...props} />
      <TowerControls {...props} />
      {at !== to && !W.j.locked && (
        <div className="wp-visit-actions">
          <button
            type="button"
            className="w-quiet"
            onClick={() => W.openLayer(at, W.opened.head)}
          >
            Open {customOrder ? `slot ${at + 1} (Layer ${atLayerName})` : `layer ${atLayerName}`} instead
          </button>
          <button
            type="button"
            className="w-quiet"
            onClick={() => setSlot(to)}
          >
            Jump back to target (Layer {W.layer})
          </button>
        </div>
      )}
    </div>
  );
}

function Alone({ W }: { W: Walk }) {
  const { flow } = W.j;
  const earlier = W.pieces.filter((p) => p.i !== W.pos);
  const start = flow.layers[0].guess;
  const end = flow.top[0];
  return (
    <div className="wp-alone">
      {W.has.several && (
        <div className="wp-before">
          <p className="w-note">Still out of reach</p>
          <p dir="auto">
            {earlier.length ? (
              <>
                {earlier.length > 22 && "… "}
                {earlier
                  .slice(-22)
                  .map((p) => (p.joined ? "" : " ") + p.label)
                  .join("")
                  .trim()}
              </>
            ) : W.has.chat ? (
              "Only turn markers before it"
            ) : (
              "Only special markers before it"
            )}
          </p>
        </div>
      )}
      <AlonePicture3D W={W} />
      <div className="wp-guesses">
        {[start, end].map((t, n) => (
          <div key={n}>
            <span className="w-note">
              {n ? (W.layers === 1 ? "After the layer" : "After all layers") : "If it guessed now"}
            </span>
            <b>{cleanWord(t.text)}</b>
            <span>{share(t.p)}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

function Needed({ W }: { W: Walk }) {
  const [more, expand] = useState(false);
  const earlier = W.pieces.filter((p) => p.i !== W.pos);
  // Even a chat with no visible words can have pieces before the newest one.
  const words = earlier.length
    ? earlier
    : W.j.flow.tokens.slice(0, W.pos).map((t) => ({ i: t.i, label: cleanWord(t.text) }));
  return (
    <div className="wp-needed">
      <NeededPicture3D W={W} />
      <div className="wp-needed-picker">
        <p className="w-note">Which tokens would help {W.me}? (Your picks — not measured attention)</p>
        <div className="wp-words" role="group" aria-label="Choose clues">
          {(more ? words : words.slice(-24)).map(({ i, label }) => (
            <button
              key={i}
              type="button"
              aria-pressed={W.picks.includes(i)}
              onClick={() => W.togglePick(i)}
            >
              {label}
            </button>
          ))}
        </div>
        {words.length > 24 && (
          <button
            type="button"
            className="w-quiet"
            aria-expanded={more}
            onClick={() => expand(!more)}
          >
            {more ? "Show just the last 24" : `Show ${words.length - 24} more`}
          </button>
        )}
        <p className="wp-picks" aria-live="polite">
          {W.picks.length ? (
            <>
              <span className="w-note">Your clues (dashed in 3D)</span>
              {W.picks
                .slice()
                .sort((a, b) => a - b)
                .map((i) => (
                  <b key={i}>{cleanWord(W.j.flow.tokens[i].text)}</b>
                ))}
            </>
          ) : (
            "Tap a token above or in the 3D scene to pick it."
          )}
        </p>
      </div>
    </div>
  );
}

function planHalves(W: Walk): LayerOp[][] {
  const norm1On = hasNorm1(W);
  const norm2On = hasNorm2(W);
  const first: LayerOp[] = [
    ...(norm1On
      ? [{
          name: "Level 1",
          term: "First norm",
          kind: "norm1" as const,
          why: "A few very large numbers could drown out the rest when tokens look for a match. Works on this token’s notes only.",
        }]
      : []),
    {
      name: "Look back",
      term: "Attention",
      kind: "attn",
      crosses: W.has.several,
      why: W.has.several
        ? "Without attention each token would still be on its own. This is the only step inside a layer that reads other tokens’ notes."
        : "Attention reads notes. With only one token it can only read its own — no other tokens exist to connect to.",
    },
    {
      name: "Add 1",
      term: "First addition",
      kind: "add1",
      why: "Attention’s update is added number by number onto the kept notes, so the token doesn’t lose what it started with.",
    },
  ];
  const second: LayerOp[] = [
    ...(norm2On
      ? [{
          name: "Level 2",
          term: "Second norm",
          kind: "norm2" as const,
          why: "Adding can make the numbers large again. Levelling keeps their size from deciding which patterns stand out. Works locally.",
        }]
      : []),
    {
      name: "Think",
      term: "MLP",
      kind: "mlp",
      why: "Gathering brings the clues together. The MLP spots patterns inside that single token’s notes — it never reads other tokens.",
    },
    {
      name: "Add 2",
      term: "Second addition",
      kind: "add2",
      why: "The next layer needs both the clues and what this token made of them. Adding number by number onto the same line keeps both.",
    },
  ];
  return [first, second];
}

function describeAdd(label: string, before: number, update: number, after: number, angleDeg?: number | null) {
  if (update <= 0) {
    return `${label} changes nothing here (length stays ${fmtSigned(before, 3)}).`;
  }
  if (after < before) {
    const dir = angleDeg != null && angleDeg > 90 ? "points partly against the notes" : "partly cancels the notes";
    return `${label} ${dir}. Their length drops from ${fmtSigned(before, 3)} to ${fmtSigned(after, 3)}.`;
  }
  if (after > before) {
    return `${label} adds onto the notes. Their length grows from ${fmtSigned(before, 3)} to ${fmtSigned(after, 3)}.`;
  }
  return `${label} leaves the overall length at ${fmtSigned(after, 3)}.`;
}

function SampleSumRows({
  sample,
  dim,
  which,
}: {
  sample: number[][];
  dim: number;
  which: "add1" | "add2";
}) {
  if (!sample.length) return null;
  const isAdd1 = which === "add1";
  const aLabel = isAdd1 ? "In" : "Mid";
  const bLabel = isAdd1 ? "Update" : "Update";
  const cLabel = isAdd1 ? "Mid" : "Out";
  return (
    <div className="wp-sample-sums" aria-label={`Sample number-by-number sums for ${isAdd1 ? "Add 1" : "Add 2"}`}>
      <p className="wp-sample-head">
        First {sample.length} of {dim.toLocaleString()} numbers (shown rounded; added before rounding)
      </p>
      <div className="wp-sample-grid" role="table">
        <div className="wp-sample-row wp-sample-hdr" role="row">
          <span role="columnheader">Entry</span>
          <span role="columnheader">{aLabel}</span>
          <span role="columnheader" aria-hidden="true">+</span>
          <span role="columnheader">{bLabel}</span>
          <span role="columnheader" aria-hidden="true">=</span>
          <span role="columnheader">{cLabel}</span>
        </div>
        {sample.map((row, idx) => {
          const [pre, dAttn, mid, dMlp, post] = row;
          const a = isAdd1 ? pre : mid;
          const b = isAdd1 ? dAttn : dMlp;
          const res = isAdd1 ? mid : post;
          return (
            <div className="wp-sample-row" role="row" key={idx}>
              <span role="cell" className="wp-sample-idx">#{idx + 1}</span>
              <span role="cell">{fmtSigned(a, 3)}</span>
              <span role="cell" className="wp-sample-op" aria-hidden="true">+</span>
              <span role="cell">{fmtSigned(b, 3)}</span>
              <span role="cell" className="wp-sample-op" aria-hidden="true">=</span>
              <span role="cell" className="wp-sample-res">{fmtSigned(res, 3)}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function Plan({ W }: { W: Walk }) {
  const [chosen, choose] = useState("Attention");
  const halves = planHalves(W);
  const allOps = halves.flat();
  const current = allOps.find((s) => s.term === chosen) ?? allOps[0];
  const stream = W.ins?.stream ?? null;

  const measuredNote = (op: LayerOp) => {
    if (!stream) return null;
    if (op.kind === "attn") {
      if (stream.attn.norm <= 0) return `Attention update is zero at layer ${W.layer}.`;
      return `Layer ${W.layer}: update size ${fmtSigned(stream.attn.norm, 3)}${stream.attn.angle_deg != null ? ` (${fmtSigned(stream.attn.angle_deg, 1)}° from incoming notes)` : ""}.`;
    }
    if (op.kind === "add1") {
      return describeAdd("The attention update", stream.pre.norm, stream.attn.norm, stream.mid.norm, stream.attn.angle_deg);
    }
    if (op.kind === "mlp") {
      if (stream.mlp.norm <= 0) return `MLP update is zero at layer ${W.layer}.`;
      return `Layer ${W.layer}: update size ${fmtSigned(stream.mlp.norm, 3)}${stream.mlp.angle_deg != null ? ` (${fmtSigned(stream.mlp.angle_deg, 1)}° from mid notes)` : ""}.`;
    }
    if (op.kind === "add2") {
      return describeAdd("The MLP update", stream.mid.norm, stream.mlp.norm, stream.post.norm, stream.mlp.angle_deg);
    }
    if (op.kind === "norm1" && W.ins) {
      return `Layer ${W.layer}: length levelled from ${fmtSigned(W.ins.norm1.before, 3)} to ${fmtSigned(W.ins.norm1.after, 3)}.`;
    }
    if (op.kind === "norm2" && W.ins) {
      return `Layer ${W.layer}: length levelled from ${fmtSigned(W.ins.mlp.norm.before, 3)} to ${fmtSigned(W.ins.mlp.norm.after, 3)}.`;
    }
    return null;
  };
  const extra = measuredNote(current);
  const maxNorm = stream
    ? Math.max(stream.pre.norm, stream.attn.norm, stream.mid.norm, stream.mlp.norm, stream.post.norm, 1e-9)
    : 1;

  return (
    <div className="wp-plan">
      <LayerPlan3D W={W} ops={allOps} selected={current.term} onSelect={choose} />

      <div className="wp-ops" role="group" aria-label="Choose a step to see why it matters">
        {halves.map((half, k) => (
          <div className="wp-ops-half" key={k}>
            <span className="wp-ops-head">{k === 0 ? "1 · Cross-token half" : "2 · Local-only half"}</span>
            <div className="wp-ops-row">
              {half.map((s) => (
                <button
                  key={s.term}
                  type="button"
                  aria-pressed={current === s}
                  aria-label={`${s.name}, ${s.term}${s.crosses ? " (reads other tokens)" : ""}`}
                  onClick={() => choose(s.term)}
                >
                  {s.kind === "add1" || s.kind === "add2" ? (
                    <span className="wp-op-plus" aria-hidden="true">+</span>
                  ) : null}
                  <span>{s.name}</span>
                  <small>{s.kind === "attn" ? (W.has.several ? "Crosses" : "Self") : s.kind === "mlp" ? "Local" : s.kind.startsWith("norm") ? "Norm" : "Residual"}</small>
                </button>
              ))}
            </div>
          </div>
        ))}
      </div>

      <div className="wp-explain" aria-live="polite">
        <b>Why {current.name.toLowerCase()}?</b> {current.why}
        {extra && <span className="wp-measured-inline">{extra}</span>}
        {stream && (current.kind === "add1" || current.kind === "add2") && stream.sample?.length > 0 && (
          <SampleSumRows sample={stream.sample} dim={W.dim} which={current.kind} />
        )}
      </div>

      {stream && (
        <div className="wp-stream-wrap" aria-label={`Measured lengths at layer ${W.layer}`}>
          <p className="wp-stream-caption">
            Size of each list at layer {W.layer} — separate lengths, they don’t add up
          </p>
          <div className="wp-stream-strip">
            {[
              { label: "In notes", val: stream.pre.norm, tone: "notes", term: null },
              { label: "Attn update", val: stream.attn.norm, tone: "attn", term: "Attention" },
              { label: "Mid notes", val: stream.mid.norm, tone: "notes", term: "First addition" },
              { label: "MLP update", val: stream.mlp.norm, tone: "mlp", term: "MLP" },
              { label: "Out notes", val: stream.post.norm, tone: "notes", term: "Second addition" },
            ].map((item) => {
              const inner = (
                <>
                  <span className="wp-s-label">{item.label}</span>
                  <span className="wp-s-track">
                    <i
                      className={item.tone}
                      style={{ width: `${item.val <= 0 ? 0 : Math.min(100, (item.val / maxNorm) * 100)}%` }}
                    />
                  </span>
                  <b>{fmtSigned(item.val, 2)}</b>
                </>
              );
              return item.term ? (
                <button
                  key={item.label}
                  type="button"
                  className={`wp-s-cell${current.term === item.term ? " on" : ""}`}
                  onClick={() => choose(item.term!)}
                >
                  {inner}
                </button>
              ) : (
                <div key={item.label} className="wp-s-cell">
                  {inner}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}

function normNote(W: Walk, detail = false) {
  const norm1 = hasNorm1(W);
  const norm2 = hasNorm2(W);
  if (norm1 && norm2)
    return detail
      ? "A norm levels the notes before attention and before the MLP. "
      : "Each reads a levelled copy of the notes. ";
  if (norm1)
    return detail
      ? "A norm levels the notes before attention. "
      : "Attention reads a levelled copy of the notes. ";
  if (norm2)
    return detail
      ? "A norm levels the notes before the MLP. "
      : "The MLP reads a levelled copy of the notes. ";
  return "";
}

function stop(W: Walk) {
  const { i, w } = W.opened;
  const piece = W.pieces.find((p) => p.i === i);
  const telling = piece && !piece.special && !piece.reply && saysSomething(piece.label) && w >= 0.12;
  const slotNote = isCustomOrder(W) ? ` (execution slot ${W.opened.slot + 1})` : "";
  if (!W.has.several)
    return (
      <>
        With only {W.me} to look at, each search gives it all its attention. We’ll open{" "}
        <b>layer {W.layer}</b>{slotNote} to see how a search works.
      </>
    );
  if (W.custom && !W.ins)
    return (
      <>
        We’ll open <b>layer {W.layer}</b>{slotNote} to follow the search you chose.
      </>
    );
  return (
    <>
      {W.has.below ? "Climb from the bottom to " : "Start with "}
      <b>layer {W.layer}</b>{slotNote}.{" "}
      {w > 0 && (
        <>
          One search there gives <b>{share(w)}</b> of its attention to{" "}
          <b>{i === W.pos ? "itself" : W.name(i)}</b>.{" "}
        </>
      )}
      {W.custom
        ? "That’s the search you chose to follow."
        : i === W.pos
          ? "We’ll open it to see how a search works."
          : telling
            ? "That’s the strongest look at one of your key words. That’s why we stop here."
            : "We’ll open it to see how it found that token."}
    </>
  );
}

export const views: Views = {
  alone: {
    term: () => "Before any layer",
    head: (W) =>
      W.has.several
        ? ["Alone,", "it knows almost nothing."]
        : ["One token.", "What can it tell us?"],
    why: (W) => (
      <>
        The notes for <b>{namedWord(W.j.flow.tokens[W.pos].text)}</b> come from the dictionary
        {W.has.learnedPlaces && " and its place in the text"}.
        {!W.has.several
          ? " There are no earlier tokens to help it guess."
          : W.has.learnedPlaces
            ? " At the same place, it gets the same notes whatever comes before it."
            : " It gets the same notes in every text. Nothing in them says what came before."}
      </>
    ),
    what: ({ j: { flow }, layers }) => (
      <>
        If it had to answer now, its top guess would be{" "}
        <b>{namedWord(flow.layers[0].guess.text)}</b> ({share(flow.layers[0].guess.p)}).{" "}
        {layers === 1 ? "After the layer," : "After all the layers,"}{" "}
        {flow.top[0].id === flow.layers[0].guess.id ? "it’s still" : "it’s"}{" "}
        <b>{namedWord(flow.top[0].text)}</b> ({share(flow.top[0].p)}).
      </>
    ),
    next: (W) =>
      W.has.several ? "Where are the missing clues?" : "How can it work on its own notes?",
    value: (W) => share(W.j.flow.layers[0].guess.p),
    picture: Alone,
    exact: ({ j: { flow } }) => (
      <>
        <p>
          We use the model’s usual way of reading an answer, first on the starting notes and then
          on the finished ones.
        </p>
        <p>Chance in percent = probability × 100.</p>
        {[flow.layers[0].guess, flow.top[0]].map((t, i) => (
          <p key={i}>
            {i ? "At the end" : "At the start"}, {namedWord(t.text)} gets {t.p.toPrecision(6)} × 100
            ≈ {Number((100 * t.p).toPrecision(6))}%.
          </p>
        ))}
      </>
    ),
  },
  needed: {
    term: () => "What is needed",
    head: () => ["The clues are in the other tokens.", "Which would you look at?"],
    why: (W) => (
      <>
        {W.me} has to help guess what comes next. But each earlier token still has its own notes,
        and {W.me} can’t read them yet.
      </>
    ),
    what: () =>
      "Pick the tokens you’d want to read first. Your picks appear as dashed blue guesses — later you can compare them with the model’s measured orange attention.",
    next: () => "How can one token read another’s notes?",
    value: (W) => (W.picks.length ? `${W.picks.length} picked` : null),
    picture: Needed,
  },
  plan: {
    term: () => "One layer",
    head: () => ["Look back, then think.", "That’s one layer."],
    why: (W) =>
      W.has.several ? (
        <>{W.me} needs to gather clues before it can see how they fit together.</>
      ) : (
        <>
          Even alone, {W.me} can read its own notes and find patterns in them. The model uses the
          same steps for a whole sentence.
        </>
      ),
    what: (W) => (
      <>
        Looking back is called <b>attention</b>. The part that thinks is called the <b>MLP</b>{" "}
        (multi-layer perceptron), a small network that works on each token by itself.{" "}
        {normNote(W)}Both add to the original list entry by entry.{" "}
        {W.layers === 1 ? (
          "This model has just one layer."
        ) : (
          <>
            Each token goes through <b>{W.layers} layers</b> like this, from the bottom up.
          </>
        )}
      </>
    ),
    next: (W) => (W.layers > 1 ? "What happens on the way up?" : "What does this layer find?"),
    value: (W) => `${W.layers} in all`,
    picture: Plan,
    exact: (W) => (
      <>
        <p>{normNote(W, true)}The original notes stay on the line.</p>
        <p>Notes in between = starting notes + attention’s update (entry by entry).</p>
        <p>Notes out = notes in between + the MLP’s update (entry by entry).</p>
        {W.ins?.stream && (
          <>
            <p>
              Each size shown above is the list’s Euclidean (L2) length: square every entry, add
              them up, and take the square root. Because updates add entry by entry, opposing signs
              cancel — so L2 lengths do not add up, and the result can shrink.
            </p>
            <p>
              Measured at layer {W.layer} — in notes {W.ins.stream.pre.norm.toPrecision(4)};
              attention update {W.ins.stream.attn.norm.toPrecision(4)}
              {W.ins.stream.attn.angle_deg != null
                ? ` (angle between incoming notes and update: ${fmtSigned(W.ins.stream.attn.angle_deg, 1)}°)`
                : ""};
              mid notes {W.ins.stream.mid.norm.toPrecision(4)};
              MLP update {W.ins.stream.mlp.norm.toPrecision(4)}
              {W.ins.stream.mlp.angle_deg != null
                ? ` (angle between mid notes and update: ${fmtSigned(W.ins.stream.mlp.angle_deg, 1)}°)`
                : ""};
              out notes {W.ins.stream.post.norm.toPrecision(4)}.
            </p>
            {W.ins.stream.sample?.length > 0 && (
              <>
                <p>
                  Add 1 sample entries (first {W.ins.stream.sample.length} of {W.dim.toLocaleString()},
                  in + Attn update = mid, rounded to 3 d.p.):{" "}
                  {W.ins.stream.sample
                    .map(([pre, dAttn, mid], idx) => `#${idx + 1}: ${fmtSigned(pre, 3)} + ${fmtSigned(dAttn, 3)} = ${fmtSigned(mid, 3)}`)
                    .join("; ")}.
                </p>
                <p>
                  Add 2 sample entries (first {W.ins.stream.sample.length} of {W.dim.toLocaleString()},
                  mid + MLP update = out, rounded to 3 d.p.):{" "}
                  {W.ins.stream.sample
                    .map(([, , mid, dMlp, post], idx) => `#${idx + 1}: ${fmtSigned(mid, 3)} + ${fmtSigned(dMlp, 3)} = ${fmtSigned(post, 3)}`)
                    .join("; ")}.
                </p>
              </>
            )}
          </>
        )}
        <p>
          Each addition works one number at a time. That’s {W.dim.toLocaleString()} additions twice
          per token, in each layer. Across this run that’s {W.dim.toLocaleString()} × 2 × {W.T} ×{" "}
          {W.layers} = {(W.dim * 2 * W.T * W.layers).toLocaleString()} additions just to update the
          notes.
        </p>
      </>
    ),
  },
  "up-to-here": {
    term: (W) =>
      W.step.id !== "up-to-here"
        ? "The climb"
        : W.has.below
          ? `Layers ${layerName(W.j.flow.layers, 0)} to ${W.layer}`
          : `Layer ${W.layer}`,
    head: (W) => [
      W.layers > 1 ? "Up through the layers." : "Inside one layer.",
      W.has.several ? `What does ${W.me} find?` : "One token can look at itself.",
    ],
    why: (W) =>
      W.layers === 1
        ? "This layer has one chance to add to the notes before the model makes its guess."
        : "Each layer gets the notes the last one left behind. As those notes change, the next layer can look for something different.",
    what: stop,
    next: (W) => `What happens inside layer ${W.layer}?`,
    value: (W) => share(W.opened.w),
    picture: ({ W }) => <Climb W={W} key={W.j.flow.tokens.map((t) => t.id).join(",")} />,
    exact: (W) => (
      <>
        <p>
          Each layer runs {W.j.model.heads === 1 ? "one search" : `${W.j.model.heads} searches`} for{" "}
          {W.me}. Each search is called a head.
        </p>
        {(!W.custom || W.ins) && (
          <p>
            In slot {W.opened.slot + 1} of {W.layers} (layer {W.layer}), head {W.opened.head} gives
            token {W.opened.i + 1} ({W.name(W.opened.i)}) a share of {W.opened.w.toPrecision(6)}.
            Multiply by 100 to get {Number((W.opened.w * 100).toPrecision(6))}%.
          </p>
        )}
        <p>
          Each guess comes from reading the notes just after that layer, as if the model stopped
          there.
        </p>
      </>
    ),
  },
};
