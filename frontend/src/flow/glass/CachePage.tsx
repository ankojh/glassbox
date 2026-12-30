import React from "react";
import { cacheWarning, stepFor } from "../journey/steps";
import type { CacheData } from "../journey/data";
import { many } from "./wayShared";
import { PartLink, Say, Sec, StepTail, ToolLink, useAttention, useDetail, wordPlaces } from "./attnShared";
import { size } from "./out";
import { Finished, nameOf, type OutPageProps } from "./outShared";
import { quotedWord } from "./partShared";

export function CachePage({ onOpen, weights }: OutPageProps) {
  const { j, d, arch } = useAttention();
  const { data } = useDetail<CacheData>("/cache", {});
  const step = stepFor("memory", j), T = j.flow.tokens.length, c = j.preview.chosen;
  // With a warning, one new token is not enough for an exact answer, so nothing here may say so.
  const warning = cacheWarning(j), ahead = j.flow.cache_warning === "ahead", next = c ? nameOf(c.text) : "the new token";
  const heads = Number(arch?.n_heads ?? d?.dims.heads ?? 0), kv = Number(arch?.n_kv_heads ?? d?.dims.kv_heads ?? 0), dh = Number(arch?.d_head ?? d?.dims.head_dim ?? 0);
  const room = Number(arch?.effective_context_limit ?? arch?.max_position_embeddings ?? 0);
  // Counted in the real store: its layers, its sets and its bytes, not what they ought to be.
  const kept = data?.slots.length ?? 0, layers = data?.k_norm?.shape[0] ?? j.nLayers, sets = data?.k_norm?.shape[1] ?? kv;
  const numbers = 2 * sets * dh * layers, bytes = kept && data?.bytes ? data.bytes / kept : null;
  // The reader’s own words stand for all the tokens; the rest are counted.
  // As many of the last ones as a phone can name in full.
  const last5 = wordPlaces(j).slice(-5).map((i) => j.flow.tokens[i]);
  let room5 = 20 - Math.min(10, nameOf(c?.text ?? "new").length);
  const shown = last5.reverse().filter((t, i) => (room5 -= Math.max(3, nameOf(t.text).length)) >= 0 || i === 0).reverse(), before = T - shown.length;
  // Ten more words, with the work saved and without.
  const ten = 10, without = Array.from({ length: ten }, (_, i) => T + 1 + i).reduce((a, b) => a + b, 0);

  return (
    <>
      <div className="fi-picture">
        <Finished j={j} />
        <div className="fo-cache" role="img" aria-label={`${kept} sets of keys and values are kept. ${warning ?? `Only ${next} has to be worked out next.`}`}>
          {before > 0 && <span className="more">{before.toLocaleString()} others</span>}
          {shown.map((t, i) => <span key={i} className={ahead ? "new" : undefined}><b>{nameOf(t.text)}</b><i>K{ahead && "?"}</i><i>V{ahead && "?"}</i></span>)}
          <span className="new"><b>{c ? nameOf(c.text) : "new"}</b><i>?</i><i>?</i></span>
        </div>
        {warning ? (
          <div className="fi-eq" data-testid="cache-work" aria-label={`${T + 1} tokens to work out for an exact answer`}>
            <span>{(T + 1).toLocaleString()}<small>tokens to work out for an exact answer</small></span>
          </div>
        ) : (
          <div className="fi-eq" data-testid="cache-work" aria-label={`1 token to work out next instead of ${T + 1}`}>
            <span>1<small>token to work out</small></span>
            <span className="fi-eq-res"><u>not</u><span>{(T + 1).toLocaleString()}<small>the whole text again</small></span></span>
          </div>
        )}
        <Say>K and V are the key and the value of each token: the lists other tokens look at. {warning ?? "Every layer keeps them, so in the next round only the new token goes through the model."}</Say>
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open><p>{step.plain as React.ReactNode}</p><p>This store is called the <strong>KV cache</strong>: K for keys, V for values, and a cache is a place for things you will need again soon.</p></Sec>
        <Sec t="How big is it now?">
          {bytes !== null ? (
            <>
              <div className="fi-shapes">
                <div className="fi-shape-item"><small>Per new token</small><strong>{size(bytes)}</strong><span>{numbers.toLocaleString()} numbers</span></div>
                <div className="fi-shape-item"><small>Now, for {many(kept, "token")}</small><strong>{size(bytes * kept)}</strong><span>{(numbers * kept).toLocaleString()} numbers</span></div>
                {room > 0 && <div className="fi-shape-item"><small>Full, at {room.toLocaleString()} tokens</small><strong>{size(bytes * room)}</strong><span>{(numbers * room).toLocaleString()} numbers</span></div>}
              </div>
              <p>For one token that is 2 lists (key and value) × {many(sets, "set")} × {dh} numbers × {many(layers, "layer")} = {numbers.toLocaleString()} numbers, of {Number((bytes / numbers).toFixed(1))} bytes each.</p>
              <p>It grows with every token. That is why long chats need more memory, also in big models.</p>
              {kept !== T && <p>Right now {kept.toLocaleString()} of the {T.toLocaleString()} tokens are kept. Only saved entries are available for reuse.</p>}
            </>
          ) : <p>{data ? "Nothing is kept right now. It fills up in the next round." : "Loading the size…"}</p>}
        </Sec>
        <Sec t="What does it save?">
          <p>Say the model writes ten more tokens. {warning ? "When the saved work fits, it" : "With the store it"} works out {ten} tokens in all, one per round. Without it, every round would start from the first token again: {without.toLocaleString()} tokens.</p>
          <p>{warning ?? "The result is the same either way. Only the time differs."}</p>
        </Sec>
        <Sec t="Why are the queries not kept?">
          <p>A <strong>query</strong> is a token’s own question: which tokens matter to me? It is asked once, when the token goes through a layer, and never needed again. Later tokens ask questions of their own, and for that they need the keys and values of the tokens before them.</p>
          {!warning && <p>It is safe to keep those because no token may look ahead. An earlier token never notices the tokens that come after it, so its key and value stay the same.</p>}
          <div className="fi-links"><PartLink to="qkv" onOpen={onOpen}>Query, key, value</PartLink><PartLink to="mask" onOpen={onOpen}>Causal mask</PartLink></div>
        </Sec>
        {heads > 0 && kv > 0 && (
          <Sec t="Shared sets make it smaller">
            {kv < heads
              ? <p>Each layer has {heads} heads but only {many(kv, "set")} of keys and values, shared by {heads / kv} heads each. With a set for every head, the store would be {Number((heads / kv).toFixed(1))} times as big. Keeping it small is the main reason for sharing.</p>
              : <p>In this model all {heads} heads have keys and values of their own. Many newer models share them between heads, mainly to make this store smaller.</p>}
          </Sec>
        )}
        <Sec t="In your text"><p>{step.now?.(j)}</p>{c && <p>The new one would be {quotedWord(c.text)}.</p>}</Sec>
        <Sec t="The exact maths"><p>{typeof step.maths === "function" ? step.maths(j) : step.maths}</p></Sec>
        <StepTail
          partId="cache" onOpen={onOpen} weights={weights} mixup={<p>{step.mixup}</p>}
          quiz={{ q: "You start a new chat. What is left of this store?", options: [
            { t: "Nothing", ok: true, why: "Right. It belongs to one text and goes away with it." },
            { t: "Everything, that is how the model remembers you", why: "It is only saved work on the current text. The model itself learns nothing from it." },
          ] }}
          change={<><p>In the KV cache tab you can look into every slot, delete some, or break one and see what happens.</p><div className="fi-links"><ToolLink tab="cache">Explore: KV cache</ToolLink></div></>}
        />
      </div>
    </>
  );
}
