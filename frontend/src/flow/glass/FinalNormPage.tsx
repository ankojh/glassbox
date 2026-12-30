import React from "react";
import { css, fmt } from "../../lib/color";
import { Asker, PartLink, Say, Sec, StepTail, ToolLink, signed, useAttention } from "./attnShared";
import { Finished, useOut, type OutPageProps } from "./outShared";
import { BidiStrip, quotedWord, namedWord } from "./partShared";
import { many } from "./wayShared";

export function FinalNormPage({ onOpen, weights }: OutPageProps) {
  const { j, arch } = useAttention();
  const { data, error } = useOut();
  const fin = j.flow.final, n = data?.norm, T = j.flow.tokens.length;
  const layerNorm = (n?.kind ?? arch?.norm_kind) === "layernorm", name = layerNorm ? "LayerNorm" : "RMSNorm";
  const last = j.flow.layers[j.flow.layers.length - 1].layer;
  const cols = data?.columns.values ?? [], top = Math.max(...cols.flat().map(Math.abs), 1e-9);
  const div = n ? Math.sqrt((layerNorm ? n.var ?? 0 : n.rms * n.rms) + (n.eps ?? 0)) : 1;
  const dp = n && Math.max(...n.sample_before.map(Math.abs)) < 0.5 ? 4 : 2;
  const off = n ? !n.enabled : false;

  return (
    <>
      <div className="fi-picture">
        <Finished j={j} />
        {data?.fresh && !j.flow.fresh && <div className="fi-layer-notice" role="status"><p>The last step was missing, so these numbers come from a fresh run.</p></div>}
        <div className="fo-cols">
          {!cols.length && <p className="fa-say" role="status">{j.locked ? "Rerun your change first, then the lists can be drawn." : "Reading the lists…"}</p>}
          <div className="fo-cols-all" hidden={!cols.length} role="img" aria-label={`The lists of the last ${cols.length} tokens after layer ${last}. Only the last one goes on.`}>
            {cols.map((c, i) => (
              <span key={i} className={i === cols.length - 1 ? "on" : ""}>{c.map((v, k) => <i key={k} style={{ background: css("div", 0.5 + (v / top) / 2) }} />)}</span>
            ))}
          </div>
          <div className="fo-cols-key" hidden={!cols.length}>
            <span>{T > 1 ? `${many(T - 1, "earlier token")}: their work is done` : "No earlier tokens"}</span>
            <b>{namedWord(j.last.text)} goes on</b>
          </div>
        </div>
        <div className="fi-eq" data-testid="final-norm" aria-label={`Strength ${fmt(fin.before, 1)} before and ${fmt(fin.after, 1)} after the final norm`}>
          <span>{fmt(fin.before, 1)}<small>strength after layer {last}</small></span>
          <span className="fi-eq-res"><u>→</u><span>{fmt(fin.after, 1)}<small>{off ? "the same: switched off" : "strength after the final norm"}</small></span></span>
        </div>
        <Say>
          The next token is worked out from one list only: that of <Asker j={j} />.{" "}
          {off ? <>The final norm is switched off, so its numbers go on as they are.</> : fin.before > fin.after ? <>Its numbers have grown layer by layer, and the final norm brings them back to an even strength.</> : <>The final norm brings its numbers to an even strength.</>}
        </Say>
      </div>

      <div className="fi-sections">
        <Sec t="What happens" open>
          <p>After the last layer, every token has its finished list of {j.dim.toLocaleString()} numbers. The last token’s list is taken, levelled one more time and passed on to be compared with every token the model knows.</p>
        </Sec>
        <Sec t="In your text">
          <p>
            Leaving layer {last}, the list of {quotedWord(j.last.text)} (place {j.flow.pos}) has a strength of {fmt(fin.before, 2)}. Strength is one number for a whole list: square all its numbers, add them up, take the root. In maths it is called the norm of the list.
            After the final norm it is {fmt(fin.after, 2)}.
          </p>
          <p>From this list the model’s favourite for the next token is {quotedWord(j.flow.top[0].text)}.</p>
        </Sec>
        <Sec t="Why only the last list?">
          <p>
            Each list guesses what comes after its own token. What follows the earlier tokens is already written, so those guesses are of no use now. They are useful in training, where the model is marked on every place at once.
          </p>
          <p>The earlier tokens are not ignored. The last one looked back at them in every layer, and what it took is already in its list.</p>
          <div className="fi-links"><PartLink to="attention" onOpen={onOpen}>Attention</PartLink></div>
        </Sec>
        <Sec t="Before and after, up close">
          {n ? (
            <>
              <div className="fi-strip-pairs">
                <div className="fi-strip-row"><div className="fi-strip-head"><b>Before</b><span className="num">strength {fmt(n.before, 1)}</span></div><BidiStrip values={n.strip_before} label={`The list before the final norm, strength ${fmt(n.before, 1)}`} /></div>
                <div className="fi-strip-row"><div className="fi-strip-head"><b>After {name}</b><span className="num">strength {fmt(n.after, 1)}</span></div><BidiStrip values={n.strip_after} color="var(--fi-blue)" label={`The list after the final norm, strength ${fmt(n.after, 1)}`} /></div>
              </div>
              <p>The {j.dim.toLocaleString()} numbers are drawn as {n.strip_before.length} bars, each the average of a few neighbours. Each strip is scaled to its own tallest bar, so compare the pattern here and the strength in the figures.</p>
            </>
          ) : <p>{error ? `Could not load the lists: ${error}` : "Loading the two lists…"}</p>}
        </Sec>
        <Sec t="The exact maths">
          <p>
            {layerNorm
              ? <><strong>LayerNorm:</strong> <code>y = ((x − mean) ÷ √(var + ε)) × g + b</code>. The average is taken off, the rest is divided by its spread, and a learned gain <code>g</code> and bias <code>b</code> set each number’s own level.</>
              : <><strong>RMSNorm:</strong> <code>y = (x ÷ √(RMS² + ε)) × g</code>. RMS is the root of the average square: how large a typical number in the list is. The learned gain <code>g</code> then sets each number’s own level.</>}{" "}
            <code>ε</code> is a tiny number that keeps us from dividing by zero.
          </p>
          {n && (
            <>
              <p>Here {layerNorm ? <>the average is {signed(n.mean ?? 0, 3)} and the divisor <code>√(var + ε)</code> is {div.toFixed(3)}</> : <>RMS is {n.rms.toFixed(3)}, and with <code>ε = {n.eps}</code> the divisor is {div.toFixed(3)}</>}.{off && " Because the norm is switched off, none of this is applied."}</p>
              <div className="jr-scroll">
                <table className="jr-tbl fi-num-tbl" aria-label="The first numbers of the list, worked out">
                  <thead><tr><th>Number</th><th>before</th>{layerNorm && <th>− mean</th>}<th>÷ divisor</th>{n.sample_gain && <th>× gain</th>}<th>after</th></tr></thead>
                  <tbody>
                    {n.sample_before.map((x, i) => {
                      const c = layerNorm ? x - (n.mean ?? 0) : x;
                      return <tr key={i}><td>#{i + 1}</td><td className="num">{signed(x, dp)}</td>{layerNorm && <td className="num">{signed(c, dp)}</td>}<td className="num">{signed(c / div, 3)}</td>{n.sample_gain && <td className="num">{signed(n.sample_gain[i], 2)}</td>}<td className="num"><b>{signed(n.sample_after[i], 3)}</b></td></tr>;
                    })}
                  </tbody>
                </table>
              </div>
              {layerNorm && n.sample_bias && <p>The last column also has the bias added: {n.sample_bias.map((b) => signed(b, 3)).join(", ")}.</p>}
            </>
          )}
        </Sec>
        <StepTail
          partId="finalnorm" onOpen={onOpen} weights={weights}
          mixup={<p>In the layers, only a copy is levelled and the stream itself runs on untouched. Here the stream has reached its end, so the levelled list is the one that is used.</p>}
          quiz={{ q: "Your text has many tokens. How many finished lists are used to choose the next token?", options: [
            { t: "One, the last token’s", ok: true, why: "Right. It has already collected what it needs from the others, through attention." },
            { t: "All of them, averaged", why: "Nothing is averaged. The others did their part earlier, when the last token looked back at them." },
          ] }}
          change={<><p>Switch the final norm off in Surgery and see how the scores fall apart.</p><div className="fi-links"><ToolLink tab="surgery">Tinker: Surgery</ToolLink></div></>}
        />
      </div>
    </>
  );
}
