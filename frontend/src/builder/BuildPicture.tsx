import { Skeleton } from "../components/ui";
import { bytes } from "../lib/color";
import { blockWidth, buildBlocks } from "./build";

/** The model as a stack of its parts, with its size, exactly as the server worked it out for the current choices. */
export function BuildPicture({ data, busy }: { data: any; busy: boolean }) {
  const p = data?.preview;
  if (!p) return data ? null : <Skeleton kind="bars" rows={5} />;
  const { blocks, rest } = buildBlocks(p.params);
  const width = Number(p.resolved.hidden_size);
  const layers = blocks.filter((b) => b.kind === "layer").length;
  const memory = Number(p.memory.loaded_inference_model_bytes), file = Number(p.memory.checkpoint_f32_bytes);
  return (
    <figure className="build-pic" data-testid="build-picture" data-total={p.params.total} data-memory={memory} aria-busy={busy || undefined}>
      <figcaption className="build-head" role="status">
        <span><strong className="num">{Number(p.params.total).toLocaleString()}</strong> numbers</span>
        <span><strong className="num">{bytes(memory)}</strong> of memory</span>
        <span className="muted">{layers} {layers === 1 ? "layer" : "layers"}, {width.toLocaleString()} numbers per token</span>
      </figcaption>
      <p className="build-end">Text goes in ↓</p>
      <ol className={`build-stack${blocks.length > 11 ? " tight" : ""}`} aria-label="Parts of the model, first to last">
        {blocks.map((b) => (
          <li key={b.key} className={`build-block ${b.kind}`} style={{ width: `${blockWidth(width)}%` }} title={b.count ? `${b.label}: ${b.count.toLocaleString()} numbers` : "It uses the numbers of the token table again, so it adds none (tied)."}>
            <span>{b.label}{b.note && <small> · {b.note}</small>}</span>
            {b.count ? <span className="num">{b.count.toLocaleString()}</span> : <small>uses the token table</small>}
          </li>
        ))}
      </ol>
      <p className="build-end">Next token comes out ↓</p>
      <p className="small muted build-note">
        {rest > 0 && <>{rest.toLocaleString()} more numbers keep the final values in range. </>}
        Each number takes 4 bytes ({bytes(file)}){memory === 2 * file ? ", and Glassbox keeps a second, untouched copy so changes can be undone" : ""}.
      </p>
    </figure>
  );
}
