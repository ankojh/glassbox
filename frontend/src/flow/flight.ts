import { vis } from "../lib/color";

export type FlightOrigin = { x: number; y: number; label: string; id: number };

/** One disposable overlay for position-measured teaching flights. No idle work. */
export class FlightController {
  private container: HTMLDivElement | null = null;
  private active = new Set<Animation>();
  private reduced = false;
  attach(el: HTMLDivElement | null) {
    this.clearAll();
    this.container = el;
  }
  setReduced(value: boolean) {
    this.reduced = value;
    if (value) this.clearAll();
  }
  clearAll() {
    for (const a of this.active) a.cancel();
    this.active.clear();
    this.container?.replaceChildren();
  }
  finishAll() {
    this.clearAll();
  }
  flyChip({
    fromEl,
    toEl,
    label,
    duration = 800,
    clone,
    guess,
    origin,
  }: {
    origin?: FlightOrigin;
    guess?: string;
    clone?: Element | null;
    fromEl?: Element | null;
    toEl: Element | null;
    label: string;
    duration?: number;
  }) {
    if (this.reduced || !this.container || (!fromEl && !origin) || !toEl) return;
    const base = this.container.getBoundingClientRect(),
      a = fromEl?.getBoundingClientRect(),
      b = toEl.getBoundingClientRect();
    const el = document.createElement("span");
    el.className = "flight-chip";
    el.textContent = vis(label);
    if (guess) {
      const bubble = document.createElement("b");
      bubble.className = "flight-guess";
      bubble.textContent = vis(guess);
      el.append(bubble);
    }
    if (clone) {
      el.replaceChildren(clone.cloneNode(true));
      el.style.width = "220px";
    }
    const x = origin?.x ?? a!.left - base.left + a!.width / 2;
    const y = origin?.y ?? a!.top - base.top + a!.height / 2;
    el.style.left = `${x}px`;
    el.style.top = `${y}px`;
    if (origin) {
      el.dataset.tokenId = String(origin.id);
      const witness = document.createElement("span");
      witness.className = "flight-source";
      witness.dataset.tokenId = String(origin.id);
      witness.textContent = `Previously picked: ${vis(origin.label)}`;
      witness.style.left = `${x}px`;
      witness.style.top = `${y}px`;
      this.container.append(witness);
      const hold = witness.animate([{ opacity: 1 }, { opacity: 1 }], { duration });
      this.active.add(hold);
      const remove = () => {
        this.active.delete(hold);
        witness.remove();
      };
      hold.onfinish = remove;
      hold.oncancel = remove;
    }
    this.container.append(el);
    const dx = b.left - base.left + b.width / 2 - x,
      dy = b.top - base.top + b.height / 2 - y;
    const anim = el.animate(
      [
        { transform: "translate(-50%,-50%)" },
        {
          transform: `translate(-50%,-50%) translate(${dx * 0.5}px,${dy * 0.5 - 70}px)`,
          offset: 0.5,
        },
        { transform: `translate(-50%,-50%) translate(${dx}px,${dy}px)` },
      ],
      { duration, easing: "cubic-bezier(.22,1,.36,1)" },
    );
    this.active.add(anim);
    const done = () => {
      this.active.delete(anim);
      el.remove();
    };
    anim.onfinish = done;
    anim.oncancel = done;
  }
}
