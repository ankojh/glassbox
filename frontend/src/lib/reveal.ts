/** Opens an item and every closed section around it, brings it to the top and puts the keyboard on it. False when it is not on the page. */
export function reveal(id: string): boolean {
  const el = document.getElementById(id);
  if (!el) return false;
  for (let n: HTMLElement | null = el; n; n = n.parentElement) if (n instanceof HTMLDetailsElement) n.open = true;
  el.scrollIntoView({ block: "start", behavior: "instant" as ScrollBehavior });
  (el.querySelector<HTMLElement>(":scope > summary") ?? el).focus({ preventScroll: true });
  return true;
}
