import { useEffect, useRef } from "react";

type Owner = { current: () => void };
// Open menus, popovers and dialogs, oldest first. Only the newest one hears Escape.
const owners: Owner[] = [];

function onKey(e: KeyboardEvent) {
  if (e.key !== "Escape" || e.isComposing) return;
  e.preventDefault();
  e.stopPropagation();
  if (!e.repeat) owners[owners.length - 1].current();
}

/** Give Escape to `owner` until the returned function is called. */
export function ownEscape(owner: Owner): () => void {
  if (!owners.length) document.addEventListener("keydown", onKey, true);
  owners.push(owner);
  return () => {
    owners.splice(owners.indexOf(owner), 1);
    if (!owners.length) document.removeEventListener("keydown", onKey, true);
  };
}

/** While `open`, Escape calls `close` and goes no further. The caller returns focus to its opener. */
export function useEscape(open: boolean, close: () => void) {
  const latest = useRef(close);
  latest.current = close;
  useEffect(() => (open ? ownEscape(latest) : undefined), [open]);
}
