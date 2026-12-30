type Box = { left: number; top: number; bottom: number };
type Size = { width: number; height: number };

const EDGE = 8, GAP = 6, ENOUGH = 160;

/**
 * Where a menu opened from `trigger` goes so that all of it stays on screen. It hangs below the trigger, moved left when
 * it would run off the right edge, and scrolls when it is taller than the space left. On a screen so short that almost
 * nothing is left below the trigger it moves up over it. All sizes are in screen pixels.
 */
export function placeMenu(trigger: Box, menu: Size, screen: Size): { left: number; top: number; maxHeight: number } {
  const left = Math.max(EDGE, Math.min(trigger.left, screen.width - EDGE - menu.width));
  const under = trigger.bottom + GAP;
  const lowest = screen.height - EDGE - Math.min(menu.height, ENOUGH);
  const top = Math.max(EDGE, Math.min(under, lowest));
  return { left, top, maxHeight: Math.max(0, screen.height - EDGE - top) };
}
