import React, { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useLayout } from "../layout/store";
import { useEscape } from "./escape";
import { placeMenu } from "./placeMenu";

export type NavItem<T extends string> = {
  id: T; label: string; desc: string; testId?: string;
  /** Items next to each other with the same group share a heading. */
  group?: string;
  /** Points to a page of another menu, so it is never shown as the open page of this one. */
  pointer?: boolean;
};

/** A header button that opens a menu. The menu always fits the screen, scrolling inside when it has to. */
export function NavMenu<T extends string>({
  label,
  items,
  activeTab,
  onSelect,
  triggerClass = "nav-btn",
}: {
  label: string;
  items: NavItem<T>[];
  activeTab?: string;
  onSelect: (id: T) => void;
  triggerClass?: string;
}) {
  const [open, setOpen] = useState(false);
  const [place, setPlace] = useState<React.CSSProperties>({});
  const scale = useLayout((s) => s.config.fontScale);
  const menuRef = useRef<HTMLDivElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const btnRef = useRef<HTMLButtonElement>(null);
  const itemRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const focusIndexRef = useRef<number | null>(null);

  const activeItem = items.find((i) => i.id === activeTab && !i.pointer);
  const menuId = `nav-menu-${label.toLowerCase().replace(/ /g, "-")}`;

  useLayoutEffect(() => {
    if (!open) return;
    const fit = () => {
      const menu = menuRef.current, wrap = wrapRef.current?.getBoundingClientRect();
      if (!menu || !wrap) return;
      const box = menu.getBoundingClientRect();
      const at = placeMenu(wrap, { width: box.width, height: (menu.scrollHeight + 2) * scale }, { width: window.innerWidth, height: window.innerHeight });
      // The larger text setting scales the whole app, this menu included.
      setPlace({ left: (at.left - wrap.left) / scale, top: (at.top - wrap.top) / scale, maxHeight: at.maxHeight / scale });
    };
    fit();
    window.addEventListener("resize", fit);
    return () => window.removeEventListener("resize", fit);
  }, [open, scale]);

  useEffect(() => {
    if (!open) return;
    const idx = focusIndexRef.current;
    if (idx !== null) {
      focusIndexRef.current = null;
      itemRefs.current[idx]?.focus();
    }
    const onDown = (e: MouseEvent) => {
      if (!wrapRef.current?.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    return () => document.removeEventListener("mousedown", onDown);
  }, [open]);
  useEscape(open, () => {
    setOpen(false);
    btnRef.current?.focus();
  });

  const openAndFocus = (idx: number) => {
    focusIndexRef.current = idx;
    setOpen(true);
  };

  const onTriggerKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowDown" || e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      if (!open) {
        const cur = activeItem ? items.indexOf(activeItem) : -1;
        openAndFocus(cur >= 0 ? cur : 0);
      } else {
        setOpen(false);
      }
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      openAndFocus(items.length - 1);
    }
  };

  const onMenuKeyDown = (e: React.KeyboardEvent, idx: number) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      itemRefs.current[(idx + 1) % items.length]?.focus();
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      itemRefs.current[(idx - 1 + items.length) % items.length]?.focus();
    } else if (e.key === "Home") {
      e.preventDefault();
      itemRefs.current[0]?.focus();
    } else if (e.key === "End") {
      e.preventDefault();
      itemRefs.current[items.length - 1]?.focus();
    } else if (e.key === "Tab") {
      setOpen(false);
    }
  };

  return (
    <div className="nav-menu-wrap" ref={wrapRef}>
      <button
        ref={btnRef}
        type="button"
        className={`${triggerClass} nav-drop${activeItem ? " on" : ""}${open ? " open" : ""}`}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-controls={open ? menuId : undefined}
        onClick={() => setOpen((v) => !v)}
        onKeyDown={onTriggerKeyDown}
      >
        <span>{activeItem ? <><span className="nav-group">{label} · </span>{activeItem.label}</> : label}</span>
        <span className="nav-caret" aria-hidden="true">▾</span>
      </button>
      {open && (
        <div ref={menuRef} id={menuId} className="nav-dropdown" role="menu" aria-label={label} style={place}>
          {items.map((item, idx) => <React.Fragment key={item.id}>
            {item.group && item.group !== items[idx - 1]?.group && <div className="nav-dd-group" role="presentation">{item.group}</div>}
            <button
              ref={(el) => { itemRefs.current[idx] = el; }}
              type="button"
              role="menuitem"
              data-testid={item.testId}
              className={`nav-dd-item${item === activeItem ? " on" : ""}${item.pointer ? " pointer" : ""}`}
              onClick={() => {
                onSelect(item.id);
                setOpen(false);
                btnRef.current?.focus();
              }}
              onKeyDown={(e) => onMenuKeyDown(e, idx)}
            >
              <span className="nav-dd-title">{item.label}</span>
              <span className="nav-dd-desc">{item.desc}</span>
            </button>
          </React.Fragment>)}
        </div>
      )}
    </div>
  );
}
