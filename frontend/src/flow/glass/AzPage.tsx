import React, { useMemo, useState } from "react";
import { useLab } from "../../store";
import { isFeatureUsed, partToHash, type PartId } from "./parts";
import { GLOSSARY_ENTRIES, GLOSSARY_GROUPS, searchParts } from "./search";

/**
 * A to Z directory of every part and term in the transformer.
 * Built directly from PARTS_TREE and TERMS via search.ts so it can never drift from the pages.
 */
export function AzPage({
  onOpen,
  layerNum,
  layerTime = 0,
}: {
  onOpen: (id: PartId, section?: string) => void;
  layerNum: number;
  layerTime?: number;
}) {
  const arch = useLab((s) => s.info?.arch);
  const noRope = arch?.supports_rope === false;
  const cleanLabel = (text: string) => (noRope ? text.replace(/Position \(RoPE\)/g, "Position") : text);
  const [filter, setFilter] = useState("");
  const matches = useMemo(
    () => (filter.trim() ? searchParts(filter, GLOSSARY_ENTRIES.length, arch) : null),
    [filter, arch],
  );

  const jumpTo = (letter: string) => {
    setFilter("");
    window.setTimeout(() => {
      document.getElementById(`fi-az-${letter}`)?.scrollIntoView({ block: "start", behavior: "smooth" });
    }, 0);
  };

  return (
    <div className="fi-az" data-testid="az-directory">
      <div className="fi-az-top">
        <div className="fi-find-field">
          <label className="sr-only" htmlFor="fi-az-filter">Filter A to Z</label>
          <input
            id="fi-az-filter"
            type="search"
            className="fi-find-input"
            placeholder="Filter by name, term or question…"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Escape" && filter) {
                e.preventDefault();
                e.stopPropagation();
                setFilter("");
              } else if (e.key === "Enter" && matches && matches.length > 0) {
                e.preventDefault();
                onOpen(matches[0].part.id, matches[0].section);
              }
            }}
            autoComplete="off"
          />
          {filter && (
            <button type="button" className="fi-find-clear" aria-label="Clear filter" onClick={() => setFilter("")}>
              ×
            </button>
          )}
        </div>
        <nav className="fi-az-letters" aria-label="Jump to letter">
          {GLOSSARY_GROUPS.map((g) => (
            <button key={g.letter} type="button" className="fi-az-letter" onClick={() => jumpTo(g.letter)}>
              {g.letter}
            </button>
          ))}
        </nav>
      </div>

      {matches ? (
        matches.length === 0 ? (
          <p className="fi-az-empty" role="status">
            Nothing matched “{filter.trim()}”.{" "}
            <button type="button" className="fi-link-btn" onClick={() => setFilter("")}>
              Show all {GLOSSARY_ENTRIES.length} entries
            </button>
          </p>
        ) : (
          <ul className="fi-az-list" role="list">
            {matches.map((m) => (
              <li key={m.id}>
                <a
                  href={partToHash(m.part.id, layerNum, null, null, null, layerTime)}
                  className="fi-az-row"
                  data-az-part={m.part.id}
                  data-az-entry={m.id}
                  onClick={(e) => {
                    e.preventDefault();
                    onOpen(m.part.id, m.section);
                  }}
                >
                  <span className="fi-az-name">
                    <b>{cleanLabel(m.title)}</b>
                    <small>
                      {cleanLabel(m.where)}
                      {m.notUsed ? " · Not used by this model" : ""}
                    </small>
                  </span>
                  <span className="fi-az-line">{m.line}</span>
                </a>
              </li>
            ))}
          </ul>
        )
      ) : (
        <div className="fi-az-groups">
          {GLOSSARY_GROUPS.map((group) => (
            <section key={group.letter} id={`fi-az-${group.letter}`} className="fi-az-group" aria-label={`Letter ${group.letter}`}>
              <h2 className="fi-az-heading">{group.letter}</h2>
              <ul className="fi-az-list" role="list">
                {group.entries.map((entry) => {
                  const unused = !isFeatureUsed(entry.feature, arch);
                  return (
                    <li key={entry.id}>
                      <a
                        href={partToHash(entry.partId, layerNum, null, null, null, layerTime)}
                        className="fi-az-row"
                        data-az-part={entry.partId}
                        data-az-entry={entry.id}
                        onClick={(e) => {
                          e.preventDefault();
                          onOpen(entry.partId, entry.section);
                        }}
                      >
                        <span className="fi-az-name">
                          <b>{cleanLabel(entry.name)}</b>
                          <small>
                            {cleanLabel(entry.where)}
                            {unused ? " · Not used by this model" : ""}
                          </small>
                        </span>
                        <span className="fi-az-line">{entry.line}</span>
                      </a>
                    </li>
                  );
                })}
              </ul>
            </section>
          ))}
        </div>
      )}
    </div>
  );
}
