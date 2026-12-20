import { useState } from "react";
import { CONCEPTS } from "../concepts";
import { useLab } from "../store";
import { Card, TabHead } from "../components/ui";

export function Learn() {
  const setTab = useLab((s) => s.setTab);
  const [q, setQ] = useState("");
  const groups = Array.from(new Set(CONCEPTS.map((c) => c.group)));
  const ql = q.toLowerCase();
  const hit = (c: (typeof CONCEPTS)[0]) => !ql || (c.title + c.body).toLowerCase().includes(ql);
  return (
    <>
      <TabHead
        title="Learn"
        sub={`${CONCEPTS.length} concepts in the order a token meets them, each linking straight to where you can try it.`}
        analogy="A field guide to every mechanism inside the box, in the order a word meets it."
      >
        <input className="input" placeholder="search concepts" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search concepts" />
      </TabHead>
      <div className="grid2">
        {groups.map((g) => {
          const cs = CONCEPTS.filter((c) => c.group === g && hit(c));
          if (!cs.length) return null;
          return (
            <Card key={g} title={g}>
              <div>
                {cs.map((c) => (
                  <div key={c.id} id={`concept-${c.id}`} className="concept">
                    <h4>
                      {c.title}
                      <button className="btn sm ghost" onClick={() => setTab(c.tab)}>open {c.tab} →</button>
                    </h4>
                    <p className="muted">{c.body}</p>
                    {c.try && <p className="small"><b>Try:</b> {c.try}</p>}
                  </div>
                ))}
              </div>
            </Card>
          );
        })}
      </div>
    </>
  );
}
