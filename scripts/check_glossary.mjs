#!/usr/bin/env node
// Scans frontend/src for every glossary term referenced via <Info term=...> or an
// info=... prop on the shared UI primitives, and fails if any referenced term is
// missing from GLOSSARY in frontend/src/glossary.ts.
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import { fileURLToPath } from "node:url";

const SCRIPT_DIR = fileURLToPath(new URL(".", import.meta.url));
const ROOT = join(SCRIPT_DIR, "..");
const SRC_DIR = join(ROOT, "frontend", "src");
const GLOSSARY_FILE = join(SRC_DIR, "glossary.ts");

function walk(dir, exts, out = []) {
  for (const name of readdirSync(dir)) {
    const full = join(dir, name);
    const st = statSync(full);
    if (st.isDirectory()) {
      walk(full, exts, out);
    } else if (exts.some((e) => name.endsWith(e))) {
      out.push(full);
    }
  }
  return out;
}

function lineOf(text, index) {
  let line = 1;
  for (let i = 0; i < index; i++) if (text.charCodeAt(i) === 10) line++;
  return line;
}

// ---------------------------------------------------------------- glossary keys
function glossaryKeys() {
  const text = readFileSync(GLOSSARY_FILE, "utf8");
  const keys = new Set();
  // Top-level entries are indented with exactly two spaces: `  key_name: {`
  const re = /^ {2}([A-Za-z_$][A-Za-z0-9_$]*):\s*\{/gm;
  let m;
  while ((m = re.exec(text))) keys.add(m[1]);
  return keys;
}

// --------------------------------------------------------- resolving one `info` expr
// Given the raw JS expression inside `info={...}` / `term={...}`, return the set of
// glossary term names it could statically refer to, resolving simple object-literal
// lookup tables (e.g. `opInfo[op]`) declared earlier in the same file.
function resolveExprTerms(expr, fileText) {
  const terms = new Set();
  const trimmed = expr.trim();

  // A whole expression that is just one string literal.
  const soleLitRe = /^["']([A-Za-z_][A-Za-z0-9_]*)["']$/;
  const sm = soleLitRe.exec(trimmed);
  if (sm) terms.add(sm[1]);

  // Ternary branches, e.g. `mode === "mean" ? "mean_ablation" : "zero_ablation"`.
  // Only strings immediately after `?` or `:` are candidate terms - this
  // deliberately skips comparison literals like the `"mean"` in `mode === "mean"`.
  const ternaryRe = /[?:]\s*["']([A-Za-z_][A-Za-z0-9_]*)["']/g;
  let m;
  while ((m = ternaryRe.exec(expr))) terms.add(m[1]);

  // Lookup-table reference, e.g. `metricInfo[metric]` or `STAGE_INFO[st.stage]`.
  const lookupRe = /^\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*\[/;
  const lm = lookupRe.exec(expr);
  if (lm) {
    const ident = lm[1];
    const objRe = new RegExp(`(?:const|let|var)\\s+${ident}\\s*(?::[^=]+)?=\\s*\\{([\\s\\S]*?)\\}`);
    const om = objRe.exec(fileText);
    if (om) {
      const body = om[1];
      let vm;
      const valRe = /["']([A-Za-z_][A-Za-z0-9_]*)["']/g;
      while ((vm = valRe.exec(body))) terms.add(vm[1]);
    }
  }

  return terms;
}

// -------------------------------------------------------------------- scanning
function scanFile(file) {
  const text = readFileSync(file, "utf8");
  const refs = []; // {term, line}

  // <Info term="x" /> or <Info term={expr} />
  const infoTagRe = /<Info\s+term=(?:"([^"]+)"|'([^']+)'|\{([^}]*)\})/g;
  let m;
  while ((m = infoTagRe.exec(text))) {
    const line = lineOf(text, m.index);
    if (m[1] || m[2]) {
      refs.push({ term: m[1] || m[2], line });
    } else if (m[3] != null) {
      for (const term of resolveExprTerms(m[3], text)) refs.push({ term, line });
    }
  }

  // info="x" / info={expr} prop passed to shared UI primitives (Card, Slider, Seg, ...)
  const infoPropRe = /(?:^|[\s{(,])info=(?:"([^"]+)"|'([^']+)'|\{([^}]*)\})/gm;
  while ((m = infoPropRe.exec(text))) {
    const line = lineOf(text, m.index);
    if (m[1] || m[2]) {
      refs.push({ term: m[1] || m[2], line });
    } else if (m[3] != null) {
      const expr = m[3].trim();
      // A bare identifier with no quotes and no lookup brackets is just a
      // pass-through prop (e.g. `info={info}` inside ui.tsx itself) - not a
      // literal term reference, so nothing to check here.
      if (/^[A-Za-z_$][A-Za-z0-9_$]*$/.test(expr)) continue;
      for (const term of resolveExprTerms(expr, text)) refs.push({ term, line });
    }
  }

  return refs;
}

function main() {
  const glossary = glossaryKeys();
  if (glossary.size === 0) {
    console.error(`error: found no entries in ${relative(ROOT, GLOSSARY_FILE)} - check the parser/regex`);
    process.exit(1);
  }

  const files = walk(SRC_DIR, [".ts", ".tsx"]).filter((f) => f !== GLOSSARY_FILE);
  const missing = [];
  let totalRefs = 0;

  for (const file of files) {
    const refs = scanFile(file);
    totalRefs += refs.length;
    for (const { term, line } of refs) {
      if (!glossary.has(term)) {
        missing.push({ file: relative(ROOT, file), line, term });
      }
    }
  }

  if (missing.length > 0) {
    console.error(`Glossary check FAILED: ${missing.length} missing term reference(s):\n`);
    for (const { file, line, term } of missing) {
      console.error(`  ${file}:${line} -> "${term}" not found in GLOSSARY`);
    }
    process.exit(1);
  }

  console.log(`Glossary check OK: ${totalRefs} term reference(s) across ${files.length} file(s), all present in GLOSSARY (${glossary.size} entries).`);
  process.exit(0);
}

main();
