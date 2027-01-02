#!/usr/bin/env node
/**
 * Standalone browser verification suite for Glassbox Flow.
 *
 * Usage:
 *   node frontend/scripts/check-flow.mjs <server-url> [options]
 *
 * Options:
 *   --suite=<name>   One of: still, edges, walk, steps, layout, prompts, speed, models, path, resilience, all (default: all)
 *   --allow-8800     Explicitly permit running against port 8800 (refused by default)
 *   --chrome=<path>  Path to Chrome/Chromium binary (auto-detected if omitted)
 *   --jobs=<1..4>    Max parallel browsers for multi-item suites (default: 2, capped at 4)
 *   --only=<names>   With edges, prompts, path, or resilience: run only these comma-separated cases (fails if 0 match)
 *   --shots=<dir>    Optional directory to save layout PNGs (390 & 1440, light & dark)
 *
 * Exits 0 if all selected checks pass, 1 otherwise. Always deletes its temporary
 * server workspaces, closes Chrome processes, and removes temp profile directories.
 */

import { removeWorkspace } from "./flow-cleanup.mjs";
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const ALL_PARTS = [
  "transformer", "model",
  "text", "prompt", "template", "openturn", "tokenizer", "ids", "embedding",
  "layers", "layer", "norm1", "attention", "qkv", "position", "scores", "mask", "softmax", "sum", "heads", "map", "output",
  "add1", "norm2", "mlp", "widen", "gate", "neurons", "narrow", "add2", "stream",
  "finalnorm", "unembedding", "probabilities", "sampling", "draw", "next", "loop", "cache", "stopping",
];

// Order visited when pressing "Next" from Transformer (excluding off-chain Model fact sheet).
const NEXT_CHAIN_MIN = 38;

const VIEWPORTS = [
  { w: 390, h: 844 },
  { w: 820, h: 1024 },
  { w: 1000, h: 800 },
  { w: 1440, h: 900 },
  { w: 1920, h: 1080 },
];

const LAYOUT_SCREENS = [
  { id: "map", hash: "#flow/transformer", waitSel: '[data-part-view="transformer"]' },
  { id: "layer", hash: "#flow/layer-13", waitSel: '[data-part-view="layer"]' },
  { id: "attention", hash: "#flow/layer-13/attention", waitSel: '[data-part-view="attention"]' },
  { id: "scores", hash: "#flow/layer-13/attention/scores", waitSel: '[data-part-view="scores"]' },
  { id: "gate", hash: "#flow/layer-13/mlp/gate", waitSel: '[data-part-view="gate"]' },
  { id: "sampling", hash: "#flow/sampling", waitSel: '[data-part-view="sampling"]' },
  { id: "az", hash: "#flow/a-z", waitSel: '[data-part-view="a-z"]' },
];

const PROMPT_CASES = [
  {
    id: "default",
    setup: null,
  },
  {
    id: "one-word",
    setup: { compose: { mode: "chat", messages: [{ role: "user", content: "Ocean" }] } },
  },
  {
    id: "250-tokens",
    setup: {
      compose: {
        mode: "chat",
        messages: [{
          role: "user",
          content: Array.from(
            { length: 24 },
            (_, i) => `Sentence ${i + 1}: gentle waves roll across the dark blue ocean under quiet northern stars tonight.`
          ).join(" "),
        }],
      },
    },
  },
  {
    id: "emoji-scripts",
    setup: {
      compose: {
        mode: "chat",
        messages: [{ role: "user", content: "Hello 🌍 こんにちは مرحبا café 🚀 naïve" }],
      },
    },
  },
  {
    id: "plain-text",
    setup: {
      compose: { mode: "raw", raw: "The deep blue ocean stretches past the horizon." },
    },
  },
  {
    id: "ended-reply",
    setup: {
      compose: { mode: "chat", messages: [{ role: "user", content: "Say yes." }] },
      generate: 24,
    },
  },
];

const MODEL_CASES = [
  {
    id: "mha-untied",
    allowMoeNotice: false,
    spec: {
      name: "chk-mha-untied",
      family: "llama",
      vocab_size: 257,
      max_position_embeddings: 128,
      num_hidden_layers: 2,
      hidden_size: 32,
      num_attention_heads: 4,
      num_key_value_heads: 4,
      head_dim: 8,
      mlp_expansion: 2.0,
      norm_type: "rmsnorm",
      activation: "silu",
      position_scheme: "rope",
      tie_word_embeddings: false,
      tokenizer_template: "plain_continuation",
      seed: 42,
    },
  },
  {
    id: "gpt2-plain",
    allowMoeNotice: false,
    spec: {
      name: "chk-gpt2",
      family: "gpt2",
      vocab_size: 257,
      max_position_embeddings: 128,
      num_hidden_layers: 2,
      hidden_size: 32,
      num_attention_heads: 4,
      num_key_value_heads: 4,
      head_dim: 8,
      mlp_expansion: 2.0,
      norm_type: "layernorm",
      activation: "gelu_new",
      position_scheme: "learned_absolute_table",
      tie_word_embeddings: true,
      tokenizer_template: "plain_continuation",
      seed: 42,
    },
  },
  {
    id: "moe-last",
    allowMoeNotice: true,
    spec: {
      name: "chk-moe",
      family: "llama",
      vocab_size: 257,
      max_position_embeddings: 128,
      num_hidden_layers: 2,
      hidden_size: 32,
      num_attention_heads: 4,
      num_key_value_heads: 2,
      head_dim: 8,
      mlp_expansion: 2.0,
      norm_type: "rmsnorm",
      activation: "silu",
      position_scheme: "rope",
      tie_word_embeddings: true,
      tokenizer_template: "plain_continuation",
      moe_enabled: true,
      moe_num_experts: 4,
      moe_top_k: 2,
      moe_layers: "last",
      seed: 42,
    },
  },
];

// ---------------------------------------------------------------------------
// CLI argument parsing & safety guard
// ---------------------------------------------------------------------------

function parseArgs(argv) {
  let url = "";
  let suite = "all";
  let allow8800 = false;
  let chrome = process.env.CHROME_BIN || "";
  let jobs = 2;
  let shotsDir = "";
  let only = "";

  for (const arg of argv.slice(2)) {
    if (arg === "--allow-8800") allow8800 = true;
    else if (arg.startsWith("--suite=")) suite = arg.slice("--suite=".length);
    else if (arg.startsWith("--chrome=")) chrome = arg.slice("--chrome=".length);
    else if (arg.startsWith("--jobs=")) jobs = Number(arg.slice("--jobs=".length));
    else if (arg.startsWith("--only=")) only = arg.slice("--only=".length);
    else if (arg.startsWith("--shots=")) shotsDir = arg.slice("--shots=".length);
    else if (arg === "--help" || arg === "-h") {
      console.log("Usage: node frontend/scripts/check-flow.mjs <server-url> [--suite=still|edges|walk|steps|layout|prompts|speed|models|path|resilience|all] [--allow-8800] [--chrome=<path>] [--jobs=1..4] [--only=<names>] [--shots=<dir>]");
      process.exit(0);
    } else if (!arg.startsWith("-") && !url) {
      url = arg;
    } else {
      throw new Error(`Unknown argument: ${arg}`);
    }
  }

  if (!url) {
    throw new Error("Missing server URL argument, e.g.: node frontend/scripts/check-flow.mjs http://127.0.0.1:8899");
  }

  let parsed;
  try {
    parsed = new URL(url);
  } catch {
    throw new Error(`Invalid server URL: ${url}`);
  }

  const effectivePort = parsed.port || (parsed.protocol === "https:" ? "443" : "80");
  if (effectivePort === "8800" && !allow8800) {
    throw new Error("Refusing to run against port 8800 by default. Point at a test server (e.g. :8899) or pass --allow-8800.");
  }

  const validSuites = new Set(["still", "edges", "walk", "steps", "layout", "prompts", "speed", "models", "path", "resilience", "all"]);
  if (!validSuites.has(suite)) {
    throw new Error(`Invalid --suite=${suite}. Expected one of: ${[...validSuites].join(", ")}`);
  }

  if (!Number.isFinite(jobs) || jobs < 1) jobs = 1;
  if (jobs > 4) jobs = 4;

  const baseUrl = `${parsed.protocol}//${parsed.host}`;
  return { baseUrl, suite, chrome, jobs, shotsDir, only };
}

function findChrome(explicitPath) {
  if (explicitPath) {
    if (!fs.existsSync(explicitPath)) throw new Error(`Chrome binary not found: ${explicitPath}`);
    return explicitPath;
  }

  const candidates = [
    "/usr/bin/google-chrome",
    "/usr/bin/google-chrome-stable",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  ];

  const traycerRoot = path.join(os.homedir(), ".traycer", "browsers", "chrome");
  if (fs.existsSync(traycerRoot)) {
    for (const entry of fs.readdirSync(traycerRoot)) {
      candidates.push(path.join(traycerRoot, entry, "chrome-linux64", "chrome"));
    }
  }

  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  throw new Error("Could not find Chrome/Chromium. Pass --chrome=/path/to/chrome or set CHROME_BIN.");
}

// ---------------------------------------------------------------------------
// Minimal CDP browser harness (zero external dependencies, always cleans up)
// ---------------------------------------------------------------------------

/** Test models that could not be deleted. */
const leftBehind = [];
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const activeBrowsers = new Set();
/** How to close each open page, with everything it made on the server. */
const openPages = new Set();

function cleanupAllBrowsers() {
  for (const cleanup of activeBrowsers) {
    try { cleanup(); } catch { /* ignore */ }
  }
  activeBrowsers.clear();
}

/** Close every browser that is still open the proper way, so the workspaces and models it made go too. */
async function closeEverything() {
  await Promise.race([Promise.allSettled([...openPages].map((close) => close())), wait(9000)]);
  cleanupAllBrowsers();
}
let stopping = false;
for (const sig of ["SIGINT", "SIGTERM", "SIGHUP"]) {
  process.on(sig, () => {
    // A second signal means now.
    if (stopping) { cleanupAllBrowsers(); process.exit(143); }
    stopping = true;
    console.log(`Stopped by ${sig}: removing what was made…`);
    void closeEverything().finally(() => process.exit(143));
  });
}
process.on("exit", cleanupAllBrowsers);

async function openBrowser(chromePath, url, { w = 1440, h = 900 } = {}) {
  const prof = fs.mkdtempSync(path.join(os.tmpdir(), "glassbox-check-"));
  const proc = spawn(
    chromePath,
    [
      "--headless=new",
      "--no-sandbox",
      "--disable-gpu-sandbox",
      "--remote-debugging-port=0",
      `--user-data-dir=${prof}`,
      "--hide-scrollbars",
      "--use-angle=swiftshader",
      "--enable-unsafe-swiftshader",
      "about:blank",
    ],
    { stdio: ["ignore", "ignore", "pipe"] }
  );

  let ws = null;
  let closed = false;
  const cleanupSync = () => {
    if (closed) return;
    closed = true;
    try { ws?.close(); } catch { /* ignore */ }
    try { proc.kill("SIGKILL"); } catch { /* ignore */ }
    try { fs.rmSync(prof, { recursive: true, force: true }); } catch { /* ignore */ }
    activeBrowsers.delete(cleanupSync);
  };
  activeBrowsers.add(cleanupSync);

  try {
    const wsUrl = await new Promise((resolve, reject) => {
      let buf = "";
      const timer = setTimeout(() => reject(new Error(`Chrome did not start within 15s:\n${buf.slice(-600)}`)), 15000);
      proc.once("exit", (code) => {
        clearTimeout(timer);
        reject(new Error(`Chrome exited early (${code}):\n${buf.slice(-600)}`));
      });
      proc.stderr.on("data", (chunk) => {
        buf += chunk.toString();
        const m = buf.match(/ws:\/\/\S+/);
        if (m) {
          clearTimeout(timer);
          resolve(m[0]);
        }
      });
    });

    const port = new URL(wsUrl).port;
    let tab = null;
    for (let attempt = 0; attempt < 50 && !tab; attempt++) {
      try {
        const targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
        tab = targets.find((t) => t.type === "page") || null;
      } catch { /* retry */ }
      if (!tab) await wait(100);
    }
    if (!tab) throw new Error("No page target found in Chrome");

    ws = new WebSocket(tab.webSocketDebuggerUrl);
    await new Promise((resolve, reject) => {
      ws.onopen = resolve;
      ws.onerror = reject;
    });

    let nextId = 0;
    const pending = new Map();
    const errs = [];
    const requests = [];

    ws.onmessage = (evt) => {
      const msg = JSON.parse(evt.data);
      if (msg.id) {
        const fn = pending.get(msg.id);
        if (fn) {
          pending.delete(msg.id);
          fn(msg);
        }
        return;
      }
      if (msg.method === "Runtime.exceptionThrown") {
        const d = msg.params.exceptionDetails;
        errs.push(`EXC ${d.exception?.description || d.text}`);
      } else if (msg.method === "Runtime.consoleAPICalled" && (msg.params.type === "error" || msg.params.type === "warning")) {
        const txt = msg.params.args.map((a) => a.value ?? a.description ?? "").join(" ").slice(0, 300);
        errs.push(`CON(${msg.params.type}) ${txt}`);
      } else if (msg.method === "Network.requestWillBeSent") {
        requests.push(msg.params.request.url);
      } else if (msg.method === "Network.responseReceived" && msg.params.response.status >= 400) {
        errs.push(`HTTP ${msg.params.response.status} ${msg.params.response.url}`);
      }
    };

    const send = (method, params = {}) =>
      new Promise((resolve, reject) => {
        const id = ++nextId;
        const timer = setTimeout(() => {
          pending.delete(id);
          reject(new Error(`CDP timeout: ${method}`));
        }, 25000);
        pending.set(id, (res) => {
          clearTimeout(timer);
          if (res.error) reject(new Error(`CDP ${method}: ${res.error.message}`));
          else resolve(res);
        });
        ws.send(JSON.stringify({ id, method, params }));
      });

    const ev = async (expression) => {
      const res = await send("Runtime.evaluate", {
        expression,
        awaitPromise: true,
        returnByValue: true,
      });
      if (res.result?.exceptionDetails) {
        throw new Error(res.result.exceptionDetails.exception?.description || res.result.exceptionDetails.text);
      }
      return res.result?.result?.value;
    };

    const size = (width, height) =>
      send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });

    const until = async (expr, timeoutMs = 25000) => {
      const t0 = Date.now();
      while (Date.now() - t0 < timeoutMs) {
        if (await ev(`Boolean(${expr})`).catch(() => false)) return true;
        await wait(120);
      }
      const snippet = await ev("document.body ? document.body.innerText.slice(0, 240) : ''").catch(() => "");
      throw new Error(`Timeout waiting for (${expr}). Errors: ${errs.join(" | ")}. Body: ${snippet.replace(/\s+/g, " ")}`);
    };

    const shot = async (filePath) => {
      const res = await send("Page.captureScreenshot", { format: "png" });
      fs.mkdirSync(path.dirname(filePath), { recursive: true });
      fs.writeFileSync(filePath, Buffer.from(res.result.data, "base64"));
    };

    const navigate = async (nextUrl) => {
      await send("Page.navigate", { url: nextUrl });
    };

    const apiPost = async (apiPath, body) => {
      return ev(`(async () => {
        const tok = sessionStorage.getItem('glassbox.workspace');
        const headers = {};
        if (tok) headers['X-Lab-Workspace'] = tok;
        const init = { method: 'POST', headers };
        if (${body !== undefined ? "true" : "false"}) {
          headers['Content-Type'] = 'application/json';
          init.body = ${JSON.stringify(body === undefined ? null : JSON.stringify(body))};
        }
        const r = await fetch(${JSON.stringify(apiPath)}, init);
        return { status: r.status, body: (await r.text()).slice(0, 300) };
      })()`);
    };

    /** Ids of the models this page made. They outlive the workspace, so they are deleted on their own. */
    const models = [], modelNames = [];
    let closing = null;
    const close = () => (closing ??= (async () => {
      let told = false;
      try {
        await Promise.race([
          ev(`(async () => {
            return (${removeWorkspace})(${JSON.stringify(models)}, ${JSON.stringify(modelNames)});
          })()`).then((left) => { for (const id of left ?? []) leftBehind.push(id); told = true; }),
          wait(6000),
        ]);
      } catch { /* the page is gone: said below */ }
      if (!told) leftBehind.push(...new Set([...models, ...modelNames]), "workspace (the page stopped answering)");
      openPages.delete(close);
      cleanupSync();
    })());
    openPages.add(close);

    await send("Page.enable");
    await send("Runtime.enable");
    await send("Network.enable");
    await size(w, h);
    await navigate(url);

    return { ev, send, size, until, shot, navigate, apiPost, errs, requests, models, modelNames, close };
  } catch (err) {
    cleanupSync();
    throw err;
  }
}

async function runPool(items, maxConcurrent, worker) {
  const results = new Array(items.length);
  let cursor = 0;
  const runners = Array.from({ length: Math.min(maxConcurrent, items.length) }, async () => {
    while (cursor < items.length) {
      const idx = cursor++;
      results[idx] = await worker(items[idx], idx);
    }
  });
  await Promise.all(runners);
  return results;
}

// ---------------------------------------------------------------------------
// Shared DOM inspection helpers
// ---------------------------------------------------------------------------

const CHECK_PAGE_SCRIPT = `(() => {
  const root = document.querySelector('.fi-root');
  if (!root) return { ok: false, reason: 'missing .fi-root' };
  const head = root.querySelector('.fi-head')?.textContent?.trim() || '';
  const text = root.innerText || '';
  const details = [...root.querySelectorAll('.fi-sections details')];
  const summaries = details.map(d => d.querySelector('summary')?.textContent?.trim() || '');
  const hasQuiz = summaries.some(s => /quick check/i.test(s));
  const hasChange = summaries.some(s => /change it/i.test(s));
  const notices = [];
  if (/cannot open|cannot show/i.test(text)) {
    const m = text.match(/[^.\\n]*(?:cannot open|cannot show)[^.\\n]*/i);
    notices.push(m ? m[0].trim() : 'cannot open/show');
  }
  if (/mixture of experts/i.test(text) && /no single row of neurons/i.test(text)) {
    notices.push('MoE router explanation');
  }
  return {
    ok: true,
    head,
    textLen: text.length,
    secCount: details.length,
    summaries,
    hasQuiz,
    hasChange,
    notices,
    hasNaN: /\\bNaN\\b/.test(text),
    hasUndefined: /\\bundefined\\b/.test(text),
    hasBlackBox: /black\\s*box/i.test(text),
    hasDice: /\\bdice\\b/i.test(text),
  };
})()`;

const CHECK_LAYOUT_SCRIPT = `(() => {
  const vw = window.innerWidth;
  const docSw = document.documentElement.scrollWidth;
  const mainEl = document.querySelector('.main');
  const mainSw = mainEl ? mainEl.scrollWidth : 0;
  const mainCw = mainEl ? mainEl.clientWidth : 0;
  const overflow = docSw > vw + 1 || (mainEl && mainSw > mainCw + 1);

  const clipped = [];
  const checkSelectors = [
    '.fi-head', '.fi-crumb', '.fi-tile b', '.fi-tile small', '.fi-az-name b',
    '.fi-find-input', '.fi-btn', '.fi-link-btn', '.fi-pill-link', '.g-btn', '.c-row b'
  ];
  // Text that runs out of its own button, tile or table cell.
  const root = document.querySelector('.fi-root');
  const texts = root && document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  for (let k = texts?.nextNode(); k; k = texts.nextNode()) {
    const p = k.parentElement, box = p.closest('button, td, th');
    if (!k.data.trim() || !box || p.closest('svg, [aria-hidden=true]') || !p.checkVisibility()) continue;
    let cut = p;
    while (cut !== box && getComputedStyle(cut).overflowX === 'visible') cut = cut.parentElement;
    if (getComputedStyle(cut).overflowX !== 'visible') continue;
    const range = document.createRange(); range.selectNodeContents(k);
    const t = range.getBoundingClientRect(), q = box.getBoundingClientRect();
    if (t.width > 2 && q.width > 2 && (t.right > q.right + 2 || t.left < q.left - 2)) clipped.push({ sel: box.tagName, kind: 'spills-out', text: k.data.trim().slice(0, 60), by: Math.round(Math.max(t.right - q.right, q.left - t.left)) });
  }

  const canvasCtx = document.createElement('canvas').getContext('2d');

  for (const sel of checkSelectors) {
    for (const el of document.querySelectorAll(sel)) {
      const rect = el.getBoundingClientRect();
      if (rect.width < 2 || rect.height < 2) continue;
      const cs = getComputedStyle(el);
      if (cs.visibility === 'hidden' || cs.display === 'none' || cs.opacity === '0') continue;

      if (el.tagName === 'INPUT' && el.placeholder && canvasCtx) {
        canvasCtx.font = cs.fontWeight + ' ' + cs.fontSize + ' ' + cs.fontFamily;
        const phW = canvasCtx.measureText(el.placeholder).width;
        const avail = el.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
        if (phW > avail + 2) {
          clipped.push({ sel, kind: 'placeholder', text: el.placeholder, phW: Math.round(phW), avail: Math.round(avail) });
        }
        continue;
      }

      if (cs.textOverflow === 'ellipsis' || cs.overflowX === 'auto' || cs.overflowX === 'scroll') continue;
      if ((cs.overflowX === 'hidden' || cs.overflowX === 'clip') && el.scrollWidth > el.clientWidth + 3) {
        clipped.push({
          sel,
          kind: 'horizontal-clip',
          text: (el.textContent || '').trim().slice(0, 60),
          sw: Math.round(el.scrollWidth),
          cw: Math.round(el.clientWidth),
        });
      }
      if (rect.right > vw + 2 && !el.closest('[style*="overflow"], .fi-map, table')) {
        clipped.push({
          sel,
          kind: 'off-right-edge',
          text: (el.textContent || '').trim().slice(0, 60),
          right: Math.round(rect.right),
          vw,
        });
      }
    }
  }

  return { vw, docSw, mainSw, mainCw, overflow, clipped: clipped.slice(0, 8) };
})()`;

// ---------------------------------------------------------------------------
// Suites
// ---------------------------------------------------------------------------

/** Pages that must stay where the reader left them. Between them they use every kind of page and every late detail. */
const STILL_PARTS = [
  "transformer", "layer-13", "layer-13/attention", "layer-13/attention/scores", "layer-13/mlp/neurons",
  "layers", "text/embedding", "next/stopping", "a-z",
];

/** Where one page stands: how far it is scrolled, what has the focus, and how high every block is. */
const STILL_SCRIPT = `((doc) => {
  // Frames share one focus, so a page is also asked whether it called for the focus, or lost the control that had it.
  const win = doc.defaultView, main = doc.querySelector('.main'), a = win.__control ?? doc.activeElement;
  const blocks = [...doc.querySelectorAll('.fi-head, .fi-way, .fi-foot, .fi-picture, .fi-picture > *, .fi-sections > *, .fi-map > *')];
  return {
    at: Math.round((main ? main.scrollTop : 0) + doc.scrollingElement.scrollTop),
    focus: win.__asked ? 'taken by ' + win.__asked : a ? (a.isConnected ? '' : 'gone: ') + a.tagName + ':' + (a.textContent || a.value || '').trim().slice(0, 40) : 'none',
    heights: blocks.map((e) => (e.className || e.tagName).toString().split(' ')[0] + ' ' + Math.round(e.getBoundingClientRect().height)).join(', '),
  };
})`;

/**
 * While the reader is still, nothing moves: not the page, not the focus, not the height of a block.
 * Every page is a frame of its own inside one browser, so all of them wait at the same time. The wait
 * covers one whole round of the app's regular requests, because those used to send the page to its top.
 */
async function suiteStill(ctx) {
  const failures = [];
  let watched = 0, rounds = 0, back = "";
  await runPool([{ w: 390, h: 844 }, { w: 1440, h: 900 }], 2, async (vp) => {
    const b = await openBrowser(ctx.chrome, `${ctx.baseUrl}/#flow/transformer`, vp);
    try {
      await b.until(`document.querySelector('[data-part-view="transformer"]')`, 25000);
      // Going back with the browser returns to where the reader was on that page.
      await b.ev(`location.hash = '#flow/layer-13/attention'`);
      await b.until(`document.querySelector('[data-part-view="attention"] .fi-sections')`);
      await wait(700);
      await b.ev(`document.querySelector('.main').scrollTop = 500`);
      await wait(200);
      const left = await b.ev(`document.querySelector('.main').scrollTop`);
      await b.ev(`document.querySelector('[data-action="next-part"]').click()`);
      await b.until(`document.querySelector('[data-part-view="qkv"]')`);
      await wait(300);
      const opened = await b.ev(`(${STILL_SCRIPT})(document)`);
      if (opened.at !== 0 || !opened.focus.startsWith("H1")) failures.push(`${vp.w}px: opening a part must start at its top, on its headline: ${opened.at} ${opened.focus}`);
      await b.ev(`history.back()`);
      await b.until(`document.querySelector('[data-part-view="attention"]')`);
      await wait(700);
      const returned = await b.ev(`document.querySelector('.main').scrollTop`);
      back += `${vp.w}px ${left}->${returned} `;
      if (left < 300 || Math.abs(returned - left) > 2) failures.push(`${vp.w}px: Back went to ${returned}, but the reader had left the page at ${left}`);

      const tInfo = () => b.requests.filter((u) => /\/api\/info$/.test(u)).length;
      await b.ev(`(() => {
        const box = document.createElement('div');
        box.style.cssText = 'position:fixed;inset:0;overflow:hidden;z-index:9999;background:#fff';
        for (const part of ${JSON.stringify(STILL_PARTS)}) {
          const f = document.createElement('iframe');
          f.dataset.part = part;
          f.style.cssText = 'position:absolute;left:0;top:0;border:0;width:${vp.w}px;height:${vp.h}px';
          f.src = '/#flow/' + part;
          box.append(f);
        }
        document.body.append(box);
      })()`);
      const each = (body) => b.ev(`[...document.querySelectorAll('iframe')].map((f) => { const doc = f.contentDocument, part = f.dataset.part; ${body} })`);
      await b.until(`[...document.querySelectorAll('iframe')].every((f) => f.contentDocument?.querySelector('.fi-sections, .fi-map, .fi-az-row'))`, 30000);
      await wait(2500);
      await each(`doc.querySelector('.main').scrollTop = 600; return 0`);
      await wait(300);
      // A control in view gets the focus, as it has after a reader used it.
      await each(`
        const from = (e) => Math.abs(e.getBoundingClientRect().top - ${vp.h} / 2);
        const can = [...doc.querySelectorAll('.fi-root summary, .fi-root button, .fi-root a')].filter((e) => !e.disabled && e.offsetParent);
        const win = doc.defaultView, focus = win.HTMLElement.prototype.focus;
        win.__control = can.sort((a, z) => from(a) - from(z))[0];
        win.__control?.focus({ preventScroll: true });
        win.HTMLElement.prototype.focus = function (o) { win.__asked = this.tagName + ' ' + (this.textContent || '').trim().slice(0, 30); return focus.call(this, o); };
        return 0;`);
      await wait(200);
      const first = await each(`return (${STILL_SCRIPT})(doc)`);
      first.forEach((s, i) => { if (/^(BODY|H1|none)/.test(s.focus)) failures.push(`${vp.w}px #flow/${STILL_PARTS[i]}: no control could take the focus, so nothing was proven`); });
      const t0 = Date.now(), info0 = tInfo();
      const moved = new Set();
      const watch = async () => {
        const now = await each(`return (${STILL_SCRIPT})(doc)`);
        now.forEach((s, i) => {
          const part = STILL_PARTS[i], was = first[i], sec = ((Date.now() - t0) / 1000).toFixed(1);
          const say = (what, a, z) => { const key = `${part} ${what}`; if (!moved.has(key)) { moved.add(key); failures.push(`${vp.w}px #flow/${part}: ${what} changed after ${sec}s without the reader: ${a} -> ${z}`); } };
          if (s.at !== was.at) say("position", was.at, s.at);
          if (s.focus !== was.focus) say("focus", was.focus, s.focus);
          if (s.heights !== was.heights) {
            const a = was.heights.split(", "), z = s.heights.split(", "), n = z.findIndex((x, k) => x !== a[k]);
            say("height", a[n], z[n]);
          }
        });
      };
      // At least 12 seconds, and until every page has made its regular request once more.
      while (Date.now() - t0 < 12000 || (tInfo() - info0 < STILL_PARTS.length + 1 && Date.now() - t0 < 24000)) {
        await watch();
        await wait(250);
      }
      await wait(800);
      await watch();
      if (tInfo() - info0 < STILL_PARTS.length + 1) failures.push(`${vp.w}px: the regular request did not come round, so nothing was proven`);
      first.forEach((s, i) => { if (s.at < 100 && STILL_PARTS[i] !== "transformer") failures.push(`${vp.w}px #flow/${STILL_PARTS[i]}: could not be scrolled, so nothing was proven`); });
      watched += first.length;
      rounds += tInfo() - info0;
      if (b.errs.length) failures.push(`${vp.w}px: errors: ${b.errs.slice(0, 3).join(" | ")}`);
    } finally {
      await b.close();
    }
  });
  return { suite: "still", pass: failures.length === 0, summary: `pages=${watched}, regular requests seen=${rounds}, back=${back.trim()}`, failures };
}

/** Small tools inside the page: press a button by its words, type, and hold an answer back as a slow server would. */
const PAGE_TOOLS = `(() => {
  const real = window.fetch.bind(window), holds = [];
  window.fetch = async (u, o) => {
    const h = holds.find((x) => x.left > 0 && x.re.test(String(u)));
    if (h) h.left--;
    if (h?.lose) { h.hit++; return new Response('{"detail":"lost on the way"}', { status: 503, headers: { 'Content-Type': 'application/json' } }); }
    if (h?.before) { h.hit++; await h.gate; return real(u, o); }
    const r = await real(u, o);
    if (h) { h.hit++; await h.gate; }
    return r;
  };
  const shown = (e) => e.offsetParent !== null;
  window.__t = {
    /** Keep an answer back until free(). \`before\` keeps the question back instead, \`lose\` answers with an error. */
    hold(re, n = 1, how = {}) { const h = { re: new RegExp(re), left: n, hit: 0, ...how }; h.gate = new Promise((ok) => { h.free = ok; }); holds.push(h); return holds.length - 1; },
    hit: (i) => holds[i].hit,
    free(i) { holds[i].left = 0; holds[i].free(); },
    btn(re, root = document) { const b = [...root.querySelectorAll('button, a')].find((e) => shown(e) && !e.disabled && new RegExp(re, 'i').test((e.textContent || '').trim())); if (!b) throw new Error('no button ' + re); return b; },
    press(re, root) { this.btn(re, root).click(); },
    type(sel, v) {
      const e = [...document.querySelectorAll(sel)].find(shown); if (!e) throw new Error('no field ' + sel);
      const proto = e.tagName === 'SELECT' ? HTMLSelectElement : e.tagName === 'TEXTAREA' ? HTMLTextAreaElement : HTMLInputElement;
      Object.getOwnPropertyDescriptor(proto.prototype, 'value').set.call(e, v);
      e.dispatchEvent(new Event(e.tagName === 'SELECT' ? 'change' : 'input', { bubbles: true }));
    },
    async api(path, body, method) {
      const headers = { 'X-Lab-Workspace': sessionStorage.getItem('glassbox.workspace') };
      if (body !== undefined) headers['Content-Type'] = 'application/json';
      const r = await real('/api' + path, { method: method || (body === undefined ? 'GET' : 'POST'), headers, body: body === undefined ? undefined : JSON.stringify(body) });
      const answer = (await r.text()).trim();
      let d; try { d = JSON.parse(answer); } catch { d = JSON.parse(answer.split('\\n').pop()); } // a stream: its last line tells how it ended
      if (!r.ok) throw new Error(path + ' ' + r.status + ' ' + JSON.stringify(d).slice(0, 200)); return d;
    },
    root: () => document.querySelector('.fi-root'),
    said: () => (document.querySelector('.fi-root, .flow-col') || document.body).innerText,
    top: () => document.querySelector('.main').scrollTop,
  };
})()`;

/** A very small untrained model of one family. */
const tiny = (family, change = {}) => ({
  ...MODEL_CASES.find((m) => (family === "gpt2" ? m.id === "gpt2-plain" : m.id === "mha-untied")).spec,
  name: `chk-edge-${family}-${Date.now().toString(36).slice(-5)}${Math.random().toString(36).slice(2, 5)}`, ...change,
});
/** Make a model and use it in this page’s workspace. It is deleted when the page is closed. */
async function makeModel(b, spec) {
  b.modelNames.push(spec.name);
  const made = await b.ev(`(async () => {
    const tok = sessionStorage.getItem('glassbox.workspace');
    const r = await fetch('/api/builder/create', { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Lab-Workspace': tok }, body: ${JSON.stringify(JSON.stringify({ spec, activate: true }))} });
    const d = await r.json();
    return { status: r.status, id: d.model_id, text: JSON.stringify(d).slice(0, 300) };
  })()`);
  if (made.id) b.models.push(made.id);
  if (made.status >= 400) throw new Error(`could not make ${spec.name}: ${made.status} ${made.text}`);
  return spec.name;
}

/** A browser with a text and settings of its own, on the page asked for. */
async function startCase(ctx, { hash, wait: sel, setup = [], model = null, w = 1440, h = 900, scripts = [] }) {
  const b = await openBrowser(ctx.chrome, `${ctx.baseUrl}/#flow/transformer`, { w, h });
  try {
    await b.until(`document.querySelector('[data-part-view="transformer"]')`, 25000);
    await b.send("Page.addScriptToEvaluateOnNewDocument", { source: PAGE_TOOLS });
    for (const source of scripts) await b.send("Page.addScriptToEvaluateOnNewDocument", { source });
    await b.ev(PAGE_TOOLS);
    if (model) await makeModel(b, model);
    for (const [path, body] of setup) await b.ev(`__t.api(${JSON.stringify(path)}, ${JSON.stringify(body)}).then(() => 0)`);
    await b.ev(`location.hash = ${JSON.stringify(hash)}`);
    await b.send("Page.reload", {});
    await wait(300);
    await b.until(`window.__t && document.querySelector(${JSON.stringify(sel)})`, 25000);
    await wait(300);
    b.errs.length = 0;
    return b;
  } catch (e) {
    await b.close();
    throw e;
  }
}
const view = (part) => `[data-part-view="${part}"]`;
const raw = (text) => ["/compose", { mode: "raw", raw: text }];
/** Change the text on the Prompt page, without running it yet. */
async function retype(b, text) {
  await b.ev(`location.hash = '#flow/prompt'`);
  await b.until(`document.querySelector('${view("prompt")}')`);
  await wait(150);
  await b.ev(`document.querySelector('textarea[aria-label="Prompt text"]') ? 0 : __t.press('^Change', document.querySelector('[data-station="1"]'))`);
  await b.until(`document.querySelector('textarea[aria-label="Prompt text"]')`);
  await b.ev(`__t.type('textarea[aria-label="Prompt text"]', ${JSON.stringify(text)})`);
  await wait(80);
  await b.ev(`__t.press('^Apply$', document.querySelector('[data-station="1"]'))`);
  await b.until(`/hasn.t been run yet/.test(document.body.innerText)`);
}

/** Rare moments: late answers, repeated layers, other settings. Each one was a fault once. */
const EDGE_CASES = {
  /** A shorter text while a page still holds details of the longer one. */
  async "shorter-text"(ctx, fail) {
    for (const [part, sel] of [["heads", ".fa-heads"], ["scores", ".fa-rows"]]) {
      const b = await startCase(ctx, { hash: `#flow/layer-0/attention/${part}`, wait: sel, setup: [raw("The capital of France is Paris")] });
      try {
        await retype(b, "Hi");
        await b.ev(`location.hash = '#flow/layer-0/attention/${part}'`);
        await b.until(`document.querySelector('${view(part)}')`);
        const h = await b.ev(`__t.hold('/api/flow/(inside|match)', 9)`);
        await b.ev(`__t.press('^Rerun now')`);
        await b.until(`__t.hit(${h}) > 0`);
        await wait(300);
        const during = await b.ev(`__t.root() ? __t.root().innerText : 'BLANK PAGE'`);
        if (during === "BLANK PAGE") { fail(`${part}: the page went blank: ${b.errs[0]?.slice(0, 160)}`); continue; }
        const old = during.match(/France|Paris|capital/);
        if (old) fail(`${part}: “${old[0]}” from the old text is still shown beside the new text`);
        await b.ev(`__t.free(${h})`);
        await b.until(`document.querySelector(${JSON.stringify(sel)}) && /Hi/.test(__t.root().innerText)`, 8000).catch(() => fail(`${part}: the new text never appeared`));
        if (b.errs.length) fail(`${part}: ${b.errs[0].slice(0, 200)}`);
      } finally { await b.close(); }
    }
  },

  /** Leave Flow while it is asking, change the text elsewhere, come back: the old answer must not win. */
  async "left-and-back"(ctx, fail) {
    const b = await startCase(ctx, { hash: "#flow/transformer", wait: view("transformer"), setup: [raw("The capital of France is")] });
    try {
      await retype(b, "The capital of Italy is");
      const h = await b.ev(`__t.hold('/api/flow$')`);
      await b.ev(`__t.press('^Rerun now')`);
      await b.until(`__t.hit(${h}) > 0`);
      await b.ev(`(async () => { __t.press('^Debug', document.querySelector('header')); })()`);
      await b.until(`!__t.root()`);
      await b.until(`[...document.querySelectorAll('textarea[aria-label="Raw prompt"]')].length`);
      await b.ev(`__t.type('textarea[aria-label="Raw prompt"]', 'Roses are')`);
      await wait(80);
      await b.ev(`__t.press('^Apply prompt')`);
      await wait(400);
      await b.ev(`__t.press('^Flow', document.querySelector('header'))`);
      await wait(1200);
      await b.ev(`location.hash = '#flow/ids'`);
      await b.until(`document.querySelector('${view("ids")}')`);
      await wait(300);
      await b.ev(`__t.free(${h})`);
      await wait(900);
      const said = await b.ev(`__t.root().innerText`);
      if (/Italy|capital/.test(said)) fail("the answer for the old text replaced the newer one");
      if (!/oses \(place 1\)/.test(said)) fail(`the newer text is not shown: ${said.slice(0, 160).replace(/\s+/g, " ")}`);
    } finally { await b.close(); }
  },

  /** The same layer run twice: each time keeps its own place in the pickers, the labels, the link, Next and Back. */
  async "layer-twice"(ctx, fail) {
    const b = await startCase(ctx, { hash: "#flow/layers", wait: ".fi-lens-grid", setup: [raw("The capital of France is"), ["/knobs", { layer_order: [0, 2, 0, 3] }]] });
    const slot = `Number([...document.querySelectorAll('.fi-layer-select')].find((s) => /layer/i.test(s.getAttribute('aria-label')))?.value ?? -1)`;
    const state = async () => ({ slot: await b.ev(slot), hash: await b.ev("location.hash"), crumb: await b.ev(`document.querySelector('.fi-crumb').innerText.replace(/\\s+/g, ' ')`) });
    try {
      await b.ev(`document.querySelectorAll('.fi-lens-cell')[3].click()`);
      await wait(250);
      const on = await b.ev(`[...document.querySelectorAll('.fi-lens-cell')].map((c, i) => c.getAttribute('aria-pressed') === 'true' ? i : -1).filter((i) => i >= 0).join()`);
      if (on !== "3") fail(`picking the second layer 0 marks box ${on}, not box 3`);
      await b.ev(`__t.press('^Open layer')`);
      await b.until(`document.querySelector('${view("layer")}')`);
      await wait(300);
      let s = await state();
      if (s.slot !== 2) fail(`the second layer 0 opened place ${s.slot} in the run, not 2`);
      if (!/Layer 0, second time/.test(s.crumb)) fail(`the path says “${s.crumb}”`);
      await b.ev(`document.querySelector('[data-action="next-part"]').click()`);
      await b.until(`document.querySelector('${view("norm1")}')`);
      await b.ev(`document.querySelector('[data-action="next-part"]').click()`);
      await b.until(`document.querySelector('${view("attention")} .fi-layer-select')`);
      await wait(200);
      s = await state();
      if (s.slot !== 2) fail(`after Next, attention shows place ${s.slot}, not 2`);
      await b.ev(`history.back()`); await wait(300); await b.ev(`history.back()`);
      await b.until(`document.querySelector('${view("layer")}')`); await wait(300);
      s = await state();
      if (s.slot !== 2) fail(`after Back, the layer page shows place ${s.slot}, not 2`);
      await b.send("Page.reload", {}); await wait(400);
      await b.until(`window.__t && document.querySelector('${view("layer")} .fi-layer-select')`, 20000); await wait(400);
      s = await state();
      if (s.slot !== 2) fail(`the link ${s.hash} opened place ${s.slot}, not 2`);
      if (b.errs.length) fail(b.errs[0].slice(0, 200));
    } finally { await b.close(); }
  },

  /** Undo after "Skip this layer" brings back the exact order there was. */
  async "undo-skip"(ctx, fail) {
    const order = [2, 0, 2, 1];
    const b = await startCase(ctx, { hash: "#flow/layers", wait: ".fi-lens-grid", setup: [raw("The capital of France is"), ["/knobs", { layer_order: order }]] });
    const now = () => b.ev(`__t.api('/state').then((s) => JSON.stringify(s.knobs.layer_order))`);
    try {
      await b.ev(`document.querySelectorAll('.fi-lens-cell')[2].click()`); await wait(200);
      await b.ev(`document.querySelectorAll('.fi-lens-cell')[1].click()`); await wait(300);
      await b.ev(`__t.press('^Skip this layer')`); await wait(500);
      const skipped = await now();
      if (skipped !== "[0,1]") fail(`skipping layer 2 gave ${skipped}`);
      await b.ev(`__t.press('^Rerun now')`); await b.until(`!/hasn.t been run yet/.test(document.body.innerText)`); await wait(300);
      await b.ev(`__t.press('^Undo$')`); await wait(500);
      const back = await now();
      if (back !== JSON.stringify(order)) fail(`undo gave ${back}, the order was ${JSON.stringify(order)}`);
    } finally { await b.close(); }
  },

  /** A setting changed on a page moves neither the page nor the focus, also when its answer comes late. */
  async "settings-stay"(ctx, fail) {
    await runPool([390, 1440], 2, async (w) => {
      const b = await startCase(ctx, { hash: "#flow/layer-13/attention", wait: `${view("attention")} [data-testid="attn-head"]`, w, h: 844 });
      const check = async (name, sel, act, done, hold) => {
        await b.ev(`(() => { const e = ${sel}; const m = document.querySelector('.main'); m.scrollTop = 0; m.scrollTop = Math.max(0, e.getBoundingClientRect().top - 260); e.focus({ preventScroll: true }); window.__e = e; })()`);
        await wait(120);
        const from = await b.ev(`__t.top()`), h = hold ? await b.ev(`__t.hold(${JSON.stringify(hold)}, 4)`) : null;
        await b.ev(act);
        const look = async (when) => {
          const s = await b.ev(`({ at: __t.top(), here: document.activeElement === (${sel}), who: document.activeElement?.tagName + ' ' + (document.activeElement?.textContent || '').trim().slice(0, 40) })`);
          if (Math.abs(s.at - from) > 1) fail(`${w}px ${name}: the page moved from ${Math.round(from)} to ${Math.round(s.at)} ${when}`);
          if (!s.here) fail(`${w}px ${name}: the focus went to “${s.who}” ${when}`);
        };
        await wait(400);
        if (h !== null) { await look("while waiting"); if (/another head|press a head/.test(name) && !/Still showing head/.test(await b.ev(`document.querySelector('.fi-late')?.textContent || ''`))) fail(`${w}px ${name}: does not say that the numbers are of the head before`); await b.ev(`__t.free(${h})`); }
        await b.until(done, 8000);
        await wait(300);
        await look("afterwards");
      };
      const pick = (label) => `document.querySelector('.fi-layer-select[aria-label="${label}"]')`;
      const set = (label, v) => `(() => { const e = ${pick(label)}; Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set.call(e, '${v}'); e.dispatchEvent(new Event('change', { bubbles: true })); })()`;
      const inside = "/api/flow/inside";
      try {
        await check("attention, another head", pick("Head"), set("Head", 2), `${pick("Head")}?.value === '2' && !document.querySelector('[data-waiting]')`, inside);
        await check("attention, another layer", pick("Layer"), set("Layer", 5), `${pick("Layer")}?.value === '5' && document.querySelector('.fi-sections')`, inside);
        const open = async (part, sel) => { await b.ev(`location.hash = '#flow/layer-13/${part}'`); await b.until(`document.querySelector('${sel}')`); await wait(500); };
        await open("attention/heads", ".fa-heads button");
        const third = `document.querySelectorAll('.fa-heads button')[7]`;
        await check("heads, press a head", third, `${third}.click()`, `${third}?.getAttribute('aria-pressed') === 'true'`, inside);
        await open("attention/scores", ".fa-rows button");
        const row = `document.querySelectorAll('.fa-rows button')[1]`;
        await check("scores, press a word", row, `${row}.click()`, `${row}?.getAttribute('aria-pressed') === 'true'`, "/api/flow/match");
        await open("mlp/neurons", ".fi-layer-select");
        await check("neurons, another layer", pick("Layer"), set("Layer", 6), `${pick("Layer")}?.value === '6'`, "/api/flow/(inside|mlp)");
        if (b.errs.length) fail(`${w}px: ${b.errs[0].slice(0, 200)}`);
      } finally { await b.close(); }
    });
  },

  /** A page opened with a button starts at its top, also the second time. Only the browser's Back goes to the old place. */
  async "opens-at-top"(ctx, fail) {
    const b = await startCase(ctx, { hash: "#flow/transformer", wait: view("transformer"), w: 390, h: 844 });
    try {
      await b.ev(`document.querySelector('.main').scrollTop = 900`); await wait(200);
      const left = await b.ev(`__t.top()`);
      await b.ev(`document.querySelector('[data-part="stopping"]').click()`); await b.until(`document.querySelector('${view("stopping")}')`); await wait(300);
      await b.ev(`history.back()`); await b.until(`document.querySelector('${view("transformer")}')`); await wait(700);
      if (Math.abs(await b.ev(`__t.top()`) - left) > 2) fail(`Back went to ${await b.ev(`__t.top()`)}, not to ${left}`);
      await b.ev(`document.querySelector('[data-action="flow-home"]').click()`); await b.until(`document.querySelector('.w-root .w-step')`, 15000); await wait(300);
      await b.ev(`document.querySelector('.w-modes button')?.click()`); await b.until(`document.querySelector('${view("transformer")}')`, 15000); await wait(700);
      const top = await b.ev(`__t.top()`);
      if (top > 2) fail(`the map opened ${top} pixels down`);
    } finally { await b.close(); }
  },

  /** The text changed behind the page’s back and the first tries to fetch it fail. The page must still get there. */
  async "late-details"(ctx, fail) {
    const b = await startCase(ctx, { hash: "#flow/layer-3/attention", wait: `${view("attention")} .fi-tile`, setup: [raw("The capital of France is")] });
    try {
      await b.ev(`__t.hold('/api/state$', 2, { lose: true })`);
      await b.ev(`__t.api('/context', { op: 'replace', index: 3, id: 7042 }).then(() => 0)`);
      const word = await b.ev(`__t.api('/flow').then((f) => f.tokens[3].text.trim())`);
      await b.ev(`location.hash = '#flow/layer-4/attention'`);
      await b.until(`__t.root()?.innerText.includes(${JSON.stringify(word)}) && document.querySelector('${view("attention")} .fi-tile')`, 9000).catch(() => fail(`“${word}” never appeared: the page keeps waiting`));
      if (await b.ev(`__t.hit(0)`) < 2) fail("the lost answers were never asked for");
      // The new answer itself gets lost: the page says so and offers to run again.
      await b.ev(`__t.hold('/api/flow$', 1, { lose: true })`);
      await b.ev(`__t.api('/context', { op: 'replace', index: 3, id: 260 }).then(() => 0)`);
      const next = await b.ev(`__t.api('/flow').then((f) => f.tokens[3].text.trim())`);
      await b.ev(`location.hash = '#flow/layer-5/attention'`);
      await b.until(`__t.hit(1) === 1`, 9000);
      await b.until(`[...document.querySelectorAll('button')].some((e) => /^Rerun/.test(e.textContent.trim()) && !e.disabled)`, 5000).catch(() => fail("a lost answer leaves no way to run again"));
      await b.ev(`__t.press('^Rerun')`);
      await b.until(`__t.root()?.innerText.includes(${JSON.stringify(next)}) && document.querySelector('${view("attention")} .fi-tile')`, 9000).catch(() => fail(`“${next}” never appeared after running again`));
    } finally { await b.close(); }
  },

  /** The totals of the model were asked for with the old text. The next text must ask for its own. */
  async "late-weights"(ctx, fail) {
    const b = await startCase(ctx, { hash: "#flow/walk/job", wait: '[data-walk="job"] .w-step', setup: [raw("The capital of France is")] });
    try {
      const h = await b.ev(`__t.hold('/api/weights$', 1, { before: true })`);
      await b.ev(`location.hash = '#flow/model'`);
      await b.until(`__t.hit(${h}) === 1`, 8000);
      await retype(b, "Roses are red");
      await b.ev(`__t.press('^Rerun now')`).catch(() => {});
      await b.until(`/Roses/.test(__t.said()) && !/hasn.t been run yet/.test(document.body.innerText)`, 9000);
      await b.ev(`location.hash = '#flow/model'`);
      await b.until(`document.querySelector('${view("model")}')`);
      await b.ev(`__t.free(${h})`);
      await b.until(`/106,202,880/.test(__t.root().textContent)`, 8000).catch(() => fail("the learned numbers per part never appeared"));
    } finally { await b.close(); }
  },

  /** The text changed while old saved work was kept: the answer and the layers are two runs, and the page says so. */
  async "kept-cache"(ctx, fail) {
    const b = await startCase(ctx, { hash: "#flow/unembedding?word=7042", wait: view("unembedding"), setup: [
      raw("The capital of France is"), ["/flow"], ["/policy", { policy: "keep" }], ["/context", { op: "replace", index: 3, id: 7042 }],
    ] });
    const open = async (part) => { await b.ev(`location.hash = '#flow/${part}'`); await b.until(`document.querySelector('${view(part.split("/").pop().replace("layer-3", "layer").split("?")[0])}')`); await wait(600); };
    try {
      const f = await b.ev(`__t.api('/flow').then((f) => ({ fresh: f.fresh, top: f.top[0], n: f.logits.ids.indexOf(7042), v: f.logits.values[f.logits.ids.indexOf(7042)] }))`);
      if (!f.fresh) return fail("this set-up no longer gives two runs");
      const said = () => b.ev(`document.querySelector('[data-testid="fresh-note"]')?.innerText ?? ''`);
      for (const part of ["layers", "layer-3", "layer-3/attention", "stream", "unembedding"]) {
        await open(part);
        const s = await said();
        if (!/saved work/.test(s)) fail(`${part}: nothing says that the answer comes from another run`);
      }
      await open("unembedding?word=7042");
      await b.until(`document.querySelector('[data-testid="score-table"]')`, 8000);
      const sum = await b.ev(`document.querySelector('[data-testid="score-table"]').querySelector('tbody tr:last-child').textContent`);
      const out = await b.ev(`document.querySelector('.fa-rows .hot em').innerText`);
      if (!sum.includes(out)) fail(`the list says ${out}, the sum below it ends at ${sum.replace(/\s+/g, " ")}`);
      await open("cache");
      if (/The result is the same either way/.test(await b.ev(`document.querySelector('.fi-root').textContent`))) fail("the KV cache page still promises the same result");
      await b.ev(`location.hash = '#flow/ids'`); await b.until(`document.querySelector('${view("ids")}')`);
      if (await said()) fail("the note is also on a page it has nothing to do with");
    } finally { await b.close(); }
  },

  /** A model with a fixed number of places, all taken: Flow says so and offers nothing it cannot do. */
  async "full-text"(ctx, fail) {
    const b = await startCase(ctx, { hash: "#flow/next", wait: view("next"), model: tiny("gpt2", { max_position_embeddings: 32 }), setup: [raw("a".repeat(31))] });
    const count = () => b.ev(`__t.api('/state').then((s) => s.tokens.length)`);
    try {
      await b.until(`!document.querySelector('[data-action="play-words"]').disabled`, 8000);
      await b.ev(`document.querySelector('[data-action="play-words"]').click()`);
      await b.until(`document.querySelector('[data-testid="text-full"]')`, 9000).catch(() => fail("nothing says that the text is full"));
      if (await count() !== 32) fail(`the text has ${await count()} tokens, the model has 32 places`);
      const s = await b.ev(`document.querySelector('[data-testid="text-full"]')?.innerText ?? ''`);
      if (s && !/32/.test(s)) fail(`the message does not name the limit: ${s}`);
      if (!await b.ev(`document.querySelector('[data-action="add-word"]').disabled`)) fail("Add can still be pressed");
      const again = await b.ev(`__t.api('/generate', { n: 1 }).then(() => 0, () => 0).then(() => __t.api('/flow')).then((f) => f.tokens.length, (e) => String(e))`).catch((e) => e.message);
      if (again !== 32) fail(`after one more try the text cannot be read any more: ${again}`);
      if (b.errs.length) fail(b.errs[0].slice(0, 200));
    } finally { await b.close(); }
  },

  /** The causal rule switched off: the mask and the map draw what the model really did. */
  async "mask-off"(ctx, fail) {
    const b = await startCase(ctx, { hash: "#flow/layer-5/attention/mask", wait: ".fa-tri", setup: [raw("The capital of France is Paris"), ["/knobs", { causal: false }]] });
    try {
      const mask = await b.ev(`({ no: document.querySelectorAll('.fa-tri .no').length, text: __t.root().textContent })`);
      if (mask.no) fail(`mask: ${mask.no} squares are drawn as blocked`);
      if (/No (word|token) may look ahead|is replaced before shares|held back in the same way/i.test(mask.text)) fail("mask: the text still says that nobody looks ahead");
      await b.ev(`location.hash = '#flow/layer-5/attention/map'`);
      await b.until(`document.querySelector('.fa-map canvas')`); await wait(500);
      await b.ev(`document.querySelector('.fa-map canvas').focus()`);
      const key = (k) => b.ev(`document.querySelector('.fa-map canvas').dispatchEvent(new KeyboardEvent('keydown', { key: '${k}', bubbles: true }))`);
      for (let i = 0; i < 8; i++) { await key("ArrowUp"); await key("ArrowRight"); }
      await wait(150);
      const read = await b.ev(`document.querySelector('#fa-map-read').innerText`);
      const w = await b.ev(`__t.api('/attention?slot=5&head=0&start=0&size=6').then((a) => { const d = Uint8Array.from(atob(a.pattern.b64), (c) => c.charCodeAt(0)); return a.pattern.dtype === 'u8' ? a.pattern.lo + d[5] / 255 * (a.pattern.hi - a.pattern.lo) : new Float32Array(d.buffer)[5]; })`);
      if (!/The.*(gives).*Paris/s.test(read)) fail(`map: the first word looking at the last one reads “${read}” (share ${w.toFixed(3)})`);
      const map = await b.ev(`__t.root().textContent`);
      if (/empty corner is the future|Why is the upper right corner empty/.test(map)) fail("map: the text still calls the corner empty");
      await b.ev(`location.hash = '#flow/layer-5/attention'`); await b.until(`document.querySelector('${view("attention")} [data-part="map"] rect')`); await wait(400);
      const hollow = await b.ev(`document.querySelectorAll('[data-part="map"] rect[fill="none"]').length`);
      if (hollow) fail(`attention: the small map leaves out ${hollow} squares`);
    } finally { await b.close(); }
  },

  /** An edit on one head: the page says where it acts, and shows what the head really gave. */
  async "edited-head"(ctx, fail) {
    for (const [name, iv, where, sum] of [
      ["off", { type: "head", mode: "zero", heads: [2] }, /result/i, /nothing/i],
      ["shares", { type: "attn_force", key: 0, heads: [2] }, /shares/i, null],
    ]) {
      const b = await startCase(ctx, { hash: "#flow/layer-5/attention/sum?head=2", wait: ".fa-add", setup: [raw("The capital of France is"), ["/interventions", { layers: [5], ...iv }]] });
      try {
        const s = await b.ev(`({ note: document.querySelector('[data-testid="edited-note"]')?.innerText ?? '', gave: document.querySelector('[data-testid="head-gave"]')?.innerText ?? '' })`);
        if (!where.test(s.note)) fail(`${name}: the note does not say where the edit acts: “${s.note}”`);
        if (sum && !/edit changes what/.test(await b.ev(`document.querySelector('.fi-head').textContent`))) fail(`${name}: the headline still says what the head takes home`);
        if (sum && !sum.test(s.gave)) fail(`${name}: the page does not show that the head gave nothing: “${s.gave}”`);
      } finally { await b.close(); }
    }
  },

  /** The chance to stop is named, is given again after the settings, and nothing is called finished too early. */
  async "stop-chance"(ctx, fail) {
    const end = 2, ask = ["/compose", { mode: "chat", messages: [{ role: "user", content: "Say yes." }] }];
    const boost = ["/interventions", { type: "logit_bias", token: end, bias: 40 }];
    const see = async (setup, on, run) => {
      const b = await startCase(ctx, { hash: "#flow/stopping", wait: view("stopping"), setup });
      try { await run(b, await b.ev(`({ own: document.querySelector('[data-testid="stop-chance"]')?.innerText ?? '', after: document.querySelector('[data-testid="stop-after"]')?.innerText ?? '', text: __t.root().innerText, done: Boolean(document.querySelector('[data-testid="reply-finished"]')) })`)); } catch (e) { fail(`${on}: ${e.message.slice(0, 200)}`); } finally { await b.close(); }
    };
    await see([ask, boost], "boosted", async (b, s) => {
      if (!/100%|99/.test(s.after)) fail(`boosted: the chance after the settings is not shown: “${s.after}”`);
      if (!/model.s own/i.test(s.text)) fail("boosted: the first chance is not named as the model’s own");
      if (!/next pick is the end marker/i.test(s.text)) fail("boosted: the next pick is the end marker, and the page does not say so");
      if (/reply is finished\./i.test(s.text.replace(/Once you add it, the reply is finished\./i, ""))) fail("boosted: the reply is called finished before the marker is added");
    });
    await see([ask, boost, ["/sampler", { ignore_eos: true }]], "carry on", async (b, s) => {
      if (s.done || /reply is finished/i.test(s.text)) fail("carry on: the reply is called finished although the settings go on past the end marker");
      await b.ev(`location.hash = '#flow/next'`); await b.until(`document.querySelector('${view("next")}')`); await wait(200);
      if (/reply is finished/i.test(await b.ev(`__t.root().innerText`))) fail("carry on: the next page calls it finished");
    });
    await see([ask, ["/interventions", { type: "logit_bias", token: end, ban: true }]], "banned", async (b, s) => {
      if (!/0%|cannot|never/i.test(s.after)) fail(`banned: the page does not say that it cannot be picked: “${s.after}”`);
    });
  },

  /** In a long text a late word’s look at an early one can be seen. */
  async "far-words"(ctx, fail) {
    const b = await startCase(ctx, { hash: "#flow/layer-5/attention/map", wait: ".fa-map canvas", w: 390, h: 844, setup: [raw("The capital of France is Paris. ".repeat(30))] });
    try {
      await b.ev(`__t.press('^Every token$')`); await wait(500);
      const T = await b.ev(`__t.api('/state').then((s) => s.tokens.length)`);
      const pick = async (label, v) => { await b.ev(`__t.type('select[aria-label="${label}"]', '${v}')`); await wait(500); };
      const last = await b.ev(`document.querySelector('select[aria-label="Tokens that look"]')?.options.length ?? 0`);
      if (!last) return fail("rows and columns cannot be moved on their own");
      await pick("Tokens that look", last - 1); await pick("Tokens looked at", 0);
      await b.until(`document.querySelector('.fa-map canvas')`); // the map is away while a new part of it loads
      await b.ev(`document.querySelector('.fa-map canvas').focus()`);
      const key = (k) => b.ev(`document.querySelector('.fa-map canvas').dispatchEvent(new KeyboardEvent('keydown', { key: '${k}', bubbles: true }))`);
      for (let i = 0; i < 40; i++) { await key("ArrowDown"); await key("ArrowLeft"); }
      await wait(200);
      const read = await b.ev(`document.querySelector('#fa-map-read').innerText`);
      const head = await b.ev(`document.querySelector('[data-testid="attn-head"]').value`);
      const w = await b.ev(`__t.api('/flow/inside?slot=5&head=${head}').then((d) => d.query.keys[0].w)`);
      const want = w >= 0.995 ? "99%+" : w > 0 && w < 0.005 ? "under 1%" : `${Math.round(w * 100)}%`;
      if (!read.includes(want)) fail(`the last of ${T} tokens gives the first one ${want}, the map says “${read.replace(/\s+/g, " ")}”`);
    } finally { await b.close(); }
  },

  /** Another kind of model: nothing on any step or part speaks of sharing, a gate or turning that it does not have. */
  async "other-model"(ctx, fail) {
    const b = await startCase(ctx, { hash: "#flow/model", wait: view("model"), model: tiny("gpt2"), setup: [raw("The capital of France is")] });
    const no = /share a set|grouped-query|makes the gate|a gate that says|SwiGLU gate|RMSNorm|Rotary position|dials are turned|turned like the hands/;
    try {
      await b.until(`/learned numbers|parameters/i.test(__t.root().innerText)`); await wait(500);
      const w = await b.ev(`__t.api('/weights').then((r) => { const n = (re) => r.tensors.filter((t) => re.test(t.name)).reduce((a, t) => a + t.numel, 0); return { word: n(/wte/), place: n(/wpe/) }; })`);
      const facts = await b.ev(`__t.root().textContent`);
      if (facts.includes((w.word + w.place).toLocaleString("en-US"))) fail(`the word table is said to have ${(w.word + w.place).toLocaleString("en-US")} numbers, it has ${w.word.toLocaleString("en-US")}`);
      if (!facts.includes(w.place.toLocaleString("en-US"))) fail("the table of places is not counted by name");
      for (const part of ["layer-0/attention/qkv", "layer-0/attention/position", "layer-0/mlp", "layer-0/mlp/widen", "layer-0/mlp/neurons", "unembedding"]) {
        await b.ev(`location.hash = '#flow/${part}'`); await b.until(`document.querySelector('${view(part.split("/").pop())}')`); await wait(350);
        const hit = (await b.ev(`document.querySelector('.fi-sheet').textContent`)).match(no);
        if (hit) fail(`${part}: “${hit[0]}”`);
      }
      for (const id of ["level", "query", "position", "think", "answers", "compare"]) {
        await b.ev(`location.hash = '#flow/walk/${id}'`);
        await waitWalkReady(b);
        const cur = await b.ev(`document.querySelector('.w-root')?.dataset.walk || ''`);
        const hit = (await b.ev(`document.querySelector('.w-root')?.innerText || ''`)).match(no);
        if (hit) fail(`step “${cur || id}”: “${hit[0]}”`);
      }
    } finally { await b.close(); }
  },

  /** Another model while old numbers are still on their way or kept: none of them may be shown for the new one. */
  async "new-model"(ctx, fail) {
    const b = await startCase(ctx, { hash: "#flow/model", wait: view("model") });
    try {
      await b.until(`/134,515,008/.test(__t.root().textContent)`, 10000);
      const h = await b.ev(`__t.hold('/api/weights', 9)`);
      const name = await makeModel(b, tiny("llama"));
      await b.until(`document.querySelector('.fi-model-banner, .fi-root') && __t.root()?.innerText.includes(${JSON.stringify(name)})`, 20000);
      await wait(400);
      if (/134,515,008/.test(await b.ev(`__t.root().textContent`))) fail("the totals of the model before are shown for the new one");
      await b.ev(`__t.free(${h})`);
      const total = await b.ev(`__t.api('/weights').then((r) => r.tensors.reduce((a, t) => a + t.numel, 0).toLocaleString('en-US'))`);
      await b.until(`__t.root().textContent.includes(${JSON.stringify(total)})`, 8000).catch(() => fail(`the new total ${total} never appeared`));
    } finally { await b.close(); }
  },

  /** Every layer, the lists of layers and the attention page give one answer to “where does this layer look?”. */
  async "one-story"(ctx, fail) {
    const b = await startCase(ctx, { hash: "#flow/walk/every-layer", wait: ".we-screen" });
    try {
      const real = await b.ev(`__t.api('/flow').then((f) => {
        const raw = atob(f.looks.w.b64), bytes = Uint8Array.from(raw, (c) => c.charCodeAt(0)), scale = f.looks.w.dtype === 'f32' ? 1 : 0;
        const w = scale ? new Float32Array(bytes.buffer) : Array.from(bytes, (x) => x / 255), T = f.tokens.length;
        return f.looks.head.map((h, s) => { let a = 0; for (let i = 0; i < T; i++) if (w[s * T + i] > w[s * T + a]) a = i; return { i: a, raw: f.tokens[a].text, text: f.tokens[a].text.trim(), head: h[a] }; });
      })`);
      const slots = [0, 4, 13].filter((s) => s < real.length);
      for (const slot of slots) {
        await b.ev(`(() => { const d = document.querySelector('.we-chart'); d.focus(); d.dispatchEvent(new KeyboardEvent('keydown', { key: 'Home', bubbles: true })); })()`);
        for (let i = 0; i < slot; i++) {
          await b.ev(`document.querySelector('.we-chart').dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }))`);
          await wait(20);
        }
        await b.until(`document.querySelector('.we-chart')?.getAttribute('aria-valuenow') === '${slot}'`, 5000);
        await wait(180);
        const said = await b.ev(`document.querySelector('.we-look')?.innerText || ''`);
        const raw = real[slot].raw;
        const want = real[slot].text || (/[\r\n]/.test(raw) ? "a line break" : /^ +$/.test(raw) ? (raw.length === 1 ? "a space" : `${raw.length} spaces`) : "part of a character");
        if (!said.includes(want)) fail(`layer ${slot}: “It looks back” never names “${want}”: ${said}`);
        const hm = /head (\d+) gives it/.exec(said);
        if (!hm || Number(hm[1]) !== real[slot].head) fail(`layer ${slot}: “It looks back” says head ${hm?.[1] ?? "?"}, the numbers say ${real[slot].head}`);
        // Open the attention page for this layer from the steps that follow it.
        await b.ev(`document.querySelector('.we-open')?.click()`);
        await waitWalkReady(b, "level");
        await b.ev(`document.querySelector('.w-about')?.click()`);
        await b.until(`document.querySelector('[data-part-view="norm1"]')`, 12000);
        await wait(250);
        await b.ev(`[...document.querySelectorAll('.fi-crumb button')].find((x) => /^Layer /.test(x.textContent.trim()))?.click()`);
        await b.until(`document.querySelector('[data-part-view="layer"]')`, 12000);
        await wait(250);
        await b.ev(`document.querySelector('.fi-node-attn')?.click()`);
        await b.until(`document.querySelector('[data-part-view="attention"] [data-testid="attn-head"]')`, 12000);
        await wait(250);
        const got = await b.ev(`document.querySelector('[data-testid="attn-head"]')?.value`);
        if (got !== String(real[slot].head)) fail(`layer ${slot}: attention page opens on head ${got}, “It looks back” said ${real[slot].head}`);
        await b.ev(`location.hash = '#flow/walk/every-layer'`);
        await b.until(`document.querySelector('.we-screen')`, 12000);
        await wait(350);
      }
      if (b.errs.length) fail(b.errs.slice(0, 2).join(" | "));
    } finally { await b.close(); }
  },

  /** “↵” means nothing to someone who has not met it, so each screen says what it is where it first comes up in a sentence. */
  async "line-break"(ctx, fail) {
    const b = await startCase(ctx, { hash: "#flow/transformer", wait: view("transformer"), w: 390, h: 844 });
    try {
      for (const hash of ["layer-0", "layer-0/attention/scores", "layer-0/attention/softmax", "layer-0/attention/sum", "layer-0/attention/heads", "layer-0/attention/map", "layer-0/attention/qkv", "layer-0/mlp", "layers", "stream", "finalnorm", "text"]) {
        const part = /^layer-\d+$/.test(hash) ? "layer" : hash.split("/").pop();
        await b.ev(`location.hash = '#flow/${hash}'`); await b.until(`document.querySelector('${view(part)}')`); await wait(500);
        const t = await b.ev(`(() => { let t = ''; const w = document.createTreeWalker(document.querySelector('.fi-root'), 4); let n; while ((n = w.nextNode())) { const e = n.parentElement; if (e.closest('select, .sr-only, svg') || (e.closest('details:not([open])') && !e.closest('summary'))) continue; const r = e.getBoundingClientRect(); if (r.width && r.height) t += n.data + ' '; } return t.replace(/\\s+/g, ' '); })()`);
        const at = t.indexOf("“↵”"), told = t.search(/line break/);
        if ((at >= 0 || t.includes("↵")) && told < 0) fail(`${hash}: “↵” is never explained`);
        else if (at >= 0 && told > at + 12 && !/^“↵” ?\(a line break/.test(t.slice(at))) fail(`${hash}: “↵” comes before its explanation: …${t.slice(Math.max(0, at - 40), at + 40)}…`);
      }
    } finally { await b.close(); }
  },

  /** The test on random tokens belongs to the model it was made with, also when its answer comes late. */
  async "old-test"(ctx, fail) {
    const b = await startCase(ctx, { hash: "#flow/layer-0/attention/heads", wait: ".fa-heads", setup: [raw("The capital of France is")] });
    try {
      await b.ev(`document.querySelectorAll('.fi-sections details').forEach((d) => { d.open = true; })`);
      await b.ev(`__t.press('^Test every head')`);
      await b.until(`/Best in this layer/.test(__t.root().textContent)`, 9000);
      await makeModel(b, tiny("llama"));
      await b.until(`document.querySelectorAll('.fa-heads button').length === 4`, 20000);
      await wait(300);
      if (/Best in this layer/.test(await b.ev(`__t.root().textContent`))) fail("the result of the model before is shown for the new one");
      if (b.errs.some((e) => /^EXC/.test(e))) fail(b.errs.find((e) => /^EXC/.test(e)).slice(0, 200));
    } finally { await b.close(); }
  },
};

function selectOnly(items, only, getName, suiteName) {
  if (!only) return items;
  const wanted = only.split(",").map((s) => s.trim()).filter(Boolean);
  if (!wanted.length) throw new Error(`--only was empty for suite "${suiteName}"`);
  const picked = items.filter((item) => wanted.includes(getName(item)));
  if (!picked.length) {
    throw new Error(`--only=${only} matched 0 cases in suite "${suiteName}". Valid: ${items.map(getName).join(", ")}`);
  }
  return picked;
}

async function suiteEdges(ctx) {
  const names = selectOnly(Object.keys(EDGE_CASES), ctx.only, (n) => n, "edges");
  const failures = [], done = [];
  await runPool(names, ctx.jobs, async (name) => {
    const mine = [];
    try { await EDGE_CASES[name](ctx, (m) => mine.push(m)); } catch (e) { mine.push(e.message.slice(0, 400)); }
    mine.forEach((m) => failures.push(`${name}: ${m}`));
    done.push(`${name}:${mine.length ? "FAIL" : "ok"}`);
  });
  return { suite: "edges", pass: failures.length === 0, summary: done.join(", "), failures };
}

async function suiteWalk(ctx) {
  const b = await openBrowser(ctx.chrome, `${ctx.baseUrl}/#flow/transformer`, { w: 1440, h: 900 });
  const failures = [];
  const quizzes = new Set();
  const controls = new Set();
  let directVisited = 0;
  let nextVisited = 0;

  try {
    await b.until(`document.querySelector('[data-part-view="transformer"]')`, 25000);
    await wait(500);

    // 1. Open all 40 parts by direct hash link
    for (const part of ALL_PARTS) {
      await b.ev(`location.hash = ${JSON.stringify(`#flow/${part}`)}`);
      await b.until(`document.querySelector('[data-part-view="${part}"]')`, 12000);
      await wait(part === "layer" || part === "attention" || part === "mlp" ? 180 : 60);

      const snap = await b.ev(CHECK_PAGE_SCRIPT);
      directVisited++;
      if (!snap.ok) {
        failures.push(`link #flow/${part}: ${snap.reason}`);
        continue;
      }
      if (!snap.head || snap.textLen < 60) failures.push(`link #flow/${part}: sparse page (len=${snap.textLen})`);
      if (part !== "transformer" && part !== "model" && snap.secCount === 0) {
        failures.push(`link #flow/${part}: zero sections`);
      }
      if (snap.notices.length > 0) {
        failures.push(`link #flow/${part}: unexpected notice on default model: ${snap.notices.join("; ")}`);
      }
      if (snap.hasNaN) failures.push(`link #flow/${part}: contains NaN`);
      if (snap.hasUndefined) failures.push(`link #flow/${part}: contains undefined`);
      if (snap.hasBlackBox) failures.push(`link #flow/${part}: contains "black box"`);
      if (snap.hasDice) failures.push(`link #flow/${part}: contains "dice"`);
      if (snap.hasQuiz) quizzes.add(part);
      if (snap.hasChange) controls.add(part);
    }

    // 2. Walk entire Next chain starting from Transformer
    await b.ev(`location.hash = '#flow/transformer'`);
    await b.until(`document.querySelector('[data-part-view="transformer"]')`, 10000);
    const seenByNext = new Set(["transformer"]);
    for (let step = 0; step < 50; step++) {
      const canNext = await b.ev(`(() => {
        const btn = document.querySelector('[data-action="next-part"]');
        if (!btn || btn.disabled) return false;
        btn.click();
        return true;
      })()`);
      if (!canNext) break;
      await wait(60);
      const cur = await b.ev(`document.querySelector('.fi-root')?.getAttribute('data-part-view')`);
      if (cur) seenByNext.add(cur);
    }
    nextVisited = seenByNext.size;
    if (nextVisited < NEXT_CHAIN_MIN) {
      failures.push(`Next chain visited only ${nextVisited} parts (expected >= ${NEXT_CHAIN_MIN})`);
    }

    // 3. Test Find a part on the map (real name, question, synonym, unknown -> A to Z)
    await b.ev(`location.hash = '#flow/transformer'`);
    await b.until(`document.querySelector('[data-testid="find-part-input"]')`, 10000);
    const searchChecks = [
      { q: "softmax", expect: /softmax/i },
      { q: "RoPE", expect: /position|rope/i },
      { q: "why does it stop", expect: /stopping|end/i },
      { q: "weight tying", expect: /weight tying|unembedding/i },
      { q: "xyzzynotapart", expect: /a to z|nothing found/i },
    ];
    for (const sc of searchChecks) {
      const resText = await b.ev(`(async () => {
        const inp = document.querySelector('[data-testid="find-part-input"]');
        inp.focus();
        const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
        set.call(inp, ${JSON.stringify(sc.q)});
        inp.dispatchEvent(new Event('input', { bubbles: true }));
        await new Promise(r => setTimeout(r, 80));
        return document.querySelector('[data-testid="find-part-results"]')?.innerText || '';
      })()`);
      if (!sc.expect.test(resText)) {
        failures.push(`Find a part "${sc.q}" did not match ${sc.expect}: got "${resText.slice(0, 80)}"`);
      }
    }

    // 4. A to Z directory + section deep link
    await b.ev(`location.hash = '#flow/a-z'`);
    await b.until(`document.querySelector('[data-testid="az-directory"]')`, 10000);
    const azCount = await b.ev(`document.querySelectorAll('.fi-az-row').length`);
    if (azCount < 80) failures.push(`A to Z has only ${azCount} entries (expected >= 80)`);
    await b.ev(`(() => {
      const row = [...document.querySelectorAll('.fi-az-row')].find(r => (r.querySelector('.fi-az-name b')?.textContent?.trim() || '') === 'Dot product');
      if (!row) throw new Error('missing Dot product row in A to Z');
      row.click();
    })()`);
    await b.until(`document.querySelector('[data-part-view="scores"]')`, 10000);
    const dotOpenedMaths = await b.ev(`[...document.querySelectorAll('.fi-sections details[open] > summary')].some(s => /exact maths/i.test(s.textContent || ''))`);
    if (!dotOpenedMaths) failures.push("Clicking 'Dot product' in A to Z did not open 'The exact maths' on Scores");

    // 5. Ctrl+K finds parts & terms
    await b.ev(`(() => {
      const btn = [...document.querySelectorAll('button')].find(x => /Search/i.test(x.textContent || '') && /Ctrl/i.test(x.textContent || ''));
      if (btn) btn.click();
    })()`);
    await b.until(`document.querySelector('[role="dialog"] input')`, 6000);
    const cmdHit = await b.ev(`(async () => {
      const inp = document.querySelector('[role="dialog"] input');
      const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
      set.call(inp, 'logits');
      inp.dispatchEvent(new Event('input', { bubbles: true }));
      await new Promise(r => setTimeout(r, 120));
      return /Logits/i.test(document.querySelector('[role="dialog"]')?.innerText || '');
    })()`);
    if (!cmdHit) failures.push("Ctrl+K search did not return 'Logits'");

    if (quizzes.size < 14) failures.push(`Found only ${quizzes.size} quizzes (expected >= 14)`);
    if (controls.size < 8) failures.push(`Found only ${controls.size} 'Change it' control sections (expected >= 8)`);
    if (b.errs.length > 0) failures.push(`Console/HTTP errors (${b.errs.length}): ${b.errs.slice(0, 5).join(" | ")}`);

    return {
      suite: "walk",
      pass: failures.length === 0,
      summary: `direct=${directVisited}/${ALL_PARTS.length}, next=${nextVisited}, az=${azCount}, quizzes=${quizzes.size}, controls=${controls.size}, errs=${b.errs.length}`,
      failures,
    };
  } finally {
    await b.close();
  }
}

/** The two views, the old Glass address, and the way back from part pages. */
async function suiteSteps(ctx) {
  const failures = [];
  const b = await openBrowser(ctx.chrome, `${ctx.baseUrl}/#flow/walk/job`, { w: 1440, h: 900 });
  try {
    await b.until(`document.querySelector('[data-walk="job"] .w-step')`, 25000);
    await wait(300);
    b.errs.length = 0;

    // 1. Only Step by step and Map are offered, and the help text names only them.
    const views = await b.ev(`(() => {
      const modes = [...document.querySelectorAll('.w-modes a, .w-modes button')].map((e) => e.textContent.trim());
      const help = document.querySelector('.w-views details')?.textContent || '';
      const text = document.querySelector('.flow-col')?.innerText || '';
      return { modes, help, text };
    })()`);
    if (views.modes.length !== 3 || !/^Short walk · \d+ stops$/.test(views.modes[0]) || !/^Every step · \d+$/.test(views.modes[1]) || views.modes[2] !== "Map") failures.push(`view switch shows ${JSON.stringify(views.modes)}`);
    if (!/Step by step/.test(views.help) || !/Map/.test(views.help)) failures.push(`view help is missing a view: ${views.help.slice(0, 160)}`);
    if (/\bGlass\b|Look closer|\bTours\b/.test(views.help)) failures.push(`view help still offers removed views: ${views.help.slice(0, 160)}`);
    if (/\bGlass\b|Look closer|\bTours\b/.test(views.text)) failures.push("Flow still mentions Glass, Look closer or Tours");

    // 2. An old #flow/glass address opens Every layer, and Back is not trapped.
    await b.ev(`location.hash = '#flow/glass'`);
    await b.until(`document.querySelector('[data-walk="every-layer"] .w-step')`, 20000);
    await wait(250);
    const legacy = await b.ev(`({ hash: location.hash, step: document.querySelector('.w-root')?.dataset.walk || '' })`);
    if (legacy.step !== "every-layer" || legacy.hash !== "#flow/walk/every-layer") failures.push(`#flow/glass opened ${legacy.hash} (${legacy.step || "no step"})`);
    if (/\bGlass\b|Look closer|\bTours\b/.test(await b.ev(`document.querySelector('.flow-col')?.innerText || ''`))) failures.push("#flow/glass still offers a removed view");
    await b.ev(`history.back()`);
    await b.until(`document.querySelector('[data-walk="job"] .w-step')`, 8000).catch(() => {});
    await wait(250);
    if ((await currentStep(b)) !== "job") failures.push(`Back from #flow/glass landed on ${await currentStep(b) || "blank"}, not job`);

    // 3. Start on a part page and Back with no earlier step go to the saved step.
    await b.ev(`location.hash = '#flow/walk/shares'`);
    await waitWalkReady(b, "shares");
    if ((await currentStep(b)) !== "shares") failures.push("could not open the shares step to save it");
    await b.ev(`location.hash = '#flow/transformer'`);
    await b.until(`document.querySelector('[data-part-view="transformer"]')`, 15000);
    await wait(300);
    await b.ev(`document.querySelector('[data-action="flow-home"]').click()`);
    await b.until(`document.querySelector('.w-root .w-step')`, 15000);
    await wait(250);
    if ((await currentStep(b)) !== "shares") failures.push(`Start on a part page went to ${await currentStep(b) || "blank"}, not the saved step (shares)`);

    await b.ev(`location.hash = '#flow/transformer'`);
    await b.until(`document.querySelector('[data-part-view="transformer"]')`, 15000);
    await wait(300);
    await b.ev(`document.querySelector('[data-action="back-out"]').click()`);
    await b.until(`document.querySelector('.w-root .w-step')`, 15000);
    await wait(250);
    if ((await currentStep(b)) !== "shares") failures.push(`Back out with no earlier step went to ${await currentStep(b) || "blank"}, not the saved step (shares)`);

    // 4. A part page opened from a step links back to that exact step, and shows only the two views.
    await b.ev(`location.hash = '#flow/walk/ids'`);
    await waitWalkReady(b, "ids");
    await b.ev(`document.querySelector('.w-about').click()`);
    await b.until(`document.querySelector('[data-part-view="ids"]')`, 15000);
    await wait(250);
    const bar = await b.ev(`({ href: document.querySelector('.fi-tour-bar a')?.getAttribute('href') || '', text: document.querySelector('.fi-tour-bar')?.innerText || '' })`);
    if (bar.href !== "#flow/walk/ids") failures.push(`part page from ids links back to ${bar.href || "nothing"}`);
    if (!/Map/.test(bar.text) || /\bGlass\b|Look closer|\bTours\b/.test(bar.text)) failures.push(`part page view links: ${bar.text.replace(/\s+/g, " ")}`);
    await b.ev(`document.querySelector('.fi-tour-bar a')?.click()`);
    await b.until(`document.querySelector('[data-walk="ids"] .w-step')`, 15000);

    // 5. A layer and head picked in the steps go along to the part pages and into attention and MLP links.
    await b.ev(`location.hash = '#flow/walk/up-to-here'`);
    await waitWalkReady(b, "up-to-here");
    const counts = await b.ev(`(() => { const d = document.querySelector('.w-picker'); if (d) d.open = true; return [...document.querySelectorAll('.w-picker select')].map((s) => s.options.length); })()`);
    if (counts.length < 2 || counts[0] < 3 || counts[1] < 2) {
      failures.push(`layer/head picker missing on up-to-here: ${JSON.stringify(counts)}`);
    } else {
      const pick = (index, value) => b.ev(`(() => { const s = document.querySelectorAll('.w-picker select')[${index}]; Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set.call(s, ${JSON.stringify(String(value))}); s.dispatchEvent(new Event('change', { bubbles: true })); })()`);
      await pick(0, 2);
      await pick(1, 1);
      await wait(250);
      const chosen = await b.ev(`[...document.querySelectorAll('.w-picker select')].map((s) => Number(s.value))`);
      if (chosen[0] !== 2 || chosen[1] !== 1) failures.push(`picker could not choose layer 2 and head 1: ${chosen.join("/")}`);
      const layerNum = await b.ev(`(async () => { const r = await fetch('/api/flow', { headers: { 'X-Lab-Workspace': sessionStorage.getItem('glassbox.workspace') } }); const f = await r.json(); return f.layers[3].layer; })()`);
      await b.ev(`location.hash = '#flow/walk/level'`);
      await waitWalkReady(b, "level");
      await b.ev(`document.querySelector('.w-about').click()`);
      await b.until(`document.querySelector('[data-part-view="norm1"]')`, 15000);
      await wait(300);
      const normHash = await b.ev(`location.hash`);
      if (!normHash.includes(`/layer-${layerNum}/`)) failures.push(`picked layer ${layerNum} is missing from the part link ${normHash}`);
      await b.ev(`[...document.querySelectorAll('.fi-crumb button')].find((x) => /^Layer /.test(x.textContent.trim()))?.click()`);
      await b.until(`document.querySelector('[data-part-view="layer"]')`, 15000);
      await wait(300);
      await b.ev(`document.querySelector('.fi-node-attn')?.click()`);
      await b.until(`document.querySelector('[data-part-view="attention"] [data-testid="attn-head"]')`, 15000);
      await wait(300);
      const attn = await b.ev(`({ hash: location.hash, head: document.querySelector('[data-testid="attn-head"]')?.value })`);
      if (attn.head !== "1" || !/[?&]head=1(?:&|$)/.test(attn.hash)) failures.push(`attention page lost the picked head: ${attn.hash} / head ${attn.head}`);
      await b.ev(`[...document.querySelectorAll('.fi-crumb button')].find((x) => /^Layer /.test(x.textContent.trim()))?.click()`);
      await b.until(`document.querySelector('[data-part-view="layer"]')`, 15000);
      await wait(300);
      await b.ev(`document.querySelector('.fi-node-mlp')?.click()`);
      await b.until(`document.querySelector('[data-part-view="mlp"] .fi-layer-select')`, 15000);
      await wait(300);
      const mlp = await b.ev(`({ hash: location.hash, slot: document.querySelector('.fi-layer-select[aria-label="Layer"]')?.value })`);
      if (mlp.slot !== "2" || !mlp.hash.includes(`/layer-${layerNum}/mlp`)) failures.push(`MLP page lost the picked layer: ${mlp.hash} / slot ${mlp.slot}`);
    }

    const errs = b.errs.filter((e) => !isKnownThreeWarn(e));
    if (errs.length) failures.push(`Console/HTTP errors (${errs.length}): ${errs.slice(0, 5).join(" | ")}`);

    return {
      suite: "steps",
      pass: failures.length === 0,
      summary: `views=${views.modes.join("/")}, legacy=${legacy.step}, saved-step, part-back, head/layer links, errs=${errs.length}`,
      failures,
    };
  } finally {
    await b.close();
  }
}

async function suiteLayout(ctx) {
  const themes = ["light", "dark"];
  const failures = [];
  let checked = 0;

  // One browser per theme (max 2 browsers), resizing cleanly across all widths.
  await runPool(themes, Math.min(ctx.jobs, 2), async (theme) => {
    const b = await openBrowser(ctx.chrome, `${ctx.baseUrl}/#flow/transformer`, VIEWPORTS[0]);
    try {
      await b.until(`document.querySelector('[data-part-view="transformer"]')`, 25000);
      await setTheme(b, theme);
      await wait(200);

      for (const vp of VIEWPORTS) {
        await b.size(vp.w, vp.h);
        await wait(120);

        for (const scr of LAYOUT_SCREENS) {
          await b.ev(`location.hash = ${JSON.stringify(scr.hash)}`);
          await b.until(`document.querySelector(${JSON.stringify(scr.waitSel)})`, 12000);
          await wait(180);

          const res = await b.ev(CHECK_LAYOUT_SCRIPT);
          checked++;
          if (res.overflow) {
            failures.push(`${theme} ${vp.w}px ${scr.id}: sideways overflow (doc=${res.docSw}/${res.vw}, main=${res.mainSw}/${res.mainCw})`);
          }
          if (res.clipped.length > 0) {
            failures.push(`${theme} ${vp.w}px ${scr.id}: clipped text: ${JSON.stringify(res.clipped[0])}`);
          }
          if (ctx.shotsDir && (vp.w === 390 || vp.w === 1440) && (scr.id === "map" || scr.id === "az" || scr.id === "scores")) {
            await b.shot(path.join(ctx.shotsDir, `t07-check-${scr.id}-${vp.w}-${theme}.png`));
          }
        }
      }

      if (b.errs.length > 0) {
        failures.push(`${theme}: console/HTTP errors: ${b.errs.slice(0, 3).join(" | ")}`);
      }
    } finally {
      await b.close();
    }
  });

  return {
    suite: "layout",
    pass: failures.length === 0,
    summary: `checked=${checked} (${VIEWPORTS.length} widths × 2 themes × ${LAYOUT_SCREENS.length} screens)`,
    failures,
  };
}

/** What each page must show, worked out from the server's own answers. Empty answers give nothing to show, and that is a failure too. */
const REAL_VALUES = `(async (part) => {
  const root = document.querySelector('.fi-root'), text = root.textContent;
  const flow = await __t.api('/flow'), T = flow.tokens.length, top = flow.top[0];
  const need = (what, v) => { if (v === undefined || v === null || v === '') throw new Error('the server gave no ' + what); return v; };
  const share = (p) => (p >= 0.995 ? '99' : p < 0.01 ? '%' : Math.round(p * 100) + '%');
  const slot = Number((text.match(/Layer (\\d+)/) || [])[1] ?? -1), head = document.querySelector('[data-testid="attn-head"]')?.value;
  const inside = ['layer', 'attention', 'scores', 'mlp'].includes(part) ? await __t.api('/flow/inside?slot=' + slot + (head ? '&head=' + head : '')) : null;
  const best = () => need('scores', inside.query?.keys?.length) && inside.query.keys.reduce((a, k) => (k.w > a.w ? k : a));
  const id = document.querySelector('[data-testid="way-token"]')?.value;
  const want = {
    transformer: () => T + ' tokens',
    tokenizer: () => '(place ' + (T - 1) + ')',
    embedding: () => need('token', flow.tokens[id]).id.toLocaleString('en-US'),
    layer: () => need('sizes', inside.stream?.attn?.norm).toFixed(1),
    attention: () => share(best().w),
    scores: () => best().score.toFixed(2).replace('-', '\u2212'),
    mlp: () => need('neurons', inside.mlp?.busy).toLocaleString('en-US') + ' clearly respond',
    unembedding: () => top.logit.toFixed(2),
    sampling: () => share(top.p),
    next: () => need('next word', top.text) && T + 1 + '',
    stopping: () => T.toLocaleString('en-US') + ' of ',
  }[part]();
  const waiting = [...root.querySelectorAll('[role="status"]')].map((e) => e.textContent).find((t) => /^(Loading|Could not load)/.test(t));
  return { want, shown: text.includes(want), waiting: waiting || null };
})`;

async function suitePrompts(ctx) {
  const failures = [];
  const summaryParts = [];
  const checkViews = ["transformer", "tokenizer", "embedding", "layer", "attention", "scores", "mlp", "unembedding", "sampling", "next", "stopping"];

  // Each browser has its own workspace cookie; mutations stay isolated and are deleted on close.
  const selectedPrompts = selectOnly(PROMPT_CASES, ctx.only, (c) => c.id, "prompts");
  await runPool(selectedPrompts, Math.min(ctx.jobs, 4), async (pc) => {
    const mine = [];
    let b = null;
    try {
      const setup = [];
      if (pc.setup?.compose) setup.push(["/compose", pc.setup.compose]);
      if (pc.setup?.generate) setup.push(["/generate", { n: pc.setup.generate }]);
      b = await startCase(ctx, { hash: "#flow/transformer", wait: view("transformer"), setup, w: 1280, h: 860 });

      for (const part of checkViews) {
        await b.ev(`location.hash = ${JSON.stringify(`#flow/${part}`)}`);
        await b.until(`document.querySelector('${view(part)}')`, 15000);
        // The numbers come a moment after the page: give them a few seconds, then they must be there.
        let real = null, why = "";
        for (let i = 0; i < 25; i++) {
          await wait(i ? 160 : 60);
          real = await b.ev(`${REAL_VALUES}(${JSON.stringify(part)})`).catch((e) => { why = e.message.split("\n")[0]; return null; });
          if (real ? real.shown && !real.waiting : i > 5) break;
        }
        if (!real) mine.push(`#flow/${part}: ${why}`);
        else if (real.waiting) mine.push(`#flow/${part}: still says “${real.waiting}”`);
        else if (!real.shown) mine.push(`#flow/${part}: does not show ${real.want}, the server’s own number`);

        const snap = await b.ev(CHECK_PAGE_SCRIPT);
        if (!snap.ok) mine.push(`#flow/${part}: ${snap.reason}`);
        if (snap.hasNaN) mine.push(`#flow/${part}: NaN`);
        if (snap.hasUndefined) mine.push(`#flow/${part}: undefined`);
        if (snap.notices.length > 0) mine.push(`#flow/${part}: notice=${snap.notices.join("; ")}`);
        if (await b.ev(`document.documentElement.scrollWidth > window.innerWidth + 1`)) mine.push(`#flow/${part}: sideways overflow`);

        if (pc.id === "ended-reply" && (part === "next" || part === "stopping")) {
          const end = await b.ev(`__t.api('/flow').then((f) => ({ last: f.tokens.map((t) => t.id).lastIndexOf(f.end?.id), start: f.tokens.map((t) => t.text).lastIndexOf('<|im_start|>'), end: f.end?.text ?? '' }))`);
          if (!end.end || end.last < end.start) mine.push("the reply never got its end marker, so this case checks nothing");
          if (!(await b.ev(`document.querySelector('[data-testid="reply-finished"]') !== null`))) mine.push(`#flow/${part}: does not say that the reply is finished`);
          if (part === "stopping" && (await b.ev(`document.querySelector('[data-testid="stop-chance"]')?.textContent`)) !== "Done") mine.push(`#flow/${part}: does not say that the model is done`);
        }
      }
      if (b.errs.length > 0) mine.push(`errors: ${b.errs.slice(0, 3).join(" | ")}`);
    } catch (err) {
      mine.push(err.message.slice(0, 300));
    } finally {
      await b?.close();
    }
    failures.push(...mine.map((m) => `prompt:${pc.id} ${m}`));
    summaryParts.push(`${pc.id}:${mine.length ? "FAIL" : "ok"}`);
  });

  return {
    suite: "prompts",
    pass: failures.length === 0,
    summary: summaryParts.join(", "),
    failures,
  };
}

async function suiteSpeed(ctx) {
  const b = await openBrowser(ctx.chrome, `${ctx.baseUrl}/#flow/transformer`, { w: 1440, h: 900 });
  const failures = [];
  const timings = [];
  const layerTimings = [];

  try {
    await b.until(`document.querySelector('[data-part-view="transformer"]')`, 25000);

    const sampleParts = [
      "transformer", "text", "tokenizer", "ids", "embedding",
      "layer", "norm1", "attention", "qkv", "scores", "softmax",
      "mlp", "gate", "unembedding", "sampling", "a-z",
    ];

    // Warm all sample parts once so client-side caches hold their payloads.
    for (const part of sampleParts) {
      await b.ev(`location.hash = ${JSON.stringify(`#flow/${part}`)}`);
      await b.until(`document.querySelector('[data-part-view="${part}"]')`, 15000);
      await wait(120);
    }
    await wait(300);

    // Measure warm opens across all 16 parts: DOM commit + next animation frame.
    for (const part of sampleParts) {
      await wait(60);
      const res = await b.ev(`new Promise((resolve, reject) => {
        const t0 = performance.now();
        const done = () => {
          const domMs = Math.round((performance.now() - t0) * 10) / 10;
          requestAnimationFrame(() => {
            const paintMs = Math.round((performance.now() - t0) * 10) / 10;
            resolve({ domMs, paintMs });
          });
        };
        const obs = new MutationObserver(() => {
          if (document.querySelector('[data-part-view="${part}"]')) {
            obs.disconnect();
            done();
          }
        });
        obs.observe(document.body, { subtree: true, childList: true, attributes: true, attributeFilter: ['data-part-view'] });
        location.hash = ${JSON.stringify(`#flow/${part}`)};
        if (document.querySelector('[data-part-view="${part}"]')) {
          obs.disconnect();
          done();
        }
        setTimeout(() => { obs.disconnect(); reject(new Error('timeout opening ${part}')); }, 5000);
      })`);
      timings.push({ part, ...res });
      if (res.domMs >= 200) failures.push(`Warm open ${part} DOM took ${res.domMs} ms (limit < 200 ms)`);
    }

    // Measure moving between layers on the Layer screen
    await b.ev(`location.hash = '#flow/layer-13'`);
    await b.until(`document.querySelector('[data-part-view="layer"]')`, 10000);
    await wait(250);
    for (const targetLayer of [14, 15, 14, 13]) {
      await wait(60);
      const ms = await b.ev(`new Promise((resolve, reject) => {
        const t0 = performance.now();
        const poll = () => {
          const h = document.querySelector('.fi-head')?.textContent || '';
          if (h.includes('Layer ${targetLayer}.')) {
            resolve(Math.round((performance.now() - t0) * 10) / 10);
            return;
          }
          if (performance.now() - t0 > 5000) return reject(new Error('timeout layer ${targetLayer}'));
          requestAnimationFrame(poll);
        };
        location.hash = ${JSON.stringify(`#flow/layer-${targetLayer}`)};
        requestAnimationFrame(poll);
      })`);
      layerTimings.push({ layer: targetLayer, ms });
    }

    const domSorted = timings.map((t) => t.domMs).sort((a, z) => a - z);
    const paintSorted = timings.map((t) => t.paintMs).sort((a, z) => a - z);
    const domMed = domSorted[Math.floor(domSorted.length / 2)];
    const domMax = domSorted[domSorted.length - 1];
    const paintMed = paintSorted[Math.floor(paintSorted.length / 2)];
    const paintMax = paintSorted[paintSorted.length - 1];
    const maxLayer = Math.max(...layerTimings.map((t) => t.ms));

    if (paintMed >= 200) failures.push(`Warm open median paint took ${paintMed} ms (limit < 200 ms)`);

    return {
      suite: "speed",
      pass: failures.length === 0,
      summary: `warm opens (${timings.length}): dom med=${domMed}ms max=${domMax}ms (<200ms), paint med=${paintMed}ms max=${paintMax}ms; layer switch max=${maxLayer}ms`,
      failures,
    };
  } finally {
    await b.close();
  }
}

async function suiteModels(ctx) {
  const failures = [];
  const noticesLog = [];
  const runTag = Date.now().toString(36).slice(-4);

  // Each browser has its own isolated workspace cookie and deletes it on close.
  await runPool(MODEL_CASES, Math.min(ctx.jobs, 3), async (mc) => {
    const spec = { ...mc.spec, name: `${mc.spec.name}-${runTag}` };
    const b = await openBrowser(ctx.chrome, `${ctx.baseUrl}/#flow/transformer`, { w: 1280, h: 860 });
    try {
      await b.until(`document.querySelector('[data-part-view="transformer"]')`, 25000);
      await makeModel(b, spec);

      await b.send("Page.reload", { ignoreCache: true });
      await wait(350);
      await b.until(`document.querySelector('[data-part-view="transformer"]') && document.querySelector('.fi-model-banner')?.textContent?.includes(${JSON.stringify(spec.name)})`, 20000);
      await wait(300);
      b.errs.length = 0;

      const views = [...ALL_PARTS, "a-z"];
      for (const part of views) {
        await b.ev(`location.hash = ${JSON.stringify(`#flow/${part}`)}`);
        await b.until(`document.querySelector('[data-part-view="${part}"]')`, 10000);
        await wait(part === "layer" || part === "mlp" || part === "attention" ? 180 : 60);

        if (mc.allowMoeNotice && (part === "mlp" || part === "widen" || part === "gate")) {
          await b.ev(`(() => {
            const sel = document.querySelector('.fi-picker select, select[aria-label*="Layer"]');
            if (sel && sel.options.length > 1) {
              sel.value = sel.options[1].value;
              sel.dispatchEvent(new Event('change', { bubbles: true }));
            }
          })()`);
          await wait(200);
        }

        const snap = await b.ev(CHECK_PAGE_SCRIPT);
        if (!snap.ok) failures.push(`model:${mc.id} #flow/${part}: ${snap.reason}`);
        if (snap.hasNaN) failures.push(`model:${mc.id} #flow/${part}: NaN`);
        if (snap.hasUndefined) failures.push(`model:${mc.id} #flow/${part}: undefined`);
        if (snap.hasBlackBox) failures.push(`model:${mc.id} #flow/${part}: "black box"`);
        if (snap.notices.length > 0) {
          for (const n of snap.notices) noticesLog.push(`${mc.id}/${part}: ${n}`);
          if (!mc.allowMoeNotice && snap.notices.some((n) => /cannot open|cannot show/i.test(n))) {
            failures.push(`model:${mc.id} #flow/${part}: could not open (${snap.notices.join("; ")})`);
          }
        }
        if (!mc.allowMoeNotice && ["mlp", "widen", "gate", "neurons", "narrow"].includes(part) && snap.secCount < 3) {
          failures.push(`model:${mc.id} #flow/${part}: missing sections (${snap.secCount})`);
        }
      }

      if (b.errs.length > 0) failures.push(`model:${mc.id}: errors: ${b.errs.slice(0, 5).join(" | ")}`);
    } catch (err) {
      failures.push(`model:${mc.id}: ${err.message}`);
    } finally {
      await b.close();
    }
  });

  // Also train a Small model on Train your own, use it, walk key Flow steps, and go back to the default model.
  const bScratch = await openBrowser(ctx.chrome, `${ctx.baseUrl}/#train-your-own`, { w: 1280, h: 860 });
  try {
    await bScratch.until(`document.querySelector('[data-testid="scratch-train-btn"]:not([disabled])')`, 25000);
    const orig = await bScratch.ev(`(async () => {
      const tok = sessionStorage.getItem('glassbox.workspace');
      const h = tok ? { 'X-Lab-Workspace': tok } : {};
      const [info, state] = await Promise.all([
        fetch('/api/info', { headers: h }).then((r) => r.json()),
        fetch('/api/state', { headers: h }).then((r) => r.json()),
      ]);
      return { id: info.model?.model_id ?? info.model_id, name: info.model?.name, mode: state.compose?.mode };
    })()`);

    await bScratch.ev(`(() => {
      const small = document.querySelector('label.ty-opt input[value="small"]');
      if (small) small.click();
      document.querySelector('[data-testid="scratch-train-btn"]')?.click();
    })()`);
    await bScratch.until(`document.querySelector('[data-testid="scratch-stop-btn"]')`, 12000);
    await wait(3500);
    await bScratch.ev(`document.querySelector('[data-testid="scratch-stop-btn"]')?.click()`);
    await bScratch.until(`document.querySelector('[data-testid="scratch-back-btn"]')`, 20000);
    await wait(400);
    bScratch.errs.length = 0;

    // Walk Flow steps with the trained Small byte model.
    const scratchWalkSteps = ["job", "pieces", "ids", "row", "score", "shares", "chances", "settings", "draw", "append", "stop", "recap"];
    for (const s of scratchWalkSteps) {
      await bScratch.ev(`location.hash = ${JSON.stringify(`#flow/walk/${s}`)}`);
      await bScratch.until(`document.querySelector('[data-walk="${s}"] .w-step') && !document.querySelector('.w-waiting')`, 15000);
      await wait(250);
      const snap = await bScratch.ev(`(() => {
        const main = document.querySelector('.main') || document.body;
        const text = main.innerText || '';
        return {
          textLen: text.length,
          hasNaN: /\\bNaN\\b/.test(text),
          hasUndefined: /\\bundefined\\b/.test(text),
          hasBlackBox: /black\\s*box/i.test(text),
          hasSubword: /a word, part of a word/i.test(text),
          hasByteToken: /single byte/i.test(text),
        };
      })()`);
      if (snap.textLen < 40) failures.push(`model:trained-small walk/${s}: empty`);
      if (snap.hasNaN) failures.push(`model:trained-small walk/${s}: NaN`);
      if (snap.hasUndefined) failures.push(`model:trained-small walk/${s}: undefined`);
      if (snap.hasBlackBox) failures.push(`model:trained-small walk/${s}: "black box"`);
      if (s === "job" && (snap.hasSubword || !snap.hasByteToken)) {
        failures.push(`model:trained-small walk/job: expected single-byte token wording (subword=${snap.hasSubword}, byte=${snap.hasByteToken})`);
      }
      if (s === "pieces" && snap.hasSubword) {
        failures.push(`model:trained-small walk/pieces: untrue subword wording`);
      }
    }

    // Model facts page must show the model's real name, not its built-* id.
    await bScratch.ev(`location.hash = '#flow/model'`);
    await bScratch.until(`document.querySelector('[data-part-view="model"]')`, 10000);
    await wait(200);
    const modelHead = await bScratch.ev(`document.querySelector('.fi-head')?.textContent?.trim() || ''`);
    if (/^built-/.test(modelHead)) failures.push(`model:trained-small #flow/model shows raw id: ${modelHead}`);

    // Return to Train your own and go back to the original model.
    await bScratch.ev(`location.hash = '#train-your-own'`);
    await bScratch.until(`document.querySelector('[data-testid="scratch-back-btn"]')`, 15000);
    await bScratch.ev(`document.querySelector('[data-testid="scratch-back-btn"]')?.click()`);
    await bScratch.until(`document.querySelector('[data-testid="scratch-use-btn"]')`, 20000);
    await wait(300);
    const afterBack = await bScratch.ev(`(async () => {
      const tok = sessionStorage.getItem('glassbox.workspace');
      const h = tok ? { 'X-Lab-Workspace': tok } : {};
      const [info, state] = await Promise.all([
        fetch('/api/info', { headers: h }).then((r) => r.json()),
        fetch('/api/state', { headers: h }).then((r) => r.json()),
      ]);
      return { id: info.model?.model_id ?? info.model_id, mode: state.compose?.mode };
    })()`);
    if (afterBack.id !== orig.id) failures.push(`model:trained-small go-back loaded ${afterBack.id}, expected ${orig.id}`);
    if (orig.mode && afterBack.mode !== orig.mode) failures.push(`model:trained-small go-back mode ${afterBack.mode}, expected ${orig.mode}`);

    if (bScratch.errs.length > 0) failures.push(`model:trained-small: errors: ${bScratch.errs.slice(0, 5).join(" | ")}`);
  } catch (err) {
    failures.push(`model:trained-small: ${err.message}`);
  } finally {
    await bScratch.close();
  }

  return {
    suite: "models",
    pass: failures.length === 0,
    summary: `models=${MODEL_CASES.map((m) => m.id).join(",")},trained-small (41 views each + walk); notices=[${noticesLog.join(" | ") || "none"}]`,
    failures,
  };
}


// ---------------------------------------------------------------------------
// Suite: path (Ticket 8 — full Flow step-by-step walk verification)
// ---------------------------------------------------------------------------

const PATH_VIEWPORTS = [
  { w: 390, h: 844 },
  { w: 820, h: 1024 },
  { w: 1440, h: 900 },
  { w: 1920, h: 1080 },
];

// Only suppress the exact upstream Three.js/R3F Clock deprecation warning.
const isKnownThreeWarn = (e) => /^CON\(warning\) THREE\.Clock: This module has been deprecated\./.test(e);
const realErrs = (errs) => errs.filter((e) => !isKnownThreeWarn(e));

const WEBGL_TRACK_SCRIPT = `(() => {
  if (window.__glTrack) return;
  const created = [];
  window.__glTrack = {
    created,
    stats() {
      const live = created.filter((x) => {
        try { return x.canvas.isConnected && !x.gl.isContextLost(); } catch { return false; }
      }).length;
      const connectedLost = created.filter((x) => {
        try { return x.canvas.isConnected && x.gl.isContextLost(); } catch { return false; }
      }).length;
      const detachedAlive = created.filter((x) => {
        try { return !x.canvas.isConnected && !x.gl.isContextLost(); } catch { return false; }
      }).length;
      return { total: created.length, live, connectedLost, detachedAlive, canvases: document.querySelectorAll('canvas').length };
    }
  };
  const orig = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function(type, ...args) {
    const gl = orig.call(this, type, ...args);
    if (gl && (type === 'webgl2' || type === 'webgl' || type === 'experimental-webgl')) {
      created.push({ canvas: this, gl });
    }
    return gl;
  };
})();`;

const WALK_STEP_ORDER = [
  { id: "job", ch: "job" },
  { id: "speakers", ch: "numbers", when: (h) => h.chat },
  { id: "pieces", ch: "numbers" },
  { id: "ids", ch: "numbers" },
  { id: "only-a-place", ch: "numbers" },
  { id: "row", ch: "numbers" },
  { id: "space", ch: "numbers" },
  { id: "places", ch: "numbers", when: (h) => h.learnedPlaces },
  { id: "notes", ch: "numbers" },
  { id: "alone", ch: "problem" },
  { id: "needed", ch: "problem", when: (h) => h.several },
  { id: "plan", ch: "problem" },
  { id: "up-to-here", ch: "problem", when: (h) => h.attention },
  { id: "level", ch: "look", when: (h) => h.norm },
  { id: "equal", ch: "look", when: (h) => h.several },
  { id: "alike", ch: "look", when: (h) => h.several },
  { id: "query", ch: "look" },
  { id: "key", ch: "look" },
  { id: "value", ch: "look" },
  { id: "tables", ch: "look" },
  { id: "position", ch: "look", when: (h) => h.rope },
  { id: "score", ch: "look" },
  { id: "reach", ch: "look", when: (h) => h.several },
  { id: "scores", ch: "look" },
  { id: "mask", ch: "look", when: (h) => h.causal },
  { id: "shares", ch: "look" },
  { id: "take", ch: "look" },
  { id: "heads", ch: "look", when: (h) => h.multiHead },
  { id: "join", ch: "look" },
  { id: "add", ch: "look" },
  { id: "think", ch: "think" },
  { id: "widen", ch: "think", when: (h) => h.neurons },
  { id: "bend", ch: "think", when: (h) => h.neurons },
  { id: "answers", ch: "think", when: (h) => h.neurons },
  { id: "fold", ch: "think" },
  { id: "every-layer", ch: "layers", when: (h) => h.attention },
  { id: "one-list", ch: "choose" },
  { id: "compare", ch: "choose" },
  { id: "chances", ch: "choose" },
  { id: "settings", ch: "choose" },
  { id: "draw", ch: "choose" },
  { id: "append", ch: "again" },
  { id: "memory", ch: "again" },
  { id: "stop", ch: "again" },
  { id: "recap", ch: "again" },
];

function expectedWalkSteps(h) {
  return WALK_STEP_ORDER
    .filter((s) => (h.attention || !["problem", "look", "think", "layers"].includes(s.ch)) && (!s.when || s.when(h)))
    .map((s) => s.id);
}

const WALK_FLAT_STEPS = new Set([
  "job", "speakers", "pieces", "ids", "only-a-place",
  "equal", "alike", "mask", "think", "recap",
]);
// These lead with a flat picture. Their 3D view waits in a fold and must cost nothing until it is opened.
const WALK_FOLDED_3D = new Set(["row", "space", "places", "notes", "alone", "needed", "plan", "up-to-here",
  "level", "query", "key", "value", "tables", "position", "score", "reach", "scores", "shares", "take", "heads", "join", "add",
  "widen", "bend", "answers", "fold",
  "one-list", "compare", "chances", "settings", "draw", "append", "memory", "stop"]);
const OPEN_3D = `(doc) => { const d = [...doc.querySelectorAll('.w-extra')].find((x) => /3D/.test(x.querySelector('summary')?.textContent || '')); if (d) d.open = true; return Boolean(d); }`;
const expectedCanvasCount = (id) => (WALK_FLAT_STEPS.has(id) ? 0 : id === "fold" ? 2 : 1);

const WALK_SNAP_SCRIPT = `(() => {
  const root = document.querySelector('.w-root');
  if (!root) return { ok: false, reason: 'missing .w-root' };
  const id = root.dataset.walk || '';
  const h1 = root.querySelector('h1');
  const sheet = root.querySelector('.w-sheet');
  const copy = root.querySelector('.w-copy');
  const main = document.querySelector('.main');
  const txt = (root.innerText || '').trim();
  const hasNaN = /\\bNaN\\b/.test(txt);
  const hasUndefined = /\\bundefined\\b/.test(txt);
  const hasInfinity = /\\bInfinity\\b/.test(txt);
  const hasObj = /\\[object Object\\]/.test(txt);
  const overflowDoc = document.documentElement.scrollWidth > window.innerWidth + 1;
  const overflowMain = main ? main.scrollWidth > main.clientWidth + 1 : false;
  const overflowSheet = sheet ? sheet.scrollWidth > sheet.clientWidth + 1 : false;
  const docDiff = document.documentElement.scrollWidth - window.innerWidth;
  const mainDiff = main ? main.scrollWidth - main.clientWidth : 0;
  const sheetDiff = sheet ? sheet.scrollWidth - sheet.clientWidth : 0;
  return {
    ok: Boolean(h1 && h1.innerText.trim() && sheet && sheet.innerText.trim() && copy && copy.innerText.trim()),
    id,
    hasNaN,
    hasUndefined,
    hasInfinity,
    hasObj,
    overflowDoc,
    overflowMain,
    overflowSheet,
    docDiff,
    mainDiff,
    sheetDiff,
    canvases: document.querySelectorAll('canvas').length,
    worldCanvases: document.querySelectorAll('[data-world="3d"] canvas').length,
    scenes: [...document.querySelectorAll('.w-scene')].map((x) => ({
      mode: x.dataset['3d'] || '',
      hasCanvas: Boolean(x.querySelector('canvas')),
      hasTable: Boolean(x.querySelector('.w-scene-list table tbody tr')),
    })),
    text: txt,
    h1: h1 ? h1.innerText.trim().replace(/\\s+/g, ' ') : '',
    next: root.querySelector('.w-next')?.textContent?.trim().replace(/\\s+/g, ' ') || '',
    exact: [...root.querySelectorAll('.w-copy details')].map((d) => ({
      sum: d.querySelector('summary')?.textContent?.trim() || '',
      body: d.querySelector('div')?.textContent?.trim().replace(/\\s+/g, ' ') || '',
    })),
  };
})()`;

const WALK_STILL_SCRIPT = `(doc) => {
  const main = doc.querySelector('.main');
  const active = doc.activeElement;
  const focus = active && active !== doc.body ? active.tagName + ' ' + (active.textContent || '').trim().replace(/\\s+/g, ' ').slice(0, 32) : active?.tagName || 'none';
  const blocks = [...doc.querySelectorAll('.w-step > *, .w-sheet > *, .w-copy > *')].filter((e) => e.offsetParent);
  const heights = blocks.map((e) => Math.round(e.getBoundingClientRect().height)).join(',');
  return { at: Math.round(main ? main.scrollTop : 0), focus, heights };
}`;

/** Changes the theme the way a reader does: the header button, or on a small screen the item under More. */
async function setTheme(b, theme) {
  const want = JSON.stringify(theme);
  const fail = (why) => { throw new Error(`setTheme(${theme}): ${why}`); };
  if ((await b.ev(`document.documentElement.dataset.theme || 'light'`)) !== theme) {
    const button = `document.querySelector('[aria-label="Toggle theme"]')`;
    const more = `[...document.querySelectorAll('header.topbar [aria-haspopup="menu"]')].find((x) => x.textContent.trim().startsWith('More'))`;
    const menu = `document.querySelector('[role="menu"][aria-label="More"]')`;
    const item = `[...(${menu}?.querySelectorAll('[role="menuitem"]') ?? [])].find((x) => x.querySelector('.nav-dd-title')?.textContent.trim().toLowerCase() === ${want} + ' theme')`;
    // The app redraws the header a moment after the window changes width, so wait for the one that belongs to this width.
    const inMenu = await b.ev(`matchMedia('(max-width: 900px)').matches`);
    await b.until(inMenu ? `!!(${more}) && !${button}` : `!!${button}`, 5000).catch(() => fail(`missing ${inMenu ? "More menu" : '[aria-label="Toggle theme"] button'}`));
    if (inMenu) {
      await b.ev(`(() => { const x = ${more}; if (x.getAttribute('aria-expanded') !== 'true') x.click(); })()`);
      await b.until(`!!(${item})`, 5000).catch(() => fail(`the More menu has no "${theme} theme" item`));
      await b.ev(`(${item}).click()`);
    } else await b.ev(`${button}.click()`);
    await b.until(`document.documentElement.dataset.theme === ${want}`, 5000).catch(() => fail(`${inMenu ? "the item under More" : "clicking Toggle theme"} did not switch data-theme to "${theme}"`));
    if (inMenu) await b.until(`!${menu}`, 5000).catch(() => fail("the More menu stayed open"));
  }
  await wait(45);
  return b.ev(`getComputedStyle(document.body).backgroundColor`);
}

async function computeWalkHas(b, slot) {
  return b.ev(`(async () => {
    const [flow, info] = await Promise.all([__t.api('/flow'), __t.api('/info')]);
    const nLayers = Math.max(0, (flow.layers?.length ?? 1) - 1);
    const model = info.model || {};
    const cfg = model.config || {};
    const attention = !flow.empty && nLayers > 0 && Array.isArray(flow.layers) && flow.layers.length > 1;
    let ins = null;
    if (attention) {
      ins = await __t.api('/flow/inside?slot=' + ${slot === null ? "Math.floor(nLayers / 2)" : slot} + '&head=0').catch(() => null);
    }
    const T = flow.tokens?.length ?? 0;
    const chat = (flow.tokens || []).some((t) => t.special && /^<\\|im_start\\|>$|^<start_of_turn>$|^<\\|start_header_id\\|>$|^<\\|user\\|>$/.test(t.text)) ||
      (flow.chat?.turns?.length ?? 0) > 1 || Boolean(info.chat_template && flow.mode === 'chat');
    const vocab = Number(cfg.vocab_size || flow.vocab_size || model.vocab_size || 0);
    const posScheme = String(cfg.position_scheme || info.position_scheme || model.position_scheme || '').toLowerCase();
    const learnedPlaces = posScheme.includes('learned') || posScheme.includes('absolute') || Boolean(info.family === 'gpt2' && !posScheme.includes('rope'));
    const rope = Boolean(ins?.rope?.speeds?.length) && ins?.rope?.enabled !== false && !learnedPlaces;
    const norm = ins ? ins.norm1?.enabled !== false : true;
    const causal = ins ? ins.mask?.causal !== false : true;
    const multiHead = (ins?.dims?.heads ?? cfg.num_attention_heads ?? 1) > 1;
    const neurons = ins ? ins.mlp?.kind !== 'other' : Boolean(nLayers > 0);
    const tied = flow.tied ?? cfg.tie_word_embeddings ?? true;
    return {
      nLayers,
      T,
      vocab,
      heads: Number(ins?.dims?.heads ?? cfg.num_attention_heads ?? 1),
      flowMode: flow.mode,
      has: {
        attention,
        chat: Boolean(flow.turns?.length > 0 || (flow.chat?.turns?.length ?? 0) > 0),
        several: T > 1,
        vocab,
        learnedPlaces,
        rope,
        norm,
        causal,
        multiHead,
        neurons,
        below: (${slot === null ? "Math.floor(nLayers / 2)" : slot}) > 0,
        above: (${slot === null ? "Math.floor(nLayers / 2)" : slot}) < nLayers - 1,
      },
      tied,
      posScheme,
    };
  })()`);
}

async function waitWalkReady(b, expectedId = null) {
  const expr = expectedId
    ? `document.querySelector('[data-walk="${expectedId}"] .w-step') && !document.querySelector('.w-waiting')`
    : `document.querySelector('.w-step') && !document.querySelector('.w-waiting')`;
  await b.until(expr, 20000).catch(() => {});
  await wait(220);
}

async function checkWalkStep(b, failures, label, viewports, themes, checkCanvases = false) {
  const snap = await b.ev(WALK_SNAP_SCRIPT);
  if (!snap.ok) failures.push(`${label}/${snap.id}: blank step or missing heading/sheet/copy`);
  if (snap.hasNaN) failures.push(`${label}/${snap.id}: contains NaN`);
  if (snap.hasUndefined) failures.push(`${label}/${snap.id}: contains undefined`);
  if (snap.hasInfinity) failures.push(`${label}/${snap.id}: contains Infinity`);
  if (snap.hasObj) failures.push(`${label}/${snap.id}: contains [object Object]`);

  const themeBgs = {};
  for (const theme of themes) {
    // Switch at the narrowest width, where the control is under More.
    await b.size(viewports[0].w, viewports[0].h);
    themeBgs[theme] = await setTheme(b, theme);
    for (const vp of viewports) {
      await b.size(vp.w, vp.h);
      await wait(45);
      const ov = await b.ev(`(() => {
        const s = document.querySelector('.w-sheet'), m = document.querySelector('.main');
        return {
          doc: document.documentElement.scrollWidth - window.innerWidth,
          main: m ? m.scrollWidth - m.clientWidth : 0,
          sheet: s ? s.scrollWidth - s.clientWidth : 0,
        };
      })()`);
      if (ov.doc > 1) failures.push(`${label}/${snap.id} ${vp.w}px ${theme}: doc overflow +${Math.round(ov.doc)}px`);
      if (ov.main > 1) failures.push(`${label}/${snap.id} ${vp.w}px ${theme}: .main overflow +${Math.round(ov.main)}px`);
      if (ov.sheet > 1) failures.push(`${label}/${snap.id} ${vp.w}px ${theme}: .w-sheet overflow +${Math.round(ov.sheet)}px`);
    }
  }
  if (themes.includes("light") && themes.includes("dark") && themeBgs.light === themeBgs.dark) {
    failures.push(`${label}/${snap.id}: light and dark themes rendered the same body background (${themeBgs.light})`);
  }
  await setTheme(b, themes[0]);
  await b.size(1440, 900);
  if (checkCanvases) {
    const st = await b.ev(`window.__glTrack?.stats() ?? null`);
    if (st && st.detachedAlive > 0) failures.push(`${label}/${snap.id}: ${st.detachedAlive} detached WebGL context(s) still alive`);
  }
  return snap;
}

async function runWalkCase(ctx, failures, label, { setup = [], model = null, viewports = [{ w: 390, h: 844 }, { w: 1440, h: 900 }], themes = ["light", "dark"], fullDefault = false } = {}) {
  const b = await openBrowser(ctx.chrome, `${ctx.baseUrl}/#flow/transformer`, { w: 1440, h: 900 });
  try {
    await b.until(`document.querySelector('[data-part-view="transformer"]')`, 25000);
    await b.send("Page.addScriptToEvaluateOnNewDocument", { source: PAGE_TOOLS });
    await b.send("Page.addScriptToEvaluateOnNewDocument", { source: WEBGL_TRACK_SCRIPT });
    await b.ev(PAGE_TOOLS);
    if (model) await makeModel(b, model);
    for (const [apiPath, body] of setup) {
      await b.ev(`__t.api(${JSON.stringify(apiPath)}, ${JSON.stringify(body)}).then(() => 0)`);
    }
    await b.ev(`localStorage.setItem('lab-theme', 'light'); location.hash = '#flow/walk/job';`);
    await b.send("Page.reload", {});
    await wait(300);
    await b.until(`window.__t && document.querySelector('[data-walk="job"] .w-job')`, 25000);
    await wait(300);
    b.errs.length = 0;

    // Ask the page for the actual active layer/head chosen for this run (via #flow/walk/up-to-here or flow info).
    const visited = [];
    const seen = new Set();
    let attnMeta = null;
    let maxCanvasesSeen = 0;
    let threeNonZero = 0;
    const lookSnaps = {};

    for (let i = 0; i < 65; i++) {
      await waitWalkReady(b);
      const stepNow = await b.ev(`document.querySelector('.w-root')?.dataset.walk || ''`);
      const wantCanvases = expectedCanvasCount(stepNow);
      if (WALK_FOLDED_3D.has(stepNow)) {
        const closed = await checkWalkStep(b, failures, `${label} (3D closed)`, viewports, themes, true);
        if (closed.worldCanvases > 1) failures.push(`${label}/${stepNow}: ${closed.worldCanvases} world canvases (max 1)`);
        if (closed.canvases - closed.worldCanvases !== 0) failures.push(`${label}/${stepNow}: ${closed.canvases - closed.worldCanvases} folded 3D canvas(es) before opening`);
        if (!(await b.ev(`(${OPEN_3D})(document)`))) failures.push(`${label}/${stepNow}: no fold with a 3D view`);
      }
      if (wantCanvases > 0) {
        // Allow async scene mount/data fetch to settle before reading canvas count.
        await b.until(`document.querySelectorAll('.w-scene[data-3d="on"] canvas, [data-world="3d"] canvas').length >= ${wantCanvases} || document.querySelectorAll('.w-scene[data-3d="list"]').length > 0`, 12000).catch(() => {});
        await wait(120);
      }
      const snap = await checkWalkStep(b, failures, label, viewports, themes, true);
      visited.push(snap.id);
      if (snap.worldCanvases > 1) failures.push(`${label}/${snap.id}: ${snap.worldCanvases} world canvases (max 1)`);
      const nonWorldCanvases = snap.canvases - snap.worldCanvases;
      if (nonWorldCanvases > maxCanvasesSeen) maxCanvasesSeen = nonWorldCanvases;
      if (snap.canvases > 0) threeNonZero++;
      if (["level", "position", "score", "reach", "scores", "shares", "take", "heads", "join", "add"].includes(snap.id)) {
        lookSnaps[snap.id] = snap;
      }
      if (snap.id === "up-to-here") {
        // Record the layer and head picked by clearestLook so meta flags and attention math match the exact opened layer/head.
        attnMeta = await b.ev(`(() => {
          const sels = [...document.querySelectorAll('.w-picker select')];
          return { slot: sels[0] ? Number(sels[0].value) : null, head: sels[1] ? Number(sels[1].value) : null };
        })()`);
      }
      if (WALK_FLAT_STEPS.has(snap.id)) {
        if (nonWorldCanvases !== 0) {
          failures.push(`${label}/${snap.id}: unexpected ${nonWorldCanvases} non-world canvas(es) on flat step`);
        }
      } else {
        const expCount = expectedCanvasCount(snap.id);
        const listFallback = snap.scenes.some((s) => s.mode === "list" && s.hasTable);
        const liveCheck = snap.id === "every-layer" ? snap.worldCanvases : nonWorldCanvases;
        if (liveCheck !== expCount && !listFallback) {
          failures.push(`${label}/${snap.id}: expected ${expCount} 3D canvas(es), got ${liveCheck} (scenes=${JSON.stringify(snap.scenes)}, worlds=${snap.worldCanvases})`);
        }
        if (listFallback) {
          failures.push(`${label}/${snap.id}: fell back to list instead of rendering 3D (${JSON.stringify(snap.scenes)})`);
        }
      }
      if (seen.has(snap.id)) {
        failures.push(`${label}: Next loop detected at ${snap.id}`);
        break;
      }
      seen.add(snap.id);
      if (snap.id === "recap") break;
      await b.ev(`document.querySelector('.w-next').click()`);
      await b.until(`document.querySelector('.w-root')?.dataset.walk !== ${JSON.stringify(snap.id)}`, 15000);
    }

    if (visited[visited.length - 1] !== "recap") {
      failures.push(`${label}: Next walk ended at "${visited[visited.length - 1]}" instead of "recap"`);
    } else if (!fullDefault) {
      // Check live=0 and detachedAlive=0 while still on recap (before model-specific checks navigate to compare/bend).
      const recapGl = await b.ev(`window.__glTrack?.stats() ?? null`);
      if (!recapGl || recapGl.total === 0) failures.push(`${label}: WebGL tracker recorded 0 contexts`);
      else if (recapGl.live > 0 || recapGl.detachedAlive > 0) {
        failures.push(`${label}: WebGL context leaked at recap: ${JSON.stringify(recapGl)}`);
      }
    }

    // Confirm no duplicates.
    if (new Set(visited).size !== visited.length) {
      failures.push(`${label}: visited duplicate steps: ${visited.join(",")}`);
    }

    // Confirm order matches expectedWalkSteps() computed from server metadata.
    const meta = await computeWalkHas(b, attnMeta?.slot ?? null);
    // Double-check `chat` directly from whether `speakers` appears in DOM / API chat_template.
    if (label === "default" || model) {
      // On plain_continuation tiny models, speakers must NOT appear.
      if (model?.tokenizer_template === "plain_continuation" && visited.includes("speakers")) {
        failures.push(`${label}: plain_continuation model should skip "speakers"`);
      }
      if (model?.position_scheme === "learned_absolute_table") {
        if (!visited.includes("places")) failures.push(`${label}: GPT-2 learned positions must include "places"`);
        if (visited.includes("position")) failures.push(`${label}: GPT-2 learned positions must skip RoPE "position"`);
      }
      if (model?.position_scheme === "rope") {
        if (visited.includes("places")) failures.push(`${label}: RoPE model must skip "places"`);
        if (!visited.includes("position")) failures.push(`${label}: RoPE model must include "position"`);
      }
      if (model?.tie_word_embeddings === false) {
        await b.ev(`location.hash = '#flow/walk/compare'`);
        await waitWalkReady(b, "compare");
        const cmpTxt = await b.ev(`document.querySelector('.w-copy')?.innerText || ''`);
        if (/same table as at the start/i.test(cmpTxt)) {
          failures.push(`${label}: untied model compare step falsely says "same table as at the start"`);
        }
      }
      if (model?.activation === "gelu_new") {
        await b.ev(`location.hash = '#flow/walk/bend'`);
        await waitWalkReady(b, "bend");
        const bendH1 = await b.ev(`document.querySelector('h1')?.innerText || ''`);
        if (/gate/i.test(bendH1)) failures.push(`${label}: non-gated model bend headline mentions gate: "${bendH1}"`);
      }
    }
    if (label === "plain-text" && visited.includes("speakers")) {
      failures.push(`${label}: raw plain text should skip "speakers"`);
    }

    // Compare full step order against model's computed steps (using visited chat flag if backend /flow omits turns).
    const h = { ...meta.has, chat: visited.includes("speakers") };
    if (attnMeta?.slot !== null && attnMeta?.slot !== undefined) {
      h.below = attnMeta.slot > 0;
      h.above = attnMeta.slot < meta.nLayers - 1;
    }
    // Check that we match exact order for non-slot-dependent steps and full order when slot is known.
    if (attnMeta?.slot !== null && attnMeta?.slot !== undefined) {
      const exp = expectedWalkSteps(h);
      if (JSON.stringify(visited) !== JSON.stringify(exp)) {
        failures.push(`${label}: Next step order mismatch.\n    got: ${visited.join(",")}\n    exp: ${exp.join(",")}`);
      }
    } else {
      const exp = expectedWalkSteps(h);
      if (JSON.stringify(visited) !== JSON.stringify(exp)) {
        failures.push(`${label}: Next step order mismatch.\n    got: ${visited.join(",")}\n    exp: ${exp.join(",")}`);
      }
    }

    // Full checks on default text
    if (fullDefault) {
      // 1) WebGL context check
      const glStats = await b.ev(`window.__glTrack?.stats() ?? null`);
      if (!glStats || glStats.total === 0) failures.push(`${label}: WebGL tracker recorded 0 contexts (3D check unproven)`);
      else if (glStats.live > 0 || glStats.detachedAlive > 0) {
        failures.push(`${label}: WebGL context leaked at recap: ${JSON.stringify(glStats)}`);
      }
      if (threeNonZero === 0) failures.push(`${label}: saw 0 canvases across the whole path`);

      // 2) Attention chapter numbers agree with /api/flow/inside, /api/flow/walk, /api/flow/match
      if (attnMeta && attnMeta.slot !== null && attnMeta.head !== null) {
        const srv = await b.ev(`(async () => {
          const ins = await __t.api('/flow/inside?slot=${attnMeta.slot}&head=${attnMeta.head}');
          const wk = await __t.api('/flow/walk?slot=${attnMeta.slot}&head=${attnMeta.head}');
          const best = ins.query.keys.reduce((a, b) => (b.allowed && b.w > a.w ? b : a), ins.query.keys.find((k) => k.allowed) || ins.query.keys[0]);
          const mt = await __t.api('/flow/match?slot=${attnMeta.slot}&head=${attnMeta.head}&i=' + best.i);
          return {
            normBefore: ins.norm1.before,
            normAfter: ins.norm1.after,
            heads: ins.dims.heads,
            bestDot: best.dot,
            bestScore: best.score,
            bestW: best.w,
            matchDot: mt.dot,
            reachBest: wk.reach?.keys?.[best.i]?.[0] ?? null,
            reachSize: wk.reach?.size ?? null,
          };
        })()`);
        const numClose = (txt, target, tol, name) => {
          const matches = [...String(txt).replace(/−/g, "-").matchAll(/-?\d+(?:\.\d+)?/g)].map((m) => Number(m[0]));
          if (!matches.some((v) => Math.abs(v - target) <= tol)) {
            failures.push(`${label}: attention math mismatch on ${name}: expected ~${target.toFixed(4)} in "${String(txt).slice(0, 180)}"`);
          }
        };
        if (lookSnaps.level) {
          numClose(lookSnaps.level.text, srv.normBefore, 0.2, "level.normBefore");
          numClose(lookSnaps.level.text, srv.normAfter, 0.2, "level.normAfter");
        }
        if (lookSnaps.score) numClose(lookSnaps.score.text, srv.bestDot, 0.2, "score.bestDot");
        if (lookSnaps.reach && srv.reachBest !== null) {
          numClose(lookSnaps.reach.text, srv.reachBest, 0.1, "reach.height");
          numClose(lookSnaps.reach.text, srv.reachSize, 0.2, "reach.size");
        }
        if (lookSnaps.scores) numClose(lookSnaps.scores.text, srv.bestScore, 0.05, "scores.bestScore");
        if (lookSnaps.shares) numClose(lookSnaps.shares.text, srv.bestW * 100, 1, "shares.bestPct");
        if (lookSnaps.heads) numClose(lookSnaps.heads.text, srv.heads, 0, "heads.count");
        if (Math.abs(srv.bestDot - srv.matchDot) > 0.05) {
          failures.push(`${label}: server mismatch /inside dot (${srv.bestDot}) vs /match dot (${srv.matchDot})`);
        }
      } else {
        failures.push(`${label}: could not read opened layer/head from up-to-here picker`);
      }

      // 3) Back returns to previous step (within chapter and across chapter boundary)
      for (const [from, expectBack] of [["shares", "mask"], ["level", "up-to-here"]]) {
        await b.ev(`location.hash = ${JSON.stringify("#flow/walk/" + from)}`);
        await waitWalkReady(b, from);
        await b.ev(`document.querySelector('.w-back').click()`);
        await b.until(`document.querySelector('[data-walk="${expectBack}"]')`, 15000);
        const gotBack = await b.ev(`document.querySelector('.w-root')?.dataset.walk`);
        if (gotBack !== expectBack) failures.push(`${label}: Back from ${from} landed on ${gotBack}, expected ${expectBack}`);
      }

      // 4) Full page ("Everything about … ›") returns to exact step
      for (const stepId of ["ids", "shares", "compare"]) {
        await b.ev(`location.hash = ${JSON.stringify("#flow/walk/" + stepId)}`);
        await waitWalkReady(b, stepId);
        await b.ev(`document.querySelector('.w-about').click()`);
        await b.until(`document.querySelector('[data-part-view]')`, 15000);
        await wait(200);
        const backHref = await b.ev(`document.querySelector('.fi-tour-bar a')?.getAttribute('href') || ''`);
        if (backHref !== `#flow/walk/${stepId}`) {
          failures.push(`${label}: full page from ${stepId} has back href "${backHref}", expected "#flow/walk/${stepId}"`);
        }
        await b.ev(`document.querySelector('.fi-tour-bar a')?.click()`);
        await b.until(`document.querySelector('[data-walk="${stepId}"]')`, 15000);
      }

      // 5) Every layer can be reached via the layer picker on up-to-here
      await b.ev(`location.hash = '#flow/walk/up-to-here'`);
      await waitWalkReady(b, "up-to-here");
      await b.ev(`(() => { const d = document.querySelector('details.w-picker'); if (d) d.open = true; })()`);
      const layerCount = await b.ev(`document.querySelectorAll('details.w-picker select')[0]?.options.length ?? 0`);
      if (layerCount < meta.nLayers) {
        failures.push(`${label}: layer picker has ${layerCount} options, expected ${meta.nLayers}`);
      }
      for (let slot = 0; slot < layerCount; slot++) {
        await b.ev(`(() => {
          const s = document.querySelectorAll('details.w-picker select')[0];
          Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set.call(s, ${JSON.stringify(String(slot))});
          s.dispatchEvent(new Event('change', { bubbles: true }));
        })()`);
        await b.until(`document.querySelector('.w-next')?.textContent?.includes('layer ${slot}?')`, 15000);
      }
      await b.ev(`(() => {
        const btn = [...document.querySelectorAll('details.w-picker button')].find((e) => /clearest/i.test(e.textContent || ''));
        if (btn) btn.click();
      })()`);
      await wait(150);

      // 6) 25-second stillness check across 2D step (ids), async step (compare), and 3D step (up-to-here)
      const stillSteps = ["ids", "compare", "up-to-here"];
      await b.ev(`(() => {
        const box = document.createElement('div');
        box.id = 'gb-still-box';
        box.style.cssText = 'position:fixed;inset:0;overflow:hidden;z-index:9999;background:#fff';
        for (const s of ${JSON.stringify(stillSteps)}) {
          const f = document.createElement('iframe');
          f.dataset.step = s;
          f.style.cssText = 'position:absolute;left:0;top:0;border:0;width:1440px;height:900px';
          f.src = '/#flow/walk/' + s;
          box.append(f);
        }
        document.body.append(box);
      })()`);
      const each = (body) => b.ev(`[...document.querySelectorAll('#gb-still-box iframe')].map((f) => { const doc = f.contentDocument, step = f.dataset.step; ${body} })`);
      await b.until(`[...document.querySelectorAll('#gb-still-box iframe')].every((f) => f.contentDocument?.querySelector('.w-step') && !f.contentDocument?.querySelector('.w-waiting'))`, 30000);
      await each(`return (${OPEN_3D})(doc);`);
      await wait(2500);
      await each(`const m = doc.querySelector('.main'); if (m) m.scrollTop = Math.min(200, Math.max(0, m.scrollHeight - m.clientHeight)); return 0;`);
      await wait(200);
      await each(`
        const can = [...doc.querySelectorAll('.w-step summary, .w-step button, .w-step a')].filter((e) => !e.disabled && e.offsetParent);
        can[0]?.focus({ preventScroll: true });
        return 0;`);
      await wait(250);
      const first = await each(`return (${WALK_STILL_SCRIPT})(doc)`);
      const t0 = Date.now();
      const moved = new Set();
      while (Date.now() - t0 < 25200) {
        await wait(2500);
        const now = await each(`return (${WALK_STILL_SCRIPT})(doc)`);
        now.forEach((cur, idx) => {
          const s = stillSteps[idx], was = first[idx], sec = ((Date.now() - t0) / 1000).toFixed(1);
          const flag = (what, a, z) => {
            const k = `${s}:${what}`;
            if (!moved.has(k)) { moved.add(k); failures.push(`${label}: stillness ${s} ${what} moved after ${sec}s: ${a} -> ${z}`); }
          };
          if (cur.at !== was.at) flag("scroll", was.at, cur.at);
          if (cur.focus !== was.focus) flag("focus", was.focus, cur.focus);
          if (cur.heights !== was.heights) {
            const a = was.heights.split(","), z = cur.heights.split(",");
            const n = z.findIndex((x, k) => x !== a[k]);
            flag(`height[${n}]`, a[n], z[n]);
          }
        });
      }
      await b.ev(`document.querySelector('#gb-still-box')?.remove()`);
    }

    const endGl = await b.ev(`window.__glTrack?.stats() ?? null`);
    if (endGl && endGl.detachedAlive > 0) {
      failures.push(`${label}: ${endGl.detachedAlive} detached WebGL context(s) alive at end of case: ${JSON.stringify(endGl)}`);
    }
    const errs = realErrs(b.errs);
    if (errs.length) failures.push(`${label}: browser errors: ${errs.slice(0, 5).join(" | ")}`);
    return `${label}=${visited.length}steps`;
  } finally {
    await b.close();
  }
}

async function suitePath(ctx) {
  const failures = [];
  const summaryParts = [];

  const cases = [
    { label: "default", opts: { viewports: PATH_VIEWPORTS, themes: ["light", "dark"], fullDefault: true } },
    { label: "plain-text", opts: { setup: [["/compose", { mode: "raw", raw: "The deep blue ocean stretches past the horizon." }]] } },
    { label: "one-word", opts: { setup: [["/compose", { mode: "chat", messages: [{ role: "user", content: "Ocean" }] }]] } },
    {
      label: "long-text",
      opts: {
        setup: [["/compose", {
          mode: "chat",
          messages: [{
            role: "user",
            content: Array.from(
              { length: 24 },
              (_, i) => `Sentence ${i + 1}: gentle waves roll across the dark blue ocean under quiet northern stars tonight.`
            ).join(" "),
          }],
        }]],
      },
    },
    { label: "other-script", opts: { setup: [["/compose", { mode: "chat", messages: [{ role: "user", content: "Hello 🌍 こんにちは مرحبا café 🚀 naïve" }] }]] } },
    {
      label: "model-no-gate-no-rot-no-chat",
      opts: {
        model: tiny("gpt2", {
          position_scheme: "learned_absolute_table",
          activation: "gelu_new",
          norm_type: "layernorm",
          tokenizer_template: "plain_continuation",
          tie_word_embeddings: true,
        }),
      },
    },
    {
      label: "model-no-chat-untied",
      opts: {
        model: tiny("llama", {
          position_scheme: "rope",
          activation: "silu",
          norm_type: "rmsnorm",
          tokenizer_template: "plain_continuation",
          tie_word_embeddings: false,
        }),
      },
    },
  ];

  const selectedCases = selectOnly(cases, ctx.only, (c) => c.label, "path");
  await runPool(selectedCases, Math.min(ctx.jobs, 3), async (c) => {
    try {
      const part = await runWalkCase(ctx, failures, c.label, c.opts);
      summaryParts.push(part);
    } catch (err) {
      failures.push(`${c.label}: ${err.message}`);
    }
  });

  return {
    suite: "path",
    pass: failures.length === 0,
    summary: `${summaryParts.join(", ")} (390/820/1440/1920 light+dark on default; 390/1440 on variants; attention math, layers, Back, full-page round-trip, 25s stillness, WebGL cleanup)`,
    failures,
  };
}


// ---------------------------------------------------------------------------
// Walk resilience: no WebGL, keyboard, reset, touch, context loss, stale picks, slow/lost answers,
// quizzes, exact folds, deep links, Back and the return from a full part.
// ---------------------------------------------------------------------------

const NO_WEBGL_SCRIPT = `(() => {
  const o = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function (t, ...a) { return /webgl/i.test(String(t)) ? null : o.call(this, t, ...a); };
})()`;
/** Only suppress the narrow upstream Three.js Clock deprecation warning globally; scope intentional loss messages to their own checks. */
const isExpectedContextLossMsg = (e) => /context lost|webglcontextlost|WEBGL_lose_context extension not supported|Automatic fallback/i.test(e);
const isExpectedLostMlpMsg = (e) => /503|lost on the way|Failed to load resource.*\/flow\/mlp/i.test(e);
const realErrors = (b) => realErrs(b.errs);
const walkHashNow = (b) => b.ev(`location.hash`);

async function goStep(b, id) {
  await b.ev(`location.hash = '#flow/walk/${id}'`);
  await b.until(`document.querySelector('[data-walk="${id}"] .w-step')`, 20000).catch(() => {});
  await waitWalkReady(b, id);
  if (WALK_FOLDED_3D.has(id)) await b.ev(`(${OPEN_3D})(document)`);
}
async function pressKey(b, key, vk, text) {
  const base = { key, code: key, windowsVirtualKeyCode: vk, nativeVirtualKeyCode: vk };
  await b.send("Input.dispatchKeyEvent", { type: "keyDown", ...base, ...(text ? { text } : {}) });
  await b.send("Input.dispatchKeyEvent", { type: "keyUp", ...base });
  await wait(120);
}
const KEYS = { left: ["ArrowLeft", 37], right: ["ArrowRight", 39], enter: ["Enter", 13, "\r"], esc: ["Escape", 27], tab: ["Tab", 9] };
const press = (b, name) => pressKey(b, ...KEYS[name]);
const currentStep = (b) => b.ev(`document.querySelector('.w-root')?.dataset.walk || ''`);

async function checkNoWebgl(ctx, failures) {
  const b = await startCase(ctx, { hash: "#flow/walk/job", wait: '[data-walk="job"] .w-job', scripts: [NO_WEBGL_SCRIPT, WEBGL_TRACK_SCRIPT] });
  try {
    const steps = ["pieces", "space", "notes", "query", "scores", "mask", "shares", "take", "heads", "join", "think", "widen", "answers", "every-layer", "one-list", "chances", "settings", "draw", "memory", "stop"];
    for (const id of steps) {
      await goStep(b, id);
      const got = await currentStep(b);
      if (got !== id) continue; // a step this model does not have gives way to the next one: nothing to check
      const s = await b.ev(`(() => {
        const scenes = [...document.querySelectorAll('.w-scene')];
        return {
          scenes: scenes.length,
          on: scenes.filter((x) => x.dataset['3d'] === 'on').length,
          lists: scenes.filter((x) => x.querySelector('.w-scene-list table tbody tr')).length,
          canvases: document.querySelectorAll('canvas').length,
          hint: scenes.map((x) => x.querySelector('.w-scene-hint')?.textContent || '').join('|'),
          toggle: [...document.querySelectorAll('.w-scene-actions button')].some((x) => /show in 3d/i.test(x.textContent)),
          turn: document.querySelectorAll('.w-view-pad').length,
        };
      })()`);
      const snap = await b.ev(WALK_SNAP_SCRIPT);
      if (!snap.ok) failures.push(`no-webgl/${id}: blank step`);
      if (snap.hasNaN || snap.hasUndefined || snap.hasInfinity || snap.hasObj) failures.push(`no-webgl/${id}: broken text`);
      if (s.on > 0 || s.canvases > 0) failures.push(`no-webgl/${id}: drew a 3D canvas without WebGL (${s.canvases})`);
      if (s.scenes > 0 && s.lists < s.scenes) failures.push(`no-webgl/${id}: ${s.scenes - s.lists} scene(s) have no list alternative`);
      if (s.scenes > 0 && s.turn > 0) failures.push(`no-webgl/${id}: turn controls shown with no 3D view`);
      if (s.scenes > 0 && !/3D unavailable/i.test(s.hint)) failures.push(`no-webgl/${id}: hint does not say 3D is unavailable (“${s.hint}”)`);
      if (s.toggle) failures.push(`no-webgl/${id}: offers "Show in 3D" although WebGL is missing`);
      if (snap.docDiff > 1) failures.push(`no-webgl/${id}: page overflows by ${Math.round(snap.docDiff)}px`);
    }
    const errs = realErrors(b);
    if (errs.length) failures.push(`no-webgl: console errors: ${errs.slice(0, 3).join(" | ")}`);
  } finally { await b.close(); }
}

async function checkKeyboard(ctx, failures) {
  const b = await startCase(ctx, { hash: "#flow/walk/pieces", wait: '[data-walk="pieces"] .w-step' });
  try {
    await waitWalkReady(b, "pieces");
    await b.ev(`document.activeElement && document.activeElement.blur()`);
    const order = await b.ev(`[...document.querySelectorAll('.w-steps a')].map((a) => a.getAttribute('href'))`);
    await press(b, "right");
    const afterRight = await currentStep(b);
    if (afterRight === "pieces") failures.push("keyboard: ArrowRight on the page did not move to the next step");
    await waitWalkReady(b, afterRight);
    await press(b, "left");
    if ((await currentStep(b)) !== "pieces") failures.push("keyboard: ArrowLeft did not return to the previous step");
    void order;

    // Arrow keys belong to the control that has focus: a select, a text field and a 3D scene never change the step.
    await goStep(b, "up-to-here");
    await b.ev(`document.querySelector('.w-picker')?.setAttribute('open', '')`);
    const hasSelect = await b.ev(`Boolean(document.querySelector('.w-picker select'))`);
    if (hasSelect) {
      await b.ev(`document.querySelector('.w-picker select').focus()`);
      await press(b, "right"); await press(b, "left");
      if ((await currentStep(b)) !== "up-to-here") failures.push("keyboard: arrow keys in the layer select moved the step");
    }
    await goStep(b, "query");
    const sceneFocus = await b.ev(`(() => { const e = document.querySelector('.w-canvas, .w-scene-list'); if (!e) return false; e.focus(); return document.activeElement === e; })()`);
    if (sceneFocus) {
      await press(b, "right"); await press(b, "left");
      if ((await currentStep(b)) !== "query") failures.push("keyboard: arrow keys inside a scene moved the step instead of turning the view");
    }
    // Modifier keys never navigate.
    await b.ev(`document.activeElement && document.activeElement.blur()`);
    await b.send("Input.dispatchKeyEvent", { type: "keyDown", key: "ArrowRight", code: "ArrowRight", windowsVirtualKeyCode: 39, modifiers: 8 });
    await b.send("Input.dispatchKeyEvent", { type: "keyUp", key: "ArrowRight", code: "ArrowRight", windowsVirtualKeyCode: 39, modifiers: 8 });
    await wait(150);
    if ((await currentStep(b)) !== "query") failures.push("keyboard: Shift+ArrowRight navigated");

    // Details open and close from the keyboard, and the summary keeps focus.
    const folded = await b.ev(`(() => {
      const s = [...document.querySelectorAll('.w-copy details > summary')][0];
      if (!s) return null; s.focus(); return { before: s.parentElement.open, text: s.textContent.trim() };
    })()`);
    if (folded) {
      await press(b, "enter");
      const opened = await b.ev(`document.querySelector('.w-copy details > summary')?.parentElement.open`);
      if (opened === folded.before) failures.push(`keyboard: Enter did not toggle “${folded.text}”`);
      const kept = await b.ev(`document.activeElement?.tagName`);
      if (kept !== "SUMMARY") failures.push(`keyboard: focus left the summary after toggling (${kept})`);
    }
    // Tab reaches the next-step link, and Enter on it moves on.
    await b.ev(`document.querySelector('.w-actions a.w-back, .w-actions a')?.focus()`);
    await b.ev(`document.querySelector('.w-next').focus()`);
    const before = await currentStep(b);
    await press(b, "enter");
    await wait(200);
    if ((await currentStep(b)) === before) failures.push("keyboard: Enter on the focused Next link did not move on");
    // A new step puts the reader at its heading, not at the old scroll position.
    await waitWalkReady(b);
    const top = await b.ev(`document.querySelector('.main').scrollTop`);
    if (top > 80) failures.push(`keyboard: next step opened scrolled down (${top}px)`);
    const errs = realErrors(b);
    if (errs.length) failures.push(`keyboard: console errors: ${errs.slice(0, 3).join(" | ")}`);
  } finally { await b.close(); }
}

async function checkResets(ctx, failures) {
  const b = await startCase(ctx, { hash: "#flow/walk/up-to-here", wait: '[data-walk="up-to-here"] .w-step' });
  try {
    await waitWalkReady(b, "up-to-here");
    const read = () => b.ev(`[...document.querySelectorAll('.w-picker select')].map((s) => s.value)`);
    const start = await read();
    const nOpts = await b.ev(`[...document.querySelectorAll('.w-picker select')].map((s) => s.options.length)`);
    if (start.length === 2 && nOpts[0] > 1) {
      await b.ev(`document.querySelector('.w-picker').open = true`);
      const other = String((Number(start[0]) + 1) % nOpts[0]);
      await b.ev(`__t.type('.w-picker select', ${JSON.stringify(other)})`);
      await wait(400);
      const moved = await read();
      if (moved[0] !== other) failures.push(`reset: choosing layer ${other} left the picker on ${moved[0]}`);
      const hasBtn = await b.ev(`[...document.querySelectorAll('.w-picker button')].some((x) => /clearest look/i.test(x.textContent))`);
      if (!hasBtn) failures.push("reset: no “Use the clearest look” after choosing another layer");
      else {
        await b.ev(`__t.press('clearest look', document.querySelector('.w-picker'))`);
        await wait(500);
        const back = await read();
        if (back.join() !== start.join()) failures.push(`reset: “Use the clearest look” returned ${back} not ${start}`);
        const still = await b.ev(`[...document.querySelectorAll('.w-picker button')].some((x) => /clearest look/i.test(x.textContent))`);
        if (still) failures.push("reset: the button stays after the clearest look is back");
      }
    }
    // Start again returns to the first step and keeps the page usable.
    await goStep(b, "scores");
    await b.ev(`document.querySelector('.w-menu').open = true`);
    await b.ev(`__t.press('^Start again$', document.querySelector('.w-menu'))`).catch(() => failures.push("reset: no “Start again” link away from the first step"));
    await wait(300);
    if ((await currentStep(b)) !== "job") failures.push(`reset: “Start again” went to ${await currentStep(b)}`);
    const none = await b.ev(`[...document.querySelectorAll('.w-top a')].some((a) => /^start again$/i.test(a.textContent.trim()))`);
    if (none) failures.push("reset: “Start again” still shown on the first step");
    const errs = realErrors(b);
    if (errs.length) failures.push(`reset: console errors: ${errs.slice(0, 3).join(" | ")}`);
  } finally { await b.close(); }
}

async function checkTouch(ctx, failures) {
  const b = await startCase(ctx, { hash: "#flow/walk/query", wait: '[data-walk="query"] .w-step', w: 390, h: 844 });
  try {
    await b.send("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 2, mobile: true });
    await b.send("Emulation.setTouchEmulationEnabled", { enabled: true });
    for (const id of ["notes", "query", "scores", "shares", "widen", "compare", "draw"]) {
      await goStep(b, id);
      if ((await currentStep(b)) !== id) continue;
      await b.until(`document.querySelector('.w-canvas canvas') || document.querySelector('.w-scene-list')`, 15000).catch(() => {});
      await wait(300);
      const s = await b.ev(`(() => {
        const c = document.querySelector('.w-canvas');
        const l = document.querySelector('.w-scene-list');
        const target = c || l;
        if (target) target.scrollIntoView({ block: 'center', behavior: 'instant' });
        const main = document.querySelector('.main');
        const r = target?.getBoundingClientRect();
        const cx = r ? Math.round(r.left + r.width / 2) : 0;
        const cy = r ? Math.round(r.top + r.height / 2) : 0;
        const hit = r ? document.elementFromPoint(cx, cy) : null;
        return {
          hasCanvas: Boolean(c?.querySelector('canvas')),
          hitTag: hit?.tagName || '',
          hitInsideScene: Boolean(hit && c && c.contains(hit)),
          touch: c ? getComputedStyle(c).touchAction : null,
          canvasTouch: c?.querySelector('canvas') ? getComputedStyle(c.querySelector('canvas')).touchAction : null,
          hitTouch: hit ? getComputedStyle(hit).touchAction : null,
          docOver: document.documentElement.scrollWidth - innerWidth,
          mainOver: main.scrollWidth - main.clientWidth,
          cx, cy,
          scrollable: main.scrollHeight - main.clientHeight,
          top: main.scrollTop,
        };
      })()`);
      if (s.touch && /none/.test(s.touch)) failures.push(`touch/${id}: scene has touch-action none, so a finger on it cannot scroll the page`);
      if (s.canvasTouch && /none/.test(s.canvasTouch)) failures.push(`touch/${id}: canvas has touch-action none`);
      if (s.docOver > 1 || s.mainOver > 1) failures.push(`touch/${id}: 390px layout overflows (${s.docOver}/${s.mainOver}px)`);
      if (s.hasCanvas) {
        if (!s.hitInsideScene) {
          failures.push(`touch/${id}: centered point (${s.cx},${s.cy}) hit <${s.hitTag}> instead of the 3D scene`);
        } else if (s.scrollable > 120) {
          await b.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [{ x: s.cx, y: s.cy + 40, id: 1 }] });
          for (let step = 1; step <= 8; step++) {
            await b.send("Input.dispatchTouchEvent", { type: "touchMove", touchPoints: [{ x: s.cx, y: s.cy + 40 - step * 25, id: 1 }] });
            await wait(20);
          }
          await b.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
          await wait(350);
          const after = await b.ev(`document.querySelector('.main').scrollTop`);
          if (after <= s.top) failures.push(`touch/${id}: a real touch swipe starting on the scene did not scroll .main (${s.top} -> ${after})`);
        }
      } else {
        failures.push(`touch/${id}: no 3D canvas present to test touch scrolling`);
      }
    }
    const errs = realErrors(b);
    if (errs.length) failures.push(`touch: console errors: ${errs.slice(0, 3).join(" | ")}`);
  } finally { await b.close(); }
}

async function checkContextLoss(ctx, failures) {
  const b = await startCase(ctx, { hash: "#flow/walk/query", wait: '[data-walk="query"] .w-step', scripts: [WEBGL_TRACK_SCRIPT] });
  try {
    for (const id of ["query", "shares", "draw"]) {
      await goStep(b, id);
      if ((await currentStep(b)) !== id) continue;
      await b.until(`document.querySelector('.w-scene[data-3d="on"] canvas') || document.querySelector('.w-scene[data-3d="list"]')`, 15000).catch(() => {});
      const had3d = await b.ev(`Boolean(document.querySelector('.w-scene[data-3d="on"] canvas'))`);
      if (!had3d) continue; // this machine drew a list already: the no-WebGL check covers it
      // The canvas is on the page some 300 ms before it has a graphics context. There is nothing to take away until then.
      await b.until(`window.__glTrack.created.some((x) => x.canvas.isConnected)`, 15000).catch(() => {});
      const lost = await b.ev(`(() => {
        let n = 0;
        for (const x of window.__glTrack.created) {
          if (!x.canvas.isConnected) continue;
          const e = x.gl.getExtension('WEBGL_lose_context');
          if (e) { e.loseContext(); n++; }
        }
        return n;
      })()`);
      if (!lost) { failures.push(`context-loss/${id}: could not take the graphics context away`); continue; }
      const ok = await b.until(`document.querySelector('.w-scene[data-3d="list"] .w-scene-list tbody tr')`, 8000).then(() => true).catch(() => false);
      if (!ok) failures.push(`context-loss/${id}: scene did not fall back to its list after the context was lost`);
      const said = await b.ev(`document.querySelector('.w-scene .w-sr')?.textContent || ''`);
      if (ok && !/lost|table|unavailable/i.test(said)) failures.push(`context-loss/${id}: the loss is not announced (“${said}”)`);
      const snap = await b.ev(WALK_SNAP_SCRIPT);
      if (!snap.ok || snap.hasNaN || snap.hasUndefined) failures.push(`context-loss/${id}: step is blank or broken afterwards`);
      const blank = await b.ev(`[...document.querySelectorAll('.w-scene')].filter((x) => !x.querySelector('canvas, table')).length`);
      if (blank) failures.push(`context-loss/${id}: ${blank} scene(s) are empty`);
    }
    // Moving on after a loss must still show something for the next picture.
    await goStep(b, "scores");
    const snap = await b.ev(WALK_SNAP_SCRIPT);
    if (!snap.ok) failures.push("context-loss: the next step is blank after a loss");
    const glStats = await b.ev(`window.__glTrack?.stats() ?? null`);
    if (glStats && glStats.detachedAlive > 0) failures.push(`context-loss: ${glStats.detachedAlive} detached WebGL context(s) still alive`);
    const errs = realErrors(b).filter((e) => !isExpectedContextLossMsg(e));
    if (errs.length) failures.push(`context-loss: console errors: ${errs.slice(0, 3).join(" | ")}`);
  } finally { await b.close(); }
}

async function checkStaleSelection(ctx, failures) {
  const b = await startCase(ctx, {
    hash: "#flow/walk/up-to-here", wait: '[data-walk="up-to-here"] .w-step',
    setup: [raw("The deep blue ocean stretches past the horizon, calm and wide.")],
  });
  try {
    await waitWalkReady(b, "up-to-here");
    const n = await b.ev(`[...document.querySelectorAll('.w-picker select')].map((s) => s.options.length)`);
    if (n.length === 2) {
      await b.ev(`document.querySelector('.w-picker').open = true`);
      await b.ev(`__t.type('.w-picker select', String(${n[0]} - 1))`);
      await wait(300);
    }
    // Shrink the text and reload under the same address: whatever was picked must still be a real layer, head and piece.
    await b.ev(`__t.api('/compose', { mode: 'raw', raw: 'Hi' }).then(() => 0)`);
    await b.send("Page.reload", {});
    await b.until(`window.__t && document.querySelector('.w-root')`, 25000).catch(() => {});
    await waitWalkReady(b);
    for (const id of ["up-to-here", "query", "scores", "heads", "take", "think", "answers", "every-layer"]) {
      await goStep(b, id);
      const snap = await b.ev(WALK_SNAP_SCRIPT);
      if (!snap.ok) failures.push(`stale/${id}: blank after the text changed`);
      if (snap.hasNaN || snap.hasUndefined || snap.hasInfinity || snap.hasObj) failures.push(`stale/${id}: broken numbers after the text changed`);
      const sel = await b.ev(`[...document.querySelectorAll('.w-picker select')].map((s) => [...s.options].some((o) => o.value === s.value))`);
      if (sel.some((x) => !x)) failures.push(`stale/${id}: a picker shows a value that is not one of its options`);
    }
    // Then a longer text: the single-piece answer must not leave stale rows behind.
    await b.ev(`__t.api('/compose', { mode: 'raw', raw: 'The deep blue ocean stretches past the horizon, calm and wide today.' }).then(() => 0)`);
    await b.send("Page.reload", {});
    await b.until(`window.__t && document.querySelector('.w-root')`, 25000).catch(() => {});
    await waitWalkReady(b);
    await goStep(b, "scores");
    const snap = await b.ev(WALK_SNAP_SCRIPT);
    if (!snap.ok || snap.hasNaN) failures.push("stale/scores: broken after the text grew back");
    const errs = realErrors(b);
    if (errs.length) failures.push(`stale: console errors: ${errs.slice(0, 3).join(" | ")}`);
  } finally { await b.close(); }
}

async function checkSlowAndLost(ctx, failures) {
  const b = await startCase(ctx, { hash: "#flow/walk/fold", wait: '[data-walk="fold"] .w-step' });
  try {
    await waitWalkReady(b, "fold");
    // 1. A slow answer: the page says it is waiting, then shows the real picture with no stale numbers between.
    const i = await b.ev(`__t.hold('/flow/mlp', 1, { before: true })`);
    await b.ev(`location.hash = '#flow/walk/think'`);
    await wait(500);
    const hit = await b.ev(`__t.hit(${i})`);
    if (hit > 0) {
      const mid = await b.ev(`(() => ({ waiting: Boolean(document.querySelector('.w-waiting')), nan: /\\bNaN\\b|undefined|Infinity/.test(document.querySelector('.w-root')?.innerText || '') }))()`);
      if (mid.nan) failures.push("slow: the waiting state shows NaN/undefined");
      if (!mid.waiting) failures.push("slow: no waiting message while the MLP answer is held back");
    }
    await b.ev(`__t.free(${i})`);
    await b.until(`!document.querySelector('.w-waiting') && document.querySelector('.w-sheet')`, 20000).catch(() => failures.push("slow: still waiting after the answer arrived"));
    await waitWalkReady(b, "think");
    let snap = await b.ev(WALK_SNAP_SCRIPT);
    if (!snap.ok || snap.hasNaN || snap.hasUndefined) failures.push("slow: the step is broken after the held answer arrived");

    // 2. Leave while it is still on its way, then come back: the late answer must not draw on another step.
    const j = await b.ev(`__t.hold('/flow/mlp', 3, { before: true })`);
    await b.ev(`location.hash = '#flow/walk/fold'`);
    await waitWalkReady(b, "fold");
    await b.ev(`location.hash = '#flow/walk/think'`);
    await wait(300);
    await b.ev(`location.hash = '#flow/walk/one-list'`);
    await waitWalkReady(b, "one-list");
    await b.ev(`__t.free(${j})`);
    await wait(700);
    if ((await currentStep(b)) !== "one-list") failures.push(`slow: a late answer moved the reader off “one-list” (${await currentStep(b)})`);
    snap = await b.ev(WALK_SNAP_SCRIPT);
    if (!snap.ok || snap.hasNaN || snap.hasUndefined) failures.push("slow: broken step after a late answer for a step already left");

    // 3. The MLP request fails (the same as a layer with no neuron data): a message, no blank, and a way back in.
    const k = await b.ev(`__t.hold('/flow/mlp', 1, { lose: true })`);
    await goStep(b, "think");
    await wait(600);
    snap = await b.ev(WALK_SNAP_SCRIPT);
    if (!snap.ok) failures.push("lost: the think step is blank when the neuron data could not be loaded");
    if (snap.hasNaN || snap.hasUndefined || snap.hasInfinity || snap.hasObj) failures.push("lost: broken numbers when the neuron data could not be loaded");
    const hitLost = await b.ev(`__t.hit(${k})`);
    if (hitLost) {
      const msg = await b.ev(`Boolean(document.querySelector('.w-root [role="alert"], .w-root .w-note'))`);
      if (!msg) failures.push("lost: no message explains the missing neuron data");
    }
    // Away and back again: an earlier failure must not be cached as the answer for ever.
    await goStep(b, "fold");
    await goStep(b, "think");
    snap = await b.ev(WALK_SNAP_SCRIPT);
    if (!snap.ok) failures.push("lost: think is blank when revisited after a failed load");
    await goStep(b, "answers");
    snap = await b.ev(WALK_SNAP_SCRIPT);
    if (!snap.ok || snap.hasNaN) failures.push("lost: answers is blank or broken after a failed load");
    const errs = realErrors(b).filter((e) => !isExpectedLostMlpMsg(e));
    if (errs.length) failures.push(`slow/lost: console errors: ${errs.slice(0, 3).join(" | ")}`);
  } finally { await b.close(); }
}

async function checkQuizFoldLinks(ctx, failures) {
  // Deep link into the middle of the path, in a fresh page.
  const b = await startCase(ctx, { hash: "#flow/walk/shares", wait: '[data-walk="shares"] .w-step' });
  try {
    await waitWalkReady(b, "shares");
    if ((await currentStep(b)) !== "shares") failures.push("links: a deep link did not open its own step");
    // Exact numbers fold: closed at first, opens to real text on every step that has one.
    for (const id of ["pieces", "ids", "scores", "shares", "take", "fold", "chances", "draw"]) {
      await goStep(b, id);
      if ((await currentStep(b)) !== id) continue;
      const f = await b.ev(`(() => {
        const d = [...document.querySelectorAll('.w-copy details')].find((x) => /exact numbers/i.test(x.querySelector('summary')?.textContent || ''));
        if (!d) return null;
        const was = d.open; d.querySelector('summary').click(); return { was, now: d.open, body: (d.querySelector('div')?.innerText || '').trim().slice(0, 400) };
      })()`);
      if (!f) continue;
      if (f.was) failures.push(`links/${id}: “The exact numbers” starts open`);
      if (!f.now) failures.push(`links/${id}: clicking “The exact numbers” did not open it`);
      if (!f.body) failures.push(`links/${id}: “The exact numbers” is empty`);
      if (/\bNaN\b|undefined|Infinity|\[object/.test(f.body)) failures.push(`links/${id}: “The exact numbers” has broken numbers`);
    }
    // Quick check: opens, offers choices and answers one without an error.
    for (const id of ["pieces", "shares", "settings"]) {
      await goStep(b, id);
      if ((await currentStep(b)) !== id) continue;
      const q = await b.ev(`(() => {
        const d = [...document.querySelectorAll('.w-copy details')].find((x) => /quick check/i.test(x.querySelector('summary')?.textContent || ''));
        if (!d) return null;
        d.open = true;
        const opts = [...d.querySelectorAll('button, input[type=radio], label')];
        return { opts: opts.length, text: (d.innerText || '').trim().length };
      })()`);
      if (!q) continue;
      if (!q.opts || q.text < 20) failures.push(`links/${id}: the quick check has no question or choices`);
      await b.ev(`(() => { const d = [...document.querySelectorAll('.w-copy details')].find((x) => /quick check/i.test(x.querySelector('summary')?.textContent || '')); const o = d.querySelector('button, input[type=radio]'); if (o) o.click(); })()`);
      await wait(150);
      const after = await b.ev(`(() => { const d = [...document.querySelectorAll('.w-copy details')].find((x) => /quick check/i.test(x.querySelector('summary')?.textContent || '')); return (d?.innerText || '').trim().length; })()`);
      if (after < q.text) failures.push(`links/${id}: answering the quick check removed its text`);
    }
    // Back moves through steps in the order they were opened.
    await goStep(b, "pieces");
    await b.ev(`__t.press('^Next|→', document.querySelector('.w-actions'))`).catch(() => b.ev(`document.querySelector('.w-next').click()`));
    await wait(300);
    const second = await currentStep(b);
    await b.ev(`history.back()`);
    await wait(400);
    if ((await currentStep(b)) !== "pieces" && second !== "pieces") failures.push(`links: browser Back from ${second} did not return to “pieces” (${await currentStep(b)})`);
    // The Back link in the step itself goes to the previous step.
    await goStep(b, "scores");
    const prev = await b.ev(`document.querySelector('.w-back')?.getAttribute('href') || ''`);
    await b.ev(`document.querySelector('.w-back')?.click()`);
    await wait(300);
    if (prev && !prev.endsWith(await currentStep(b))) failures.push(`links: the Back link goes to ${prev} but the page shows ${await currentStep(b)}`);
    // Full part and back: “Everything about … ›” opens the part page, and returning lands on the same step.
    await goStep(b, "scores");
    const id = await currentStep(b);
    const open = await b.ev(`(() => { const x = document.querySelector('.w-about'); if (!x) return ''; const t = x.textContent; x.click(); return t; })()`);
    if (!open) failures.push("links: no “Everything about … ›” button on a step with a part");
    else {
      await b.until(`document.querySelector('[data-part-view]') && !document.querySelector('.w-root')`, 12000).catch(() => failures.push(`links: “${open.trim()}” did not open the full part page`));
      const emptyPart = await b.ev(`(document.querySelector('[data-part-view]')?.innerText || '').trim().length < 40`);
      if (emptyPart) failures.push("links: the full part page is empty");
      await b.ev(`history.back()`);
      await b.until(`document.querySelector('.w-root')`, 12000).catch(() => failures.push("links: Back from a full part did not return to the walk"));
      if ((await currentStep(b)) !== id) failures.push(`links: returned to “${await currentStep(b)}” instead of “${id}” after a full part`);
      const snap = await b.ev(WALK_SNAP_SCRIPT);
      if (!snap.ok) failures.push("links: the walk is blank after returning from a full part");
    }
    // An address with a step that does not exist still opens something useful.
    await b.ev(`location.hash = '#flow/walk/not-a-step'`);
    await wait(500);
    const known = await b.ev(`Boolean(document.querySelector('.w-root')) || Boolean(document.querySelector('[data-part-view]'))`);
    if (!known) failures.push("links: an unknown step address leaves the page empty");
    const errs = realErrors(b);
    if (errs.length) failures.push(`links: console errors: ${errs.slice(0, 3).join(" | ")}`);
  } finally { await b.close(); }
}

async function checkLayouts(ctx, failures) {
  const b = await startCase(ctx, { hash: "#flow/walk/scores", wait: '[data-walk="scores"] .w-step' });
  try {
    const themeBgs = {};
    for (const theme of ["light", "dark"]) {
      themeBgs[theme] = await setTheme(b, theme);
      for (const w of [390, 820, 1440, 1920]) {
        await b.size(w, w < 500 ? 844 : 900);
        for (const id of ["notes", "scores", "shares", "think", "draw"]) {
          await goStep(b, id);
          const o = await b.ev(`(() => ({ id: document.querySelector('.w-root')?.dataset.walk, doc: document.documentElement.scrollWidth - innerWidth, main: document.querySelector('.main').scrollWidth - document.querySelector('.main').clientWidth, sheet: (document.querySelector('.w-sheet')?.scrollWidth || 0) - (document.querySelector('.w-sheet')?.clientWidth || 0) }))()`);
          if (o.doc > 1 || o.main > 1 || o.sheet > 1) failures.push(`layout/${o.id} ${w}px ${theme}: overflow doc ${o.doc} main ${o.main} sheet ${o.sheet}`);
        }
      }
    }
    if (themeBgs.light === themeBgs.dark) {
      failures.push(`layout: light and dark themes rendered the same body background (${themeBgs.light})`);
    }
    const errs = realErrors(b);
    if (errs.length) failures.push(`layout: console errors: ${errs.slice(0, 3).join(" | ")}`);
    await setTheme(b, "light");
  } finally { await b.close(); }
}

async function suiteResilience(ctx) {
  const failures = [];
  const parts = [
    ["no-webgl", checkNoWebgl], ["keyboard", checkKeyboard], ["resets", checkResets], ["touch", checkTouch],
    ["context-loss", checkContextLoss], ["stale-selection", checkStaleSelection], ["slow-and-lost", checkSlowAndLost],
    ["quiz-fold-links", checkQuizFoldLinks], ["layouts", checkLayouts],
  ];
  const selectedParts = selectOnly(parts, ctx.only, ([name]) => name, "resilience");
  const ran = [];
  // One at a time: each makes its own browser and workspace, and each is closed (and its models removed) in its own finally.
  for (const [name, fn] of selectedParts) {
    try { await fn(ctx, failures); ran.push(name); }
    catch (err) { failures.push(`${name}: ${err.message}`); }
  }
  return {
    suite: "resilience",
    pass: failures.length === 0,
    summary: `${ran.join(", ")} (no WebGL, keys, resets, touch, context loss, stale picks, slow/failed answers, quizzes/folds/links, 4 widths × 2 themes)`,
    failures,
  };
}

// ---------------------------------------------------------------------------
// Main runner
// ---------------------------------------------------------------------------

async function main() {
  const opts = parseArgs(process.argv);
  const chrome = findChrome(opts.chrome);
  const ctx = { ...opts, chrome };

  // Quick reachability check. The page itself, because every question to the API opens a workspace that would stay behind.
  try {
    const r = await fetch(`${opts.baseUrl}/`);
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
  } catch (err) {
    throw new Error(`Cannot reach Glassbox server at ${opts.baseUrl}: ${err.message}`);
  }

  const registry = {
    still: suiteStill,
    edges: suiteEdges,
    walk: suiteWalk,
    steps: suiteSteps,
    layout: suiteLayout,
    prompts: suitePrompts,
    speed: suiteSpeed,
    models: suiteModels,
    path: suitePath,
    resilience: suiteResilience,
  };

  const toRun = opts.suite === "all" ? Object.keys(registry) : [opts.suite];
  const results = [];
  const tStart = Date.now();

  for (const name of toRun) {
    const t0 = Date.now();
    const res = await registry[name](ctx);
    const sec = ((Date.now() - t0) / 1000).toFixed(1);
    results.push(res);
    console.log(`${res.pass ? "PASS" : "FAIL"}  [${name}] (${sec}s)  ${res.summary}`);
    for (const f of res.failures) {
      console.log(`  - ${f}`);
    }
  }

  if (leftBehind.length) {
    results.push({ suite: "cleanup", pass: false });
    console.log(`FAIL  [cleanup]  test models left on the server: ${leftBehind.join(", ")}`);
  }
  const totalSec = ((Date.now() - tStart) / 1000).toFixed(1);
  const failed = results.filter((r) => !r.pass);
  console.log(`\n${failed.length === 0 ? "ALL CHECKS PASSED" : `${failed.length} SUITE(S) FAILED`} in ${totalSec}s.`);
  process.exit(failed.length === 0 ? 0 : 1);
}

main().catch(async (err) => {
  console.error(`ERROR: ${err.message}`);
  await closeEverything();
  process.exit(1);
});
