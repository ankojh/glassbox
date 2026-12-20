#!/usr/bin/env python3
"""Reusable Playwright verification script for the glassbox motion & clarity pass.

Run with a Python environment containing Playwright and its Chromium browser:
    python scripts/check_motion.py --url http://127.0.0.1:8801

The target server must already be running (e.g. LAB_PORT=8801 .venv/bin/python backend/server.py).
This script never starts, stops or restarts the server itself.
"""
import argparse
import asyncio
import sys

from playwright.async_api import async_playwright, Page, BrowserContext

IGNORED_CONSOLE_SUBSTRINGS = [
    "THREE.Clock: This module has been deprecated",
    "GPU stall due to ReadPixels",
]

LAUNCH_ARGS = ["--use-gl=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"]

# (tab_id, nav dropdown item label, TabHead <h1> title) — the nav label and the h1
# title differ for a couple of tabs ("MLP" vs "MLP and neurons", "Residual" vs "Residual stream").
NON_FLOW_TABS = [
    ("overview", "Overview", "Overview"),
    ("tokens", "Tokens", "Tokens"),
    ("embeddings", "Embeddings", "Embeddings"),
    ("attention", "Attention", "Attention"),
    ("mlp", "MLP", "MLP and neurons"),
    ("residual", "Residual", "Residual stream"),
    ("cache", "KV cache", "KV cache"),
    ("sampling", "Sampling", "Sampling"),
    ("weights", "Weights", "Weights"),
    ("surgery", "Surgery", "Surgery"),
    ("training", "Training", "Training"),
    ("experiments", "Experiments", "Experiments"),
    ("learn", "Learn", "Learn"),
    ("tour", "Guided tour", "Guided tour"),
]

EXPLORE_ITEMS = ["Overview", "Tokens", "Embeddings", "Attention", "MLP", "Residual", "KV cache", "Sampling"]
TINKER_ITEMS = ["Weights", "Surgery", "Training", "Experiments"]

RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, ok, detail))
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name}" + (f" — {detail}" if detail else ""), flush=True)
    return ok


async def attach_collectors(page: Page):
    page.app_errors = []  # type: ignore[attr-defined]
    page.console_problems = []  # type: ignore[attr-defined]

    def on_pageerror(exc):
        page.app_errors.append(str(exc))  # type: ignore[attr-defined]

    def on_console(msg):
        if msg.type not in ("error", "warning"):
            return
        text = msg.text
        if any(sub in text for sub in IGNORED_CONSOLE_SUBSTRINGS):
            return
        page.console_problems.append(f"{msg.type}: {text}")  # type: ignore[attr-defined]

    page.on("pageerror", on_pageerror)
    page.on("console", on_console)
    await page.add_init_script(
        """
        window.__longtasks = [];
        try {
            const po = new PerformanceObserver((list) => {
                for (const e of list.getEntries()) window.__longtasks.push(e.duration);
            });
            po.observe({ entryTypes: ['longtask'] });
        } catch (e) {}
        """
    )


def console_clean(page: Page) -> tuple[bool, str]:
    errs = getattr(page, "app_errors", [])
    cons = getattr(page, "console_problems", [])
    ok = len(errs) == 0 and len(cons) == 0
    detail = ""
    if not ok:
        detail = f"pageerrors={errs[:3]} console={cons[:3]}"
    return ok, detail


async def new_page(ctx: BrowserContext, url: str, wait_ms: int = 2000) -> Page:
    page = await ctx.new_page()
    await attach_collectors(page)
    await page.goto(url)
    await page.wait_for_timeout(wait_ms)
    return page


async def open_nav_menu(page: Page, label: str):
    btn = page.locator(".nav-menu-wrap .nav-btn.nav-drop", has_text=label).first
    await btn.click()
    await page.wait_for_timeout(200)
    return btn


async def goto_tab_via_nav(page: Page, tab_id: str, label: str):
    if tab_id == "flow":
        await page.locator(".nav-btn", has_text="Flow").first.click()
    elif tab_id == "learn":
        await page.locator(".nav-btn", has_text="Learn").first.click()
    elif tab_id == "tour":
        await page.locator(".topright .btn", has_text="Guided tour").first.click()
    elif tab_id in ("overview", "tokens", "embeddings", "attention", "mlp", "residual", "cache", "sampling"):
        await open_nav_menu(page, "Explore")
        await page.locator(".nav-dd-item .nav-dd-title", has_text=label).first.click()
    else:
        await open_nav_menu(page, "Tinker")
        await page.locator(".nav-dd-item .nav-dd-title", has_text=label).first.click()
    await page.wait_for_timeout(350)


async def set_raw_prompt(page: Page, text: str):
    """Set the backend prompt to raw text directly, then reload for a clean (non-stale) Flow.

    Setting this through the API + reload avoids the edit/rerun staleness mechanic (that
    mechanic is a feature in its own right and is covered by the rerun-loop checks in
    section 4); here we just need live, non-stale Flow data for a given prompt.
    """
    await page.evaluate(
        """(text) => fetch('/api/compose', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ mode: 'raw', raw: text }),
        })""",
        text,
    )
    await page.reload()
    await page.wait_for_timeout(2500)
    await wait_flow_ready(page)


async def set_chat_prompt(page: Page):
    await page.evaluate(
        """() => fetch('/api/compose', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ mode: 'chat' }),
        })"""
    )
    await page.reload()
    await page.wait_for_timeout(2500)
    await wait_flow_ready(page)


async def wait_flow_ready(page: Page, timeout_ms: int = 8000):
    await page.wait_for_selector(".flow-stations", timeout=timeout_ms)
    await page.wait_for_selector("#watch-think:not([disabled])", timeout=timeout_ms)


async def fetch_json(page: Page, path: str):
    return await page.evaluate(f"fetch('/api{path}').then(r => r.json())")


# ---------------------------------------------------------------------------
# 1. Brand & initial Flow state
# ---------------------------------------------------------------------------
async def test_brand_and_initial_state(browser) -> BrowserContext:
    ctx = await browser.new_context(viewport={"width": 1440, "height": 950})
    page = await new_page(ctx, URL, wait_ms=2200)

    title = await page.title()
    record("1. <title> is glassbox", title.strip() == "glassbox", f"got {title!r}")

    brand_text = await page.locator(".brand").inner_text()
    record("1. .brand shows glassbox", "glassbox" in brand_text.lower(), f"got {brand_text!r}")

    await wait_flow_ready(page)
    body_collapsed = await page.locator(".body.collapsed").count()
    record("1. Flow starts with collapsed 56px context rail", body_collapsed > 0)

    rail_width = await page.locator(".side").evaluate("el => el.getBoundingClientRect().width")
    record("1. Collapsed rail is ~56px wide", 48 <= rail_width <= 70, f"got {rail_width}")

    # Simple mode (default) hides .detail-only content.
    detail_visible_count = await page.locator(".detail-only:visible").count()
    record("1. Simple mode hides .detail-only elements", detail_visible_count == 0, f"visible={detail_visible_count}")

    # Switch to Detailed.
    await page.locator('[aria-label="Detail level"] >> text=Detailed').click()
    await page.wait_for_timeout(300)
    detail_visible_after = await page.locator(".detail-only:visible").count()
    record("1. Detailed mode reveals .detail-only elements", detail_visible_after > 0, f"visible={detail_visible_after}")

    # restore Simple for the rest of this context's use
    await page.locator('[aria-label="Detail level"] >> text=Simple').click()
    await page.wait_for_timeout(200)
    await page.close()
    return ctx


# ---------------------------------------------------------------------------
# 2. Persistence across reload
# ---------------------------------------------------------------------------
async def test_persistence(browser):
    ctx = await browser.new_context(viewport={"width": 1440, "height": 950})
    page = await new_page(ctx, URL, wait_ms=2200)
    await wait_flow_ready(page)

    await page.locator('[aria-label="Detail level"] >> text=Detailed').click()
    await page.locator('[aria-label="Animation speed"] >> text=Slow').click()
    # Expand the Flow context rail (it starts collapsed).
    await page.locator(".side .rail .btn").click()
    await page.wait_for_timeout(400)

    await page.reload()
    await page.wait_for_timeout(2200)
    await wait_flow_ready(page)

    detailed_on = await page.locator('[aria-label="Detail level"] button.on', has_text="Detailed").count()
    record("2. Detailed persists across reload", detailed_on > 0)

    slow_on = await page.locator('[aria-label="Animation speed"] button.on', has_text="Slow").count()
    record("2. Slow speed persists across reload", slow_on > 0)

    collapsed_after_reload = await page.locator(".body.collapsed").count()
    record("2. Expanded context rail persists across reload (Flow)", collapsed_after_reload == 0)

    # Now check a different tab defaults to expanded, and collapsing it persists per-tab.
    await goto_tab_via_nav(page, "attention", "Attention")
    collapsed_on_attention = await page.locator(".body.collapsed").count()
    record("2. Other tabs start expanded by default", collapsed_on_attention == 0)

    # Collapse the rail on Attention tab and verify persistence.
    collapse_btn = page.locator(".side-body .btn", has_text="«").first
    if await collapse_btn.count() == 0:
        collapse_btn = page.locator(".side-body button[aria-label*='ollapse']").first
    await collapse_btn.click()
    await page.wait_for_timeout(300)
    await page.reload()
    await page.wait_for_timeout(2200)
    await goto_tab_via_nav(page, "attention", "Attention")
    collapsed_attention_after = await page.locator(".body.collapsed").count()
    record("2. Per-tab context rail collapse persists across reload", collapsed_attention_after > 0, "Attention tab")

    await page.close()
    await ctx.close()


# ---------------------------------------------------------------------------
# 3. Watch it think
# ---------------------------------------------------------------------------
async def read_station5_captions_during_play(page: Page, total_wait_ms: int) -> list[str]:
    captions: list[str] = []
    elapsed = 0
    step_ms = 180
    while elapsed < total_wait_ms:
        await page.wait_for_timeout(step_ms)
        elapsed += step_ms
        active = await page.evaluate(
            "document.querySelector('.flow-station.on')?.getAttribute('data-station')"
        )
        if active == "5":
            text = await page.locator(".narrator-text").first.inner_text()
            if not captions or captions[-1] != text:
                captions.append(text)
    return captions


async def run_watch_it_think_once(page: Page, label: str) -> bool:
    ok = True
    flow = await fetch_json(page, "/flow")
    layer_guesses = {int(l["layer"]): l["guess"]["text"] for l in flow.get("layers", []) if l.get("layer", -1) >= 0}

    await page.locator("#watch-think").click()
    await page.wait_for_timeout(150)
    playing = await page.locator(".flow-col.playing").count()
    ok &= record(f"3[{label}]. .flow-col.playing set when Watch it think starts", playing > 0)

    all_captions = await read_station5_captions_during_play(page, 16000)
    layer_captions = [c for c in all_captions if c.startswith("Layer ")]
    ok &= record(
        f"3[{label}]. Station 5 shows at most 4 live layer sub-captions",
        1 <= len(layer_captions) <= 4,
        f"captions={layer_captions}",
    )
    for cap in layer_captions:
        try:
            ln = int(cap.split("Layer ", 1)[1].split(":", 1)[0])
        except (IndexError, ValueError):
            ln = None
        matched = ln in layer_guesses
        ok &= record(f"3[{label}]. Caption's layer number is a real layer in /api/flow", matched, f"cap={cap!r}")

    # wait for the full run to finish cleanly
    await page.wait_for_timeout(4000)
    still_playing = await page.locator(".flow-col.playing").count()
    ok &= record(f"3[{label}]. Timeline finishes cleanly (playing class removed)", still_playing == 0)
    hint = await page.locator(".narrator-text").first.inner_text()
    ok &= record(
        f"3[{label}]. Finished hint shown ('Add the word')",
        "Add the word" in hint,
        f"got {hint!r}",
    )
    await page.wait_for_timeout(600)
    anim_count = await page.evaluate("document.getAnimations().length")
    ok &= record(f"3[{label}]. 0 animations after clean finish", anim_count == 0, f"count={anim_count}")
    return ok


async def test_watch_it_think(browser):
    ctx = await browser.new_context(viewport={"width": 1440, "height": 1100})
    page = await new_page(ctx, URL, wait_ms=2200)
    await wait_flow_ready(page)

    ok_all = True

    # Prompt 1: raw "The capital of France is"
    await set_raw_prompt(page, "The capital of France is")
    await wait_flow_ready(page)
    ok_all &= await run_watch_it_think_once(page, "raw-france")

    # Restart: press again, verify restarts cleanly.
    await page.locator("#watch-think").click()
    await page.wait_for_timeout(200)
    ok_all &= record(
        "3. Pressing Watch it think again restarts it",
        await page.locator(".flow-col.playing").count() > 0,
    )

    # Mid-way cancel: open a Change panel while playing.
    await page.wait_for_timeout(600)
    await page.locator("section[data-station='1'] .btn.sm.ghost", has_text="Change").click()
    await page.wait_for_timeout(400)
    cancelled_clean = await page.locator(".flow-col.playing").count() == 0
    ok_all &= record("3. Clicking Change mid-play cancels the timeline (.playing removed)", cancelled_clean)
    await page.wait_for_timeout(1200)
    anim_after_cancel = await page.evaluate("document.getAnimations().length")
    ok_all &= record(
        "3. No stuck animations after mid-way cancel", anim_after_cancel == 0, f"count={anim_after_cancel}"
    )
    # close the edit panel back out
    await page.locator("section[data-station='1'] .btn.sm.ghost", has_text="Close").click()
    await page.wait_for_timeout(200)

    # Prompt 2: default chat prompt
    await set_chat_prompt(page)
    await wait_flow_ready(page)
    ok_all &= await run_watch_it_think_once(page, "chat-default")

    # Prompt 3: ~200-token context (raw, long text)
    long_text = " ".join(
        ["The quick brown fox jumps over the lazy dog near the old stone bridge by the river"] * 14
    )
    await set_raw_prompt(page, long_text)
    await wait_flow_ready(page)
    tok_count = await page.evaluate(
        "document.querySelectorAll('.flow-tok-list .flow-tok').length"
    )
    ok_all &= record("3[long]. Context is roughly 200 tokens", 120 <= tok_count <= 320, f"tokens={tok_count}")
    ok_all &= await run_watch_it_think_once(page, "long-context")

    ok, detail = console_clean(page)
    record("3. No console errors/pageerrors during Watch it think suite", ok, detail)

    await page.close()
    await ctx.close()
    return ok_all


# ---------------------------------------------------------------------------
# 4. Rerun loops
# ---------------------------------------------------------------------------
async def read_station_row_before_after(page: Page, station: int, text_contains: str):
    row = page.locator(f"section[data-station='{station}'] .flow-prob", has_text=text_contains).first
    val_text = await row.locator(".v").inner_text()
    return val_text


def parse_before_after_pct(val_text: str):
    # format like "47% → 16%" or "new → 16%"
    parts = val_text.replace("→", "->").split("->")
    if len(parts) != 2:
        return None, None
    before = parts[0].strip().rstrip("%")
    after = parts[1].strip().rstrip("%")
    before_v = None if before == "new" else float(before)
    try:
        after_v = float(after)
    except ValueError:
        after_v = None
    return before_v, after_v


async def test_rerun_loops(browser):
    ctx = await browser.new_context(viewport={"width": 1440, "height": 1100})
    page = await new_page(ctx, URL, wait_ms=2200)
    await wait_flow_ready(page)

    # clean slate: clear any leftover interventions from previous runs
    await page.evaluate("fetch('/api/interventions_clear', {method:'POST'})")
    await page.wait_for_timeout(300)

    await set_raw_prompt(page, "The capital of France is")
    await wait_flow_ready(page)

    ok_all = True

    # --- Loop A: Station 5 Layer 29 MLP off -> Station 6 stale -> Rerun -> diff -> Undo + rerun ---
    s5 = page.locator("section[data-station='5']")
    layer_cells = s5.locator(".flow-lc")
    await layer_cells.last.click()
    await page.wait_for_timeout(250)
    layer_label = await s5.locator(".flow-detail b", has_text="Layer").inner_text()
    ok_all &= record("4a. A numbered layer cell is selected for the MLP-off loop", "Layer" in layer_label, layer_label)

    mlp_btn = s5.locator(".btn.sm", has_text="Turn off MLP")
    await mlp_btn.click()
    await page.wait_for_timeout(500)

    s6_stale = await page.locator("section[data-station='6'] .pill.warn", has_text="Out of date").count()
    ok_all &= record("4a. Station 6 goes stale after turning off MLP", s6_stale > 0)

    before_val = await read_station_row_before_after(page, 6, "Paris")
    rerun_btn = page.locator("section[data-station='6'] .btn.primary", has_text="Rerun")
    await rerun_btn.click()
    await page.wait_for_timeout(1800)

    paris_val = await read_station_row_before_after(page, 6, "Paris")
    b, a = parse_before_after_pct(paris_val)
    ok_all &= record(
        "4a. Rerun shows before→after diff with Paris dropping (~47%→~16%)",
        b is not None and a is not None and 35 <= b <= 60 and 5 <= a <= 25,
        f"got {paris_val!r}",
    )

    morph_ok = await page.evaluate(
        "() => { const r = [...document.querySelectorAll(\"section[data-station='6'] .flow-prob\")].find(x => x.textContent.includes('Paris')); return r ? true : false; }"
    )
    ok_all &= record("4a. Station 6 row with the diff is present after rerun", bool(morph_ok))

    # Undo the MLP-off change, rerun again, verify it restores.
    undo_btn = s5.locator(".flow-change-item .link-btn", has_text="Undo")
    await undo_btn.click()
    await page.wait_for_timeout(600)
    rerun_btn2 = page.locator("section[data-station='6'] .btn.primary", has_text="Rerun")
    if await rerun_btn2.count() > 0:
        await rerun_btn2.click()
        await page.wait_for_timeout(1800)
    paris_val_restored = await read_station_row_before_after(page, 6, "Paris")
    _, a_restored = parse_before_after_pct(paris_val_restored)
    ok_all &= record(
        "4a. Undo + rerun restores Paris probability toward its original value",
        a_restored is not None and a_restored >= 30,
        f"got {paris_val_restored!r}",
    )

    # --- Loop B: Station 6 Ban "Paris" -> Station 7 stale -> Rerun -> diff -> Undo + rerun ---
    await page.evaluate("fetch('/api/interventions_clear', {method:'POST'})")
    await page.wait_for_timeout(400)
    await page.reload()
    await page.wait_for_timeout(2200)
    await wait_flow_ready(page)

    s6 = page.locator("section[data-station='6']")
    paris_btn = s6.locator(".lbl-btn", has_text="Paris").first
    await paris_btn.click()
    await page.wait_for_timeout(250)
    ban_btn = s6.locator(".btn.sm", has_text="Ban")
    await ban_btn.click()
    await page.wait_for_timeout(500)

    s7_stale = await page.locator("section[data-station='7'] .pill.warn", has_text="Out of date").count()
    ok_all &= record("4b. Station 7 goes stale after banning Paris", s7_stale > 0)

    rerun7 = page.locator("section[data-station='7'] .btn.primary", has_text="Rerun")
    await rerun7.click()
    await page.wait_for_timeout(1800)
    s7_diff = await page.locator("section[data-station='7'] .pill.ok", has_text="Rerun done").count()
    ok_all &= record("4b. Station 7 shows a before→after diff after rerun", s7_diff > 0)

    undo7 = s6.locator(".flow-change-item .link-btn", has_text="Undo")
    await undo7.click()
    await page.wait_for_timeout(600)
    rerun7b = page.locator("section[data-station='7'] .btn.primary", has_text="Rerun")
    if await rerun7b.count() > 0:
        await rerun7b.click()
        await page.wait_for_timeout(1800)
    bias_badges = await s6.locator(".pill.warn", has_text="banned").count()
    ok_all &= record("4b. Undo + rerun removes the ban cleanly", bias_badges == 0)

    ok, detail = console_clean(page)
    record("4. No console errors/pageerrors during rerun loops", ok, detail)

    await page.close()
    await ctx.close()
    return ok_all


# ---------------------------------------------------------------------------
# 5 & 6. Add the word / Keep going
# ---------------------------------------------------------------------------
async def test_add_word_and_keep_going(browser):
    ctx = await browser.new_context(viewport={"width": 1440, "height": 1100})
    page = await new_page(ctx, URL, wait_ms=2200)
    await wait_flow_ready(page)
    await page.evaluate("fetch('/api/interventions_clear', {method:'POST'})")
    await page.wait_for_timeout(300)
    await set_chat_prompt(page)
    await wait_flow_ready(page)

    ok_all = True

    # Add the word -> short replay stations 5-8 only. The click first awaits a real
    # generate+fetch round-trip before the short timeline actually starts, so poll for it.
    await page.locator(".flow-controls .btn", has_text="Add the word").click()
    timeline_started = False
    for _ in range(20):
        await page.wait_for_timeout(250)
        if await page.locator(".flow-col.playing").count() > 0:
            timeline_started = True
            break
    ok_all &= record("5. Add the word triggers the short replay timeline", timeline_started)

    s1_4_done = await page.evaluate(
        "[1,2,3,4].every(n => document.querySelector(`.flow-station[data-station='${n}']`)?.classList.contains('done'))"
    )
    ok_all &= record("5. Add the word: stations 1–4 are marked done (skipped)", bool(s1_4_done))
    s5_on = await page.evaluate("document.querySelector(\"section[data-station='5']\")?.classList.contains('on')")
    ok_all &= record("5. Add the word: station 5 is the active ('on') station", bool(s5_on))

    still_playing = True
    for _ in range(20):
        await page.wait_for_timeout(300)
        if await page.locator(".flow-col.playing").count() == 0:
            still_playing = False
            break
    ok_all &= record("5. Add the word replay finishes cleanly", not still_playing)
    await page.wait_for_timeout(600)
    anim_count = await page.evaluate("document.getAnimations().length")
    ok_all &= record("5. 0 animations after Add the word finishes", anim_count == 0, f"count={anim_count}")

    # Keep going: generate 20 tokens, no .playing timeline, no long tasks > 100ms
    await page.evaluate("window.__longtasks = []")
    await page.locator(".flow-controls .btn", has_text="Keep going").click()
    saw_playing_timeline = False
    for _ in range(80):
        await page.wait_for_timeout(500)
        if await page.locator(".flow-col.playing").count() > 0:
            saw_playing_timeline = True
        tokens_generated = await page.evaluate(
            "document.querySelectorAll('.flow-slots .flow-slot').length"
        )
        stopped = await page.locator(".flow-controls .btn", has_text="Stop").count() == 0
        if stopped:
            break
    if await page.locator(".flow-controls .btn", has_text="Stop").count() > 0:
        await page.locator(".flow-controls .btn", has_text="Stop").click()
        await page.wait_for_timeout(300)

    ok_all &= record("6. Keep going never triggers the Watch-it-think timeline (.flow-col.playing)", not saw_playing_timeline)

    longtasks = await page.evaluate("window.__longtasks || []")
    over_100 = [t for t in longtasks if t > 100]
    ok_all &= record(
        "6. No main-thread long task over 100ms during Keep going",
        len(over_100) == 0,
        f"longtasks={longtasks}",
    )

    ok, detail = console_clean(page)
    record("5/6. No console errors/pageerrors during Add the word / Keep going", ok, detail)

    await page.close()
    await ctx.close()
    return ok_all


# ---------------------------------------------------------------------------
# 7. Memory row -> KV cache tab
# ---------------------------------------------------------------------------
async def test_memory_row(browser):
    ctx = await browser.new_context(viewport={"width": 1440, "height": 1100})
    page = await new_page(ctx, URL, wait_ms=2200)
    await wait_flow_ready(page)

    await page.locator(".flow-memory-row").click()
    await page.wait_for_timeout(500)

    on_cache_tab = await page.locator(".tab-head h1", has_text="KV cache").count()
    record("7. Clicking the memory row opens the KV cache tab", on_cache_tab > 0)

    menu_label = await page.locator(".nav-menu-wrap .nav-btn.nav-drop.on").first.inner_text()
    record(
        "7. Explore menu label shows 'Explore · KV cache'",
        "Explore" in menu_label and "KV cache" in menu_label,
        f"got {menu_label!r}",
    )

    await page.close()
    await ctx.close()


# ---------------------------------------------------------------------------
# 8. Nav & tab intros
# ---------------------------------------------------------------------------
async def test_nav_and_tabs(browser):
    ctx = await browser.new_context(viewport={"width": 1440, "height": 1100})
    page = await new_page(ctx, URL, wait_ms=2200)
    await wait_flow_ready(page)

    ok_all = True

    # Mouse: open Explore, click an item.
    explore_btn = page.locator(".nav-menu-wrap .nav-btn.nav-drop", has_text="Explore").first
    await explore_btn.click()
    await page.wait_for_timeout(200)
    opened = await page.locator(".nav-dropdown[role='menu']").count()
    ok_all &= record("8. Explore ▾ opens a dropdown menu on click", opened > 0)
    await page.locator(".nav-dd-item .nav-dd-title", has_text="Attention").first.click()
    await page.wait_for_timeout(300)
    label_after_mouse = await explore_btn.inner_text()
    ok_all &= record(
        "8. Active submenu label shows 'Explore · Attention'",
        "Explore" in label_after_mouse and "Attention" in label_after_mouse,
        f"got {label_after_mouse!r}",
    )

    # Keyboard: focus Tinker trigger, ArrowDown opens + focuses first item, Escape closes + returns focus.
    tinker_btn = page.locator(".nav-menu-wrap .nav-btn.nav-drop", has_text="Tinker").first
    await tinker_btn.focus()
    await page.keyboard.press("ArrowDown")
    await page.wait_for_timeout(200)
    menu_open = await page.locator(".nav-dropdown[role='menu']").count()
    ok_all &= record("8. ArrowDown on Tinker ▾ opens its dropdown", menu_open > 0)
    focused_in_menu = await page.evaluate(
        "document.activeElement?.closest('.nav-dropdown') !== null"
    )
    ok_all &= record("8. ArrowDown moves focus into the dropdown", bool(focused_in_menu))

    await page.keyboard.press("Escape")
    await page.wait_for_timeout(200)
    menu_closed = await page.locator(".nav-dropdown[role='menu']").count()
    ok_all &= record("8. Escape closes the dropdown", menu_closed == 0)
    focus_returned = await page.evaluate(
        "document.activeElement?.classList.contains('nav-drop')"
    )
    ok_all &= record("8. Escape returns focus to the trigger button", bool(focus_returned))

    # Every tab reachable + .tab-analogy present on every non-Flow tab.
    for tab_id, nav_label, h1_title in NON_FLOW_TABS:
        await goto_tab_via_nav(page, tab_id, nav_label)
        h1 = await page.locator(".tab-head h1").first.inner_text()
        reached = h1_title in h1
        ok_all &= record(f"8. Tab '{tab_id}' is reachable via nav", reached, f"h1={h1!r}")
        analogy_count = await page.locator(".tab-analogy").count()
        ok_all &= record(f"8. Tab '{tab_id}' shows a .tab-analogy line", analogy_count > 0)

    ok, detail = console_clean(page)
    record("8. No console errors/pageerrors during nav suite", ok, detail)

    await page.close()
    await ctx.close()
    return ok_all


# ---------------------------------------------------------------------------
# 9. Overview "Watch a forward pass"
# ---------------------------------------------------------------------------
async def test_overview_forward_pass(browser):
    ctx = await browser.new_context(viewport={"width": 1440, "height": 1100})
    page = await new_page(ctx, URL, wait_ms=2200)
    await wait_flow_ready(page)
    await goto_tab_via_nav(page, "overview", "Overview")

    ok_all = True
    await page.locator(".btn.sm.primary", has_text="Watch a forward pass").click()
    await page.wait_for_timeout(700)
    arch_dot = await page.locator(".arch-dot").count()
    ok_all &= record("9. .arch-dot appears while the forward pass plays", arch_dot > 0)
    narrator_present = await page.locator(".narrator").count()
    ok_all &= record("9. .narrator caption is shown during the forward pass", narrator_present > 0)

    await page.wait_for_timeout(9500)
    stopped = await page.locator(".btn.sm", has_text="Stop").count() == 0
    ok_all &= record("9. Forward pass finishes cleanly (Stop button gone)", stopped)
    await page.wait_for_timeout(500)
    anim_count = await page.evaluate("document.getAnimations().length")
    ok_all &= record("9. 0 animations remaining after the forward pass finishes", anim_count == 0, f"count={anim_count}")

    ok, detail = console_clean(page)
    record("9. No console errors/pageerrors during forward pass", ok, detail)

    await page.close()
    await ctx.close()
    return ok_all


# ---------------------------------------------------------------------------
# 10. Reduced motion
# ---------------------------------------------------------------------------
async def test_reduced_motion(browser):
    ctx = await browser.new_context(viewport={"width": 1440, "height": 1100})
    page = await new_page(ctx, URL, wait_ms=1500)
    await page.emulate_media(reduced_motion="reduce")
    await page.wait_for_timeout(500)
    await wait_flow_ready(page)

    ok_all = True
    await set_chat_prompt(page)
    await wait_flow_ready(page)

    await page.locator("#watch-think").click()
    await page.wait_for_timeout(150)
    captions_seen = set()
    for _ in range(60):
        await page.wait_for_timeout(250)
        cap = await page.locator(".narrator-text").first.inner_text()
        captions_seen.add(cap)
        if await page.locator(".flow-col.playing").count() == 0:
            break
    ok_all &= record(
        "10. Watch it think still steps through captions under reduced motion",
        len(captions_seen) >= 4,
        f"n_captions={len(captions_seen)}",
    )

    max_dur = await page.evaluate(
        """
        Math.max(0, ...document.getAnimations().map(a => {
            try { return a.effect.getTiming().duration || 0; } catch (e) { return 0; }
        }))
        """
    )
    ok_all &= record("10. Max CSS/animation duration is <= 1ms under reduced motion", max_dur <= 1, f"max={max_dur}")

    await page.wait_for_timeout(3000)
    anim_count = await page.evaluate("document.getAnimations().length")
    ok_all &= record("10. 0 animations at rest after reduced-motion run", anim_count == 0, f"count={anim_count}")

    await page.close()
    await ctx.close()
    return ok_all


# ---------------------------------------------------------------------------
# 11. Zero animations at rest & console cleanliness, light & dark
# ---------------------------------------------------------------------------
async def set_theme(page: Page, theme: str):
    current = await page.evaluate("document.documentElement.dataset.theme")
    if current != theme:
        await page.locator(".topright .btn.sm.ghost").last.click()
        await page.wait_for_timeout(300)


async def test_zero_animations_at_rest(browser):
    ctx = await browser.new_context(viewport={"width": 1440, "height": 1100})
    page = await new_page(ctx, URL, wait_ms=2200)
    await wait_flow_ready(page)

    ok_all = True
    all_tabs = [("flow", None, "How the next word is chosen")] + NON_FLOW_TABS

    for theme in ("light", "dark"):
        await set_theme(page, theme)
        got_theme = await page.evaluate("document.documentElement.dataset.theme")
        ok_all &= record(f"11. Theme switched to {theme}", got_theme == theme, f"got {got_theme!r}")

        for tab_id, nav_label, _h1_title in all_tabs:
            if tab_id == "flow":
                await page.locator(".nav-btn", has_text="Flow").first.click()
            else:
                await goto_tab_via_nav(page, tab_id, nav_label)
            # wait for any loading skeleton to finish, then settle for 3s idle.
            try:
                await page.wait_for_selector(".skel", state="detached", timeout=4000)
            except Exception:
                pass
            await page.wait_for_timeout(3000)
            anim_count = await page.evaluate("document.getAnimations().length")
            ok_all &= record(
                f"11. 0 animations at rest on '{tab_id}' ({theme})",
                anim_count == 0,
                f"count={anim_count}",
            )

    ok, detail = console_clean(page)
    record("11. No console errors/pageerrors across all tabs, both themes", ok, detail)

    await page.close()
    await ctx.close()
    return ok_all


async def main(url: str):
    global URL
    URL = url
    async with async_playwright() as p:
        browser = await p.chromium.launch(args=LAUNCH_ARGS)
        try:
            await test_brand_and_initial_state(browser)
            await test_persistence(browser)
            await test_watch_it_think(browser)
            await test_rerun_loops(browser)
            await test_add_word_and_keep_going(browser)
            await test_memory_row(browser)
            await test_nav_and_tabs(browser)
            await test_overview_forward_pass(browser)
            await test_reduced_motion(browser)
            await test_zero_animations_at_rest(browser)
        finally:
            await browser.close()

    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    n_total = len(RESULTS)
    print(f"\n{n_total - n_fail}/{n_total} checks passed.")
    if n_fail:
        print(f"{n_fail} FAILURES:")
        for name, ok, detail in RESULTS:
            if not ok:
                print(f"  - {name}" + (f" ({detail})" if detail else ""))
    return 1 if n_fail else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8801")
    args = parser.parse_args()
    sys.exit(asyncio.run(main(args.url)))
