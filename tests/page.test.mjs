// Opens the real site in Chrome, with the headers Vercel sends. Run with: node --test tests/page.test.mjs
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { extname, join } from "node:path";
import test, { after, before } from "node:test";
import { fileURLToPath } from "node:url";

const ROOT = fileURLToPath(new URL("..", import.meta.url)), WEB = join(ROOT, "web");
const CHROME = [process.env.CHROME, "C:/Program Files/Google/Chrome/Application/chrome.exe", "/usr/bin/google-chrome", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"].find(p => p && existsSync(p));
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".json": "application/json", ".woff2": "font/woff2", ".jpg": "image/jpeg" };
const KEY = "test-key-not-a-real-one";
const check = (name, body) => test(name, { skip: !CHROME && !process.env.CI && "Chrome is not installed", timeout: 60_000 }, body);
const wait = ms => new Promise(done => setTimeout(done, ms));

let base, send, stop, listeners = [];

before(async () => {
  if (!CHROME && !process.env.CI) return;
  // The site is served without TLS here, so the two headers that force https are left out.
  const headers = Object.fromEntries(JSON.parse(readFileSync(join(ROOT, "vercel.json"))).headers[0].headers
    .filter(h => h.key !== "Strict-Transport-Security").map(h => [h.key, h.value.replace("; upgrade-insecure-requests", "")]));
  const server = createServer((request, response) => {
    const file = join(WEB, new URL(request.url, "http://x").pathname.replace(/\/$/, "/index.html"));
    if (!file.startsWith(WEB) || !existsSync(file)) return response.writeHead(404).end();
    response.writeHead(200, { ...headers, "Content-Type": TYPES[extname(file)] ?? "application/octet-stream" }).end(readFileSync(file));
  });
  await new Promise(done => server.listen(0, "127.0.0.1", done));
  base = `http://127.0.0.1:${server.address().port}/`;

  const profile = mkdtempSync(join(tmpdir(), "bnb-page-"));
  const chrome = spawn(CHROME, ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run", "--hide-scrollbars", ...(process.env.CI ? ["--no-sandbox"] : []), "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
  const address = await new Promise((done, fail) => {
    let text = "";
    chrome.stderr.on("data", d => { const m = (text += d).match(/ws:\/\/\S+/); if (m) done(m[0]); });
    chrome.on("exit", () => fail(new Error(`Chrome stopped: ${text}`)));
  });
  const socket = new WebSocket(address), waiting = new Map();
  await new Promise(done => socket.addEventListener("open", done));
  let id = 0;
  socket.addEventListener("message", ({ data }) => {
    const m = JSON.parse(data);
    if (!m.id) return listeners.forEach(f => f(m));
    const [done, fail] = waiting.get(m.id);
    waiting.delete(m.id);
    m.error ? fail(new Error(m.error.message)) : done(m.result);
  });
  send = (method, params = {}, sessionId) => new Promise((done, fail) => { waiting.set(++id, [done, fail]); socket.send(JSON.stringify({ id, method, params, sessionId })); });
  stop = async () => {
    const gone = new Promise(done => chrome.on("exit", done));
    send("Browser.close").catch(() => {});
    await gone;
    server.close();
    rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
  };
});
after(() => stop?.());

// A page of the given size. `first` runs before the site's own scripts; `block` names files that fail to load.
async function open(t, width, height, { still = true, touch = false, first, block } = {}) {
  const { targetId } = await send("Target.createTarget", { url: "about:blank" }), { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
  const s = (method, params) => send(method, params, sessionId), errors = [];
  listeners.push(m => {
    if (m.sessionId !== sessionId) return;
    if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text);
    if (m.method === "Log.entryAdded" && m.params.entry.level === "error") errors.push(m.params.entry.text);
  });
  t.after(() => send("Target.closeTarget", { targetId }));
  for (const domain of ["Runtime", "Log", "Page", "Network"]) await s(`${domain}.enable`);
  const size = (w, h) => s("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 1, mobile: touch });
  await size(width, height);
  if (touch) await s("Emulation.setTouchEmulationEnabled", { enabled: true });
  if (still) await s("Emulation.setEmulatedMedia", { features: [{ name: "prefers-reduced-motion", value: "reduce" }] });
  if (first) await s("Page.addScriptToEvaluateOnNewDocument", { source: `(${first})()` });
  if (block) await s("Network.setBlockedURLs", { urls: [block] });
  const run = async (f, ...args) => {
    const r = await s("Runtime.evaluate", { expression: `(${f})(...${JSON.stringify(args)})`, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text);
    return r.result.value;
  };
  const until = async (f, ...args) => {
    for (const from = Date.now(); Date.now() - from < 10_000; await wait(40)) if (await run(f, ...args)) return;
    assert.fail(`never happened: ${f} ${args}`);
  };
  const click = async (selector, nth = 0) => {
    const at = await run((q, n) => { const r = document.querySelectorAll(q)[n].getBoundingClientRect(); return { x: r.left + r.width / 2, y: r.top + r.height / 2 }; }, selector, nth);
    for (const type of ["mousePressed", "mouseReleased"]) await s("Input.dispatchMouseEvent", { type, ...at, button: "left", clickCount: 1 });
  };
  await s("Page.navigate", { url: base });
  await until(() => document.readyState === "complete" && !!document.querySelector(".ball:not([hidden])"));
  return { s, run, until, click, size, errors };
}
const text = selector => document.querySelector(selector).textContent;

check("every page fills in, without an error or a broken number", async t => {
  const p = await open(t, 1440, 810);
  const seen = await p.run(() => ({
    rows: Object.fromEntries(["team-table", "proof", "desk-proof", "upcoming-table", "player-table", "rights-table"].map(id => [id, document.getElementById(id).tBodies[0].rows.length])),
    markets: document.querySelectorAll("#pick-market option").length,
    empty: [...document.querySelectorAll("table, .chart, main p:not([hidden]), main ul, main ol")].filter(e => !e.closest(".tip") && !e.textContent.trim() && !e.querySelector("path")).map(e => e.id || e.outerHTML.slice(0, 80)),
    bad: document.body.innerText.match(/.*(NaN|undefined|Infinity|[-−]0(\.0+)?%).*/g),
    unnamed: [...document.querySelectorAll(".chart svg")].filter(e => !e.getAttribute("aria-label")).length,
  }));
  assert.deepEqual(seen, { rows: { "team-table": 29, proof: 15, "desk-proof": 6, "upcoming-table": 12, "player-table": 12, "rights-table": 12 }, markets: 209, empty: [], bad: null, unnamed: 0 });
  assert.deepEqual(p.errors, []);
});

// Everything on the first page that the text may not touch, in one list of clashes.
const clashes = () => {
  const lines = q => [...document.querySelectorAll(q)].flatMap(e => { const range = document.createRange(); range.selectNodeContents(e); return [...range.getClientRects()].filter(r => r.width > 1); });
  const words = { heading: lines(".claim h2"), intro: lines(".claim p"), figures: lines(".foot p"), links: lines(".links a") }, hero = document.querySelector(".hero").getBoundingClientRect();
  const boxes = { logo: [document.querySelector(".logo").getBoundingClientRect()], menu: [document.querySelector(".menu").getBoundingClientRect()], player: [...document.querySelectorAll("#court .body")].map(e => e.getBoundingClientRect()) };
  const marks = [...document.querySelectorAll("#court .line")].flatMap(l => { const m = l.getScreenCTM(); return Array.from({ length: Math.ceil(l.getTotalLength() / 3) }, (_, i) => l.getPointAtLength(i * 3).matrixTransform(m)); });
  const half = document.querySelector("#court").getScreenCTM().a * 3.5, out = [];
  for (const [name, rects] of Object.entries(words)) {
    for (const [other, list] of Object.entries({ ...boxes, ...words })) if (other !== name && rects.some(r => list.some(b => r.left < b.right && r.right > b.left && r.top < b.bottom && r.bottom > b.top))) out.push(`${name} on ${other}`);
    if (rects.some(r => marks.some(m => m.x > r.left - half && m.x < r.right + half && m.y > r.top - half && m.y < r.bottom + half))) out.push(`${name} on a court line`);
    if (rects.some(r => r.right > innerWidth || r.left < 0 || r.bottom > hero.bottom)) out.push(`${name} past the edge`);
  }
  return out;
};
check("the first page keeps its text clear at every window size", async t => {
  const p = await open(t, 1440, 810), found = {};
  for (const [w, h] of [[320, 568], [390, 844], [768, 1024], [740, 360], [844, 390], [1024, 600], [1366, 650], [1440, 750], [1536, 760], [1920, 945], [1920, 1080], [2560, 1080]]) {
    await p.size(w, h);
    await wait(80);
    const list = await p.run(clashes);
    if (list.length) found[`${w}x${h}`] = list;
  }
  assert.deepEqual(found, {});
});

check("a small phone with large text still shows both figures", async t => {
  const p = await open(t, 320, 568);
  await p.run(() => { document.documentElement.style.fontSize = "24px"; document.querySelector("#key-low").textContent = "Timberwolves 13.2%"; document.querySelector("#key-high").textContent = "Mavericks 25.7%"; });
  assert.ok(await p.run(() => document.querySelector("#key-high").getBoundingClientRect().right <= innerWidth));
});

check("on a phone nothing is cut off and the results are in view", async t => {
  const p = await open(t, 390, 844, { touch: true });
  const seen = await p.run(() => ({
    sideways: document.documentElement.scrollWidth - innerWidth,
    cutHeadings: [...document.querySelectorAll(".scene h2")].filter(h => h.scrollHeight > h.clientHeight).map(h => h.textContent),
    hiddenColumns: ["effects", "tv-trend", "rights-bars", "rights-table", "guarantee", "seasons", "policies", "sensitivity", "drift", "wnba", "load-proof", "category-check"].filter(id => { const e = document.getElementById(id); return e.offsetWidth > e.parentElement.clientWidth; }),
    methods: [...document.querySelectorAll("#proof td:first-child small")].filter(e => e.offsetHeight).length,
  }));
  assert.deepEqual(seen, { sideways: 0, cutHeadings: [], hiddenColumns: [], methods: 15 });
});

check("a tap on a chart shows the values at that spot", async t => {
  const p = await open(t, 390, 844, { touch: true });
  const at = await p.run(() => { const e = document.querySelector("#wp svg"); e.scrollIntoView({ block: "center", behavior: "instant" }); const r = e.getBoundingClientRect(); return { x: Math.round(r.left + r.width * .6), y: Math.round(r.top + r.height / 2), from: r.left }; });
  await p.s("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [{ x: at.x, y: at.y }] });
  await p.s("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
  await wait(300);
  const seen = await p.run(() => ({ hidden: document.querySelector("#wp .tip").hidden, line: +document.querySelector("#wp .cross").getAttribute("d")?.match(/[\d.]+/)[0] }));
  assert.equal(seen.hidden, false);
  assert.ok(Math.abs(seen.line - (at.x - at.from)) < 6, `${seen.line} is not where the finger was`);
});

check("arrow keys walk along a chart", async t => {
  const p = await open(t, 1440, 810), key = name => p.s("Input.dispatchKeyEvent", { type: "keyDown", key: name, code: name, windowsVirtualKeyCode: name === "ArrowRight" ? 39 : 37 });
  await p.run(() => document.querySelector("#sweep svg").focus());
  const tip = () => p.run(text, "#sweep .tip"), start = await tip();
  await key("ArrowRight");
  const next = await tip();
  assert.notEqual(next, start);
  await key("ArrowLeft");
  assert.equal(await tip(), start);
  await p.run(() => document.activeElement.blur());
  assert.ok(await p.run(() => document.querySelector("#sweep .tip").hidden));
});

check("a click on a player opens the Teams page at its start, with that team", async t => {
  const p = await open(t, 1440, 810);
  const name = await p.run(() => document.querySelector("#court [data-player]").getAttribute("aria-label"));
  await p.click("#court [data-player] .ring");
  await p.until(() => Math.abs(document.querySelector("#teams").getBoundingClientRect().top) < 2);
  const picked = await p.run(() => [...document.querySelectorAll(".picked")].map(r => r.id));
  assert.equal(picked.length, 1);
  assert.ok(name.includes(`, ${picked[0].replace("team-", "")}:`), `${name} opened ${picked[0]}`);
  assert.match(await p.run(text, "#teams-point"), /in garbage time, number \d+ of 29\. See the full row$/);
});

check("the menu marks the current page, closes with Escape and stays put after a turn of the phone", async t => {
  const p = await open(t, 390, 844, { touch: true });
  await p.run(() => document.querySelector("#replays").scrollIntoView({ behavior: "instant" }));
  await p.until(() => document.querySelector(".all [aria-current=true]")?.hash === "#replays");
  await p.click(".menu");
  assert.equal(await p.run(() => document.querySelector(".menu").getAttribute("aria-expanded")), "true");
  assert.equal(await p.run(() => document.querySelectorAll(".all [aria-current]").length), 1);
  await p.s("Input.dispatchKeyEvent", { type: "keyDown", key: "Escape", code: "Escape", windowsVirtualKeyCode: 27 });
  assert.ok(await p.run(() => !document.querySelector(".all").classList.contains("open") && document.activeElement === document.querySelector(".menu")));
  await p.size(844, 390);
  await p.size(390, 844);
  await wait(300);
  assert.ok(await p.run(() => document.querySelector(".menu").getBoundingClientRect().right <= innerWidth && document.documentElement.scrollWidth === innerWidth));
});

check("the controls change the results", async t => {
  const p = await open(t, 1440, 810), set = (id, value, event) => p.run((i, v, e) => { const x = document.getElementById(i); x.value = v; x.dispatchEvent(new Event(e, { bubbles: true })); }, id, value, event);
  const price = await p.run(text, "#q-cpm");
  await set("margin", 35, "input");
  assert.notEqual(await p.run(text, "#q-cpm"), price);
  await set("period", 5, "input");
  assert.equal(await p.run(() => document.querySelector("#minutes").max), "5");
  await set("pick-city", "Denver", "change");
  assert.match(await p.run(() => document.querySelector("#pick-game").selectedOptions[0].text), /DEN/);
  await set("pick-upcoming", await p.run(() => document.querySelector("#pick-upcoming").options[1].value), "change");
  assert.equal(await p.run(() => new Set([...document.querySelectorAll("#upcoming-table tbody td:nth-child(2)")].map(c => c.textContent)).size), 1);
  const plan = await p.run(text, "#plan");
  await set("goal", "retention", "change");
  assert.match(await p.run(text, "#plan"), /customers likely to leave/);
  assert.notEqual(await p.run(text, "#plan"), plan);
  await set("shade", await p.run(() => document.querySelector("#shade").options[1].value), "change");
  assert.match(await p.run(text, "#map-title"), /^Share of ad slots for /);
  const market = await p.run(() => { const shape = document.querySelectorAll("#map path")[5]; shape.dispatchEvent(new MouseEvent("click")); return document.querySelector("#pick-market").selectedOptions[0].text; });
  assert.ok((await p.run(text, "#plan")).startsWith(market));
  assert.deepEqual(p.errors, []);
});

check("search answers a question, and a second click closes it", async t => {
  const p = await open(t, 1440, 810);
  await p.run(() => { document.querySelector("#question").value = "which city has the most blowouts"; document.querySelector("#ask-form").requestSubmit(); });
  assert.match(await p.run(text, "#questions .reply"), /^Closest results/);
  assert.equal(await p.run(() => document.querySelector("#questions .q").getAttribute("aria-expanded")), "true");
  await p.run(() => document.querySelector("#questions .q").click());
  assert.ok(await p.run(() => document.querySelector("#questions .reply").hidden));
  await p.run(() => { document.querySelector("#question").value = "zzqx"; document.querySelector("#ask-form").requestSubmit(); });
  assert.match(await p.run(text, "#questions .reply"), /^No result matches/);
});

check("with a key the answer cites its sources, and removing the key clears it", async t => {
  // Google is replaced inside the page: nothing leaves this computer.
  const p = await open(t, 1440, 810, { first: () => {
    const real = window.fetch;
    window.fetch = async (url, options) => {
      if (!String(url).startsWith("https://generativelanguage.googleapis.com/")) return real(url, options);
      const body = options.body && JSON.parse(options.body), reply = data => new Response(JSON.stringify(data));
      if (body?.requests) return reply({ embeddings: body.requests.map((_, i) => ({ values: [1, i] })) });
      if (!body) return reply({});
      const source = body.contents.at(-1).parts[0].text.match(/\[([a-z0-9-]+)\]/)[1];
      return reply({ candidates: [{ content: { parts: [{ text: `Real [${source}]. Made up [no-such-page]. It earns 98765.` }] } }] });
    };
  } });
  const use = key => p.run(k => { document.querySelector("#key").value = k; document.querySelector("#key-form").requestSubmit(); }, key);
  await use("too short");
  assert.match(await p.run(text, "#key-status"), /not a valid Gemini key format/);
  await use(KEY);
  await p.until(() => document.querySelector("#key-status").textContent.startsWith("Key accepted"));
  assert.equal(await p.run(() => document.querySelector("#key").value), "");
  await p.run(() => document.querySelector("#questions .q").click());
  await p.until(() => document.querySelector("#questions .reply .cite"));
  const reply = await p.run(text, "#questions .reply");
  assert.match(reply, /Real\s*\[1\]\. Made up\. It earns 98765\./);
  assert.match(reply, /Not found in the sources: 98765/);
  assert.ok(!(await p.run(() => document.documentElement.outerHTML)).includes(KEY));
  await p.run(() => document.querySelector("#forget").click());
  await p.until(() => document.querySelector("#key-status").textContent === "Key removed.");
  assert.ok(await p.run(() => document.querySelector("#forget").hidden && !document.querySelector(".reply").textContent && document.querySelector("#questions .reply").hidden));
});

check("a failed download is reported on the first screen", async t => {
  const p = await open(t, 390, 844, { block: "*summary.json*" });
  const note = await p.run(() => { const e = document.querySelector("[role=alert]"), r = e.getBoundingClientRect(); return { text: e.textContent, inView: r.top >= 0 && r.bottom <= innerHeight }; });
  assert.match(note.text, /could not be loaded/);
  assert.ok(note.inView);
});

check("the ball follows a scroll, lands on the next court and comes to rest", async t => {
  const p = await open(t, 1440, 810, { still: false }), at = () => p.run(() => document.querySelector(".ball").style.transform);
  await p.s("Input.dispatchMouseEvent", { type: "mouseWheel", x: 700, y: 400, deltaX: 0, deltaY: 900 });
  await p.until(() => scrollY > 850);
  await p.run(() => document.querySelector("#replays").scrollIntoView({ behavior: "instant" }));
  let last;
  for (const from = Date.now(); last !== (last = await at()); await wait(250)) assert.ok(Date.now() - from < 15_000, "the ball never stops");
  assert.ok(await p.run(() => { const b = document.querySelector(".ball").getBoundingClientRect(), c = document.querySelector("#replays .scene").getBoundingClientRect(); return b.top > c.top && b.bottom < c.bottom && b.left > 0 && b.right < innerWidth; }));
  assert.deepEqual(p.errors, []);
});

check("with reduced motion the ball and the logo lie still", async t => {
  const p = await open(t, 1440, 810), look = () => p.run(() => document.querySelector(".ball").style.transform + document.querySelector(".logo path").getAttribute("d"));
  const first = await look();
  await wait(300);
  assert.equal(await look(), first);
  await p.run(() => document.querySelector("#desk").scrollIntoView({ behavior: "instant" }));
  await p.until(was => !was.startsWith(document.querySelector(".ball").style.transform), first);
  assert.ok(await p.run(() => { const b = document.querySelector(".ball").getBoundingClientRect(); return b.top > 0 && b.bottom < innerHeight; }));
});
