// Run with: node --test tests/rag.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { GROOVES, LOGO, grooves } from "../web/ball.js";
import { GeminiError, ask, checkKey, makeIndex, retrieve, search, unchecked } from "../web/rag.js";

const docs = JSON.parse(readFileSync(new URL("../web/artifacts/docs.json", import.meta.url)));
const index = makeIndex(docs), KEY = "test-key-not-a-real-one";

// Questions in a visitor's words, with the document that answers each.
const GOLD = [
  ["does a close finish keep people watching", "excitement"], ["how early can you predict a blowout", "garbage-alarm"],
  ["is dynamic CPM better than a rate card", "dynamic-price"], ["when would dynamic pricing lose money", "pricing-risk"],
  ["how much audience should we promise upfront", "guarantee"], ["which ads make the most profit in each market", "ad-plan"],
  ["which matchups can I charge a premium for", "matchups"], ["which player should our brand sponsor", "sponsorship"],
  ["will the game overrun into the next programme", "end-time"], ["warn the ad server before a timeout", "break-timing"],
  ["how far ahead does SSAI know about a commercial break", "break-timing"], ["pick which live game to show like redzone", "switcher"],
  ["automatic highlight reel", "highlights"], ["how much CDN capacity to reserve tonight", "capacity"],
  ["which games should a streaming service buy", "rights"], ["do Prime Video games get less attention than TV", "streaming-vs-tv"],
  ["does this work for the WNBA", "wnba"], ["did you try a neural network", "deep-learning"], ["are the models drifting this season", "drift"],
  ["what data did you use", "data"], ["what are the assumptions behind the revenue", "limits"], ["how was it tested", "method"],
  ["how many homes are in the Houston Rockets market", "team-hou"], ["Philadelphia 76ers garbage time", "team-phi"], ["what are the biggest TV markets", "markets"], ["which city has the most blowouts", "garbage-by-team"],
  ["which ads should run in Denver to win new customers", "market-denver-co"], ["what ads to show in Boise", "market-boise-id"], ["ads for Miami", "market-miami-ft-lauderdale-fl"],
  ["how do I win new customers and keep the old ones", "new-and-lost-customers"], ["was the ad plan checked against real sales", "ad-plan-check"],
  ["where do people still have cable", "cable-homes"],
  ["best remaining games worth buying this season", "rights-next"],
];

test("word search finds the right document for real questions", () => {
  const rank = GOLD.map(([q, id]) => search(index, q, 6).findIndex(d => d.id === id));
  const missed = GOLD.filter((_, i) => rank[i] < 0).map(g => g[0]);
  const first = rank.filter(r => r === 0).length;
  console.log(`# in the top 6: ${rank.length - missed.length} of ${rank.length}, first: ${first}`);
  assert.ok(missed.length <= 1, `missed: ${missed.join(" | ")}`);
  assert.ok(first / rank.length >= 0.7);
});

test("nonsense finds nothing", () => assert.deepEqual(search(index, "zzqx the of and"), []));

const reply = (body, status = 200) => ({ ok: status < 400, status, json: async () => body });
const embed = body => ({ embeddings: JSON.parse(body).requests.map((r, i) => ({ values: [1, i % 3, 0.5] })) });
const say = (...parts) => ({ candidates: [{ content: { role: "model", parts } }] });

function google(answers) {
  const seen = [];
  const http = async (url, init) => {
    seen.push({ url, init, body: init.body && JSON.parse(init.body) });
    return url.includes("batchEmbed") ? reply(embed(init.body)) : answers.shift();
  };
  return { http, seen };
}

test("the key travels in a header to Google and nowhere else", async () => {
  const { http, seen } = google([reply(say({ text: "It pays [dynamic-price]." }))]);
  await ask({ index, question: "Does re-pricing pay?", key: KEY, model: "gemini-3.5-flash-lite", engine: () => ({}), http });
  assert.equal(seen.length, 2);
  for (const { url, init } of seen) {
    assert.ok(url.startsWith("https://generativelanguage.googleapis.com/v1beta/models/"));
    assert.equal(init.headers["x-goog-api-key"], KEY);
    assert.ok(!url.includes(KEY) && !init.body.includes(KEY));
    assert.equal(init.credentials, "omit");
  }
  assert.equal(seen[1].body.store, false);
});

test("the model can run the pricing engine and its result goes back with the signature", async () => {
  const turn = { functionCall: { name: "price_break", id: "7", args: { margin: 18, quarter: 4, minutes_left: 8 } }, thoughtSignature: "sig" };
  const { http, seen } = google([reply(say(turn)), reply(say({ text: "Charge $21.37." }))]);
  const r = await ask({ index, question: "Up 18?", key: KEY, model: "gemini-3.5-flash-lite", http, engine: a => ({ cpm: 21.37, lead: a.margin }) });
  const sent = seen.at(-1).body.contents;
  assert.equal(sent.at(-2).parts[0].thoughtSignature, "sig");
  assert.deepEqual(sent.at(-1).parts[0].functionResponse, { name: "price_break", id: "7", response: { cpm: 21.37, lead: 18 } });
  assert.deepEqual(r.unchecked, []);
  assert.equal(r.runs.length, 1);
});

test("a bad tool call is reported to the model and does not break the page", async () => {
  const { http, seen } = google([reply(say({ functionCall: { name: "delete_all", args: {} } })), reply(say({ text: "Sorry." }))]);
  const r = await ask({ index, question: "x", key: KEY, model: "m", http, engine: () => assert.fail("must not run") });
  assert.match(seen.at(-1).body.contents.at(-1).parts[0].functionResponse.response.error, /no tool/);
  assert.equal(r.runs.length, 0);
});

test("a model that never stops calling tools is cut off", async () => {
  const http = async (url, init) => url.includes("batchEmbed") ? reply(embed(init.body)) : reply(say({ functionCall: { name: "price_break", args: {} } }));
  await assert.rejects(ask({ index, question: "x", key: KEY, model: "m", http, engine: () => ({}) }), GeminiError);
});

test("embedding failure falls back to word search", async () => {
  const r = await retrieve(makeIndex(docs), "highlight reel", KEY, { http: async () => reply({ error: {} }, 429) });
  assert.equal(r.semantic, false);
  assert.equal(r.docs[0].id, "highlights");
});

test("errors are explained and never repeat what Google sent", async () => {
  const bad = (status, message) => checkKey(KEY, "m", { http: async () => reply({ error: { message } }, status) }).then(() => assert.fail(), e => e);
  for (const e of [await bad(400, `API key not valid: ${KEY}`), await bad(429, KEY), await bad(500, KEY)]) {
    assert.ok(e instanceof GeminiError);
    assert.ok(!e.message.includes(KEY));
  }
  assert.match((await bad(400, "API key not valid")).message, /rejected this key/);
  const broken = error => checkKey(KEY, "m", { http: async () => { throw error; } }).then(() => assert.fail(), e => e);
  assert.match((await broken(new TypeError("fetch failed"))).message, /could not be reached/);
  assert.equal((await broken(new DOMException("stopped", "AbortError"))).name, "AbortError"); // the page tells this apart from a failure
});

test("invented numbers are caught, rounded and listed ones are not", () => {
  const evidence = "Revenue rose 1.42% over 15,352 breaks in 2025-26.";
  assert.deepEqual(unchecked("It rose 1.4% [dynamic-price] over 15,352 breaks. Two ideas: 1. test 2. scale", evidence), []);
  assert.deepEqual(unchecked("It rose 37% and earned $4,000.", evidence), ["37", "4000"]);
});

test("the ball has the eight panels of a real basketball, and the favicon shows it", () => {
  // The first two grooves are the circles z = 0 and y = 0, which cross twice. Count where the ovals cross them.
  const crossings = (line, axis) => Array.from({ length: 360 }, (_, i) => Math.sign(line((i + .5) * Math.PI / 180)[axis])).filter((s, i, all) => s !== all.at(i - 1)).length;
  const meets = 2 + GROOVES.slice(2).reduce((n, oval) => n + crossings(oval, 1) + crossings(oval, 2), 0);
  assert.equal(meets + 2, 8); // Euler: four lines leave each crossing, so there are two more panels than crossings
  for (const file of ["favicon.svg", "index.html"]) assert.ok(readFileSync(new URL(`../web/${file}`, import.meta.url), "utf8").includes(grooves(LOGO)), file);
});
