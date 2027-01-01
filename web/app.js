// The page. Every number comes from /artifacts or from engine.js, and all text is set as text, never as HTML.
import { quote as price } from "./engine.js";
import { GeminiError, MODELS, ask, checkKey, makeIndex, search } from "./rag.js";

const $ = s => document.querySelector(s);
const pct = (v, d = 0) => (v * 100).toFixed(d) + "%";
const signed = (v, d = 1) => (v > 0 ? "+" : "") + pct(v, d);
const NS = "http://www.w3.org/2000/svg";

function svg(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.append(e);
  return e;
}
function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}
function row(tbody, cells) {
  const tr = el("tr");
  for (const c of cells) {
    const td = c instanceof Node ? c : el("td", c.text ?? c, c.num ? "num" : "");
    if (c.note) td.append(el("small", c.note));
    tr.append(td);
  }
  tbody.append(tr);
  return tr;
}
const load = async name => {
  const r = await fetch(`artifacts/${name}.json`);
  if (!r.ok) throw new Error(`${name}.json returned ${r.status}`);
  return r.json();
};

// ---- Court: one player per team, shadow length shows the share of breaks aired in garbage time ----
const SPOTS = [ // x, y, turn, jersey
  { x: 436, y: 164, turn: 20, kit: "#f6c026", skin: "#a85b36" }, { x: 588, y: 184, turn: -35, kit: "#fff", skin: "#7d432b" },
  { x: 740, y: 368, turn: 60, kit: "#f6c026", skin: "#b9683f" }, { x: 1018, y: 212, turn: 10, kit: "#fff", skin: "#c47b50" },
  { x: 1072, y: 360, turn: -70, kit: "#fff", skin: "#8e4e31" }, { x: 970, y: 494, turn: 35, kit: "#f6c026", skin: "#a85b36" }];

function drawCourt(all) {
  // Six of the 29 teams fit on the court: the three that wasted the fewest breaks and the three that wasted the most.
  const ranked = [...all].sort((a, b) => a.breaks_in_garbage - b.breaks_in_garbage), cities = [0, -1, 1, -2, 2, -3].map(i => ranked.at(i));
  const c = $("#court");
  // Everyone's shadow falls the same way, down and to the left.
  const lines = svg("g", {}, c);
  for (const d of ["M440 -4Q269 370 446 742", "M648 152A211 211 0 0 0 648 574", "M1320 76H648V644H1320", "M1162 204A156.5 156.5 0 1 0 1162 512"])
    svg("path", { d, class: "line" }, lines);
  const casts = svg("g", { class: "cast", fill: "#1b5e9b", stroke: "#1b5e9b", "stroke-linecap": "round", "stroke-linejoin": "round" }, c);
  svg("path", { d: "M1320 404V452L930 742H872L1230 474Z", stroke: "none" }, casts);

  const share = cities.map(t => t.breaks_in_garbage), lo = Math.min(...share), hi = Math.max(...share);
  const tip = $("#court-tip"), people = svg("g", {}, c);
  cities.forEach((t, i) => {
    const s = SPOTS[i], len = 190 + 270 * (t.breaks_in_garbage - lo) / (hi - lo);
    const g = svg("g", { transform: `translate(${s.x} ${s.y + 14}) rotate(143) scale(${len / 100} 2.3)` }, casts);
    svg("path", { d: "M0 -4L46 -2M2 8L46 3", "stroke-width": 7, fill: "none" }, g);
    svg("path", { d: "M46 0H76", "stroke-width": 15, fill: "none" }, g);
    svg("path", { d: i % 2 ? "M75 -6L61 -17L47 -14M75 6L69 19L84 24" : "M75 -6L68 -20L82 -23M75 6L60 17L48 13", "stroke-width": 4.5, fill: "none" }, g);
    svg("ellipse", { cx: 87, cy: 0, rx: 6.5, ry: 6.5, stroke: "none" }, g);

    const label = `${t.city}, ${t.team}: ${pct(t.breaks_in_garbage)} of breaks aired in garbage time`;
    const a = svg("a", { href: `#team-${t.team}`, "aria-label": label }, people);
    svg("circle", { class: "ring", cx: s.x, cy: s.y, r: 46, fill: "transparent", stroke: "transparent", "stroke-width": 4 }, a);
    const b = svg("g", { class: "body" }, a), p = svg("g", { transform: `translate(${s.x} ${s.y}) rotate(${s.turn})`, "stroke-linecap": "round", "stroke-linejoin": "round", fill: "none" }, b);
    svg("path", { d: "M-6 12L-14 34M8 12L16 30", stroke: s.skin, "stroke-width": 10 }, p);
    svg("path", { d: "M-15 36L-19 41M17 32L23 36", stroke: "#fff", "stroke-width": 9 }, p);
    svg("path", { d: "M-7 9L-10 20M8 9L11 19", stroke: s.kit === "#fff" ? "#1d3f66" : "#c8322b", "stroke-width": 15 }, p);
    svg("path", { d: i % 2 ? "M-20 0L-36 14L-30 30M20 -2L38 -14L46 -30" : "M-20 -2L-38 -10L-48 6M20 0L36 14L28 30", stroke: s.skin, "stroke-width": 9 }, p);
    svg("rect", { x: -25, y: -11, width: 50, height: 25, rx: 12, fill: s.kit }, p);
    svg("circle", { cx: 0, cy: -9, r: 13, fill: s.skin }, p);
    svg("circle", { cx: 0, cy: -5, r: 14, fill: "#17294f" }, p);

    const show = () => {
      tip.replaceChildren(el("b", pct(t.breaks_in_garbage)), `of ${t.team} breaks aired in garbage time. ${t.city}, ${(t.homes / 1e6).toFixed(1)}M homes.`);
      tip.hidden = false;
      const r = a.querySelector(".ring").getBoundingClientRect(), box = c.getBoundingClientRect();
      const right = r.right - box.left + 8, fits = right + tip.offsetWidth < box.width - 12;
      tip.style.left = Math.max(fits ? right : r.left - box.left - tip.offsetWidth - 8, 12) + "px";
      tip.style.top = Math.max(r.top - box.top - 20, 76) + "px";
    };
    for (const e of ["pointerenter", "focus"]) a.addEventListener(e, show);
    for (const e of ["pointerleave", "blur"]) a.addEventListener(e, () => { tip.hidden = true; });
  });

  const h = svg("g", { fill: "none" }, c); // hoop, drawn last so it sits above the shadows
  svg("path", { d: "M1262 354H1320M1262 262L1320 300M1262 448L1320 408", stroke: "#dbe7f0", "stroke-width": 6 }, h);
  svg("path", { d: "M1264 354H1320", stroke: "#b9c8d4", "stroke-width": 20 }, h);
  svg("path", { d: "M1232 206L1264 192V514L1232 500Z", fill: "#eef5fa", stroke: "#1d2c4d", "stroke-width": 5, "stroke-linejoin": "round" }, h);
  svg("path", { d: "M1232 304H1244V404H1232", stroke: "#1d2c4d", "stroke-width": 4 }, h);
  svg("path", { d: "M1206 332H1232V376H1206", fill: "#e8502a" }, h);
  for (let k = 0; k < 12; k++) {
    const t = k * Math.PI / 6;
    svg("path", { d: `M${1180 + 40 * Math.cos(t)} ${354 + 40 * Math.sin(t)}L${1180 + 20 * Math.cos(t + .3)} ${354 + 20 * Math.sin(t + .3)}`, stroke: "#fff", "stroke-width": 3 }, h);
  }
  svg("circle", { cx: 1180, cy: 354, r: 20, stroke: "#fff", "stroke-width": 3 }, h);
  svg("circle", { cx: 1180, cy: 354, r: 45, stroke: "#e8502a", "stroke-width": 9 }, h);
  svg("circle", { cx: 1170, cy: 400, r: 21, fill: "#e8502a", stroke: "#9c2f17", "stroke-width": 2 }, h);
  svg("path", { d: "M1149 400H1191M1170 379V421M1155 386Q1168 400 1155 414M1185 386Q1172 400 1185 414", stroke: "#9c2f17", "stroke-width": 2 }, h);

  const least = cities[share.indexOf(lo)], most = cities[share.indexOf(hi)];
  $("#key-low").textContent = `${pct(lo, 1)} of ${least.name} breaks aired in garbage time`;
  $("#key-high").textContent = `${pct(hi, 1)} for the ${most.name}`;
}

// ---- Charts ----
const PAD = { l: 44, r: 58, t: 12, b: 28 };
function frame(host, { height, x, y, xTicks, yTicks, xFmt, yFmt, zero }) {
  host.replaceChildren();
  const W = host.clientWidth; // drawn at real size so labels stay readable on a phone
  const s = svg("svg", { viewBox: `0 0 ${W} ${height}`, role: "img" }, host);
  const X = v => PAD.l + (v - x[0]) / (x[1] - x[0]) * (W - PAD.l - PAD.r);
  const Y = v => height - PAD.b - (v - y[0]) / (y[1] - y[0]) * (height - PAD.t - PAD.b);
  for (const v of yTicks) {
    svg("path", { d: `M${PAD.l} ${Y(v)}H${W - PAD.r}`, class: v === zero ? "zero" : "grid" }, s);
    svg("text", { x: PAD.l - 8, y: Y(v) + 4, "text-anchor": "end" }, s).textContent = yFmt(v);
  }
  for (const v of xTicks) svg("text", { x: X(v), y: height - 6, "text-anchor": "middle" }, s).textContent = xFmt(v);
  return { s, X, Y, W, height };
}
const path = (xs, ys, X, Y) => xs.map((x, i) => `${i ? "L" : "M"}${X(x).toFixed(1)} ${Y(ys[i]).toFixed(1)}`).join("");

// Crosshair that snaps to the nearest of `xs`; arrow keys do the same as the pointer.
function hover(host, f, xs, rows) {
  const line = svg("path", { class: "cross", visibility: "hidden" }, f.s), tip = el("div", null, "tip");
  tip.hidden = true;
  host.append(tip);
  let at = 0;
  const show = i => {
    at = i;
    line.setAttribute("d", `M${f.X(xs[i])} ${PAD.t}V${f.height - PAD.b}`);
    line.setAttribute("visibility", "visible");
    tip.replaceChildren(...rows(i).map(([v, k], n) => n ? el("div", `${v} ${k}`) : el("b", `${v} ${k}`)));
    tip.hidden = false;
    const px = f.X(xs[i]);
    tip.style.left = (px > host.clientWidth / 2 ? px - tip.offsetWidth - 12 : px + 12) + "px";
    tip.style.top = "8px";
  };
  const hide = () => { tip.hidden = true; line.setAttribute("visibility", "hidden"); };
  f.s.setAttribute("tabindex", 0);
  f.s.addEventListener("pointermove", e => {
    const r = f.s.getBoundingClientRect(), px = (e.clientX - r.left) / r.width * f.W;
    show(xs.reduce((b, v, i) => Math.abs(f.X(v) - px) < Math.abs(f.X(xs[b]) - px) ? i : b, 0));
  });
  f.s.addEventListener("pointerleave", hide);
  f.s.addEventListener("blur", hide);
  f.s.addEventListener("focus", () => show(at));
  f.s.addEventListener("keydown", e => {
    const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (step) { e.preventDefault(); show(Math.min(Math.max(at + step, 0), xs.length - 1)); }
  });
}

const clock = (g, i) => {
  const left = g.period[i] <= 4 ? g.clock[i] - (4 - g.period[i]) * 720 : g.clock[i];
  return `${g.period[i] <= 4 ? "Q" + g.period[i] : "OT"} ${Math.floor(left / 60)}:${String(left % 60).padStart(2, "0")}`;
};

function drawGame(g) {
  const mins = g.p.map((_, i) => i), x = [0, mins.length - 1], every = $("#wp").clientWidth < 600 ? 60 : 30, xTicks = mins.filter(i => i % every === 0);
  $("#wp-title").textContent = `Chance that ${g.home_name} win`;
  const f = frame($("#wp"), { height: 280, x, y: [0, 1], xTicks, yTicks: [0, .25, .5, .75, 1], xFmt: v => `${v} min`, yFmt: v => pct(v), zero: .5 });
  for (let i = 0; i < mins.length; i++) if (g.garbage[i]) {
    let j = i;
    while (g.garbage[j + 1]) j++;
    svg("rect", { x: f.X(i), y: PAD.t, width: Math.max(f.X(j) - f.X(i), 3), height: f.height - PAD.t - PAD.b, fill: "#bcdcf1" }, f.s);
    i = j;
  }
  svg("path", { d: path(mins, g.p, f.X, f.Y), fill: "none", stroke: "#1b5e9b", "stroke-width": 2.5, "stroke-linejoin": "round" }, f.s);
  for (const k of g.plays) svg("circle", { cx: f.X(k.minute), cy: f.Y(g.p[k.minute]), r: 6, fill: "#f6c026", stroke: "#12355b", "stroke-width": 1.5 }, f.s);
  $("#reel").replaceChildren(...g.plays.map(k => {
    const li = el("li"), pts = Math.round(Math.abs(k.shift) * 100);
    li.append(el("b", k.player), `, ${k.team}, ${k.when}. Moved the odds by ${pts} ${pts === 1 ? "point" : "points"}.`);
    return li;
  }));
  hover($("#wp"), f, mins, i => [[pct(g.p[i]), "home win"], [clock(g, i), ""], [Math.abs(g.margin[i]) || "Level", g.margin[i] ? `up, ${g.margin[i] > 0 ? g.home : g.away}` : ""], [pct(g.risk[i]), "garbage time in 10 min"]]);

  const all = g.breaks.flatMap(b => [b.price, b.audience]);
  const y = [Math.min(.8, Math.floor(Math.min(...all) * 10) / 10), Math.max(1.2, Math.ceil(Math.max(...all) * 10) / 10)];
  const yTicks = []; for (let v = y[0]; v <= y[1] + 1e-9; v += .1) yTicks.push(+v.toFixed(1));
  const p = frame($("#bp"), { height: 240, x, y, xTicks, yTicks, xFmt: v => `${v} min`, yFmt: v => v.toFixed(1), zero: 1 });
  for (const b of g.breaks) {
    svg("path", { d: `M${p.X(b.minute)} ${p.Y(b.audience)}V${p.Y(b.price)}`, stroke: "#9fbcd4", "stroke-width": 2 }, p.s);
    svg("rect", { x: p.X(b.minute) - 5, y: p.Y(b.audience) - 5, width: 10, height: 10, fill: "#1b5e9b", stroke: "#f4faff", "stroke-width": 2 }, p.s);
    svg("circle", { cx: p.X(b.minute), cy: p.Y(b.price), r: 6, fill: "#e8502a", stroke: "#f4faff", "stroke-width": 2 }, p.s);
  }
  hover($("#bp"), p, g.breaks.map(b => b.minute), i => [[g.breaks[i].price.toFixed(2), "price"], [g.breaks[i].audience.toFixed(2), "audience"], [g.breaks[i].kind, `at ${g.breaks[i].minute} min`]]);
  const body = $("#break-table tbody");
  body.replaceChildren();
  for (const b of g.breaks) row(body, [{ text: b.minute, num: 1 }, b.kind[0].toUpperCase() + b.kind.slice(1), { text: b.price.toFixed(2), num: 1 }, { text: b.audience.toFixed(2), num: 1 }]);
}

function drawSweep(sweep) {
  const full = sweep.full_belief, half = sweep.half_belief, xs = full.map(d => d.truth);
  const all = [...full, ...half].map(d => d.over_rate_card * 100), y = [Math.floor(Math.min(...all)), Math.ceil(Math.max(...all))];
  const yTicks = Array.from({ length: y[1] - y[0] + 1 }, (_, i) => (y[0] + i) / 100);
  const f = frame($("#sweep"), { height: 300, x: [0, 1.5], y: y.map(v => v / 100), xTicks: [0, .5, 1, 1.5], yTicks,
    xFmt: v => v === 0 ? "None" : v === 1 ? "Same" : `${v}x`, yFmt: v => signed(v, 0), zero: 0 });
  for (const [d, color] of [[half, "#1b5e9b"], [full, "#e8502a"]]) {
    svg("path", { d: path(xs, d.map(v => v.over_rate_card), f.X, f.Y), fill: "none", stroke: color, "stroke-width": 2.5 }, f.s);
    const last = d.at(-1).over_rate_card;
    svg("text", { x: f.X(1.5) + 8, y: f.Y(last) + 4 }, f.s).textContent = signed(last);
  }
  hover($("#sweep"), f, xs, i => [[signed(full[i].over_rate_card), "at full strength"], [signed(half[i].over_rate_card), "at half strength"], [`${xs[i]}x`, "the readers' response"]]);
}

// ---- Tables ----
function teamTable(teams) {
  const max = Math.max(...teams.map(c => c.breaks_in_garbage));
  for (const c of [...teams].sort((a, b) => b.breaks_in_garbage - a.breaks_in_garbage)) {
    const td = el("td"), m = el("div", null, "meter"), bar = el("i");
    bar.style.width = c.breaks_in_garbage / max * 8 + "rem";
    m.append(bar, pct(c.breaks_in_garbage));
    td.append(m);
    const [p] = c.premium;
    row($("#team-table tbody"), [{ text: c.name, note: `${c.games} games` }, { text: c.homes.toLocaleString("en-US"), num: 1 }, td,
      { text: `${p.home ? "vs" : "at"} ${p.opponent}, ${day(p.date)}`, note: `${signed(p.predicted, 0)} attention forecast` }]).id = `team-${c.team}`;
  }
}

function playerTable(players) {
  for (const p of players.slice(0, 12))
    row($("#player-table tbody"), [p.player, { text: p.city, note: p.team }, { text: p.ppg.toFixed(1), num: 1 }, { text: p.views_next.toLocaleString("en-US"), num: 1 }, { text: `${(1 + p.value_gap).toFixed(1)}x`, num: 1 }]);
}

const shown = n => n || "Local broadcast";
const day = d => new Date(d + "T12:00").toLocaleDateString("en-US", { weekday: "short", month: "short", day: "numeric" });

function upcomingTable(games, asOf) {
  const pick = $("#pick-upcoming"), cities = [...new Set(games.map(g => g.city))].sort();
  $("#upcoming-lead").textContent = `The next week for all US teams, strongest first. Forecast made on ${day(asOf)}: how far attention to the team should rise above its normal day.`;
  if (pick.options.length === 1) {
    for (const c of cities) pick.append(new Option(c));
    pick.addEventListener("change", () => upcomingTable(games, asOf));
  }
  $("#upcoming-table tbody").replaceChildren();
  for (const g of games.filter(g => !pick.value || g.city === pick.value).sort((a, b) => b.predicted - a.predicted).slice(0, 12))
    row($("#upcoming-table tbody"), [{ text: `${g.name} ${g.home ? "vs" : "at"} ${g.opponent_name}`, note: day(g.date) }, g.city, { text: signed(g.predicted, 0), num: 1 }, { text: pct(g.home_win), num: 1 }, shown(g.network)]);
}

function rightsTables(s, ahead) {
  const d = s.rights.drawn, max = d["perfect hindsight"];
  $("#rights-lead").textContent = `A ${s.rights.games}-game package chosen before 2025-26 began, from games that broadcast and cable had not taken. Real packages also follow league rules and shared picks, so this is a guide and not a like-for-like contest.`;
  for (const [k, name] of [["perfect hindsight", "Perfect hindsight"], ["model", "Model's package"], ["actual streaming-only games", "Games that were streaming-only"], ["best teams", "Best teams last season"], ["random games", "Random games"]]) {
    const td = el("td"), m = el("div", null, "meter"), bar = el("i");
    bar.style.width = d[k] / max * 16 + "rem";
    m.append(bar, `${d[k].toFixed(2)}x`);
    td.append(m);
    row($("#rights-bars tbody"), [name, td]);
  }
  for (const g of ahead) row($("#rights-table tbody"), [day(g.date), `${g.away_name} at ${g.home_name}`, { text: `${g.index.toFixed(1)}x`, num: 1 }, shown(g.network)]);
}

function proofTable(s) {
  const a = s.alarm["10"], att = s.attention, d = s.pricing["10"].policies, g = s.guarantee.plans;
  const e = s.end, b = s.break, w = s.switch, l = s.load.plans, r = s.rights.drawn, n = s.wnba, z = s.zones, c = z.check;
  $("#proof-lead").textContent = `${s.data.games.toLocaleString("en-US")} NBA games. Results are from 2025-26, a season the models never trained on. Two kinds of rows differ: the first is an estimate from the seasons before, and the rows on markets use census and survey data. Revenue figures are simulations, because no ad bids are public.`;
  const rows = [
    ["Does excitement hold attention?", `Yes. Modelled attention is ${pct(-att.fourth_quarter_gap)} lower in fourth-quarter garbage time than in fourth quarters still in doubt`, `Chance. A shuffled game does as well ${pct(att.permutation_p.volatility, 1)} of the time`, `${att.games} games on ${att.nights} nights. The effect in each season alone, ${att.by_season[0].season} to ${att.by_season.at(-1).season}: ${att.by_season.map(x => x.beta.toFixed(2)).join(", ")}`],
    ["Can we see garbage time coming?", `${pct(a.warned_5min)} of collapses flagged 5 to 20 minutes ahead, ${pct(a.precision)} of alarms right`, `Precision-recall ${a.scores.model.pr_auc.toFixed(3)}, against ${a.scores["win prob + clock"].pr_auc.toFixed(3)} for win probability and clock`, `${a.collapse_games} collapses. A neural network scored ${s.gru.test.pr_auc.toFixed(3)}, so the trees ship`],
    ["Does re-pricing pay?", `${signed(d.dynamic.over_rate_card)} revenue, and overpaid audience falls from ${pct(d["rate card"].wasted_share, 1)} to ${pct(d.dynamic.wasted_share, 1)}`, "A rate card tuned for each quarter", `Simulated over ${s.pricing.breaks.toLocaleString("en-US")} real breaks`],
    ["When will the next break start?", `${pct(b.alert.right)} of calls right while catching ${pct(b.alert.caught)} of breaks`, `${pct(b.alert_clock.right)} right for the game clock alone`, "Two minutes of warning to fetch ads for every stream"],
    ["When will the game end?", `Off by ${e.mae.toFixed(1)} minutes on average, and the 80% range held ${pct(e.coverage)} of the time`, `Off by ${e.mae_usual.toFixed(1)} minutes for the usual time left`, `${pct(e.overrun_rate)} of games overran 150 minutes. ${pct(e.overrun.model.recall)} of those were called at the start of the 4th`],
    ["Which live game goes on the main screen?", `${pct(w.captured.model)} of the drama a perfect picker would catch`, `${pct(w.captured[w.best_rule])} for the ${w.best_rule}, ${pct(w.captured.random)} for a random game`, `${w.decisions.toLocaleString("en-US")} choices on ${w.nights} nights`],
    ["Which plays make the reel?", `Ten clips hold ${pct(s.reel["by swing"])} of a game's scoring drama`, `${pct(s.reel["ten random baskets"])} for ten random baskets`, `${s.reel.games.toLocaleString("en-US")} games, about ${Math.round(s.reel.plays_per_game)} scoring plays each`],
    ["How much capacity does tonight need?", `Short on ${pct(l.model.over, 1)} of nights with ${pct(l.model.spare)} to spare on the rest`, `Short on ${pct(l["one headroom for all"].over, 1)} with ${pct(l["one headroom for all"].spare)} to spare for one fixed headroom`, "Attention stands in for concurrent streams"],
    ["Which games should we buy?", `${r.model.toFixed(2)}x the average game's attention`, `${r["best teams"].toFixed(2)}x for picking the best teams`, `${s.rights.games} games chosen before the season`],
    ["How much can we guarantee?", `Guarantee ${pct(g["quantile model"].guaranteed_share)} of delivery for ${signed(g["quantile model"].income_per_game / g["guarantee the average"].income_per_game - 1)} income`, "Guaranteeing the average", `Simulated. One fixed quantile earns ${signed(g["same quantile for all"].income_per_game / g["guarantee the average"].income_per_game - 1)}`],
    ["Which ads go to which market?", `${pct(c.plan.real, 1)} more real sales in front of each ad view, on ${c.markets} markets with published sales`, `The same mix everywhere. Shuffled plans reach ${pct(c.shuffled_p95, 1)} at best, a perfect plan ${pct(c.best_possible, 1)}`, `2022 Economic Census sales. State accounts alone reach ${pct(c.state_only.real, 1)}, so detail inside states adds little`],
    ["Who has cable and who streams?", `State ranking for 2025 correlates ${z.tv.state_corr.cable.toFixed(2)} for cable and ${z.tv.state_corr.streamer.toFixed(2)} for streaming`, `Prediction loss ${z.tv.log_loss_model.toFixed(3)}, against ${z.tv.log_loss_national.toFixed(3)} for national shares`, `Trained on 2021 and 2023, tested on ${z.tv.homes.toLocaleString("en-US")} homes in 2025`],
    ["Which matchups deserve a premium?", `Forecast error ${s.city_demand.mae_model.toFixed(3)}`, `${s.city_demand.mae_city_average.toFixed(3)} for the market's average`, `The top fifth drew ${pct(s.city_demand.premium_lift)} more attention than the rest`],
    ["Which player to sponsor next?", `Forecast error ${s.momentum.mae_model.toFixed(3)}`, `${s.momentum.mae_last_two_weeks.toFixed(3)} for repeating the last two weeks`, `${s.momentum.players} players`],
    ["Does it work for the WNBA?", `Win probability and the alarm do. Break timing does not: ${n.breaks.pr_auc.toFixed(3)} against ${b.scores.model.pr_auc.toFixed(3)} in the NBA`, `Alarm ${n.alarm.pr_auc.toFixed(3)}, against ${n.alarm.win_prob_only.toFixed(3)} for win probability alone`, `${n.games} games, nothing refitted`]];
  for (const [q, res, rival, note] of rows) row($("#proof tbody"), [q, { text: res, note }, rival]);

  const wp = s.win_prob, f3 = v => v.toFixed(3);
  for (const [name, what, was, now] of [
    ["Win probability", "Calibration error, lower is better", pct(wp.models.logistic.test_ece, 1), pct(wp.now.ece, 1)],
    ["Garbage-time alarm", "Precision-recall, higher is better", f3(a.scores.model.pr_auc), f3(a.now.pr_auc)],
    ["Next break", "Precision-recall, higher is better", f3(b.scores.model.pr_auc), f3(b.now.pr_auc)],
    ["Final whistle", "Outcomes inside the 80% range", pct(e.coverage), pct(e.coverage_now)],
    ["Matchup demand", "Forecast error, lower is better", f3(s.city_demand.mae_model), f3(s.city_demand.now.mae_model)],
    ["Capacity", "Nights that fell short, target 5%", pct(l.model.over, 1), pct(s.load.now.model.over, 1)]])
    row($("#drift tbody"), [name, what, { text: was, num: 1 }, { text: now, num: 1 }]);
}

// ---- Which ads to show in which market ----
const OFFERS = {
  cable: ["have both cable and internet", "Drop cable, keep the games"],
  first_stream: ["have internet but no cable or smart TV", "Your first streaming plan"],
  streamer: ["already stream without cable", "Stay with us: loyalty and annual plans"] };
const times = x => x > 1.5 ? "more" : x < .75 ? "less" : "same";

function zoneMap(z, s) {
  const goal = $("#goal"), shade = $("#shade"), pick = $("#pick-market"), order = z.markets.map((_, i) => i).sort((a, b) => z.markets[b].homes - z.markets[a].homes);
  const map = svg("svg", { viewBox: "0 0 975 610", role: "img", "aria-label": "Map of US TV markets. The Market menu gives the same answers as text." });
  const tip = el("div", null, "tip");
  tip.hidden = true;
  $("#map").append(map, tip);
  const shapes = z.markets.map(m => svg("path", { d: m.path }, map)), ring = svg("path", { class: "ring" }, map);
  $("#markets-lead").textContent = `${z.markets.length} TV markets cover the USA. Every advertiser keeps the same number of views nationally, and each market gets the mix its homes respond to with the most spending. Compared with one mix for the whole country, the average view meets ${pct(s.gain.profit, 1)} more spending, ${pct(s.gain.acquisition, 1)} more spending by new customers, or ${pct(s.gain.retention, 1)} more spending by customers about to stop.`;
  for (const i of [...order].sort((a, b) => z.markets[a].name.localeCompare(z.markets[b].name))) pick.append(new Option(z.markets[i].name, i));
  pick.value = order[0];

  const ratio = (g, i, c) => g.mix[i][c] / g.share[c];
  const draw = () => {
    const g = z.goals[goal.value], c = g.categories.indexOf(shade.value), key = $("#map-key");
    const cuts = [.2, .4, .6, .8].map(q => [...g.gain].sort((a, b) => a - b)[Math.floor(q * g.gain.length)]);
    const step = i => c < 0 ? cuts.filter(x => g.gain[i] >= x).length : { less: 0, same: 2, more: 4 }[times(ratio(g, i, c))];
    shapes.forEach((p, i) => p.setAttribute("class", `s${step(i)}`));
    const names = c < 0 ? [`under ${signed(cuts[0], 0)}`, null, null, null, `over ${signed(cuts[3], 0)}`] : ["About half as often", null, "As usual", null, "About twice as often"];
    $("#map-title").textContent = c < 0 ? "Extra spending each ad view meets under this plan" : `How often to show ads for ${shade.value}`;
    key.replaceChildren(...names.flatMap((n, k) => {
      if (!n && c >= 0) return [];
      const item = el("span");
      item.append(el("span", null, `sw s${k}`), n ?? "");
      return [item];
    }));
  };
  const menu = () => {
    const was = shade.value;
    shade.replaceChildren(new Option("Gain from the plan", ""), ...z.goals[goal.value].categories.map(c => new Option(`Ads for ${c}`, c)));
    shade.value = z.goals[goal.value].categories.includes(was) ? was : "";
  };
  const show = () => {
    const i = +pick.value, m = z.markets[i], g = z.goals[goal.value], n = g.categories.length;
    ring.setAttribute("d", m.path);
    const rank = [...Array(n).keys()].sort((a, b) => g.index[i][b] - g.index[i][a]);
    const list = (title, want, from) => {
      const ul = el("ul");
      for (const c of from.filter(c => times(ratio(g, i, c)) === want).slice(0, 5)) {
        const li = el("li", g.categories[c]);
        li.append(el("span", `${g.index[i][c].toFixed(2)}x`));
        ul.append(li);
      }
      return [el("h4", title), ul.children.length ? ul : el("p", "None")];
    };
    const worth = { profit: "national spending per home", acquisition: "national spending by new customers", retention: "national spending by customers about to stop" }[goal.value];
    const offers = goal.value === "retention" ? [2] : goal.value === "acquisition" ? [0, 1] : [0, 1, 2];
    const lead = offers.reduce((a, b) => m.tv[b] / z.tv.nation[b] > m.tv[a] / z.tv.nation[a] ? b : a), [who, offer] = OFFERS[z.tv.segments[lead]];
    const teams = m.teams.map(t => z.team_names[t]).join(" and ");
    $("#plan").replaceChildren(el("h3", m.name),
      el("p", `${m.homes.toLocaleString("en-US")} homes. ${m.local ? teams : `Nearest team: ${teams}, ${m.miles.toLocaleString("en-US")} miles`}.`),
      ...list("Show about twice as often", "more", rank), ...list("Show about half as often", "less", [...rank].reverse()),
      el("p", `1.00x is ${worth}. Every slot must be filled, so the best ads on offer win even when they are below that. This mix meets ${pct(g.gain[i], 1)} more than the national mix would here.`, "small"),
      el("h4", "The streaming service's own ad"), el("p", `“${offer}.” ${pct(m.tv[lead])} of homes ${who}, against ${pct(z.tv.nation[lead])} nationally.`));
    $("#mix-index").textContent = `Against ${worth}`;
    $("#mix-table tbody").replaceChildren();
    for (const c of rank) row($("#mix-table tbody"), [g.categories[c], ...[`$${m.spend[z.categories.indexOf(g.categories[c])].toLocaleString("en-US")}`, `${g.index[i][c].toFixed(2)}x`, pct(g.share[c], 1), pct(g.mix[i][c], 1)].map(text => ({ text, num: 1 }))]);
  };
  shapes.forEach((p, i) => {
    p.addEventListener("click", () => { pick.value = i; show(); });
    p.addEventListener("pointermove", e => {
      const g = z.goals[goal.value], c = g.categories.indexOf(shade.value), box = $("#map").getBoundingClientRect();
      tip.replaceChildren(el("b", c < 0 ? signed(g.gain[i]) : `${ratio(g, i, c).toFixed(1)}x as often`), z.markets[i].name);
      tip.hidden = false;
      tip.style.left = Math.min(Math.max(e.clientX - box.left + 14, 0), box.width - tip.offsetWidth) + "px";
      tip.style.top = e.clientY - box.top + 18 + "px";
    });
    p.addEventListener("pointerleave", () => { tip.hidden = true; });
  });
  goal.addEventListener("change", () => { menu(); draw(); show(); });
  shade.addEventListener("change", draw);
  pick.addEventListener("change", show);
  menu(); draw(); show();
}

// ---- Live desk ----
function updateDesk(engine) {
  const v = id => +$("#" + id).value;
  const lead = n => n === 0 ? "level" : `${n > 0 ? "up" : "down"} ${Math.abs(n)}`;
  const set = (id, t) => { $(`output[for=${id}]`).textContent = t; };
  // Overtime lasts 5 minutes.
  $("#minutes").max = v("period") === 5 ? 5 : 12;
  set("margin", lead(v("margin"))); set("margin_10_ago", lead(v("margin_10_ago")));
  for (const id of ["minutes", "since_break", "timeouts"]) set(id, v(id));
  const q = price(engine, { margin: v("margin"), margin_10_ago: v("margin_10_ago"), period: v("period"), seconds_left: Math.round(v("minutes") * 60), horizon: v("horizon"), since_break: v("since_break"), timeouts: v("timeouts") });
  $("#q-cpm").textContent = `$${q.cpm.toFixed(2)}`;
  $("#q-price").textContent = signed(q.price_index - 1);
  $("#q-wp").textContent = pct(q.home_win_prob);
  $("#q-risk").textContent = q.garbage_now ? "Already there" : pct(q.garbage_risk);
  $("#q-break").textContent = pct(q.break_soon) + (q.fetch_ads ? ", fetch ads now" : "");
  $("#q-end").textContent = `${Math.round(q.minutes_left)} min (${Math.round(q.minutes_left_low)} to ${Math.round(q.minutes_left_high)})`;
}

// What the analyst may run, in the units it is told to quote.
const priceBreak = engine => a => {
  const minutes = Math.min(a.minutes_left, a.quarter === 5 ? 5 : 12);
  const q = price(engine, { margin: a.margin, margin_10_ago: a.margin_10_ago ?? a.margin, period: a.quarter, seconds_left: Math.round(minutes * 60),
    ...(a.since_break != null && { since_break: a.since_break }), ...(a.timeouts != null && { timeouts: a.timeouts }) });
  const percent = x => Math.round(x * 100);
  return { cpm_dollars_simulated: +q.cpm.toFixed(2), price_against_average_break_percent: +((q.price_index - 1) * 100).toFixed(1), home_win_percent: percent(q.home_win_prob),
    garbage_time_now: q.garbage_now, garbage_time_when_break_airs_percent: percent(q.garbage_risk), break_within_two_minutes_percent: percent(q.break_soon),
    minutes_to_final_whistle: Math.round(q.minutes_left), minutes_to_final_whistle_80_percent_range: [Math.round(q.minutes_left_low), Math.round(q.minutes_left_high)] };
};

// ---- Analyst ----
const PROMPTS = ["Home team up 18 with 8 minutes left in the 4th. What should I charge for the next break?", "How far ahead can you warn ad servers about a break?",
  "Which ads should run in Denver to win new customers?", "Write a short pitch to a Phoenix advertiser", "When would dynamic pricing lose money?"];

function analyst(docs, engine) {
  const index = makeIndex(docs), byId = new Map(docs.map(d => [d.id, d])), out = $("#answer"), status = $("#key-status");
  let key = "", history = [], busy; // the key lives in this variable and nowhere else
  for (const [id, name] of Object.entries(MODELS)) $("#model").append(new Option(name, id));
  const say = (text, bad) => { status.textContent = text; status.classList.toggle("bad", !!bad); };
  const link = (d, text) => { const a = el("a", text); a.href = `#${d.at}`; return a; };

  const sources = (list, title) => {
    const ol = el("ol", null, "sources");
    for (const d of list) { const li = el("li"); li.append(link(d, d.title), el("p", d.text)); ol.append(li); }
    return [el("h3", title), ol];
  };
  const lookup = q => {
    const found = search(index, q, 4);
    out.replaceChildren(...(found.length ? sources(found, "Closest results") : [el("p", "Nothing here matches those words. Try a team, a city, a player or a topic such as capacity, highlights or rights.")]));
  };
  const show = r => {
    const p = el("p"), order = [];
    // A citation becomes a numbered link only when it names a source that was really given.
    const known = new Set(r.docs.map(d => d.id));
    const text = r.text.replace(/\*\*/g, "").replace(/\s*\[([a-z0-9-]+(?:, ?[a-z0-9-]+)*)\]/g, (all, ids) => ids.split(/, ?/).some(id => known.has(id)) ? all : "");
    for (const piece of text.split(/(\[[a-z0-9-]+(?:, ?[a-z0-9-]+)*\])/)) {
      if (!/^\[[a-z]/.test(piece)) { p.append(piece); continue; }
      for (const id of piece.slice(1, -1).split(/, ?/)) {
        const d = byId.get(id);
        if (!known.has(id)) continue;
        if (!order.includes(d)) order.push(d);
        const a = link(d, `[${order.indexOf(d) + 1}]`);
        a.className = "cite";
        a.setAttribute("aria-label", `Source: ${d.title}`);
        p.append(a);
      }
    }
    const notes = [];
    if (r.runs.length) notes.push(el("p", "Used the live models for this situation. Ad prices are simulated.", "status"));
    if (!order.length && !r.runs.length) notes.push(el("p", "This answer names no source, so check it before you use it.", "status bad"));
    if (r.unchecked.length) notes.push(el("p", `Not found in the sources: ${r.unchecked.join(", ")}. Check before you use ${r.unchecked.length === 1 ? "it" : "them"}.`, "status bad"));
    if (!r.semantic) notes.push(el("p", "Sources were picked by word search only, because Google's embedding service did not answer.", "status"));
    out.replaceChildren(p, ...notes, ...(order.length ? sources(order, "Sources") : []));
  };

  $("#key-form").addEventListener("submit", async e => {
    e.preventDefault();
    const typed = $("#key").value.trim();
    if (!typed) return say("Paste a key first.", true);
    $("#key").value = "";
    if (!/^[\w.~-]{20,200}$/.test(typed)) return say("That does not look like a Gemini key. Copy the whole key from Google AI Studio.", true);
    $("#use-key").disabled = true;
    say("Checking the key with Google.");
    try {
      await checkKey(typed, $("#model").value);
      key = typed;
      $("#forget").hidden = false;
      $("#ask-button").textContent = "Ask";
      say("Key ready. It stays in this tab until you reload, close it or forget the key.");
    } catch (err) { say(err.message, true); }
    $("#use-key").disabled = false;
  });
  $("#forget").addEventListener("click", () => {
    busy?.abort();
    key = ""; history = [];
    $("#forget").hidden = true;
    $("#ask-button").textContent = "Search";
    out.replaceChildren();
    say("Key forgotten.");
  });
  $("#ask-form").addEventListener("submit", async e => {
    e.preventDefault();
    const q = $("#question").value.trim();
    if (!q) return $("#question").focus();
    if (!key) return lookup(q);
    busy?.abort();
    const mine = busy = new AbortController();
    $("#ask-button").disabled = true;
    out.replaceChildren(el("p", "Reading the sources."));
    try {
      const r = await ask({ index, question: q, key, model: $("#model").value, engine: priceBreak(engine), history, signal: mine.signal });
      history = r.history;
      show(r);
    } catch (err) {
      if (err.name === "AbortError") return;
      lookup(q);
      out.prepend(el("p", err instanceof GeminiError ? err.message : "The answer could not be read. Try again.", "status bad"));
    } finally { if (busy === mine) $("#ask-button").disabled = false; }
  });
  $("#question").addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#ask-form").requestSubmit(); } });
  for (const text of PROMPTS) {
    const b = el("button", text);
    b.type = "button";
    b.addEventListener("click", () => { $("#question").value = text; $("#ask-form").requestSubmit(); });
    $("#prompts").append(b);
  }
}

// ---- Start ----
(async () => {
  $(".menu").addEventListener("click", e => {
    const open = $("#links").classList.toggle("open");
    e.currentTarget.setAttribute("aria-expanded", open);
  });
  $("#links").addEventListener("click", () => { $("#links").classList.remove("open"); $(".menu").setAttribute("aria-expanded", false); });
  try {
    const [summary, teams, markets, replays, players, upcoming, rights, docs, engine] = await Promise.all(["summary", "teams", "markets", "replays", "players", "upcoming", "rights", "docs", "engine"].map(load));
    $("#quote").addEventListener("submit", e => e.preventDefault());
    $("#quote").addEventListener("input", () => updateDesk(engine));
    updateDesk(engine);
    analyst(docs, engine);
    drawCourt(teams); teamTable(teams); zoneMap(markets, summary.zones); playerTable(players); upcomingTable(upcoming, summary.data.last_game); rightsTables(summary, rights); proofTable(summary); drawSweep(summary.pricing.sweep);
    const city = $("#pick-city"), game = $("#pick-game");
    for (const c of [...new Set(teams.map(c => c.city))].sort()) city.append(new Option(c));
    const fill = () => {
      const ours = teams.filter(c => c.city === city.value).map(c => c.team);
      game.replaceChildren(...replays.filter(g => ours.includes(g.home) || ours.includes(g.away))
        .map(g => new Option(`${g.date}  ${g.away} ${g.score[1]} at ${g.home} ${g.score[0]}`, g.id)));
      drawGame(replays.find(g => g.id === game.value));
    };
    city.addEventListener("change", fill);
    game.addEventListener("change", () => drawGame(replays.find(g => g.id === game.value)));
    fill();
    let timer, width = innerWidth;
    addEventListener("resize", () => {
      if (innerWidth === width) return; // a phone's address bar changes only the height
      width = innerWidth;
      clearTimeout(timer);
      timer = setTimeout(() => { drawGame(replays.find(g => g.id === game.value)); drawSweep(summary.pricing.sweep); }, 150);
    });
  } catch (e) {
    $("main").prepend(el("p", `The results could not be loaded: ${e.message}. Reload the page to try again.`, "error"));
  }
})();
