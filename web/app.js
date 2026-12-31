// Frontend for the Baskets & Ballers API. Every number on the page comes from /artifacts or /api/quote.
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

function drawCourt(cities) {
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
    const a = svg("a", { href: `#city-${t.team}`, "aria-label": label }, people);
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
      tip.replaceChildren(el("b", pct(t.breaks_in_garbage)), `of ${t.team} breaks aired in garbage time. ${t.city}, ${(t.tv_homes / 1e6).toFixed(1)}M TV homes.`);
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
  $("#key-low").textContent = `${pct(lo)} of ${least.city} breaks aired in garbage time`;
  $("#key-high").textContent = `${pct(hi)} in ${most.city}`;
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
function cityTable(cities) {
  const max = Math.max(...cities.map(c => c.breaks_in_garbage));
  for (const c of cities) {
    const td = el("td"), m = el("div", null, "meter"), bar = el("i");
    bar.style.width = c.breaks_in_garbage / max * 8 + "rem";
    m.append(bar, pct(c.breaks_in_garbage));
    td.append(m);
    const best = el("td");
    for (const p of c.premium) {
      const day = new Date(p.date + "T12:00").toLocaleDateString("en-US", { month: "short", day: "numeric" });
      best.append(el("div", `${day} ${p.home ? "vs" : "at"} ${p.opponent}, ${signed(p.predicted, 0)} attention forecast`));
    }
    row($("#city-table tbody"), [{ text: c.city, note: `${c.team}, ${c.games} games` }, { text: c.tv_homes.toLocaleString("en-US"), num: 1 }, td, best]).id = `city-${c.team}`;
  }
}

function playerTable(players) {
  for (const p of players.slice(0, 12))
    row($("#player-table tbody"), [p.player, { text: p.city, note: p.team }, { text: p.ppg.toFixed(1), num: 1 }, { text: p.views_next.toLocaleString("en-US"), num: 1 }, { text: `${(1 + p.value_gap).toFixed(1)}x`, num: 1 }]);
}

function proofTable(s) {
  const a = s.alarm["10"], att = s.attention, d = s.pricing["10"].policies, g = s.guarantee.plans, e = s.elasticity.effects;
  const rows = [
    ["Does excitement hold attention?", `Yes. Modelled attention is ${pct(-att.fourth_quarter_gap)} lower in fourth-quarter garbage time than in fourth quarters still in doubt`, `Chance. A shuffled game does as well ${pct(att.permutation_p.volatility, 1)} of the time`, `${att.games} games on ${att.nights} nights, half-life ${Math.round(att.half_life_min)} minutes`],
    ["Can we see garbage time coming?", `${pct(a.warned_5min)} of collapses flagged 5 to 20 minutes ahead, ${pct(a.precision)} of alarms right`, `Precision-recall ${a.scores.model.pr_auc.toFixed(3)}, against ${a.scores["win prob + clock"].pr_auc.toFixed(3)} for win probability and clock`, `${a.collapse_games} collapses in 2022-23`],
    ["Does re-pricing pay?", `${signed(d.dynamic.over_rate_card)} revenue, and overpaid audience falls from ${pct(d["rate card"].wasted_share, 1)} to ${pct(d.dynamic.wasted_share, 1)}`, "A rate card tuned for each quarter", `Simulated over ${s.pricing.breaks.toLocaleString("en-US")} real breaks`],
    ["How much can we guarantee?", `Guarantee ${pct(g["quantile model"].guaranteed_share)} of delivery for ${signed(g["quantile model"].income_per_game / g["guarantee the average"].income_per_game - 1)} income`, "Guaranteeing the average", `A simple fixed quantile earns ${signed(g["same quantile for all"].income_per_game / g["guarantee the average"].income_per_game - 1)}, so the model adds little`],
    ["Which campaign goes where?", `${signed(s.allocation.mean_gain)} buyer value`, "First come, first served", `${s.allocation.nights.length} random nights, illustrative campaigns`],
    ["Which matchups deserve a premium?", `Forecast error ${s.city_demand.mae_model.toFixed(3)}`, `${s.city_demand.mae_city_average.toFixed(3)} for the city's average`, `The top fifth drew ${pct(s.city_demand.premium_lift)} more attention than the rest`],
    ["Which player to sponsor next?", `Forecast error ${s.momentum.mae_model.toFixed(3)}`, `${s.momentum.mae_last_two_weeks.toFixed(3)} for repeating the last two weeks`, `${s.momentum.players} players`],
    ["Does it transfer to cricket?", `Partly. Win probability transfers; the alarm scores ${s.ipl.alarm.scores.model.pr_auc.toFixed(3)}`, `${s.ipl.alarm.scores["win prob + clock"].pr_auc.toFixed(3)} for win probability and balls left, so use that instead`, `${s.ipl.test_matches} IPL chases, 2023 to ${s.ipl.last_match.slice(0, 4)}`]];
  for (const [q, r, b, note] of rows) row($("#proof tbody"), [q, { text: r, note: note }, b]);
}

// ---- Live quote ----
let pending;
async function quote() {
  const v = id => +$("#" + id).value;
  const lead = n => n === 0 ? "level" : `${n > 0 ? "up" : "down"} ${Math.abs(n)}`;
  const set = (id, t) => { $(`output[for=${id}]`).textContent = t; };
  // Overtime lasts 5 minutes.
  $("#minutes").max = v("period") === 5 ? 5 : 12;
  set("margin", lead(v("margin"))); set("margin_10_ago", lead(v("margin_10_ago"))); set("minutes", v("minutes"));
  pending?.abort();
  pending = new AbortController();
  try {
    const r = await fetch("api/quote", { method: "POST", signal: pending.signal, headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ margin: v("margin"), margin_10_ago: v("margin_10_ago"), period: v("period"), seconds_left: Math.round(v("minutes") * 60), horizon: v("horizon") }) });
    if (!r.ok) throw new Error(`the price service returned ${r.status}`);
    const q = await r.json();
    $("#q-cpm").textContent = `$${q.cpm.toFixed(2)}`;
    $("#q-price").textContent = signed(q.price_index - 1);
    $("#q-wp").textContent = pct(q.home_win_prob);
    $("#q-risk").textContent = q.garbage_now ? "Already there" : pct(q.garbage_risk);
  } catch (e) {
    if (e.name !== "AbortError") { $("#q-cpm").textContent = "No price"; $("#q-price").textContent = e.message; }
  }
}

// ---- Start ----
(async () => {
  $(".menu").addEventListener("click", e => {
    const open = $("#links").classList.toggle("open");
    e.currentTarget.setAttribute("aria-expanded", open);
  });
  $("#links").addEventListener("click", () => { $("#links").classList.remove("open"); $(".menu").setAttribute("aria-expanded", false); });
  $("#quote").addEventListener("input", quote);
  quote();
  try {
    const [summary, cities, replays, players] = await Promise.all(["summary", "cities", "replays", "players"].map(load));
    drawCourt(cities); cityTable(cities); playerTable(players); proofTable(summary); drawSweep(summary.pricing.sweep);
    const city = $("#pick-city"), game = $("#pick-game");
    for (const c of [...new Set(cities.map(c => c.city))]) city.append(new Option(c));
    const fill = () => {
      const teams = cities.filter(c => c.city === city.value).map(c => c.team);
      game.replaceChildren(...replays.filter(g => teams.includes(g.home) || teams.includes(g.away))
        .map(g => new Option(`${g.date}  ${g.away} ${g.score[1]} at ${g.home} ${g.score[0]}`, g.id)));
      drawGame(replays.find(g => g.id === game.value));
    };
    city.addEventListener("change", fill);
    game.addEventListener("change", () => drawGame(replays.find(g => g.id === game.value)));
    fill();
    let timer;
    addEventListener("resize", () => {
      clearTimeout(timer);
      timer = setTimeout(() => { drawGame(replays.find(g => g.id === game.value)); drawSweep(summary.pricing.sweep); }, 150);
    });
  } catch (e) {
    $("main").prepend(el("p", `The results could not be loaded: ${e.message}. Run "python -m bnb.pipeline train", then reload.`, "error"));
  }
})();
