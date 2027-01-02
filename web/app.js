// The page. Every number comes from /artifacts or from engine.js, and all text is set as text, never as HTML.
import { quote as price } from "./engine.js";
import { start } from "./motion.js";
import { GeminiError, MODELS, ask, checkKey, makeIndex, search } from "./rag.js";

const $ = s => document.querySelector(s);
const pct = (v, d = 0) => (v * 100).toFixed(d) + "%";
const signed = (v, d = 1) => { const t = pct(Math.abs(v), d); return (/[1-9]/.test(t) ? v > 0 ? "+" : "-" : "") + t; }; // a rounded zero has no sign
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
// Fills an empty table. A column head that starts with # holds numbers.
function table(id, heads, rows) {
  const t = $(id), head = el("tr"), body = el("tbody"), num = heads.map(h => h[0] === "#");
  heads.forEach((h, i) => head.append(el("th", h.replace("#", ""), num[i] ? "num" : "")));
  t.replaceChildren(el("thead"), body);
  t.tHead.append(head);
  for (const cells of rows) row(body, cells.map((c, i) => c instanceof Node ? c : { text: c.text ?? c, note: c.note, num: num[i] }));
}
function meter(v, max, text, rem = 8) {
  const td = el("td"), m = el("div", null, "meter"), bar = el("i");
  bar.style.width = `min(${v / max * rem}rem, ${v / max * 45}vw)`;
  m.append(bar, text);
  td.append(m);
  return td;
}
const bars = (id, heads, pairs, text = v => pct(v)) => table(id, heads, pairs.map(([name, v]) => [name, meter(v, Math.max(...pairs.map(x => x[1])), text(v), 11)]));
const load = async name => {
  const r = await fetch(`artifacts/${name}.json`);
  if (!r.ok) throw new Error(`${name}.json returned ${r.status}`);
  return r.json();
};

// ---- Court: one player per team, shadow length shows the share of breaks aired in garbage time ----
function drawCourt(all) {
  // Six of the 29 teams fit on the court: the three that wasted the fewest breaks and the three that wasted the most.
  const ranked = [...all].sort((a, b) => a.breaks_in_garbage - b.breaks_in_garbage), cities = [0, -1, 1, -2, 2, -3].map(i => ranked.at(i));
  const c = $("#court"), casts = c.querySelectorAll(".cast g");
  const share = cities.map(t => t.breaks_in_garbage), lo = Math.min(...share), hi = Math.max(...share);
  const tip = $("#court-tip"), people = c.querySelectorAll("[data-player]");
  cities.forEach((t, i) => {
    // Stretch the drawn shadow along the light, which falls down and to the left.
    const k = .78 + .44 * (t.breaks_in_garbage - lo) / (hi - lo) - 1, [x, y] = [-.785, .619], cast = casts[i];
    cast.setAttribute("transform", `${cast.getAttribute("transform")} matrix(${1 + k * x * x} ${k * x * y} ${k * x * y} ${1 + k * y * y} 0 0)`);
    const a = people[i];
    a.setAttribute("href", "#teams");
    a.addEventListener("click", () => pickTeam(t));
    a.setAttribute("aria-label", `${t.city}, ${t.team}: ${pct(t.breaks_in_garbage)} of breaks aired in garbage time`);

    const show = () => {
      tip.replaceChildren(el("b", pct(t.breaks_in_garbage)), `of ${t.name} ad breaks aired in garbage time. ${t.city}: ${(t.homes / 1e6).toFixed(1)} million homes.`);
      tip.hidden = false;
      const r = a.querySelector(".ring").getBoundingClientRect(), box = c.parentElement.getBoundingClientRect();
      const right = r.right - box.left + 8, fits = right + tip.offsetWidth < box.width - 12;
      tip.style.left = Math.max(fits ? right : r.left - box.left - tip.offsetWidth - 8, 12) + "px";
      tip.style.top = Math.max(r.top - box.top - 20, 76) + "px";
    };
    for (const e of ["pointerenter", "focus"]) a.addEventListener(e, show);
    for (const e of ["pointerleave", "blur"]) a.addEventListener(e, () => { tip.hidden = true; });
  });

  const least = cities[share.indexOf(lo)], most = cities[share.indexOf(hi)];
  $("#key-low").textContent = `${least.name.split(" ").at(-1)} ${pct(lo, 1)}`;
  $("#key-high").textContent = `${most.name.split(" ").at(-1)} ${pct(hi, 1)}`;
}

// ---- Charts ----
const PAD = { l: 44, t: 12, b: 28 };
function frame(host, { height, x, y, xTicks, yTicks, xFmt, yFmt, zero, right = 20 }) {
  host.replaceChildren();
  const W = host.clientWidth; // drawn at real size so labels stay readable on a phone
  const s = svg("svg", { viewBox: `0 0 ${W} ${height}`, role: "img", "aria-label": host.closest("figure").querySelector("figcaption").textContent }, host);
  const X = v => PAD.l + (v - x[0]) / (x[1] - x[0]) * (W - PAD.l - right);
  const Y = v => height - PAD.b - (v - y[0]) / (y[1] - y[0]) * (height - PAD.t - PAD.b);
  for (const v of yTicks) {
    svg("path", { d: `M${PAD.l} ${Y(v)}H${W - right}`, class: v === zero ? "zero" : "grid" }, s);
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
  tip.setAttribute("role", "status");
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
  for (const event of ["pointermove", "pointerdown"]) f.s.addEventListener(event, e => {
    const r = f.s.getBoundingClientRect(), px = (e.clientX - r.left) / r.width * f.W;
    show(xs.reduce((b, v, i) => Math.abs(f.X(v) - px) < Math.abs(f.X(xs[b]) - px) ? i : b, 0));
  });
  f.s.addEventListener("pointerleave", e => { if (e.pointerType !== "touch") hide(); }); // a tap keeps its values on screen until the next one
  f.s.addEventListener("pointercancel", hide);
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
  $("#wp-title").textContent = `Win probability: ${g.home_name}`;
  const f = frame($("#wp"), { height: 280, x, y: [0, 1], xTicks, yTicks: [0, .25, .5, .75, 1], xFmt: v => `${v} min`, yFmt: v => pct(v), zero: .5 });
  for (let i = 0; i < mins.length; i++) if (g.garbage[i]) {
    let j = i;
    while (g.garbage[j + 1]) j++;
    svg("rect", { x: f.X(i), y: PAD.t, width: Math.max(f.X(j) - f.X(i), 3), height: f.height - PAD.t - PAD.b, class: "band" }, f.s);
    i = j;
  }
  svg("path", { d: path(mins, g.p, f.X, f.Y), class: "line-b" }, f.s);
  for (const k of g.plays) svg("circle", { cx: f.X(k.minute), cy: f.Y(g.p[k.minute]), r: 6, class: "play" }, f.s);
  $("#reel").replaceChildren(...g.plays.map(k => {
    const li = el("li"), pts = Math.round(Math.abs(k.shift) * 100);
    li.append(el("b", k.player), `, ${k.team}, ${k.when}. Changed win probability by ${pts} ${pts === 1 ? "point" : "points"}.`);
    return li;
  }));
  hover($("#wp"), f, mins, i => [[pct(g.p[i]), "home win"], [clock(g, i), ""], [Math.abs(g.margin[i]) || "Level", g.margin[i] ? `up, ${g.margin[i] > 0 ? g.home : g.away}` : ""], [pct(g.risk[i]), "garbage time in 10 min"]]);

  const all = g.breaks.flatMap(b => [b.price, b.audience]);
  const y = [Math.min(.8, Math.floor(Math.min(...all) * 10) / 10), Math.max(1.2, Math.ceil(Math.max(...all) * 10) / 10)];
  const yTicks = []; for (let v = y[0]; v <= y[1] + 1e-9; v += .1) yTicks.push(+v.toFixed(1));
  const p = frame($("#bp"), { height: 240, x, y, xTicks, yTicks, xFmt: v => `${v} min`, yFmt: v => v.toFixed(1), zero: 1 });
  for (const b of g.breaks) {
    svg("path", { d: `M${p.X(b.minute)} ${p.Y(b.audience)}V${p.Y(b.price)}`, class: "link" }, p.s);
    svg("rect", { x: p.X(b.minute) - 5, y: p.Y(b.audience) - 5, width: 10, height: 10, class: "dot-b" }, p.s);
    svg("circle", { cx: p.X(b.minute), cy: p.Y(b.price), r: 6, class: "dot-a" }, p.s);
  }
  hover($("#bp"), p, g.breaks.map(b => b.minute), i => [[g.breaks[i].price.toFixed(2), "price"], [g.breaks[i].audience.toFixed(2), "audience"], [g.breaks[i].kind, `at ${g.breaks[i].minute} min`]]);
  const body = $("#break-table tbody");
  body.replaceChildren();
  for (const b of g.breaks) row(body, [{ text: b.minute, num: 1 }, b.kind[0].toUpperCase() + b.kind.slice(1), { text: b.price.toFixed(2), num: 1 }, { text: b.audience.toFixed(2), num: 1 }]);
}

function drawCalibration(c) {
  const f = frame($("#calibration"), { height: 300, x: [0, 1], y: [0, 1], xTicks: [0, .25, .5, .75, 1], yTicks: [0, .25, .5, .75, 1], xFmt: v => pct(v), yFmt: v => pct(v) });
  svg("path", { d: `M${f.X(0)} ${f.Y(0)}L${f.X(1)} ${f.Y(1)}`, class: "ideal" }, f.s);
  c.p.forEach((p, i) => svg("circle", { cx: f.X(p), cy: f.Y(c.y[i]), r: 6, class: "dot-a" }, f.s));
  hover($("#calibration"), f, c.p, i => [[pct(c.y[i]), "won"], [pct(c.p[i]), "forecast"], [c.n[i].toLocaleString("en-US"), "game minutes"]]);
}

function drawSweep(sweep) {
  const full = sweep.full_belief, half = sweep.half_belief, xs = full.map(d => d.truth);
  const all = [...full, ...half].map(d => d.over_rate_card * 100), y = [Math.floor(Math.min(...all)), Math.ceil(Math.max(...all))];
  const yTicks = Array.from({ length: y[1] - y[0] + 1 }, (_, i) => (y[0] + i) / 100);
  const f = frame($("#sweep"), { height: 300, x: [0, 1.5], y: y.map(v => v / 100), xTicks: [0, .5, 1, 1.5], yTicks,
    xFmt: v => v === 0 ? "No response" : v === 1 ? "As assumed" : `${v}x`, yFmt: v => signed(v, 0), zero: 0, right: 58 }); // room for the labels at the line ends
  for (const [d, name] of [[half, "line-b"], [full, "line-a"]]) {
    svg("path", { d: path(xs, d.map(v => v.over_rate_card), f.X, f.Y), class: name }, f.s);
    const last = d.at(-1).over_rate_card;
    svg("text", { x: f.X(1.5) + 8, y: f.Y(last) + 4 }, f.s).textContent = signed(last);
  }
  hover($("#sweep"), f, xs, i => [[signed(full[i].over_rate_card), "at full strength"], [signed(half[i].over_rate_card), "at half strength"], [`${xs[i]}x`, "the assumed response"]]);
}

// ---- Tables ----
function teamTable(teams) {
  const ranked = [...teams].sort((a, b) => b.breaks_in_garbage - a.breaks_in_garbage), worst = ranked[0], best = ranked.at(-1), max = worst.breaks_in_garbage;
  $("#teams-point").textContent = `The ${worst.name.split(" ").at(-1)} lose ${pct(max)} of their ad breaks to garbage time. The ${best.name.split(" ").at(-1)} lose ${pct(best.breaks_in_garbage)}.`;
  for (const c of ranked) {
    const [p] = c.premium;
    row($("#team-table tbody"), [{ text: c.name, note: `${c.games} games` }, { text: c.homes.toLocaleString("en-US"), num: 1 }, meter(c.breaks_in_garbage, max, pct(c.breaks_in_garbage)),
      `${p.home ? "vs" : "at"} ${p.opponent}, ${day(p.date)}`, { text: signed(p.predicted, 0), num: 1 }, { text: signed(p.actual, 0), num: 1 }]).id = `team-${c.team}`;
  }
}

// A click on a player opens the Teams page at its start, with that player's team in the first line.
function pickTeam(t) {
  const rows = [...$("#team-table tbody").rows], mine = $(`#team-${t.team}`), go = el("a", "See the full row");
  for (const r of rows) r.classList.toggle("picked", r === mine);
  go.href = `#${mine.id}`;
  $("#teams-point").replaceChildren(`The ${t.name} air ${pct(t.breaks_in_garbage)} of their ad breaks in garbage time, number ${mine.rowIndex} of ${rows.length}. `, go);
}

function playerTable(players) {
  for (const p of players.slice(0, 12))
    row($("#player-table tbody"), [p.player, { text: p.city, note: p.team }, { text: p.ppg.toFixed(1), num: 1 }, { text: p.views_next.toLocaleString("en-US"), num: 1 }, { text: `${(1 + p.value_gap).toFixed(1)}x`, num: 1 }]);
}

const shown = n => n || "Local broadcast";
const day = d => new Date(d + "T12:00").toLocaleDateString("en-US", { weekday: "short", month: "short", day: "numeric" });

function upcomingTable(games, asOf) {
  const pick = $("#pick-upcoming"), cities = [...new Set(games.map(g => g.city))].sort();
  $("#upcoming-lead").textContent = `The 12 games with the highest forecast attention in the next week, as of ${day(asOf)}. Select a city to see all of its games. Forecast attention is the expected rise above the team's normal day.`;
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
  $("#rights-point").textContent = `Games picked before the season drew ${d.model.toFixed(2)}x the average attention.`;
  $("#rights-lead").textContent = `The model selected ${s.rights.games} games before the 2025-26 season from the ${s.rights.pool.toLocaleString("en-US")} that broadcast and cable had not taken, with at most ${s.rights.per_team} per team. Its forecasts correlate ${s.rights.corr.toFixed(2)} with the attention the games later drew. Real packages also follow league rules and shared picks, so treat the comparison as a guide.`;
  for (const [k, name] of [["perfect hindsight", "Best possible package"], ["model", "Package chosen by the model"], ["actual streaming-only games", "Actual streaming-only games"], ["best teams", "Best teams of the previous season"], ["random games", "Random games"]])
    row($("#rights-bars tbody"), [name, meter(d[k], max, `${d[k].toFixed(2)}x`, 16)]);
  for (const g of ahead) row($("#rights-table tbody"), [day(g.date), `${g.away_name} at ${g.home_name}`, { text: `${g.index.toFixed(1)}x`, num: 1 }, shown(g.network)]);
}

function proofTable(s) {
  const a = s.alarm["10"], att = s.attention, d = s.pricing["10"].policies, g = s.guarantee.plans;
  const e = s.end, b = s.break, w = s.switch, l = s.load.plans, r = s.rights.drawn, n = s.wnba, z = s.zones, c = z.check;
  $("#proof-lead").textContent = `The models use ${s.data.games.toLocaleString("en-US")} NBA games and ${(s.data.events / 1e6).toFixed(1)} million plays from ${day(s.data.first_game)}, ${s.data.first_game.slice(0, 4)} to ${day(s.data.last_game)}, ${s.data.last_game.slice(0, 4)}. They were tested on 2025-26, a season they were not trained on. There are two exceptions: the first row is an estimate from earlier seasons, and the market rows use census and survey data. Revenue is simulated, because no ad bids are public.`;
  const rows = [
    ["Does a close game hold attention?", "State-space model", `Yes. Attention is ${pct(-att.fourth_quarter_gap)} lower in fourth-quarter garbage time than in close fourth quarters`, `${pct(att.permutation_p.volatility, 1)} of shuffled games match the effect`, `${att.games} games on ${att.nights} nights. Attention has a half-life of ${Math.round(att.half_life_min)} minutes`],
    ["Can garbage time be predicted?", "Gradient-boosted trees", `${pct(a.warned_5min)} of collapses were flagged 5 to 20 minutes ahead, and ${pct(a.precision)} of alarms were correct`, `Precision-recall of ${a.scores.model.pr_auc.toFixed(3)}, against ${a.scores["win prob + clock"].pr_auc.toFixed(3)} for win probability and clock`, `${a.collapse_games} collapses, with a median warning of ${Math.round(a.median_lead_min)} minutes`],
    ["Does dynamic pricing increase revenue?", "Audience forecast and pricing policy", `${signed(d.dynamic.over_rate_card)} revenue. Audience paid for but not delivered falls from ${pct(d["rate card"].wasted_share, 1)} to ${pct(d.dynamic.wasted_share, 1)}`, "A rate card tuned for each quarter", `Simulated on ${s.pricing.breaks.toLocaleString("en-US")} real breaks`],
    ["When will the next ad break start?", "Gradient-boosted hazard model", `${pct(b.alert.right)} of alerts are correct, and they catch ${pct(b.alert.caught)} of breaks two minutes ahead`, `${pct(b.alert_clock.right)} correct for the game clock alone`, `${b.minutes.toLocaleString("en-US")} game minutes`],
    ["When will the game end?", "Quantile trees with a conformal range", `Average error of ${e.mae.toFixed(1)} minutes. The 80% range held ${pct(e.coverage)} of outcomes`, `${e.mae_usual.toFixed(1)} minutes for the usual time left`, `${e.games.toLocaleString("en-US")} games. ${pct(e.overrun_rate)} ran past 150 minutes, and ${pct(e.overrun.model.recall)} of those were predicted at the start of the 4th quarter`],
    ["Which live game belongs on the main screen?", "Learning to rank (LambdaMART)", `${pct(w.captured.model)} of the drama that a perfect choice would show`, `${pct(w.captured[w.best_rule])} for the ${w.best_rule}, ${pct(w.captured.random)} for a random game`, `${w.decisions.toLocaleString("en-US")} decisions on ${w.nights} nights`],
    ["Which plays belong in the highlights?", "Win probability added", `Ten clips contain ${pct(s.reel["by swing"])} of a game's scoring drama`, `${pct(s.reel["ten random baskets"])} for ten random baskets`, `${s.reel.games.toLocaleString("en-US")} games with about ${Math.round(s.reel.plays_per_game)} scoring plays each`],
    ["How much capacity does a night need?", "Quantile regression", `Capacity was short on ${pct(l.model.over, 1)} of nights, with ${pct(l.model.spare)} spare on the others`, `Short on ${pct(l["one headroom for all"].over, 1)} with ${pct(l["one headroom for all"].spare)} spare for one fixed margin`, `${s.load.nights} nights. Attention stands in for concurrent streams`],
    ["Which games should a streamer buy?", "Boosted regression and integer programme", `${r.model.toFixed(2)}x the attention of the average game`, `${r["best teams"].toFixed(2)}x for the best teams, ${r["actual streaming-only games"].toFixed(2)}x for the actual streaming-only games`, `${s.rights.games} games chosen before the season`],
    ["How much audience can be guaranteed?", "Quantile trees and newsvendor rule", `${signed(g["quantile model"].income_per_game / g["guarantee the average"].income_per_game - 1)} income by guaranteeing ${pct(g["quantile model"].guaranteed_share)} of delivery`, "Guaranteeing the average", `Simulated. One fixed level earns ${signed(g["same quantile for all"].income_per_game / g["guarantee the average"].income_per_game - 1)}`],
    ["Which ads suit each market?", "Survey model and linear programme", `Each ad view reaches ${pct(c.plan.real, 1)} more real sales`, `The national mix. Shuffled plans reach ${pct(c.shuffled_p95, 1)}, and the best possible plan ${pct(c.best_possible, 1)}`, `${c.markets} markets with published sales in the 2022 Economic Census`],
    ["Who has cable and who streams?", "Logistic model by age, income and state", `Predicted state shares for 2025 correlate ${z.tv.state_corr.cable.toFixed(2)} with the survey for cable and ${z.tv.state_corr.streamer.toFixed(2)} for streaming`, `Log loss of ${z.tv.log_loss_model.toFixed(3)}, against ${z.tv.log_loss_national.toFixed(3)} for national shares`, `Trained on 2021 and 2023, tested on ${z.tv.homes.toLocaleString("en-US")} homes in 2025`],
    ["Which games justify a premium?", "Ridge regression", `Forecast error of ${s.city_demand.mae_model.toFixed(3)}. The top fifth of forecasts drew ${pct(s.city_demand.premium_lift)} more attention than the rest`, `${s.city_demand.mae_city_average.toFixed(3)} for the market average`, `${s.city_demand.test_games.toLocaleString("en-US")} team games`],
    ["Which player should a brand sponsor?", "Ridge regression", `Forecast error of ${s.momentum.mae_model.toFixed(3)}`, `${s.momentum.mae_last_two_weeks.toFixed(3)} for repeating the last two weeks`, `${s.momentum.players} players`],
    ["Do the models work for the WNBA?", "NBA models without retraining", "Win probability and the garbage-time alarm transfer. Break timing does not", `Alarm: ${n.alarm.pr_auc.toFixed(3)}, against ${n.alarm.win_prob_only.toFixed(3)} for win probability alone`, `${n.games} games`]];
  $("#evidence-point").textContent = `${rows.length} questions, each checked against a simpler answer.`;
  for (const [q, method, res, rival, note] of rows) row($("#proof tbody"), [{ text: q, note: method }, { text: res, note }, rival]);

  const wp = s.win_prob, f3 = v => v.toFixed(3);
  for (const [name, what, was, now] of [
    ["Win probability", "Calibration error, lower is better", pct(wp.models.logistic.test_ece, 1), pct(wp.now.ece, 1)],
    ["Garbage-time alarm", "Precision-recall, higher is better", f3(a.scores.model.pr_auc), f3(a.now.pr_auc)],
    ["Next ad break", "Precision-recall, higher is better", f3(b.scores.model.pr_auc), f3(b.now.pr_auc)],
    ["Game end", "Average error in minutes, lower is better", e.mae.toFixed(1), e.mae_now.toFixed(1)],
    ["Game end", "Outcomes inside the 80% range", pct(e.coverage), pct(e.coverage_now)],
    ["Game demand", "Forecast error, lower is better", f3(s.city_demand.mae_model), f3(s.city_demand.now.mae_model)],
    ["Capacity", "Nights with too little capacity, target 5%", pct(l.model.over, 1), pct(s.load.now.model.over, 1)]])
    row($("#drift tbody"), [name, what, { text: was, num: 1 }, { text: now, num: 1 }]);
}

// The detailed results behind each section.
function workings(s) {
  const f3 = v => v.toFixed(3), n0 = v => v.toLocaleString("en-US"), say = (id, text) => { $(id).textContent = text; };
  const wp = s.win_prob, a5 = s.alarm["5"], a10 = s.alarm["10"], b = s.break, e = s.end, p5 = s.pricing["5"].forecast, p10 = s.pricing["10"];
  const alarm = (a, m) => [`Garbage time in ${m} minutes`, { text: `Precision-recall ${f3(a.scores.model.pr_auc)}`, note: `${pct(a.precision)} of alarms correct, ${pct(a.recall)} of cases found` },
    { text: f3(a.scores["win prob + clock"].pr_auc), note: "Win probability and clock" }, `+${f3(a.gain_ci[0])} to +${f3(a.gain_ci[1])} over the simple rule (95% interval)`];
  table("#desk-proof", ["Figure", "Test result", "Simple rule", "Detail"], [
    ["Home team wins", { text: `Log loss ${f3(wp.models.logistic.test_log_loss)}`, note: `Average calibration error of ${pct(wp.models.logistic.test_ece, 1)}` }, { text: f3(wp.models["elo only"].test_log_loss), note: "Team strength alone" }, `${n0(wp.test_minutes)} game minutes`],
    alarm(a5, 5), alarm(a10, 10),
    ["Ad break within 2 minutes", { text: `Precision-recall ${f3(b.scores.model.pr_auc)}`, note: `${pct(b.alert.right)} of alerts correct, ${pct(b.alert.caught)} of breaks caught` }, { text: f3(b.scores["clock only"].pr_auc), note: "Game clock" }, `${n0(b.minutes)} game minutes`],
    ["Final whistle", { text: `Error of ${e.mae.toFixed(1)} minutes`, note: `80% range held ${pct(e.coverage)} of outcomes` }, { text: `${e.mae_usual.toFixed(1)} minutes`, note: "Usual time left" }, `${n0(e.games)} games. The range is ${Math.round(e.width_q4)} minutes wide in the 4th quarter`],
    ["Audience behind the price", { text: `R² of ${f3(p10.forecast.r2)}`, note: `${f3(p5.r2)} at 5 minutes ahead` }, { text: f3(p10.forecast.r2_no_change), note: "No change from now" }, `${n0(s.pricing.breaks)} ad breaks, 10 minutes ahead`]]);
  const signal = { certainty: "Certainty of the result", secs_left: "Time left", lead: "Current lead", volatility: "Recent swings in win probability", overtime: "Overtime", fav_elo: "Strength of the leading team", lead_chg5: "Lead change, 5 minutes", lead_chg10: "Lead change, 10 minutes" };
  bars("#alarm-signals", ["Signal", "Share of the model"], Object.entries(a10.importance).sort((x, y) => y[1] - x[1]).map(([k, v]) => [signal[k], v]));

  const z = s.zones, c = z.check, tv = z.tv.by_year;
  say("#markets-point", `Ads matched to each city reach ${pct(c.plan.real, 1)} more spending per view.`);
  say("#check-lead", `The 2022 Economic Census publishes real sales by county. The plan never uses these figures directly. In the ${c.markets} markets with complete data, which hold ${pct(c.home_share)} of US homes, the plan predicted a gain of ${pct(c.plan.promised, 1)} and achieved ${pct(c.plan.real, 1)}. State-level data provides most of this gain. The state accounts also draw on the Economic Census, so the test is not fully independent.`);
  bars("#plan-check", ["Plan", "Extra real sales per ad view"], [["Best possible plan", c.best_possible], ["This plan", c.plan.real], ["State averages only", c.state_only.real], ["Shuffled plans, 95th percentile", c.shuffled_p95], ["Household survey only", c.survey_only.real]], v => pct(v, 1));
  table("#category-check", ["Category", "#Markets with sales data", "#Error of this model", "#Error of one national figure"], Object.entries(c.by_category).map(([k, v]) => [k, v.markets, pct(v.error), pct(v.error_same_everywhere)]));
  say("#tv-lead", `Cable fell from ${pct(tv[2021].cable)} of homes in 2021 to ${pct(tv[2025].cable)} in 2025, while streaming without cable rose from ${pct(tv[2021].streamer)} to ${pct(tv[2025].streamer)}. The recommended streaming ad in each market follows from these groups.`);
  table("#tv-trend", ["Home type", "#2021", "#2023", "#2025"], [["cable", "Cable and home internet"], ["streamer", "Streaming without cable"], ["first_stream", "Internet, without cable or a smart TV"], ["offline", "No home internet"]].map(([k, name]) => [name, ...[2021, 2023, 2025].map(y => pct(tv[y][k], 1))]));
  say("#explained-lead", `Share of the variation between households that age, income and region explain, from ${n0(z.survey_rows)} interviews and tested on 2016. Current spending is predictable. New and departing customers are much harder to predict, so rely on the profit plan first. Ad budgets come from corporate tax returns.`);
  table("#explained", ["Category", "#Current spending", "#New customers", "#Customers likely to leave", "#Ad budget, share of sales"], Object.entries(z.explained).map(([k, v]) => [k, pct(v.profit, 1), pct(v.acquisition, 1), v.retention == null ? "Not modelled" : pct(v.retention, 1), pct(z.ad_share_of_sales[k], 1)]));

  const reel = s.reel, w = s.switch;
  say("#reel-lead", `Share of a game's scoring drama in ten clips, on ${n0(reel.games)} games. Drama is the total change in win probability.`);
  bars("#reel-proof", ["Ten clips chosen by", "Drama included"], [["Change in win probability", reel["by swing"]], ["Point value, three-pointers first", reel["biggest shots"]], ["Random baskets", reel["ten random baskets"]], ["Last ten baskets", reel["last ten baskets"]]]);
  say("#switch-lead", `Share of the best possible drama in the next ten minutes, on ${n0(w.decisions)} decisions with an average of ${w.games_on.toFixed(1)} live games. The model's lead over the best rule is ${(w.gain_ci[0] * 100).toFixed(0)} to ${(w.gain_ci[1] * 100).toFixed(0)} points (95% interval).`);
  bars("#switch-proof", ["Game chosen by", "Drama captured"], Object.entries(w.captured).sort((x, y) => y[1] - x[1]).map(([k, v]) => [k === "model" ? "This model" : k[0].toUpperCase() + k.slice(1), v]));

  const cd = s.city_demand, effect = v => signed(Math.exp(v) - 1);
  const driver = { buzz: "Attention in the previous three days", playoffs: "Playoff game", opp_pull: "Opponent's usual following", holiday: "Christmas Day", opener: "October game", home: "Home game", rest: "Days of rest", opp_elo: "Opponent's strength", opp_buzz: "Opponent's recent attention", own_elo: "Team's strength", even: "Evenly matched teams", weekend: "Friday to Sunday" };
  say("#demand-lead", `Signals are on a common scale: the change in attention when a signal rises by one standard deviation. On ${n0(cd.test_games)} team games, the forecast error was ${f3(cd.mae_model)}, against ${f3(cd.mae_city_average)} for the market average, and forecasts ranked games with a correlation of ${cd.rank_corr.toFixed(2)}.`);
  table("#demand-drivers", ["Signal", "#Change per standard deviation"], Object.entries(cd.weights).sort((x, y) => Math.abs(y[1]) - Math.abs(x[1])).map(([k, v]) => [driver[k], effect(v)]));
  const ld = s.load, plan = { model: "This model", "one headroom for all": "One fixed margin", "last 28 nights": "Margin from the last 28 nights" };
  say("#load-lead", `Capacity is set to be sufficient on 19 nights in 20, so the target is ${pct(1 - ld.level)} of nights short. The model meets the target in 2025-26 with about half the spare capacity of a fixed margin. In the current season it is short more often than the target.`);
  table("#load-proof", ["Method", "#Nights short, 2025-26", "#Spare on other nights", "#Nights short, 2026-27 to date", "#Spare on other nights"], Object.entries(plan).map(([k, name]) => [name, pct(ld.plans[k].over, 1), pct(ld.plans[k].spare), pct(ld.now[k].over, 1), pct(ld.now[k].spare)]));

  const g = s.guarantee.plans, avg = g["guarantee the average"].income_per_game;
  say("#guarantee-lead", "Advertisers buy a guaranteed audience before the season, and a shortfall must be compensated. Guaranteeing less than the average earns more, because fewer games fall short. The model adds little over one fixed level. Income is simulated.");
  table("#guarantee", ["Method", "#Delivery guaranteed", "#Games short", "#Income against the average"], [["guarantee the average", "Guarantee the average"], ["same quantile for all", "One fixed level"], ["quantile model", "Level set by the model"]].map(([k, name]) => [name, pct(g[k].guaranteed_share), pct(g[k].short_games), k === "guarantee the average" ? "Baseline" : signed(g[k].income_per_game / avg - 1, 2)]));

  const fx = s.elasticity.effects;
  say("#effects-lead", `Each team is compared with its own other games in the same season, across ${n0(s.elasticity.team_games)} team games. The opponent, form, rest and recent interest are held constant. Networks select strong games, so the broadcast and streaming rows show an association, not a cause.`);
  table("#effects", ["Factor", "#Change in attention", "#t-statistic"], [["Win instead of loss", effect(fx.won.effect), fx.won.t], ["Many swings in win probability instead of few", signed(fx.swing.p10_to_p90), fx.swing.t], ["Close game instead of one-sided game", signed(fx.closeness.p10_to_p90), fx.closeness.t], ["Much garbage time instead of little", signed(fx.garbage.p10_to_p90), fx.garbage.t],
    ["Broadcast or cable instead of local", signed(fx.on_tv.effect), fx.on_tv.t], ["Streaming only instead of local", signed(fx.streamed.effect), fx.streamed.t]].map(([name, v, t]) => [name, v, t.toFixed(1)]));

  const m = s.momentum, mover = { heat: "Attention in the last 3 days, above the last 14", trend: "Attention in the last 14 days, above the last 56", d14: "Level of attention", ppg: "Points per game", surprise: "Points above the player's average" };
  say("#momentum-lead", `On ${n0(m.test_rows)} forecasts for ${m.players} players, the error was ${f3(m.mae_model)}, against ${f3(m.mae_last_two_weeks)} for repeating the last two weeks. Predicted and actual changes correlate ${m.rank_corr_model.toFixed(2)}. A short rise tends to continue, and a longer one tends to fade.`);
  table("#momentum", ["Signal", "#Change per standard deviation"], Object.entries(m.weights).sort((x, y) => Math.abs(y[1]) - Math.abs(x[1])).map(([k, v]) => [mover[k], effect(v)]));

  const att = s.attention, last = att.by_season.at(-1);
  say("#season-lead", `The effect of a swing in win probability on attention, which all prices depend on. Across 2021-22 to 2024-25 it is ${f3(att.beta.volatility)}. In 2025-26 it is ${f3(last.beta)} on ${last.games} games, and it is not clearly above zero (t = ${att.next_season.t.toFixed(1)}). This is the main reason to start pricing at half strength.`);
  table("#seasons", ["Season", "#Games", "#Effect", "#Standard error", "#95% interval"], att.by_season.map(x => [x.season, x.games, f3(x.beta), f3(x.se), `${f3(x.beta - 1.96 * x.se)} to ${f3(x.beta + 1.96 * x.se)}`]));
  const pol = p10.policies;
  say("#policy-lead", `Each policy priced the same ${n0(s.pricing.breaks)} ad breaks of 2025-26, 10 minutes ahead. Dynamic pricing captures ${pct(pol.dynamic.uplift / pol.oracle.uplift)} of the gain available with a perfect audience forecast. Bids are simulated.`);
  table("#policies", ["Policy", "#Slots sold", "#Audience paid for but not delivered", "#Revenue against one price", "#95% interval"], [["static", "One price"], ["rate card", "Rate card by quarter"], ["dynamic", "Dynamic price"], ["oracle", "Perfect forecast"]].map(([k, name]) => [name, pct(pol[k].fill, 1), pct(Math.abs(pol[k].wasted_share), 1), pol[k].uplift == null ? "Baseline" : signed(pol[k].uplift, 2), pol[k].uplift_ci ? pol[k].uplift_ci.map(v => signed(v, 2)).join(" to ") : ""]));
  const sw = s.pricing.sweep;
  table("#sensitivity", ["Assumption", "#Revenue against the rate card", "#Audience not delivered"], [...sw.buyers.map(v => [`${v.buyers} buyers per break`, v]), ...sw.spread.map(v => [`Spread of bids ${v.spread}`, v])].map(([name, v]) => [name + (v.buyers === 10 || v.spread === .5 ? " (used above)" : ""), signed(v.over_rate_card), pct(v.wasted_dynamic, 1)]));
  say("#drift-lead", `The ${wp.now.games} games of 2026-27 played so far. Win probability is less well calibrated than in the test season and should be recalibrated.`);
  const wn = s.wnba;
  say("#wnba-lead", `The NBA models were applied to ${wn.games} WNBA games without any changes. Break timing fails because the WNBA has different timeout rules.`);
  table("#wnba", ["Model", "Measure", "#WNBA", "#Simple rule", "#NBA"], [["Win probability", "Log loss, lower is better", wn.win_prob.log_loss, wn.win_prob.elo_only, wp.models.logistic.test_log_loss], ["Garbage-time alarm", "Precision-recall, higher is better", wn.alarm.pr_auc, wn.alarm.win_prob_only, a10.scores.model.pr_auc], ["Next ad break", "Precision-recall, higher is better", wn.breaks.pr_auc, wn.breaks.base_rate, b.scores.model.pr_auc]].map(([x, y, ...v]) => [x, y, ...v.map(f3)]));

  const points = (id, list) => $(id).replaceChildren(...list.map(([head, text]) => { const li = el("li"); li.append(el("b", head), ` ${text}`); return li; }));
  points("#limits", [
    ["Dynamic pricing can lose money.", `If viewers do not respond to the game, revenue changes by ${signed(sw.full_belief[0].over_rate_card)} at full strength and ${signed(sw.half_belief[0].over_rate_card)} at half strength. Start at half strength.`],
    ["A neural network did not help.", `It scored ${f3(s.gru.test.pr_auc)} on the garbage-time alarm, against ${f3(a10.scores.model.pr_auc)} for boosted trees. The trees are used.`],
    ["A complex win probability model did not help.", `Boosted trees reached a log loss of ${f3(wp.models.boosting.test_log_loss)}, against ${f3(wp.models.logistic.test_log_loss)} for a four-parameter model. The simple model is used.`],
    ["Overruns are hard to predict.", `At the start of the 4th quarter, the model finds ${pct(e.overrun.model.recall)} of games that pass 150 minutes, against ${pct(e.overrun["usual time"].recall)} for the usual time left. ${pct(e.overrun.model.precision)} of its warnings are correct.`],
    ["Three markets have no search data.", `${z.no_search_data.join(", ").replaceAll(", AK", "")} in Alaska use the national median for interest in the NBA.`]]);
  points("#basis", [
    ["Real data.", "All games, plays, broadcast details, page views, census, spending and tax figures are real. No data was generated."],
    ["Simulated bids.", "No ad bids or minute-level ratings are public. Buyer behaviour and the average price of $30 per thousand viewers are assumptions."],
    ["Attention is not viewing.", "Wikipedia page views stand in for the audience. They are published by the hour, so they cannot show a sudden drop."],
    ["Spending reached is not sales caused.", "The ad plan measures the spending of the homes that see an ad. Only an experiment can prove that an ad changes sales."],
    ["Limits on the ad mix.", "Each market may take between half and double the usual share of a category."],
    ["Older sources.", "Household interviews are from 2014 to 2016. They are used only for differences between homes. Spending totals are from 2025."]]);
}

// ---- Which ads to show in which market ----
const OFFERS = {
  cable: ["have both cable and internet", "Replace cable and keep every game"],
  first_stream: ["have internet but no cable or smart TV", "Start your first streaming plan"],
  streamer: ["already stream without cable", "Save with an annual plan"] };
const times = x => x > 1.5 ? "more" : x < .75 ? "less" : "same";

function zoneMap(z, s) {
  const goal = $("#goal"), shade = $("#shade"), pick = $("#pick-market"), order = z.markets.map((_, i) => i).sort((a, b) => z.markets[b].homes - z.markets[a].homes);
  const map = svg("svg", { viewBox: "0 0 975 610", role: "img", "aria-label": "Map of US TV markets. The Market menu gives the same answers as text." });
  const tip = el("div", null, "tip");
  tip.hidden = true;
  $("#map").append(map, tip);
  const shapes = z.markets.map(m => svg("path", { d: m.path }, map)), ring = svg("path", { class: "ring" }, map);
  $("#markets-lead").textContent = `The plan covers all ${z.markets.length} US TV markets and ${s.counties.toLocaleString("en-US")} counties. Each market receives the ad mix that best fits its households, and every advertiser keeps the same national number of views. Compared with one national mix, each ad view reaches ${pct(s.gain.profit, 1)} more spending, ${pct(s.gain.acquisition, 1)} more spending by new customers, or ${pct(s.gain.retention, 1)} more spending by customers likely to leave.`;
  for (const i of [...order].sort((a, b) => z.markets[a].name.localeCompare(z.markets[b].name))) pick.append(new Option(z.markets[i].name, i));
  pick.value = order[0];

  const ratio = (g, i, c) => g.mix[i][c] / g.share[c];
  const draw = () => {
    const g = z.goals[goal.value], c = g.categories.indexOf(shade.value), key = $("#map-key");
    const cuts = [.2, .4, .6, .8].map(q => [...g.gain].sort((a, b) => a - b)[Math.floor(q * g.gain.length)]);
    const step = i => c < 0 ? cuts.filter(x => g.gain[i] >= x).length : { less: 0, same: 2, more: 4 }[times(ratio(g, i, c))];
    shapes.forEach((p, i) => p.setAttribute("class", `s${step(i)}`));
    const names = c < 0 ? [`under ${signed(cuts[0], 0)}`, null, null, null, `over ${signed(cuts[3], 0)}`] : ["About half the usual share", null, "Usual share", null, "About twice the usual share"];
    $("#map-title").textContent = c < 0 ? "Extra spending reached per ad view under this plan" : `Share of ad slots for ${shade.value}`;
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
    const worth = { profit: "national spending per home", acquisition: "national spending by new customers", retention: "national spending by customers likely to leave" }[goal.value];
    const offers = goal.value === "retention" ? [2] : goal.value === "acquisition" ? [0, 1] : [0, 1, 2];
    const lead = offers.reduce((a, b) => m.tv[b] / z.tv.nation[b] > m.tv[a] / z.tv.nation[a] ? b : a), [who, offer] = OFFERS[z.tv.segments[lead]];
    const teams = m.teams.map(t => z.team_names[t]).join(" and ");
    $("#plan").replaceChildren(el("h3", m.name),
      el("p", `${m.homes.toLocaleString("en-US")} homes. ${m.local ? teams : `Nearest team: ${teams}, ${m.miles.toLocaleString("en-US")} miles`}.`),
      ...list("Show more often", "more", rank), ...list("Show less often", "less", [...rank].reverse()),
      el("p", `1.00x equals ${worth}. Every slot must be filled, so the strongest categories are chosen even when they are below 1.00x. In this market, the plan reaches ${pct(g.gain[i], 1)} more spending than the national mix.`, "small"),
      el("h4", "Recommended ad for the streaming service"), el("p", `“${offer}.” ${pct(m.tv[lead])} of homes ${who}, against ${pct(z.tv.nation[lead])} nationally.`));
    $("#mix-index").textContent = `Against ${worth}`;
    $("#mix-table tbody").replaceChildren();
    for (const c of rank) row($("#mix-table tbody"), [g.categories[c], ...[`$${m.spend[z.categories.indexOf(g.categories[c])].toLocaleString("en-US")}`, `${g.index[i][c].toFixed(2)}x`, pct(g.share[c], 1), pct(g.mix[i][c], 1)].map(text => ({ text, num: 1 }))]);
  };
  shapes.forEach((p, i) => {
    p.addEventListener("click", () => { pick.value = i; show(); });
    p.addEventListener("pointermove", e => {
      const g = z.goals[goal.value], c = g.categories.indexOf(shade.value), box = $("#map").getBoundingClientRect();
      tip.replaceChildren(el("b", c < 0 ? signed(g.gain[i]) : `${ratio(g, i, c).toFixed(1)}x the usual share`), z.markets[i].name);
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
  $("#q-risk").textContent = q.garbage_now ? "Now" : pct(q.garbage_risk);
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
  const index = makeIndex(docs), byId = new Map(docs.map(d => [d.id, d])), list = $("#questions"), asked = [], status = $("#key-status");
  let key = "", history = [], busy; // the key lives in this variable and nowhere else
  for (const [id, name] of Object.entries(MODELS)) $("#model").append(new Option(name, id));
  const say = (text, bad) => { status.textContent = text; status.classList.toggle("bad", !!bad); };
  const link = (d, text) => { const a = el("a", text); a.href = `#${d.at}`; return a; };

  const sources = (list, title) => {
    const ol = el("ol", null, "sources");
    for (const d of list) { const li = el("li"); li.append(link(d, d.title), el("p", d.text)); ol.append(li); }
    return [el("h4", title), ol];
  };
  const lookup = (q, out) => {
    const found = search(index, q, 4);
    out.replaceChildren(...(found.length ? sources(found, "Closest results") : [el("p", "No result matches these words. Try a team, a city, a player, or a topic such as capacity, highlights or rights.")]));
  };
  const show = (r, out) => {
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
    if (r.runs.length) notes.push(el("p", "This answer uses the live models. Ad prices are simulated.", "status"));
    if (!order.length && !r.runs.length) notes.push(el("p", "This answer cites no source. Verify it before use.", "status bad"));
    if (r.unchecked.length) notes.push(el("p", `Not found in the sources: ${r.unchecked.join(", ")}. Verify before use.`, "status bad"));
    if (!r.semantic) notes.push(el("p", "Sources were selected by word search only, because Google's embedding service did not respond.", "status"));
    out.replaceChildren(p, ...notes, ...(order.length ? sources(order, "Sources") : []));
  };

  $("#key-form").addEventListener("submit", async e => {
    e.preventDefault();
    const typed = $("#key").value.trim();
    if (!typed) return say("Enter a key first.", true);
    $("#key").value = "";
    if (!/^[\w.~-]{20,200}$/.test(typed)) return say("This is not a valid Gemini key format. Copy the full key from Google AI Studio.", true);
    $("#use-key").disabled = true;
    say("Checking the key with Google…");
    try {
      await checkKey(typed, $("#model").value);
      key = typed;
      $("#forget").hidden = false;
      $("#ask-button").textContent = "Ask";
      say("Key accepted. It stays in this tab until you reload the page, close it or remove the key.");
    } catch (err) { say(err.message, true); }
    $("#use-key").disabled = false;
  });
  $("#forget").addEventListener("click", () => {
    busy?.abort();
    key = ""; history = [];
    $("#forget").hidden = true;
    $("#ask-button").textContent = "Search";
    for (const row of asked) if (row.written) { row.written = false; row.panel.replaceChildren(); row.open(false); }
    say("Key removed.");
  });

  const answer = async row => {
    if (!key) return lookup(row.q, row.panel);
    busy?.abort();
    const mine = busy = new AbortController();
    $("#ask-button").disabled = true;
    row.panel.replaceChildren(el("p", "Reading the sources…"));
    try {
      const r = await ask({ index, question: row.q, key, model: $("#model").value, engine: priceBreak(engine), history, signal: mine.signal });
      history = r.history;
      show(r, row.panel);
      row.written = true;
    } catch (err) {
      if (err.name === "AbortError") { row.panel.replaceChildren(); return row.open(false); }
      lookup(row.q, row.panel);
      row.panel.prepend(el("p", err instanceof GeminiError ? err.message : "The answer could not be read. Try again.", "status bad"));
    } finally { if (busy === mine) $("#ask-button").disabled = false; }
  };
  // One line per question: the first click answers it, the next one closes it. A written answer is kept, so it costs one request.
  const line = q => {
    const head = el("button", q, "q"), panel = el("div", null, "reply"), row = { q, panel, written: false };
    row.open = yes => { panel.hidden = !yes; head.setAttribute("aria-expanded", yes); };
    row.toggle = () => {
      row.open(panel.hidden);
      if (!panel.hidden && (!panel.hasChildNodes() || (key && !row.written))) answer(row);
    };
    head.type = "button";
    panel.id = `reply-${asked.push(row)}`;
    panel.setAttribute("aria-live", "polite");
    head.setAttribute("aria-controls", panel.id);
    head.addEventListener("click", row.toggle);
    row.open(false);
    row.parts = [head, panel];
    return row;
  };
  for (const q of PROMPTS) list.append(...line(q).parts);
  $("#ask-form").addEventListener("submit", e => {
    e.preventDefault();
    const q = $("#question").value.trim();
    if (!q) return $("#question").focus();
    let row = asked.find(r => r.q === q);
    if (!row) list.prepend(...(row = line(q)).parts);
    $("#question").value = "";
    if (row.panel.hidden) row.toggle();
  });
  $("#question").addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#ask-form").requestSubmit(); } });
}

// ---- Start ----
(async () => {
  const menu = $(".menu"), all = $("#all");
  const show = open => { all.classList.toggle("open", open); menu.setAttribute("aria-expanded", open); };
  menu.addEventListener("click", () => show(!all.classList.contains("open")));
  all.addEventListener("click", () => show(false));
  addEventListener("pointerdown", e => { if (!e.target.closest(".menu, .all")) show(false); });
  addEventListener("keydown", e => { if (e.key === "Escape" && all.classList.contains("open")) { show(false); menu.focus(); } });
  const here = new IntersectionObserver(seen => {
    for (const e of seen) if (e.isIntersecting) for (const a of all.children) a.hash === `#${e.target.id}` ? a.setAttribute("aria-current", "true") : a.removeAttribute("aria-current");
  }, { rootMargin: "-50% 0px" });
  for (const page of document.querySelectorAll("#home, section")) here.observe(page);
  try {
    const [summary, teams, markets, replays, players, upcoming, rights, docs, engine] = await Promise.all(["summary", "teams", "markets", "replays", "players", "upcoming", "rights", "docs", "engine"].map(load));
    $("#quote").addEventListener("submit", e => e.preventDefault());
    $("#quote").addEventListener("input", () => updateDesk(engine));
    updateDesk(engine);
    analyst(docs, engine);
    drawCourt(teams); teamTable(teams); zoneMap(markets, summary.zones); playerTable(players); upcomingTable(upcoming, summary.data.last_game); rightsTables(summary, rights); proofTable(summary); workings(summary); drawSweep(summary.pricing.sweep); drawCalibration(summary.win_prob.calibration);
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
    $("#scope").textContent = `${summary.data.games.toLocaleString("en-US")} NBA games, ${markets.markets.length} US TV markets`;
    // The tables above a linked page have just grown, so go to its start again.
    if (performance.getEntriesByType("navigation")[0]?.type === "navigate") document.getElementById(location.hash.slice(1))?.scrollIntoView({ behavior: "instant" });
    let timer, width = innerWidth;
    addEventListener("resize", () => {
      if (innerWidth === width) return; // a phone's address bar changes only the height
      width = innerWidth;
      clearTimeout(timer);
      timer = setTimeout(() => { drawGame(replays.find(g => g.id === game.value)); drawSweep(summary.pricing.sweep); drawCalibration(summary.win_prob.calibration); }, 150);
    });
  } catch (e) {
    const note = el("p", `The results could not be loaded: ${e.message}. Reload the page to try again.`, "error");
    note.setAttribute("role", "alert");
    document.body.append(note);
  }
  start();
})();
