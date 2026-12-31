// The pricing engine, in the browser. Same maths as bnb/api.py; tests/test_core.py checks that both agree.
const REAL_STEP = 21; // game seconds per real minute
const sigmoid = z => 1 / (1 + Math.exp(-z));
const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);

export const LIMITS = {
  margin: [-70, 70], margin_10_ago: [-70, 70], period: [1, 5], seconds_left: [1, 720], horizon: [5, 10], since_break: [0, 30], timeouts: [0, 8],
};

// XGBoost trees: rows below the split value go left, and the right child sits next to the left one.
function boosted(model, x) {
  const sum = [...model.base], row = x.map(Math.fround);
  for (const t of model.trees) {
    let i = 0;
    while (t.l[i] >= 0) i = t.l[i] + (row[t.f[i]] < Math.fround(t.v[i]) ? 0 : 1);
    sum[t.g] += t.v[i];
  }
  return sum;
}

export function quote(model, state) {
  const s = { horizon: 10, since_break: 4, timeouts: 1, elo_diff: 70, ...state };
  for (const [k, [lo, hi]] of Object.entries(LIMITS))
    if (!Number.isFinite(s[k]) || s[k] < lo || s[k] > hi) throw new RangeError(`${k} must be between ${lo} and ${hi}`);
  const horizon = s.horizon <= 5 ? 5 : 10;
  const left = s.period <= 4 ? s.seconds_left + (4 - s.period) * 720 : s.seconds_left;

  // The last ten minutes, on a straight line between the two scores.
  const margin = [], p = [], swing = [];
  for (let i = 0; i <= 10; i++) {
    const ago = 10 - i, lead = s.margin + (s.margin_10_ago - s.margin) * ago / 10, secs = Math.min(left + ago * REAL_STEP, 2880);
    const x = [lead / Math.sqrt(secs + 1), s.elo_diff * Math.sqrt(secs / 2880), Math.sqrt(secs / 2880)];
    margin.push(lead);
    p.push(sigmoid(model.wp.intercept + x.reduce((t, v, k) => t + v * model.wp.coef[k], 0)));
    swing.push(i ? swing[i - 1] + Math.abs(p[i] - p[i - 1]) : 0);
  }
  const now = p[10], fav = now >= 0.5 ? 1 : -1, certainty = Math.max(now, 1 - now), garbage = certainty >= 0.97, lead = s.margin * fav;
  const risk = garbage ? 1 : sigmoid(boosted(model[`alarm${horizon}`],
    [certainty, left, lead, lead - margin[5] * fav, lead - margin[0] * fav, swing[10], s.elo_diff * fav, s.period > 4 ? 1 : 0])[0]);

  const a = model.attention, decay = a.phi ** (1 / 5), gain = a.beta * (1 - decay) / (1 - a.phi);
  const played = Math.trunc(s.period <= 4 ? (2880 - left) / REAL_STEP : 145), typical = a.typical[Math.min(played, a.typical.length - 1)];
  const attention = swing.reduce((level, v) => decay * level + gain * v, typical);
  const f = model.forecast[horizon];
  const audience = Math.exp([attention - typical - f.level, swing[10], 4 * now * (1 - now), certainty, left / 2880, risk]
    .reduce((t, v, k) => t + v * f.coef[k], f.intercept));
  const price = clamp(audience, 0.5, 2);

  const live = [left, s.period, s.seconds_left, Math.abs(s.margin), s.since_break, s.timeouts, 0, 0];
  const [low, mid, high] = boosted(model.end, live).sort((x, y) => x - y);
  return {
    home_win_prob: now, garbage_now: garbage, garbage_risk: risk, audience_index: audience, price_index: price, cpm: price * model.base_cpm,
    minutes_left: mid, minutes_left_low: Math.max(low - model.widen, 0), minutes_left_high: high + model.widen,
    break_soon: sigmoid(boosted(model.break, live)[0]), fetch_ads: sigmoid(boosted(model.break, live)[0]) >= model.break_alert,
  };
}
