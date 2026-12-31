"""Streaming operations: when the game ends, when the next break starts, which game to show, how to cut the reel,
how much capacity to hold and which games to buy."""
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.linear_model import QuantileRegressor
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bnb.data import LINEAR, NOW, STREAMERS, TEST, TRAIN
from bnb.winprob import wp_features

LIVE_COLS = ["secs_left", "period", "period_left", "gap", "since_break", "timeouts", "national", "playoffs"]
QUANTILES = np.array([0.1, 0.5, 0.9])
SLOT = 150      # minutes in a standard NBA broadcast window
AHEAD = 2       # minutes of warning an ad server needs to fill a break
RANK_COLS = ["volatility", "closeness", "certainty", "secs_left", "gap", "minute", "strength", "overtime"]
CLIPS = 10
BOOST = dict(learning_rate=0.08, max_depth=5, subsample=0.8, min_child_weight=100, n_jobs=8, random_state=0)


def _held(games):
    """The same fifth of games every time, kept back from training to set thresholds and intervals."""
    return pd.util.hash_array(games.to_numpy()) % 5 == 0


def live_features(m, breaks, quarter=720):
    """What a broadcast truck knows each minute. `since_break` and `timeouts` count from the play-by-play."""
    mark = m[["game_id", "wall"]].merge(breaks[["game_id", "wall", "kind"]], on=["game_id", "wall"], how="left").kind
    mark.index = m.index
    last = m.minute.where(mark.notna()).groupby(m.game_id).ffill().fillna(0)
    return pd.DataFrame({
        "secs_left": m.secs_left, "period": m.period.clip(upper=5),
        "period_left": np.where(m.period <= 4, m.secs_left - (4 - m.period) * quarter, m.secs_left),
        "gap": m.margin.abs(), "since_break": m.minute - last,
        "timeouts": (mark == "timeout").groupby([m.game_id, m.period]).cumsum(),
        "national": m.network.str.contains(f"{STREAMERS.pattern}|{LINEAR.pattern}").astype(int),
        "playoffs": (m.season_type == "Playoffs").astype(int)}, index=m.index), mark.notna()


# --- when will the game end ------------------------------------------------------------------------

def minutes_left(m):
    """Real minutes from each live minute to the final whistle."""
    return m.minute.where(~m.live).groupby(m.game_id).transform("min") - m.minute


def fit_end(m, X):
    """Quantiles of the real time left, widened on held-out games until 80% of outcomes fall inside (conformal)."""
    y = minutes_left(m)
    ok = m.live & y.notna()
    X, y, games, season, minute = X[ok][LIVE_COLS], y[ok], m.game_id[ok], m.season[ok], m.minute[ok]
    fit, te = season.between(2021, TRAIN), season == TEST
    cal = fit & _held(games)
    model = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=QUANTILES, n_estimators=150, **BOOST)
    use = fit & ~cal & (minute % 3 == 0)  # neighbouring minutes are near copies
    model.fit(X[use], y[use])
    q = model.predict(X[cal])
    miss = np.maximum(q[:, 0] - y[cal], y[cal] - q[:, 2])
    widen = float(np.quantile(miss, 0.8))

    # Baseline: the usual time left at this point on the game clock.
    key = X.period * 1000 + X.period_left // 30
    usual = y[fit].groupby(key[fit]).median()
    q, base, yt = np.sort(model.predict(X[te]), axis=1), key[te].map(usual).fillna(usual.median()), y[te]
    now = season == NOW
    qn = np.sort(model.predict(X[now]), axis=1)
    inside = lambda q, y: float(((y >= q[:, 0] - widen) & (y <= q[:, 2] + widen)).mean())

    # The next programme: at the start of the fourth quarter, will this game run past its slot?
    first = (X[te].period == 4).to_numpy() & ~pd.Series((X[te].period == 4).to_numpy()).groupby(games[te].to_numpy()).cumsum().gt(1).to_numpy()
    over = (minute[te] + yt)[first] > SLOT
    flag = {"model": (minute[te] + q[:, 1])[first] > SLOT, "usual time": (minute[te] + base)[first] > SLOT}
    return model, widen, {
        "mae": float((yt - q[:, 1]).abs().mean()), "mae_usual": float((yt - base).abs().mean()),
        "coverage": inside(q, yt), "coverage_now": inside(qn, y[now]), "mae_now": float((y[now] - qn[:, 1]).abs().mean()),
        "width_q4": float((q[:, 2] - q[:, 0])[first].mean() + 2 * widen), "overrun_rate": float(over.mean()), "games": int(first.sum()),
        "overrun": {k: {"recall": float((f & over).sum() / over.sum()), "precision": float((f & over).sum() / max(f.sum(), 1))}
                    for k, f in flag.items()}}


# --- when will the next break start ----------------------------------------------------------------

def fit_break(m, X, at_break):
    """P(a commercial break starts in the next two minutes), so ads can be decided before they are needed."""
    by = at_break.astype(int).groupby(m.game_id)
    y = (by.shift(-1).fillna(0) + by.shift(-2).fillna(0) > 0).astype(int)
    ok = m.live & (X.since_break >= 3)  # shorter than that and the last break is still on air
    X, y, games, season = X[ok][LIVE_COLS], y[ok], m.game_id[ok], m.season[ok]
    fit, te, now = season.between(2021, TRAIN), season == TEST, season == NOW
    cal = fit & _held(games)
    model = xgb.XGBClassifier(n_estimators=150, eval_metric="logloss", **BOOST).fit(X[fit & ~cal], y[fit & ~cal])
    clock = X.period.astype(int) * 100 + (X.period_left // 30).astype(int)
    rate = y[fit].groupby(clock[fit]).mean()
    p, base, yt = model.predict_proba(X[te])[:, 1], clock[te].map(rate).fillna(y[fit].mean()).to_numpy(), y[te].to_numpy()

    # Alert level: catch 80% of breaks on held-out games.
    pc = model.predict_proba(X[cal])[:, 1]
    level = float(np.quantile(pc[y[cal] == 1], 0.2))
    level_base = float(np.quantile(clock[cal].map(rate).to_numpy()[y[cal] == 1], 0.2))
    call = lambda s, lv: {"caught": float((s >= lv)[yt == 1].mean()), "right": float(yt[s >= lv].mean())}
    return model, level, {
        "base_rate": float(yt.mean()), "minutes": len(yt), "alert": call(p, level), "alert_clock": call(base, level_base),
        "scores": {k: {"pr_auc": average_precision_score(yt, v), "roc_auc": roc_auc_score(yt, v), "brier": brier_score_loss(yt, v)}
                   for k, v in {"model": p, "clock only": base}.items()},
        "now": {"pr_auc": average_precision_score(y[now], model.predict_proba(X[now])[:, 1]), "base_rate": float(y[now].mean())}}


# --- which live game to put on the main screen -----------------------------------------------------

def switch_rows(m, every):
    """Every live game at each decision minute with at least two on. `gain` is the swing in the next ten minutes."""
    moved = m.groupby("game_id").p.diff().abs().fillna(0).groupby(m.game_id).cumsum()
    by = moved.groupby(m.game_id)
    # A game that ends inside the window counts up to its last play.
    r = m.assign(gain=by.shift(-10).fillna(by.transform("last")) - moved, gap=m.margin.abs(), strength=-m.elo_diff.abs(),
                 overtime=(m.period > 4).astype(int))
    r = r[m.live & (r.wall % every == 0)]
    r = r[r.groupby("wall").game_id.transform("size") >= 2]
    return r.sort_values(["wall", "game_id"])


def fit_switch(m):
    """LambdaMART: learns the order of games by the drama still to come."""
    tr, te = switch_rows(m[m.season.between(2021, TRAIN)], 5), switch_rows(m[m.season == TEST], 10)
    grade = np.digitize(tr.gain, tr.gain.quantile([0.5, 0.7, 0.85, 0.95]))
    model = xgb.XGBRanker(objective="rank:ndcg", n_estimators=150, **{**BOOST, "min_child_weight": 1})
    model.fit(tr[RANK_COLS], grade, qid=pd.factorize(tr.wall)[0])
    picks = {"model": model.predict(te[RANK_COLS]), "closest score": -te.gap, "most even chances": te.closeness,
             "most exciting so far": te.volatility,
             # What a producer does by hand: the latest game within six points, or the closest one if there is none.
             "latest close game": np.where(te.gap <= 6, 1e4 - te.secs_left, -te.gap), "random": pd.Series(np.random.default_rng(0).random(len(te)), te.index)}
    got = {k: te.assign(s=np.asarray(s)).sort_values(["wall", "s"]).groupby("wall").gain.last() for k, s in picks.items()}
    best, night = te.groupby("wall").gain.max(), te.groupby("wall").game_date.first()
    per = pd.DataFrame({**got, "best": best}).groupby(night).sum().to_numpy()
    cols = [*picks, "best"]
    draw = per[np.random.default_rng(0).integers(0, len(per), (1000, len(per)))].sum(axis=1)
    rival = max(list(picks)[1:], key=lambda k: got[k].sum())
    d = (draw[:, 0] - draw[:, cols.index(rival)]) / draw[:, -1]
    return model, {"decisions": len(best), "nights": int(night.nunique()), "games_on": float(te.groupby("wall").size().mean()),
                   "captured": {k: float(v.sum() / best.sum()) for k, v in got.items()}, "best_rule": rival,
                   "gain_ci": [float(v) for v in np.percentile(d, [2.5, 97.5])]}


# --- which plays make the reel ---------------------------------------------------------------------

def key_plays(events, games, wp):
    """How far every scoring play moved the home team's win probability."""
    e = events.merge(games[["game_id", "elo_diff", "season", "home", "away", "home_id"]], on="game_id")
    before = e.groupby("game_id").margin.shift(1).fillna(0)
    after = wp.predict_proba(wp_features(e))[:, 1]
    e["shift"] = after - wp.predict_proba(wp_features(e.assign(margin=before)))[:, 1]
    e = e[e.scored & (e.margin != before)]
    return e.assign(player=e.text.str.extract(r"^(.+?) makes ")[0], size=e["shift"].abs(),
                    team=np.where(e.team_id == e.home_id, e.home, e.away)).dropna(subset=["player"])


def reel_score(plays):
    """Share of a game's scoring drama that ten clips hold, by how the clips are picked."""
    p = plays.assign(late=plays.groupby("game_id").cumcount(), rand=np.random.default_rng(0).random(len(plays)))
    total = p.groupby("game_id")["size"].sum()
    share = lambda by: float((p.sort_values(by).groupby("game_id").tail(CLIPS).groupby("game_id")["size"].sum() / total).mean())
    return {"games": len(total), "plays_per_game": float(len(p) / len(total)), "by swing": share("size"),
            "last ten baskets": share("late"), "ten random baskets": share("rand"), "biggest shots": share(["value", "rand"])}


# --- how much capacity tonight needs ---------------------------------------------------------------

def nights(games, views, pages):
    """One row per game night. `load` is league-wide attention that night over its own recent median, in logs."""
    v = views[[pages[t] for t in pages]].sort_index()
    total = v.sum(axis=1)
    two, base = np.log(total + total.shift(-1)), np.log(2 * total.rolling(28).median().shift(1))
    usual = v.rolling(28).median().shift(1)
    g = games[games.game_date.isin(v.index)]
    rows = []
    for d, n in g.groupby("game_date"):
        on = [pages[t] for t in pd.concat([n.home, n.away])]
        rows.append({"date": d, "season": n.season.iloc[0], "load": two[d] - base[d], "games": len(n),
                     "pull": np.log(usual.loc[d, on].sum() / usual.loc[d].sum()), "best_pair": np.log(max(
                         usual.at[d, pages[a]] + usual.at[d, pages[b]] for a, b in zip(n.home, n.away)) / usual.loc[d].sum()),
                     "national": n.network.str.contains(f"{STREAMERS.pattern}|{LINEAR.pattern}").sum(),
                     "playoffs": int((n.season_type == "Playoffs").any()), "weekend": int(d.dayofweek >= 5),
                     "opening": int((n.season_type == "Regular Season").all() and d.month == 10), "christmas": int((d.month, d.day) == (12, 25)),
                     "finals": int(d.month == 6), "yesterday": np.log(2 * total.shift(1)[d]) - base[d],
                     "last_week": two.shift(7)[d] - base[d]})
    return pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)


LOAD_COLS = ["games", "pull", "best_pair", "national", "playoffs", "weekend", "opening", "christmas", "finals", "yesterday", "last_week"]


def fit_load(n, level=0.95):
    """Capacity that should hold 19 nights in 20. A linear quantile model: under 1,200 nights cannot feed much more."""
    d = n.dropna().reset_index(drop=True)
    tr, te, now = d.season <= TRAIN, d.season == TEST, d.season == NOW
    model = make_pipeline(StandardScaler(), QuantileRegressor(quantile=level, alpha=0.001)).fit(d.loc[tr, LOAD_COLS], d["load"][tr])
    plans = {"model": pd.Series(model.predict(d[LOAD_COLS]), d.index),
             "one headroom for all": pd.Series(d["load"][tr].quantile(level), d.index),
             "last 28 nights": d["load"].shift(1).rolling(28).quantile(level)}

    def grade(plan, rows):
        gap = d["load"][rows] - plan[rows]
        return {"over": float((gap > 0).mean()), "spare": float(np.exp(-gap[gap <= 0]).mean() - 1),
                "cost": float(np.maximum(level * gap, (level - 1) * gap).mean())}
    return model, {"nights": int(te.sum()), "level": level, "plans": {k: grade(p, te) for k, p in plans.items()},
                   "now": {k: grade(p, now) for k, p in plans.items()},
                   "weights": dict(zip(LOAD_COLS, model[-1].coef_.round(4).tolist()))}


# --- which games to buy before the season starts ---------------------------------------------------

RIGHTS_COLS = ["views_hi", "views_lo", "elo_hi", "elo_lo", "weekend", "christmas", "opening", "month"]


def rights_rows(games, views, pages):
    """Regular-season games with what is known in August, and the attention both teams then drew."""
    g = games[games.season_type == "Regular Season"].copy()
    v = np.log(views + 1)
    year = v.groupby(v.index.year + (v.index.month >= 8) - 1).mean()  # August to July, named by the starting year
    known = lambda t, s: year.at[s - 1, pages[t]] if s - 1 in year.index else np.nan
    start = pd.concat([g[["season", "home", "elo_home"]].set_axis(["s", "t", "e"], axis=1),
                       g[["season", "away", "elo_away"]].set_axis(["s", "t", "e"], axis=1)]).sort_index(kind="stable")
    start = start.groupby(["s", "t"]).e.first()  # the rating before a team's first game
    a = np.array([[known(r.home, r.season), known(r.away, r.season), start[r.season, r.home], start[r.season, r.away]] for r in g.itertuples()])
    g["views_hi"], g["views_lo"] = a[:, :2].max(axis=1), a[:, :2].min(axis=1)
    g["elo_hi"], g["elo_lo"] = a[:, 2:].max(axis=1), a[:, 2:].min(axis=1)
    d = g.game_date
    g["weekend"], g["month"] = (d.dt.dayofweek >= 5).astype(int), (d.dt.month - 10) % 12
    g["christmas"], g["opening"] = ((d.dt.month == 12) & (d.dt.day == 25)).astype(int), (d.dt.month == 10).astype(int)
    two = views + views.shift(-1)
    g["drawn"] = [two.at[r.game_date, pages[r.home]] + two.at[r.game_date, pages[r.away]] if r.game_date in two.index else np.nan
                  for r in g.itertuples()]
    return g


def choose(g, score, n, per_team, per_night=2):
    """The best `n` games with a cap per team and per night. Integer programme."""
    teams = np.array([[t in (h, a) for h, a in zip(g.home, g.away)] for t in sorted(set(g.home))], float)
    nights = pd.get_dummies(g.game_date).to_numpy(float).T
    A = np.vstack([np.ones(len(g)), teams, nights])
    cap = np.r_[n, np.full(len(teams), per_team), np.full(len(nights), per_night)]
    res = milp(-np.asarray(score, float), constraints=LinearConstraint(A, np.r_[n, np.zeros(len(cap) - 1)], cap),
               integrality=np.ones(len(g)), bounds=Bounds(0, 1), options={"time_limit": 20, "mip_rel_gap": 0.001})
    if res.x is None:
        raise RuntimeError(f"rights package failed: {res.message}")
    return res.x.round().astype(bool)


def fit_rights(g):
    """Attention forecast from last season's facts, then a package the size of the real streaming-only one."""
    d = g.dropna(subset=RIGHTS_COLS)
    tr, te = d[(d.season <= TRAIN) & d.drawn.notna()], d[(d.season == TEST) & d.drawn.notna()]
    te = te[~te.network.str.contains(LINEAR)]  # broadcast and cable pick first, so a streamer buys from what is left
    model = xgb.XGBRegressor(n_estimators=200, **{**BOOST, "max_depth": 3, "min_child_weight": 30})
    model.fit(tr[RIGHTS_COLS], np.log(tr.drawn))
    pred = np.exp(model.predict(te[RIGHTS_COLS]))
    real = te.network.str.contains(STREAMERS).to_numpy()
    n = int(real.sum())
    per_team = int(pd.concat([te.home[real], te.away[real]]).value_counts().max())
    rng = np.random.default_rng(0)
    packs = {"model": choose(te, pred, n, per_team), "best teams": choose(te, te.elo_hi + te.elo_lo, n, per_team),
             "perfect hindsight": choose(te, te.drawn, n, per_team)}
    mean = float(te.drawn.mean())
    return model, {"games": n, "per_team": per_team, "pool": len(te),
                   "drawn": {**{k: float(te.drawn[p].mean() / mean) for k, p in packs.items()}, "actual streaming-only games": float(te.drawn[real].mean() / mean),
                             "random games": float(np.mean([te.drawn.to_numpy()[rng.choice(len(te), n, False)].mean() for _ in range(200)]) / mean)},
                   "corr": float(np.corrcoef(np.log(te.drawn), np.log(pred))[0, 1])}
