"""City demand before tip-off and player sponsorship momentum, both from daily pageviews."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bnb.data import TEAM_CITY

ALPHAS = np.logspace(-2, 4, 13)


def _wide(daily, start, end):
    return (daily.pivot_table(index="date", columns="title", values="views")
            .reindex(pd.date_range(start, end)).fillna(0) + 1)


def matchups(games, daily, team_pages):
    """One row per team and game. `lift` is attention over normal, the other columns are known before tip-off.

    lift: log of views on game day and the day after (an evening game ends on the next UTC day) over the
    team's median day in the previous four weeks.
    """
    v = _wide(daily, daily.date.min(), daily.date.max())
    two, base = np.log(v.rolling(2).sum().shift(-1)), np.log(2 * v.rolling(28).median().shift(1))
    buzz = np.log(2 * v.rolling(3).mean().shift(1)) - base  # the three days before game day, never game day itself
    rows = []
    for r in games[games.game_date.isin(v.index)].itertuples():
        for us, them, at_home in ((r.home, r.away, 1), (r.away, r.home, 0)):
            ours, theirs, d = team_pages[us][0], team_pages[them][0], r.game_date
            elo_us, elo_them = (r.elo_home, r.elo_away) if at_home else (r.elo_away, r.elo_home)
            rows.append({
                "game_id": r.game_id, "date": d, "season": r.season, "team": us, "opponent": them,
                "lift": two.at[d, ours] - base.at[d, ours], "opp_pull": base.at[d, theirs] - base.at[d, ours],
                "buzz": buzz.at[d, ours], "opp_buzz": buzz.at[d, theirs], "opp_elo": elo_them, "own_elo": elo_us,
                "even": -abs(r.elo_diff), "home": at_home, "playoffs": int(r.season_type == "Playoffs"),
                "weekend": int(d.dayofweek >= 4), "opener": int(d.month == 10),
                "holiday": int((d.month, d.day) == (12, 25)), "won": int((r.final_margin > 0) == bool(at_home))})
    d = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).dropna().sort_values(["team", "date"])
    d["rest"] = d.groupby("team").date.diff().dt.days.clip(upper=7).fillna(7)
    return d.reset_index(drop=True)


def _within_ols(d, cols):
    """Regression inside each team-season, standard errors clustered by game."""
    key = d.team + d.season.astype(str)
    X = (d[cols] - d[cols].groupby(key).transform("mean")).to_numpy(float)
    y = (d.lift - d.lift.groupby(key).transform("mean")).to_numpy()
    bread = np.linalg.pinv(X.T @ X)
    b = bread @ X.T @ y
    s = pd.DataFrame(X * (y - X @ b)[:, None]).groupby(d.game_id.to_numpy()).sum().to_numpy()
    return dict(zip(cols, b)), dict(zip(cols, np.sqrt(np.diag(bread @ s.T @ s @ bread))))


def excitement_elasticity(d, m):
    """How much more attention a team gets when its game was exciting, compared with its own other games."""
    live = m[m.live].groupby("game_id")
    game = pd.DataFrame({"swing": m.groupby("game_id").p.agg(lambda s: s.diff().abs().sum()),
                         "closeness": live.closeness.mean(), "garbage": live.garbage.mean()})
    d = d.merge(game, left_on="game_id", right_index=True)
    known = ["buzz", "opp_buzz", "opp_pull", "opp_elo", "own_elo", "even", "home", "playoffs", "rest"]
    out = {}
    for name in ("swing", "closeness", "garbage"):
        b, se = _within_ols(d, known + ["won", name])
        lo, hi = d[name].quantile([0.1, 0.9])
        out[name] = {"effect": b[name], "se": se[name], "t": b[name] / se[name],
                     "p10_to_p90": float(np.exp(b[name] * (hi - lo)) - 1)}
    out["won"] = {"effect": b["won"], "se": se["won"], "t": b["won"] / se["won"]}
    return {"team_games": len(d), "games": int(d.game_id.nunique()), "effects": out}


def city_demand(d):
    """Attention lift predicted before tip-off: fitted on all 30 teams to 2021-22, tested on the five cities."""
    cols = ["opp_pull", "opp_elo", "own_elo", "even", "home", "playoffs", "weekend", "opener", "holiday", "rest",
            "buzz", "opp_buzz"]
    d = d.assign(city=d.team.map(TEAM_CITY))
    tr = d.season <= 2021
    model = make_pipeline(StandardScaler(), RidgeCV(ALPHAS)).fit(d.loc[tr, cols], d.lift[tr])
    d["predicted"] = model.predict(d[cols])
    t = d[(d.season == 2022) & d.city.notna()]
    baseline = t.city.map(d[tr].groupby("city").lift.mean())
    top = t.predicted >= t.groupby("city").predicted.transform(lambda s: s.quantile(0.8))
    metrics = {
        "test_games": len(t), "mae_model": float((t.lift - t.predicted).abs().mean()),
        "mae_city_average": float((t.lift - baseline).abs().mean()),
        "rank_corr": float(spearmanr(t.lift, t.predicted)[0]),
        "premium_lift": float(np.exp(t.lift[top].mean() - t.lift[~top].mean()) - 1),
        "weights": dict(zip(cols, model[-1].coef_.round(4).tolist()))}
    return t, metrics


def player_momentum(games, points, daily, player_pages, horizon=14):
    """Forecast each focal-team player's average daily views for the next two weeks, after every game."""
    v = _wide(daily, daily.date.min(), daily.date.max())
    p = points.merge(games[["game_id", "game_date", "season"]], on="game_id")
    p = p[p.team.isin(TEAM_CITY) & p.player.map(player_pages).isin(v.columns)].sort_values(["player", "game_date"])
    by = p.groupby("player").pts
    p["ppg"] = by.transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())
    p["surprise"] = p.pts - p.ppg
    p = p.dropna(subset=["ppg"]).copy()
    logv = np.log(v)
    # Features stop two days after the game, the target starts on the third.
    spans = {"d3": logv.rolling(3).mean().shift(-2), "d14": logv.rolling(14).mean().shift(-2),
             "d56": logv.rolling(56).mean().shift(-2), "next": logv.rolling(horizon).mean().shift(-2 - horizon)}
    page = p.player.map(player_pages)
    for name, frame in spans.items():
        p[name] = [frame.at[d, t] for d, t in zip(p.game_date, page)]
    p = p.dropna().copy()
    p["heat"], p["trend"] = p.d3 - p.d14, p.d14 - p.d56
    cols = ["d14", "heat", "trend", "surprise", "ppg"]
    tr, te = p.season <= 2021, p.season == 2022
    model = make_pipeline(StandardScaler(), RidgeCV(ALPHAS)).fit(p.loc[tr, cols], (p.next - p.d14)[tr])
    p["predicted"] = p.d14 + model.predict(p[cols])
    t = p[te]
    metrics = {"test_rows": len(t), "players": int(t.player.nunique()),
               "mae_model": float((t.next - t.predicted).abs().mean()),
               "mae_last_two_weeks": float((t.next - t.d14).abs().mean()),
               "rank_corr_model": float(spearmanr(t.next - t.d14, t.predicted - t.d14)[0]),
               "weights": dict(zip(cols, model[-1].coef_.round(4).tolist()))}
    latest = t.groupby("player").tail(1).copy()
    # Undervalued: more attention expected than players who score the same usually get.
    fit = np.polyfit(np.log(latest.ppg.clip(lower=1)), latest.predicted, 1)
    latest["value_gap"] = latest.predicted - np.polyval(fit, np.log(latest.ppg.clip(lower=1)))
    return latest, metrics
