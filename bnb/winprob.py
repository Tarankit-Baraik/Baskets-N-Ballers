"""Win probability, excitement and the garbage-time early warning."""
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, precision_recall_curve, roc_auc_score

from bnb.data import NOW, TEST, TRAIN

GARBAGE = 0.97  # one side is at least this likely to win: the result is no longer in doubt
STICKY = 0.90   # a collapse counts as final when certainty never drops below this again
HORIZONS = (5, 10)
XGB = dict(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
           min_child_weight=50, reg_lambda=5, n_jobs=8, random_state=0, eval_metric="logloss",
           early_stopping_rounds=30)


# --- win probability -------------------------------------------------------------------------------

def wp_features(m):
    left = m.secs_left.clip(lower=0)
    return pd.DataFrame({
        # A lead's worth grows as 1/sqrt(time left); pre-game strength and home edge fade as sqrt(time left).
        "margin_scaled": m.margin / np.sqrt(left + 1),
        "elo_scaled": m.elo_diff * np.sqrt(left / 2880),
        "home_scaled": np.sqrt(left / 2880),
    }, index=m.index)


def calibration(y, p, bins=10):
    """Predicted vs observed rate per bin, and the size-weighted gap (ECE)."""
    b = np.minimum((np.asarray(p) * bins).astype(int), bins - 1)
    t = pd.DataFrame({"b": b, "p": p, "y": np.asarray(y)}).groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    return t, float((t.n * (t.p - t.y).abs()).sum() / t.n.sum())


def fit_wp(m):
    """Compare on the last training season, refit the winner on all of them, report on the held-out season.

    Logistic regression ships: boosting with the same inputs plus raw margin and clock is no better.
    """
    live = m[m.live]
    X, y = wp_features(live), live.home_win
    raw = X.assign(margin=live.margin, secs_left=live.secs_left, overtime=(live.period > 4).astype(int))
    # 2018-19 is left out: every rating starts equal there and needs a season to settle.
    tr, va, te = live.season.between(2019, TRAIN - 1), (live.season == TRAIN), (live.season == TEST)

    def logit(rows):
        return LogisticRegression(C=1e3, max_iter=1000).fit(X[rows], y[rows])

    # Win probability must never fall when the lead or the team strength rises.
    gbm = xgb.XGBClassifier(**XGB, monotone_constraints=(1, 1, 0, 1, 0, 0))
    gbm.fit(raw[tr], y[tr], eval_set=[(raw[va], y[va])], verbose=False)
    model = logit(tr | va)
    elo = 1 / (1 + 10 ** (-live.elo_diff / 400))
    val = {"logistic": logit(tr).predict_proba(X[va])[:, 1], "boosting": gbm.predict_proba(raw[va])[:, 1],
           "elo only": elo[va]}
    test = {"logistic": model.predict_proba(X[te])[:, 1], "boosting": gbm.predict_proba(raw[te])[:, 1],
            "elo only": elo[te]}
    table = {k: {"val_log_loss": log_loss(y[va], val[k]), "test_log_loss": log_loss(y[te], test[k]),
                 "test_brier": brier_score_loss(y[te], test[k]), "test_ece": calibration(y[te], test[k])[1]}
             for k in val}
    curve = calibration(y[te], test["logistic"])[0].reset_index(drop=True)
    now = live.season == NOW
    p = model.predict_proba(X[now])[:, 1]
    return model, {"models": table, "calibration": curve.round(4).to_dict("list"), "test_minutes": int(te.sum()),
                   "now": {"games": int(live.game_id[now].nunique()), "log_loss": log_loss(y[now], p), "ece": calibration(y[now], p)[1]}}


def add_excitement(m, wp_model):
    """Adds p, certainty, closeness, volatility and the garbage flag to the minute panel."""
    m = m.copy()
    m["p"] = wp_model.predict_proba(wp_features(m))[:, 1]
    m.loc[~m.live, "p"] = m.home_win[~m.live].astype(float)
    m["certainty"] = np.maximum(m.p, 1 - m.p)
    m["closeness"] = 4 * m.p * (1 - m.p)
    step = m.groupby("game_id").p.diff().abs().fillna(0)
    m["volatility"] = step.groupby(m.game_id).rolling(10, min_periods=1).sum().droplevel(0)
    m["garbage"] = (m.certainty >= GARBAGE) & m.live
    return m


# --- garbage-time alarm ----------------------------------------------------------------------------

def alarm_features(m):
    fav = np.where(m.p >= 0.5, 1, -1)
    lead = m.margin * fav  # seen from the current favourite
    by_game = m.groupby("game_id").margin
    return pd.DataFrame({
        "certainty": m.certainty,
        "secs_left": m.secs_left,
        "lead": lead,
        "lead_chg5": lead - by_game.shift(5).fillna(0) * fav,
        "lead_chg10": lead - by_game.shift(10).fillna(0) * fav,
        "volatility": m.volatility,
        "fav_elo": m.elo_diff * fav,
        "overtime": (m.period > 4).astype(int),
    }, index=m.index)


def alarm_rows(m, horizon):
    """Features and label for every live minute that is not garbage time yet and has a live minute `horizon` later."""
    later = m.groupby("game_id")[["garbage", "live"]].shift(-horizon)
    ask = m.live & ~m.garbage & (later.live == True)  # noqa: E712 - NaN past the final whistle must be False
    return alarm_features(m)[ask], later.garbage[ask].astype(int)


def onset(m):
    """First minute of the final garbage stretch per game; games that stay open to the end are absent."""
    doubt = m[(m.certainty < STICKY) & m.live].groupby("game_id").minute.max()
    g = m[m.garbage]
    g = g[g.minute > g.game_id.map(doubt).fillna(-1)]
    return g.groupby("game_id").minute.min()


def _gain_ci(y, a, b, games, reps=100):
    """95% interval for PR-AUC(a) - PR-AUC(b), resampling whole games."""
    rng = np.random.default_rng(0)
    codes, uniq = pd.factorize(games)
    rows = pd.Series(np.arange(len(codes))).groupby(codes).apply(np.array).to_numpy()
    d = []
    for _ in range(reps):
        i = np.concatenate(rows[rng.integers(0, len(uniq), len(uniq))])
        d.append(average_precision_score(y[i], a[i]) - average_precision_score(y[i], b[i]))
    return [float(v) for v in np.percentile(d, [2.5, 97.5])]


def fit_alarm(m, horizon):
    """P(the game is in garbage time `horizon` minutes from now), asked only while it still is not.

    Trained on 2021-22 to 2024-25 and tested on 2025-26. The win-probability model saw the training results,
    but with four coefficients over thousands of games it cannot memorise any of them.
    """
    X, y = alarm_rows(m, horizon)
    season, games = m.season[X.index], m.game_id[X.index]
    train, test, now = season.between(2021, TRAIN), season == TEST, season == NOW
    held = pd.util.hash_array(games.to_numpy()) % 5 == 0  # whole games kept back for early stopping and the threshold
    tr, va = train & ~held, train & held

    def base(F):
        c = F.certainty.clip(0.5, 0.9999)
        return np.column_stack([np.log(c / (1 - c)), F.secs_left / 2880])

    wp_only = LogisticRegression(max_iter=1000).fit(base(X[tr])[:, :1], y[tr])
    wp_clock = LogisticRegression(max_iter=1000).fit(base(X[tr]), y[tr])
    gbm = xgb.XGBClassifier(**XGB).fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)

    prec, _, thr = precision_recall_curve(y[va], gbm.predict_proba(X[va])[:, 1])
    good = np.where(prec[:-1] >= 0.6)[0]
    threshold = float(thr[good[0]]) if len(good) else 0.5

    yt = y[test].to_numpy()
    p = {"model": gbm.predict_proba(X[test])[:, 1],
         "win prob only": wp_only.predict_proba(base(X[test])[:, :1])[:, 1],
         "win prob + clock": wp_clock.predict_proba(base(X[test]))[:, 1]}
    fired = p["model"] >= threshold
    metrics = {
        "base_rate": float(yt.mean()), "threshold": threshold,
        "scores": {k: {"pr_auc": average_precision_score(yt, v), "roc_auc": roc_auc_score(yt, v),
                       "brier": brier_score_loss(yt, v)} for k, v in p.items()},
        "precision": float(yt[fired].mean()), "recall": float(yt[fired].sum() / yt.sum()),
        "gain_ci": _gain_ci(yt, p["model"], p["win prob + clock"], games[test].to_numpy()),
        "importance": {k: round(float(v), 3) for k, v in zip(X.columns, gbm.feature_importances_)},
        "now": {"pr_auc": average_precision_score(y[now], gbm.predict_proba(X[now])[:, 1]), "base_rate": float(y[now].mean())}}

    # A collapse is only worth a warning when at least 3 minutes of game clock are left to sell.
    played = m[m.season == TEST]
    on = onset(played)
    state = played.set_index(["game_id", "minute"])
    at = state.loc[list(on.items())]
    on = on[((at.period < 4) | (at.secs_left >= 180)).to_numpy()]
    alarms = m.loc[X.index[test][fired], ["game_id", "minute"]]
    gap = alarms.game_id.map(on) - alarms.minute
    lead = gap[gap.between(5, 20)].groupby(alarms.game_id).max()
    metrics |= {"horizon": horizon, "collapse_games": len(on), "warned_5min": len(lead) / len(on),
                "median_lead_min": float(lead.median())}
    return gbm, metrics


def add_alarm(m, models):
    """Adds risk5 and risk10: 1 once garbage time has started, 0 after the final whistle."""
    X = alarm_features(m)
    for h, model in models.items():
        r = model.predict_proba(X)[:, 1]
        m[f"risk{h}"] = np.where(m.garbage, 1.0, np.where(m.live, r, 0.0))
    return m
