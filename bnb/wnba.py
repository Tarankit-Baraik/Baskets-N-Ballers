"""Transfer check: do models trained on the NBA work on WNBA games they have never seen?"""
from sklearn.metrics import average_precision_score, log_loss

from bnb import data, streaming, winprob


def run(wp, alarm, breaker):
    """No refitting. The WNBA plays 10-minute quarters, which the models only meet through the clock."""
    games, events = data.load_games("wnba"), data.load_events("wnba")
    m = winprob.add_excitement(data.minute_panel(events, games), wp)
    m = m[m.season > m.season.min()].reset_index(drop=True)  # ratings need a season to settle
    live = m[m.live]
    X, y = winprob.alarm_rows(m, 10)
    F, at_break = streaming.live_features(m, data.ad_breaks(events), data.QUARTER["wnba"])
    by = at_break.astype(int).groupby(m.game_id)
    due = (by.shift(-1).fillna(0) + by.shift(-2).fillna(0) > 0).astype(int)
    ok = m.live & (F.since_break >= 3)
    elo = 1 / (1 + 10 ** (-live.elo_diff / 400))
    return {"games": int(m.game_id.nunique()), "last_game": str(m.game_date.max().date()),
            "win_prob": {"log_loss": log_loss(live.home_win, live.p), "elo_only": log_loss(live.home_win, elo),
                         "ece": winprob.calibration(live.home_win, live.p)[1]},
            "alarm": {"pr_auc": average_precision_score(y, alarm.predict_proba(X)[:, 1]),
                      "win_prob_only": average_precision_score(y, X.certainty), "base_rate": float(y.mean())},
            "breaks": {"pr_auc": average_precision_score(due[ok], breaker.predict_proba(F[ok][streaming.LIVE_COLS])[:, 1]),
                       "base_rate": float(due[ok].mean())}}
