"""State-space attention surrogate fitted to hourly pageviews.

Latent log attention moves every 5 minutes, pageviews are only known per hour:

    a[t] = phi * a[t-1] + beta . x[t] + eta[t]          5-minute state
    y[h] = game + hour[h] + mean(a[t], t in h) + eps[h]    hourly observation

Every game shares the same 9-hour window, so the likelihood has one 8x8 covariance and beta has a closed form.
That gives the same answer as a Kalman filter with a cumulator state, with only phi and the noise ratio searched.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from bnb.data import TRAIN
from bnb.wiki import load_hours

BIN = 5                      # minutes per state step
HOURS = 9                    # window: 22:00 to 06:59 UTC
STEPS = HOURS * 60 // BIN
TIMING = ["live", "elapsed", "post"]
# Chosen on other data: over 4,457 games of daily views, win-probability swing is the strongest driver and
# closeness and garbage time add nothing beyond it (see markets.excitement_elasticity).
STATE = ["volatility"]
COLS = TIMING + STATE

AGG = np.kron(np.eye(HOURS), np.ones(60 // BIN) / (60 // BIN))            # 5-minute states to hourly means
DIFF = np.hstack([-np.ones((HOURS - 1, 1)), np.eye(HOURS - 1)])           # each hour minus the pre-game hour
HOUR_FX = DIFF[:, 1:]


def game_inputs(m):
    """Array games x steps x COLS of game state on the fixed UTC window. Games outside the window are dropped."""
    opens = m.game_date.dt.tz_localize("UTC") + pd.Timedelta(hours=22)
    at = (m.utc - opens).dt.total_seconds() / 60
    inside = at.groupby(m.game_id).agg(["min", "max"])
    keep = inside[(inside["min"] >= 60) & (inside["max"] < HOURS * 60)].index  # needs a full pre-game hour
    m = m.assign(step=(at // BIN).astype(int))[m.game_id.isin(keep)]
    live = m.live.astype(float)
    f = pd.DataFrame({"game_id": m.game_id, "step": m.step, "live": live, "elapsed": live * m.minute / 60,
                      "post": 0.0, "volatility": live * m.volatility})
    f = f.groupby(["game_id", "step"])[COLS].mean()
    x = f.reindex(pd.MultiIndex.from_product([keep, range(STEPS)], names=["game_id", "step"]))
    end = m.groupby("game_id").step.max().reindex(keep).to_numpy()
    x = np.nan_to_num(x.to_numpy().reshape(len(keep), STEPS, len(COLS)))
    x[:, :, COLS.index("post")] = np.arange(STEPS)[None, :] > end[:, None]
    return list(keep), x


def season_page(team_page, season):
    """Title of the article about one team's season, such as 2025–26_Chicago_Bulls_season."""
    return f"{season}–{(season + 1) % 100:02d}_{team_page}_season"


def game_views(m, titles, points):
    """Log share of English Wikipedia views going to both teams and everyone who scored: games x hours."""
    h = load_hours()
    table = h.pivot_table(index="ts", columns="title", values="views", fill_value=0)
    total = h.groupby("ts").total.first()
    scorers = points.groupby("game_id").player.apply(set)
    ids, rows = [], []
    for g in m.drop_duplicates("game_id").itertuples():
        ts = pd.date_range(g.game_date + pd.Timedelta(hours=22), periods=HOURS, freq="h", tz="UTC")
        if not ts.isin(table.index).all():
            continue
        teams = titles["teams"][g.home], titles["teams"][g.away]
        pages = [*teams, *(season_page(t, g.season) for t in teams)]
        pages += [titles["players"][p] for p in scorers.get(g.game_id, ()) if p in titles["players"]]
        cols = table.columns.intersection(pages)
        rows.append(np.log((table.loc[ts, cols].sum(axis=1) + 1) / total.loc[ts]).to_numpy())
        ids.append(g.game_id)
    return ids, np.array(rows)


def carry(x, phi):
    """Runs the state equation without noise: x[t] + phi * x[t-1] + ... along axis 1."""
    out = np.empty_like(x)
    acc = np.zeros_like(x[:, 0])
    for t in range(x.shape[1]):
        acc = phi * acc + x[:, t]
        out[:, t] = acc
    return out


def _covariance(phi, q):
    """Hourly covariance of (state noise + observation noise), relative to the pre-game hour."""
    lag = np.abs(np.subtract.outer(np.arange(STEPS), np.arange(STEPS)))
    ar = phi ** lag / (1 - phi ** 2)
    return DIFF @ (q * AGG @ ar @ AGG.T + np.eye(HOURS)) @ DIFF.T


def _whiten(y, x, phi, q):
    n = len(y)
    root = np.linalg.cholesky(_covariance(phi, q))
    w = np.linalg.solve(root, DIFF)
    drive = np.einsum("hs,gsk->ghk", w @ AGG, carry(x, phi))
    hours = np.broadcast_to(np.linalg.solve(root, HOUR_FX), (n, HOURS - 1, HOURS - 1))
    design = np.concatenate([drive, hours], axis=2).reshape(n * (HOURS - 1), -1)
    return (y @ w.T).ravel(), design, 2 * np.log(np.diag(root)).sum()


def _neg_loglik(theta, y, x):
    phi, q = 1 / (1 + np.exp(-theta[0])), np.exp(theta[1])
    yy, dd, logdet = _whiten(y, x, phi, q)
    r = yy - dd @ np.linalg.lstsq(dd, yy, rcond=None)[0]
    return 0.5 * (len(yy) * np.log(r @ r / len(yy)) + len(y) * logdet)


def fit(y, x, nights):
    """Maximum likelihood. Standard errors are clustered by night, since games on one night share shocks."""
    best = min((minimize(_neg_loglik, s, args=(y, x), method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-3})
                for s in ([1.0, -2.0], [3.0, -4.0])), key=lambda o: o.fun)
    phi, q = float(1 / (1 + np.exp(-best.x[0]))), float(np.exp(best.x[1]))
    yy, dd, _ = _whiten(y, x, phi, q)
    bread = np.linalg.pinv(dd.T @ dd)
    b = bread @ dd.T @ yy
    score = (dd * (yy - dd @ b)[:, None]).reshape(len(y), HOURS - 1, -1).sum(axis=1)
    meat = pd.DataFrame(score).groupby(np.asarray(nights)).sum().to_numpy()
    groups = len(meat)
    se = np.sqrt(np.diag(bread @ meat.T @ meat @ bread) * groups / (groups - 1))
    k = x.shape[2]
    return {"phi": phi, "q": q, "beta": b[:k], "se": se[:k], "hour": b[k:], "loglik": -float(best.fun)}


def predict(f, x):
    """Expected hourly log attention relative to the pre-game hour."""
    return np.einsum("hs,gsk,k->gh", DIFF @ AGG, carry(x, f["phi"]), f["beta"]) + HOUR_FX @ f["hour"]


def evaluate(y, x, nights, later, perms=300):
    """Held-out nights with and without game state, and a permutation test for the game-state effects.

    later: the same three inputs for nights of the held-out season, scored by the finished model and never fitted.
    """
    nights = np.asarray(nights)
    f = fit(y, x, nights)
    rng = np.random.default_rng(0)
    fold = pd.Series(rng.permutation(len(set(nights))) % 5, index=sorted(set(nights)))[nights].to_numpy()
    target, err = y @ DIFF.T, {}
    for name, k in {"timing only": len(TIMING), "with game state": len(COLS)}.items():
        pred = np.empty_like(target)
        for i in range(5):
            pred[fold == i] = predict(fit(y[fold != i], x[fold != i][:, :, :k], nights[fold != i]), x[fold == i][:, :, :k])
        err[name] = float(np.sqrt(np.mean((target - pred) ** 2)))

    y2, x2, n2 = later
    rmse = lambda k, g: float(np.sqrt(np.mean((y2 @ DIFF.T - predict(g, x2[:, :, :k])) ** 2)))
    ahead = {"timing only": rmse(len(TIMING), fit(y, x[:, :, :len(TIMING)], nights)), "with game state": rmse(len(COLS), f)}
    again = fit(y2, x2, n2)

    # Swap game-state paths between games that tipped off within the same half hour: timing stays, the story goes.
    tip = x[:, :, 0].argmax(axis=1) // 6
    s = len(TIMING)
    null = np.empty((perms, len(STATE)))
    for r in range(perms):
        order = np.arange(len(x))
        for t in np.unique(tip):
            i = np.where(tip == t)[0]
            order[i] = rng.permutation(i)
        xp = x.copy()
        xp[:, :, s:] = x[order][:, :, s:]
        yy, dd, _ = _whiten(y, xp, f["phi"], f["q"])
        null[r] = np.linalg.lstsq(dd, yy, rcond=None)[0][s:len(COLS)]
    p = (1 + (np.abs(null) >= np.abs(f["beta"][s:])).sum(axis=0)) / (perms + 1)
    return f, {"games": len(y), "nights": len(set(nights)), "phi": f["phi"],
               "half_life_min": float(BIN * np.log(0.5) / np.log(f["phi"])),
               "beta": dict(zip(COLS, f["beta"].tolist())), "se": dict(zip(COLS, f["se"].tolist())),
               "next_season": {"games": len(y2), "nights": len(set(n2)), "rmse": ahead, "beta": float(again["beta"][-1]),
                               "t": float(again["beta"][-1] / again["se"][-1])},
               "permutation_p": dict(zip(STATE, p.tolist())), "holdout_rmse": err}


def attention_path(m, phi, beta, start=0.0):
    """Log attention driven by the game itself, per minute. `start` is the level before each game's first row."""
    decay = phi ** (1 / BIN)                   # same half-life at one-minute steps
    gain = beta * (1 - decay) / (1 - phi)      # same long-run level as the 5-minute model
    out, level, last = np.empty(len(m)), start, None
    for i, (g, push) in enumerate(zip(m.game_id.to_numpy(), (gain * m.volatility * m.live).to_numpy())):
        if g != last:
            level, last = start, g
        level = decay * level + push
        out[i] = level
    return out


def typical_path(m, last=160):
    """Average game-driven attention at each minute of a 2024-25 game.

    Audiences build through every game and a rate card already prices that. Subtracting this leaves only how
    much this game differs from a typical one at the same minute.
    """
    t = m[m.live & (m.season == TRAIN)]
    return t.groupby(t.minute.clip(upper=last)).attention.mean().rolling(5, min_periods=1, center=True).mean()
