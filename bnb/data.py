"""NBA games and play-by-play: city config, Elo, minute-level panel, ad breaks."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from bnb.wiki import ROOT, UA

RAW = ROOT / "data/raw/nba"
KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/wyattowalsh/basketball/csv%2F"
# shortcut: byte offset of autumn 2019 in the June 2026 file, find it again if the dataset is ever republished
PBP_START = 1_880_000_000
PBP_COLS = ["game_id", "eventnum", "eventmsgtype", "period", "wctimestring", "pctimestring", "homedescription",
            "visitordescription", "score", "scoremargin", "player1_id", "player1_name", "player1_team_abbreviation"]

# The five largest US cities after New York. TV homes: Nielsen 2022-23 local market estimates (ustvdb.com).
CITIES = {
    "Los Angeles": {"teams": ["LAL", "LAC"], "tv_homes": 5_838_090},
    "Chicago": {"teams": ["CHI"], "tv_homes": 3_624_820},
    "Philadelphia": {"teams": ["PHI"], "tv_homes": 3_108_960},
    "Houston": {"teams": ["HOU"], "tv_homes": 2_666_330},
    "Phoenix": {"teams": ["PHX"], "tv_homes": 2_138_870},
}
TEAM_CITY = {t: c for c, v in CITIES.items() for t in v["teams"]}


def _get(url, **headers):
    r = requests.get(url, headers=UA | headers, timeout=300)
    r.raise_for_status()
    return r


def download():
    """Games, the last four seasons of play-by-play (376 MB of 2.3 GB, by byte range) and the IPL archive."""
    RAW.mkdir(parents=True, exist_ok=True)
    (ROOT / "data/raw/ipl").mkdir(parents=True, exist_ok=True)
    for path, url in {RAW / "game.csv": KAGGLE + "game.csv",
                      ROOT / "data/raw/ipl/ipl_json.zip": "https://cricsheet.org/downloads/ipl_json.zip"}.items():
        if not path.exists():
            path.write_bytes(_get(url).content)
    if (RAW / "pbp_recent.parquet").exists():
        return
    url, step = KAGGLE + "play_by_play.csv", 50_000_000
    head = _get(url, Range="bytes=0-2000")
    size = int(head.headers["Content-Range"].split("/")[1])
    ranges = [f"bytes={a}-{min(a + step, size) - 1}" for a in range(PBP_START, size, step)]
    with ThreadPoolExecutor(4) as pool:
        body = b"".join(pool.map(lambda r: _get(url, Range=r).content, ranges))
    if len(body) != size - PBP_START:
        raise OSError(f"play-by-play is incomplete: {len(body)} of {size - PBP_START} bytes")
    csv = RAW / "pbp_recent.csv"
    # The range starts in the middle of a line.
    csv.write_bytes(head.content.split(b"\n")[0] + b"\n" + body.split(b"\n", 1)[1])
    p = pd.read_csv(csv, usecols=PBP_COLS, dtype={"game_id": str}, low_memory=False)
    # ... and in the middle of a game.
    p[p.game_id != p.game_id.iloc[0]].reset_index(drop=True).to_parquet(RAW / "pbp_recent.parquet")
    csv.unlink()


def load_games():
    """One row per real game since 2015 with pre-game Elo. `season` is the starting year."""
    g = pd.read_csv(RAW / "game.csv", dtype={"game_id": str}, parse_dates=["game_date"], low_memory=False)
    g = g[g.season_type.isin(["Regular Season", "Playoffs"]) & (g.game_date >= "2015-10-01")]
    g = g.drop_duplicates("game_id").sort_values(["game_date", "game_id"]).reset_index(drop=True)
    g = g.rename(columns={"team_abbreviation_home": "home", "team_abbreviation_away": "away",
                          "team_name_home": "home_name", "team_name_away": "away_name"})
    g["season"] = g.season_id.astype(str).str[1:].astype(int)
    g["final_margin"] = g.pts_home - g.pts_away
    return add_elo(g)[["game_id", "game_date", "season", "season_type", "home", "away", "home_name",
                       "away_name", "pts_home", "pts_away", "final_margin", "elo_home", "elo_away", "elo_diff"]]


def add_elo(g, k=20, home_edge=70, carry=0.75):
    """Ratings before each game. `elo_diff` includes home advantage."""
    rating, season_of, home, away = {}, {}, [], []
    for r in g.itertuples():
        for t in (r.home, r.away):
            if season_of.get(t) != r.season:
                rating[t] = 1500 + carry * (rating.get(t, 1500) - 1500)
                season_of[t] = r.season
        eh, ea = rating[r.home], rating[r.away]
        home.append(eh)
        away.append(ea)
        diff = eh + home_edge - ea
        expected = 1 / (1 + 10 ** (-diff / 400))
        won = r.final_margin > 0
        # Margin multiplier from FiveThirtyEight's NBA Elo; the second term damps favourites running up scores.
        mult = (abs(r.final_margin) + 3) ** 0.8 / (7.5 + 0.006 * (diff if won else -diff))
        step = k * mult * (won - expected)
        rating[r.home] += step
        rating[r.away] -= step
    return g.assign(elo_home=home, elo_away=away, elo_diff=np.array(home) + home_edge - np.array(away))


def load_events():
    """Play-by-play with a monotone wall clock (minutes after midnight Eastern, may pass 1440)."""
    p = pd.read_parquet(RAW / "pbp_recent.parquet")
    clock = pd.to_datetime(p.wctimestring.str.strip(), format="%I:%M %p")
    p["wall"] = clock.dt.hour * 60 + clock.dt.minute
    first = p.groupby("game_id").wall.transform("first")
    p.loc[p.wall < first - 600, "wall"] += 1440
    p["wall"] = p.groupby("game_id").wall.cummax()
    mm = p.pctimestring.str.split(":", expand=True).astype(int)
    left = mm[0] * 60 + mm[1]
    p["secs_left"] = np.where(p.period <= 4, (4 - p.period) * 720 + left, left)
    margin = pd.to_numeric(p.scoremargin.replace("TIE", 0))
    p["margin"] = margin.groupby(p.game_id).ffill().fillna(0)
    return p


def minute_panel(events, games):
    """One row per game and wall-clock minute, holding the state at the end of that minute."""
    last = events.groupby(["game_id", "wall"])[["period", "secs_left", "margin"]].last()
    span = events.groupby("game_id").wall.agg(["min", "max"])
    # A feed gap longer than 4 hours is a broken clock, not a game.
    span = span[span["max"] - span["min"] <= 240]
    idx = pd.MultiIndex.from_tuples(
        [(gid, w) for gid, lo, hi in span.itertuples() for w in range(lo, hi + 1)], names=["game_id", "wall"])
    m = last.reindex(idx).groupby("game_id").ffill().reset_index()
    m = m.merge(games[["game_id", "game_date", "season", "season_type", "home", "away", "elo_diff", "final_margin"]],
                on="game_id")
    m["minute"] = m.wall - m.groupby("game_id").wall.transform("min")
    start = m.game_date + pd.to_timedelta(m.wall, unit="min")
    m["utc"] = start.dt.tz_localize("America/New_York", ambiguous=True, nonexistent="shift_forward").dt.tz_convert("UTC")
    m["home_win"] = (m.final_margin > 0).astype(int)
    m["live"] = ~((m.period >= 4) & (m.secs_left == 0) & (m.margin != 0))
    return m


def ad_breaks(events):
    """Timeouts and quarter ends: the moments a national or local spot can air."""
    b = events[(events.eventmsgtype == 9) | ((events.eventmsgtype == 13) & (events.period < 4))]
    b = b.assign(kind=np.where(b.eventmsgtype == 9, "timeout", "quarter end"))
    # A coach's timeout and a challenge in the same minute share one commercial break.
    return b.drop_duplicates(["game_id", "wall"])[["game_id", "wall", "period", "secs_left", "margin", "kind"]]


def player_points(events):
    """Points per player and game, from made shots and free throws."""
    e = events[events.eventmsgtype.isin([1, 3])]
    text = e.homedescription.fillna("") + e.visitordescription.fillna("")
    pts = np.where(e.eventmsgtype == 3, (~text.str.contains("MISS")).astype(int), np.where(text.str.contains("3PT"), 3, 2))
    return (e.assign(pts=pts).groupby(["game_id", "player1_id", "player1_name", "player1_team_abbreviation"])
            .pts.sum().reset_index().set_axis(["game_id", "player_id", "player", "team", "pts"], axis=1))


def sample_nights(games, n, seed=7):
    """Random game nights with at least two focal-city teams playing. Chosen on schedule, never on result."""
    g = games[games.season.isin([2021, 2022])]
    focal = g.home.isin(TEAM_CITY).astype(int) + g.away.isin(TEAM_CITY).astype(int)
    nights = focal.groupby(g.game_date).sum()
    nights = nights[nights >= 2].index
    return list(pd.Series(nights).sample(n, random_state=seed))
