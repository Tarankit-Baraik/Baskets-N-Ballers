"""NBA and WNBA games with play-by-play: teams, Elo, minute-level panel, ad breaks."""
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from bnb.wiki import ROOT, UA

RAW = ROOT / "data/raw/sdv"
SDV = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
# A season is named by the year it starts: 2025 is 2025-26. Nothing may be fitted or chosen on TEST or NOW.
TRAIN, TEST, NOW = 2024, 2025, 2026
FILES = {"nba": range(2019, 2028), "wnba": range(2023, 2027)}  # ESPN names NBA files by the year a season ends
QUARTER = {"nba": 720, "wnba": 600}
PBP_COLS = ["source_game_id", "period.number", "clock.displayValue", "wallclock", "homeScore", "awayScore",
            "type.text", "text", "scoringPlay", "scoreValue", "team.id"]
STREAMERS = re.compile(r"Prime Video|Peacock")
LINEAR = re.compile(r"ABC|NBC(?!SN)|ESPN|TNT|TBS")

# Every NBA team in the USA. Toronto plays in Canada, outside the US ad market.
TEAM_CITY = {
    "ATL": "Atlanta", "BKN": "New York", "BOS": "Boston", "CHA": "Charlotte", "CHI": "Chicago", "CLE": "Cleveland", "DAL": "Dallas", "DEN": "Denver",
    "DET": "Detroit", "GS": "San Francisco", "HOU": "Houston", "IND": "Indianapolis", "LAC": "Los Angeles", "LAL": "Los Angeles", "MEM": "Memphis",
    "MIA": "Miami", "MIL": "Milwaukee", "MIN": "Minneapolis", "NO": "New Orleans", "NY": "New York", "OKC": "Oklahoma City", "ORL": "Orlando",
    "PHI": "Philadelphia", "PHX": "Phoenix", "POR": "Portland", "SA": "San Antonio", "SAC": "Sacramento", "UTAH": "Salt Lake City", "WSH": "Washington"}
# The hourly pageviews were drawn for nights when these teams played. Changing the list changes the sample.
NIGHT_TEAMS = ["LAL", "LAC", "CHI", "PHI", "HOU", "PHX"]


def label(season):
    return f"{season}-{(season + 1) % 100:02d}"


def download():
    """Play-by-play and schedules from SportsDataverse (about 120 MB). Files already on disk are kept."""
    RAW.mkdir(parents=True, exist_ok=True)
    jobs = {}
    for lg, years in FILES.items():
        for y in years:
            jobs[RAW / f"pbp_{lg}_{y}.parquet"] = f"{SDV}/source_espn_{lg}_pbp/play_by_play_{y}.parquet"
            jobs[RAW / f"sched_{lg}_{y}.parquet"] = f"{SDV}/espn_{lg}_schedules/{lg}_schedule_{y}.parquet"

    def one(job):
        path, url = job
        if path.exists():
            return
        r = requests.get(url, headers=UA, timeout=300)
        r.raise_for_status()
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(r.content)
        tmp.replace(path)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, jobs.items()))


def load_games(league="nba"):
    """One row per game with pre-game Elo, oldest first. Games not played yet have no score."""
    g = pd.concat([pd.read_parquet(RAW / f"sched_{league}_{y}.parquet") for y in FILES[league]], ignore_index=True)
    g = g[g.season_type.isin([2, 3, 5]) & (g.type_abbreviation != "ALLSTAR")]
    out = pd.DataFrame({
        "game_id": g.game_id.astype(str), "tip": pd.to_datetime(g.date, utc=True),
        "season": g.season.astype(int) - (league == "nba"),
        "season_type": np.where(g.season_type == 2, "Regular Season", "Playoffs"),
        "home": g.home_abbreviation, "away": g.away_abbreviation, "home_id": g.home_id.astype(str), "away_id": g.away_id.astype(str),
        "home_name": g.home_display_name, "away_name": g.away_display_name,
        "network": g.broadcast.fillna("") if "broadcast" in g else "",
        "pts_home": pd.to_numeric(g.home_score), "pts_away": pd.to_numeric(g.away_score), "played": g.status_type_completed.astype(bool)})
    out["game_date"] = out.tip.dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    out = out[out.played | (out.tip > out.tip[out.played].max())]  # a past game with no result was cancelled
    out.loc[~out.played, ["pts_home", "pts_away"]] = np.nan
    out["final_margin"] = out.pts_home - out.pts_away
    out = out.drop_duplicates("game_id").sort_values(["tip", "game_id"]).reset_index(drop=True)
    sides = pd.concat([out[["home_id", "home"]].set_axis(["id", "abbr"], axis=1), out[["away_id", "away"]].set_axis(["id", "abbr"], axis=1)])
    abbr = sides.groupby("id").abbr.last()[sides.id.value_counts() >= 20]  # exhibition sides play once or twice
    out["home"], out["away"] = out.home_id.map(abbr), out.away_id.map(abbr)
    return add_elo(out.dropna(subset=["home", "away"]).reset_index(drop=True))


def add_elo(g, k=20, home_edge=70, carry=0.75):
    """Ratings before each game. `elo_diff` includes home advantage. Unplayed games leave ratings unchanged."""
    rating, season_of, home, away = {}, {}, [], []
    for r in g.itertuples():
        for t in (r.home, r.away):
            if season_of.get(t) != r.season:
                rating[t] = 1500 + carry * (rating.get(t, 1500) - 1500)
                season_of[t] = r.season
        eh, ea = rating[r.home], rating[r.away]
        home.append(eh)
        away.append(ea)
        if np.isnan(r.final_margin):
            continue
        diff = eh + home_edge - ea
        expected = 1 / (1 + 10 ** (-diff / 400))
        won = r.final_margin > 0
        # Margin multiplier from FiveThirtyEight's NBA Elo; the second term damps favourites running up scores.
        mult = (abs(r.final_margin) + 3) ** 0.8 / (7.5 + 0.006 * (diff if won else -diff))
        step = k * mult * (won - expected)
        rating[r.home] += step
        rating[r.away] -= step
    return g.assign(elo_home=home, elo_away=away, elo_diff=np.array(home) + home_edge - np.array(away))


def tidy_events(p, quarter=720):
    """ESPN play-by-play to one clean row per play. `wall` counts whole UTC minutes and never runs backwards."""
    e = pd.DataFrame({
        "game_id": p.source_game_id.astype(str), "period": p["period.number"].astype(int), "kind": p["type.text"].fillna(""),
        "text": p.text.fillna(""), "home_pts": p.homeScore.astype(float), "away_pts": p.awayScore.astype(float),
        "scored": p.scoringPlay.eq(True), "value": p.scoreValue.fillna(0).astype(int),
        "team_id": p["team.id"].astype(str)})
    e.loc[e.scored & (e.value == 0) & e.text.str.contains("free throw"), "value"] = 1  # 2018-19 lists them as 0 points
    t = pd.to_datetime(p.wallclock, utc=True, format="ISO8601")
    e["wall"] = (t - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(minutes=1)
    # A play without a time takes the one before it, or the first known one at the start of a game.
    e["wall"] = e.groupby("game_id").wall.cummax()
    e["wall"] = e.groupby("game_id").wall.ffill()
    e["wall"] = e.groupby("game_id").wall.bfill()
    e = e.dropna(subset=["wall"]).astype({"wall": int})
    mm = p.loc[e.index, "clock.displayValue"].astype(str).str.extract(r"^(?:(\d+):)?(\d+(?:\.\d+)?)$").astype(float).fillna(0)
    left = mm[0] * 60 + mm[1]
    e["secs_left"] = np.where(e.period <= 4, (4 - e.period) * quarter + left, left).round().astype(int)
    e["margin"] = e.home_pts - e.away_pts
    return e


def load_events(league="nba", years=None):
    p = pd.concat([pd.read_parquet(RAW / f"pbp_{league}_{y}.parquet", columns=PBP_COLS) for y in years or FILES[league]],
                  ignore_index=True)
    return tidy_events(p, QUARTER[league])


def minute_panel(events, games):
    """One row per game and wall-clock minute, holding the state at the end of that minute."""
    last = events.groupby(["game_id", "wall"])[["period", "secs_left", "margin"]].last()
    span = events.groupby("game_id").wall.agg(["min", "max"])
    # Longer than 4 hours is a suspended game or a broken clock.
    span = span[span["max"] - span["min"] <= 240]
    idx = pd.MultiIndex.from_tuples(
        [(gid, w) for gid, lo, hi in span.itertuples() for w in range(lo, hi + 1)], names=["game_id", "wall"])
    m = last.reindex(idx).groupby("game_id").ffill().reset_index()
    m = m.merge(games[["game_id", "game_date", "season", "season_type", "home", "away", "elo_diff", "final_margin", "network"]],
                on="game_id")
    # A game whose play-by-play does not end on the official score is missing plays.
    m = m[m.groupby("game_id").margin.transform("last") == m.final_margin].reset_index(drop=True)
    m["minute"] = m.wall - m.groupby("game_id").wall.transform("min")
    m["utc"] = pd.to_datetime(m.wall * 60, unit="s", utc=True)
    m["home_win"] = (m.final_margin > 0).astype(int)
    m["live"] = ~((m.period >= 4) & (m.secs_left == 0) & (m.margin != 0))
    return m


def ad_breaks(events):
    """Timeouts and quarter ends: the moments a national or local spot can air."""
    b = events[(events.kind == "Full Timeout") | ((events.kind == "End Period") & (events.period < 4))]
    b = b.assign(kind=np.where(b.kind == "Full Timeout", "timeout", "quarter end"))
    # Two timeouts in the same minute share one commercial break.
    return b.drop_duplicates(["game_id", "wall"])[["game_id", "wall", "period", "secs_left", "margin", "kind"]]


def player_points(events, games):
    """Points per player and game, from scoring plays."""
    e = events[events.scored].assign(player=lambda d: d.text.str.extract(r"^(.+?) makes ")[0]).dropna(subset=["player"])
    p = e.groupby(["game_id", "player", "team_id"]).value.sum().rename("pts").reset_index()
    ids = pd.concat([games[["home_id", "home"]].set_axis(["i", "t"], axis=1), games[["away_id", "away"]].set_axis(["i", "t"], axis=1)])
    return p.assign(team=p.team_id.map(ids.drop_duplicates("i").set_index("i").t)).dropna(subset=["team"])


def sample_nights(games, seasons, n, seed=7):
    """Random game nights with at least two of NIGHT_TEAMS playing. Chosen on schedule, never on result.

    In the order drawn, so the first k nights are themselves a random sample.
    """
    g = games[games.season.isin(seasons) & games.played]
    focal = g.home.isin(NIGHT_TEAMS).astype(int) + g.away.isin(NIGHT_TEAMS).astype(int)
    nights = focal.groupby(g.game_date).sum()
    nights = nights[nights >= 2].index
    return list(pd.Series(nights).sample(n, random_state=seed))
