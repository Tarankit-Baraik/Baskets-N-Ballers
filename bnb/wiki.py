"""Wikimedia pageviews: hourly dumps for sampled game nights, daily API for long histories."""
import json
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
HOURLY = ROOT / "data/raw/wiki_hourly"
DAILY = ROOT / "data/raw/wiki_daily"
MIRRORS = [
    "https://ftp.acc.umu.se/mirror/wikimedia.org/other/pageviews",
    "https://dumps.wikimedia.org/other/pageviews",
]
UA = {"User-Agent": "sports-attention-research/0.1"}


def _get(url, **params):
    """GET that backs off when Wikimedia asks for it or drops the connection."""
    for attempt in range(6):
        wait = ""
        try:
            r = requests.get(url, headers=UA, timeout=30, params=params or None)
            if r.status_code != 429:
                return r
            wait = r.headers.get("Retry-After", "")
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 5:
                raise
        time.sleep(min(int(wait), 60) if wait.isdigit() else 5 * (attempt + 1))
    return r


def resolve_titles(names):
    """Map player names to canonical article titles, keeping only basketball biographies."""
    found = {}
    # "X (basketball)" wins over "X": plain "Anthony Edwards" is the actor.
    for pattern in ("{} (basketball)", "{}"):
        todo = [n for n in names if n not in found]
        for i in range(0, len(todo), 50):
            asked = {pattern.format(n): n for n in todo[i:i + 50]}
            r = _get("https://en.wikipedia.org/w/api.php", action="query", format="json", formatversion=2,
                     redirects=1, prop="description", titles="|".join(asked))
            r.raise_for_status()
            time.sleep(1)
            q = r.json()["query"]
            hop = {h["from"]: h["to"] for k in ("normalized", "redirects") for h in q.get(k, [])}
            about = {p["title"]: p.get("description", "") for p in q["pages"] if not p.get("missing")}
            for title, name in asked.items():
                while title in hop:
                    title = hop[title]
                if "basketball" in about.get(title, "").lower():
                    found[name] = title.replace(" ", "_")
    return found


def fetch_hour(ts, titles):
    """Cache counts of `titles` for the hour starting at `ts` (UTC). Returns True when cached.

    Dump files are named by the END of the hour. Verified on an event at 2023-01-03 01:55 UTC:
    file 02 holds 1,719 views of the article and file 03 holds 1,066,453.
    """
    out = HOURLY / f"{ts:%Y%m%d%H}.json"
    if out.exists():
        return True
    want = {t.encode() for t in titles}
    end = ts + pd.Timedelta(hours=1)
    for attempt in range(4):
        url = f"{MIRRORS[attempt % 2]}/{end:%Y/%Y-%m/pageviews-%Y%m%d-%H}0000.gz"
        try:
            views, total, tail, finished = Counter(), 0, b"", False
            z = zlib.decompressobj(31)
            with requests.get(url, stream=True, headers=UA, timeout=60) as r:
                r.raise_for_status()
                for chunk in r.iter_content(1 << 20):
                    lines = (tail + z.decompress(chunk)).split(b"\n")
                    tail = lines.pop()
                    if not lines or lines[-1] < b"en ":
                        continue
                    if lines[0] >= b"en.m.":  # dump is sorted, English is done: skip the other ~40%
                        finished = True
                        break
                    for line in lines:
                        p = line.split(b" ")
                        if p[0] in (b"en", b"en.m") and len(p) == 4:
                            n = int(p[2])
                            total += n
                            if p[1] in want:
                                views[p[1].decode()] += n
            if not finished or not views:
                raise ValueError(f"incomplete dump: finished={finished} titles={len(views)}")
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps({"_total": total, **views}, ensure_ascii=False), encoding="utf-8")
            tmp.replace(out)
            return True
        except (requests.RequestException, zlib.error, ValueError) as e:
            print(f"{ts:%Y-%m-%d %H}h attempt {attempt + 1}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    return False


def fetch_hours(hours, titles, workers=3):
    """Three connections at most: the mirror is a shared public service."""
    HOURLY.mkdir(parents=True, exist_ok=True)
    start, done = time.time(), 0
    with ProcessPoolExecutor(workers) as pool:
        for ok in pool.map(fetch_hour, hours, [titles] * len(hours)):
            done += ok
            if done % 18 == 0:
                print(f"{done}/{len(hours)} hours, {time.time() - start:.0f}s", flush=True)
    return done


def load_hours():
    """Long frame: ts (start of the UTC hour), title, views, total (all English Wikipedia that hour)."""
    rows = []
    for f in sorted(HOURLY.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        total = d.pop("_total")
        ts = pd.Timestamp(f"{f.stem[:4]}-{f.stem[4:6]}-{f.stem[6:8]} {f.stem[8:]}:00", tz="UTC")
        rows += [(ts, t, v, total) for t, v in d.items()]
    return pd.DataFrame(rows, columns=["ts", "title", "views", "total"])


def fetch_daily(titles, start, end):
    """Daily user views per title from the REST API, one cached file per title."""
    DAILY.mkdir(parents=True, exist_ok=True)

    def one(title):
        out = DAILY / f"{quote(title, safe='')}_{start}_{end}.json"
        if not out.exists():
            url = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/"
                   f"all-access/user/{quote(title, safe='')}/daily/{start}/{end}")
            r = _get(url)
            if r.status_code == 404:  # the API answers 404 when an article had no views
                return []
            r.raise_for_status()
            out.write_text(json.dumps([(i["timestamp"][:8], i["views"]) for i in r.json()["items"]]))
        return [(title, d, v) for d, v in json.loads(out.read_text())]

    with ThreadPoolExecutor(4) as pool:
        rows = [row for part in pool.map(one, titles) for row in part]
    df = pd.DataFrame(rows, columns=["title", "date", "views"])
    df["date"] = pd.to_datetime(df.date)
    return df
