"""US TV markets: which counties they hold, their map shapes, homes and local team."""
import io
import json
import re
import zipfile

import numpy as np
import pandas as pd
import requests

from bnb.wiki import ROOT, UA

RAW = ROOT / "data/raw/usa"
CENSUS = "https://www2.census.gov"
ACS = CENSUS + "/programs-surveys/acs/summary_file/2024/table-based-SF/data/5YRData/acsdt5y2024-{}.dat"
FILES = {
    "gaz.zip": CENSUS + "/geo/docs/maps-data/data/gazetteer/2024_Gazetteer/2024_Gaz_counties_national.zip",
    "counties-albers.json": "https://cdn.jsdelivr.net/npm/us-atlas@3.0.1/counties-albers-10m.json",
    # Nielsen's 2016 county lists, kept by Gaurav Sood (also at doi.org/10.7910/DVN/IVXEHT).
    "dma_counties_2016.txt": "https://gist.githubusercontent.com/soodoku/f0f92abcf48218993d28db61a7377e5f/raw/"
                             "3ecf36ff77879bc8087058eba241ec62f54d5d1b/nielsen_2016",
    "trends_538.csv": "https://raw.githubusercontent.com/fivethirtyeight/data/master/nfl-fandom/NFL_fandom_data-google_trends.csv",
}
# Counties that Nielsen splits between markets go whole to the market holding most of their people.
SPLIT = {"Apache AZ": "ALBUQUERQUE", "El Dorado CA": "SACRAMENTO", "Kern CA": "BAKERSFIELD", "Riverside CA": "LOS ANGELES",
         "Solano CA": "SAN FRANCISCO", "Oneida NY": "UTICA", "Palm Beach FL": "WEST PALM BEACH", "Blue Earth MN": "MANKATO"}
# Connecticut's planning regions replaced its counties in 2022. Fairfield County belonged to the New York market.
CT_NEW_YORK = {"09120", "09190"}
# The map file still draws the old counties, so each borrows the market of a region in the same market.
OLD_CONNECTICUT = {"09001": "09190", **{f"090{n:02d}": "09110" for n in (3, 5, 7, 9, 11, 13, 15)}, "02261": "02063"}
# Mistakes in the source list: typing errors, and counties filed under the next state.
FIXES = {"Counties, IA: Atchison": "Counties, IA; Atchison", "Cherry County, NE, Aurora": "Cherry County, NE; Aurora", "Charles Mix, Cherry, NE; Clark": "Charles Mix, Clark",
         "Jeff Davis, Jefferson Lawrence": "Jefferson Davis, Jefferson, Lawrence", "King and Queen": "King & Queen", "Broward, Dade": "Broward, Miami-Dade",
         "Albermarle": "Albemarle", "Mercet": "Mercer", "Northhampton": "Northampton", "Osceolo": "Osceola", "Dona Ana": "Doña Ana",
         "Fairbanks plus": "Fairbanks North Star Borough, AK", "Juneau-plus": "Juneau Borough, AK"}
# Markets that the search data spells another way.
TRENDS_NAME = {"Boston, MA": "Boston MA-Manchester NH", "Dallas-Fort Worth, TX": "Dallas-Ft. Worth TX", "Kansas City, MO-Kansas City, KS": "Kansas City MO",
               "Myrtle Beach-Florence, SC": "Florence-Myrtle Beach SC", "Montgomery-Selma, AL": "Montgomery (Selma) AL",
               "Paducah, KY-Cape Girardeau, MO-Harrisburg, IL": "Paducah KY-Cape Girardeau MO-Harrisburg-Mount Vernon IL",
               "Rochester-Mason City Austin, IA-MN": "Rochester MN-Mason City IA-Austin MN"}
# Home county of every NBA team in the USA. Toronto plays in Canada.
TEAMS = {"ATL": "13121", "BKN": "36047", "BOS": "25025", "CHA": "37119", "CHI": "17031", "CLE": "39035", "DAL": "48113", "DEN": "08031",
         "DET": "26163", "GS": "06075", "HOU": "48201", "IND": "18097", "LAC": "06037", "LAL": "06037", "MEM": "47157", "MIA": "12086",
         "MIL": "55079", "MIN": "27053", "NO": "22071", "NY": "36061", "OKC": "40109", "ORL": "12095", "PHI": "42101", "PHX": "04013",
         "POR": "41051", "SA": "48029", "SAC": "06067", "UTAH": "49035", "WSH": "11001"}


def save(path, url, keep=None):
    """Download once. `keep(line)` returns True to store a line, False to skip it, None to stop early."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with requests.get(url, headers=UA, timeout=120, stream=True) as r, open(tmp, "wb") as f:
        r.raise_for_status()
        if keep is None:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        else:
            for line in r.iter_lines():
                want = keep(line)
                if want is None:
                    break
                if want:
                    f.write(line + b"\n")
    tmp.replace(path)


def download():
    for name, url in FILES.items():
        save(RAW / name, url)
    # Rows are sorted by geography: nation, states, counties, then millions of smaller places we do not need.
    first = lambda s: None if s.startswith(b"0600000US") else s.startswith((b"GEO_ID", b"0500000US"))
    for table in ("b19037", "b28002"):
        save(RAW / f"county_{table}.dat", ACS.format(table), first)


def acs(table):
    """Estimates of one American Community Survey table, one row per county (Puerto Rico dropped)."""
    d = pd.read_csv(RAW / f"county_{table}.dat", sep="|").assign(fips=lambda d: d.GEO_ID.str[9:]).set_index("fips")
    return d[d.index.str[:2] != "72"].filter(regex="_E").rename(columns=lambda c: int(c[-3:]))


def _key(name):
    name = re.sub(r"\b(County|Counties|Parish|Parishes|Borough|Census Area|Municipality|City and Borough|city)\b", "", name)
    return re.sub(r"[^a-z]", "", name.lower().replace("&", "and").replace("saint", "st"))


def _title(name):
    """WASHINGTON, DC (HAGERSTOWN, MD) becomes Washington, DC."""
    name = re.sub(r"\s*\(.*?\)|(?i:\bplus\b)", "", name).replace(" ,", ",").replace("PETERSBURG FL", "PETERSBURG, FL").strip()
    name = re.sub(r"[A-Za-z']+", lambda m: m[0].capitalize(), name)
    return re.sub(r"(, )([A-Z][a-z](?:-[A-Z][a-z])*)\b(?=$|-| &)", lambda m: m[1] + m[2].upper(), name)


def counties():
    """Every county with its name, centre and TV market."""
    z = zipfile.ZipFile(RAW / "gaz.zip")
    g = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), sep="\t", dtype={"GEOID": str}).rename(columns=str.strip)
    g = g[g.USPS != "PR"].set_index("GEOID")
    lookup = {}
    for fips, r in g.sort_values("NAME", key=lambda s: s.str.endswith(" city")).iterrows():
        lookup.setdefault((r.USPS, _key(r.NAME)), fips)  # a county wins over an independent city of the same name
        if r.NAME.endswith(" city"):
            lookup[r.USPS, _key(r.NAME) + "city"] = fips
    market, heads = {}, []
    text = (RAW / "dma_counties_2016.txt").read_text(encoding="utf-8", errors="replace")
    for wrong, right in FIXES.items():
        text = text.replace(wrong, right)
    for line in text.splitlines():
        if "--" not in line:
            continue
        head, body = (s.strip() for s in line.split("--", 1))
        heads.append(head)
        states = re.findall(r"\b[A-Z]{2}\b", line)
        for part in body.split(";"):
            own = re.search(r"\b([A-Z]{2})\.?\s*$", part.strip())
            part = part.strip()[:own.start()] if own else part
            for name in re.split(r",| and ", re.sub(r"\b(Counties|County|Parishes|Parish)\b", "", part)):
                name = name.strip()
                half = re.sub(r"\s+(North Central|North|South|East|West|Central)$", "", name)
                key = lambda n: _key(n) + ("city" if re.search(r"\bcity\b", n, re.I) else "")
                # The list files a few counties under a neighbouring state.
                for st in ([own[1]] if own else []) + states:
                    fips = lookup.get((st, key(name))) or lookup.get((st, _key(name))) or lookup.get((st, key(half)))
                    if fips:
                        if name == half or (st, key(name)) in lookup or head.startswith(SPLIT.get(f"{half} {st}", "")):
                            market.setdefault(fips, head)
                        break
    g["market"] = g.index.map(market)
    ct = g.USPS == "CT"
    g.loc[ct, "market"] = [next(h for h in heads if h.startswith("NEW YORK" if f in CT_NEW_YORK else "HARTFORD")) for f in g.index[ct]]
    # Left over: most of Alaska and a few counties the list leaves out. They join the nearest market, in their own state if it has one.
    known = g[g.market.notna()]
    for f, r in g[g.market.isna()].iterrows():
        near = known[known.USPS == r.USPS] if (known.USPS == r.USPS).any() else known
        g.loc[f, "market"] = near.market.iloc[miles(near.INTPTLAT, near.INTPTLONG, r.INTPTLAT, r.INTPTLONG).argmin()]
    g["market"] = g.market.map(_title)
    return g


def miles(lat, lon, lat0, lon0):
    a, b, c, d = (np.radians(np.asarray(v, float)) for v in (lat, lon, lat0, lon0))
    return 3959 * np.arccos(np.clip(np.sin(a) * np.sin(c) + np.cos(a) * np.cos(c) * np.cos(b - d), -1, 1))


def interest(names):
    """Share of searches for big US sports that were about the NBA, by market (Google Trends, collected by FiveThirtyEight in 2017)."""
    t = pd.read_csv(RAW / "trends_538.csv", skiprows=1).dropna(subset=["DMA"])
    key = lambda n: re.sub(r"[^a-z]", "", re.sub(r"\(.*?\)", "", n.lower()))
    share = dict(zip(t.DMA.map(key), t.NBA.str.rstrip("%").astype(float) / 100))
    out = pd.Series({n: share.get(key(TRENDS_NAME.get(n, n)), np.nan) for n in names})
    return out.fillna(out.median()), list(out.index[out.isna()])


def shapes(market_of, detail=0.6):
    """SVG path per market on the 975 x 610 map that us-atlas projects (Alaska and Hawaii moved next to Mexico)."""
    from shapely.geometry import LineString, Polygon
    from shapely.ops import unary_union
    topo = json.loads((RAW / "counties-albers.json").read_text(encoding="utf-8"))
    scale, shift = np.array(topo["transform"]["scale"]), np.array(topo["transform"]["translate"])
    # Simplifying whole arcs keeps neighbours glued together, because both use the same arc.
    arcs = [list(LineString(np.cumsum(a, axis=0) * scale + shift).simplify(detail).coords) for a in topo["arcs"]]
    parts = {}
    for c in topo["objects"]["counties"]["geometries"]:
        m = market_of(c["id"])
        for poly in ([c["arcs"]] if c["type"] == "Polygon" else c["arcs"]):
            ring = []
            for a in poly[0]:
                line = arcs[a] if a >= 0 else arcs[~a][::-1]
                ring += line[1:] if ring else line
            if len(ring) >= 4:
                parts.setdefault(m, []).append(Polygon(ring).buffer(0))
    out = {}
    for m, polys in parts.items():
        whole = unary_union(polys)
        pieces = sorted(getattr(whole, "geoms", [whole]), key=lambda p: -p.area)
        out[m] = "".join("M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in p.exterior.coords[:-1]) + "Z" for i, p in enumerate(pieces) if i == 0 or p.area > 4)
    return out
