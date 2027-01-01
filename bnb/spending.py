"""What homes in each US TV market spend, who starts buying, and who is about to stop.

Survey microdata says how spending depends on age, income and region. Census counts say who lives where.
State accounts fix the totals. Every input is a published government file; see README for the list.
"""
import csv
import io
import zipfile

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor

from bnb import geo
from bnb.wiki import ROOT

CEX = ROOT / "data/raw/cex"
CEX_URL = "https://data.nber.org/ces/20{0}/comma/intrvw{0}.zip"
CEX_YEARS = (14, 15, 16)
FILES = {
    "irs_23co51.xlsx": "https://www.irs.gov/pub/irs-soi/23co51ccr.xlsx",
    "sapce.zip": "https://apps.bea.gov/regional/zip/SAPCE.zip",
    "ec44.zip": geo.CENSUS + "/programs-surveys/economic-census/data/2022/sector44/EC2244BASIC.zip",
    "ec72.zip": geo.CENSUS + "/programs-surveys/economic-census/data/2022/sector72/EC2272BASIC.zip",
}
# ucc: spending codes in the Consumer Expenditure Survey. bea: lines of state consumption (table SAPCE4).
# irs: columns of IRS corporation table 5.1, whose advertising and receipts give the industry's ad budget.
# census: 2022 Economic Census industry, used only to check the result.
CATEGORIES = {
    "Restaurants": {"ucc": [790410, 790420], "bea": [102], "irs": [202], "census": "722"},
    "Groceries": {"ucc": [790240], "bea": [4], "irs": [116], "census": "445"},
    "Alcohol": {"ucc": [790330, 200900], "bea": [5], "irs": [33, 34]},
    "New cars": {"ucc": [450110, 450210, 450350, 450353], "bea": [55], "irs": [83], "census": "4411"},
    "Car insurance": {"ucc": [500110], "bea": [116], "irs": [157]},
    "Mobile plans": {"ucc": [270102], "bea": [71], "irs": [143]},
    "Home internet": {"ucc": [690114], "bea": [72], "irs": [143]},
    "Clothing and shoes": {"ucc": [(360110, 360999), (370110, 370999), (380110, 380999), (390110, 390999), (400110, 400310), (410110, 410999)],
                           "bea": [8, 17], "irs": [123], "census": "458"},
    "Furniture": {"ucc": [(290110, 290440)], "bea": [31], "irs": [118], "census": "4491"},
    "Electronics": {"ucc": [310140, 310231, 310232, 310316, 690111, 690115, 690118, 690119, 690120], "bea": [75, 76], "irs": [119],
                                 "census": "4492"},
    "Sports gear": {"ucc": [600210, 600310, 600410, 600420, 600430, 600901, 600902], "bea": [80], "irs": [124], "census": "45911"},
    "Flights": {"ucc": [530110], "bea": [64], "irs": [126]},
    "Hotels": {"ucc": [210210], "bea": [104], "irs": [201], "census": "721"},
}
# Bought now and then, so a quarter without a purchase does not mean a customer was lost.
ONE_OFF = {"New cars", "Furniture", "Electronics", "Flights", "Hotels", "Sports gear"}
GOALS = {"profit": "spend", "acquisition": "new", "retention": "at_risk"}
AGES = [0, 25, 45, 65, 200]  # the four age bands of census table B19037
STATE_REGION = {1: "CT ME MA NH RI VT NJ NY PA", 2: "IL IN MI OH WI IA KS MN MO NE ND SD",
                3: "DE FL GA MD NC SC VA DC WV AL KY MS TN AR LA OK TX", 4: "AZ CO ID MT NV NM UT WY AK CA HI OR WA"}
REGION = {s: r for r, states in STATE_REGION.items() for s in states.split()}


def download():
    for name, url in FILES.items():
        geo.save(geo.RAW / name, url)
    for y in CEX_YEARS:
        geo.save(CEX / f"intrvw{y}.zip", CEX_URL.format(y))


def households():
    """One row per household and quarter: age, income, region, weight and spending in every category."""
    cache = CEX / "households.parquet"
    if cache.exists():
        h = pd.read_parquet(cache)
        if set(CATEGORIES) <= set(h.columns):  # a renamed category makes the cache stale
            return h
    people, money = [], []
    code = {}
    for name, c in CATEGORIES.items():
        for u in c["ucc"]:
            code.update(dict.fromkeys(range(u[0], u[1] + 1) if isinstance(u, tuple) else [u], name))
    for y in CEX_YEARS:
        z = zipfile.ZipFile(CEX / f"intrvw{y}.zip")
        for f in z.namelist():
            if "/fmli" in f.lower():
                people.append(pd.read_csv(z.open(f), usecols=["NEWID", "AGE_REF", "FINCBTXM", "REGION", "FINLWT21", "QINTRVYR", "QINTRVMO"]))
            elif "/mtbi" in f.lower():
                t = pd.read_csv(z.open(f), usecols=["NEWID", "UCC", "COST"])
                t["category"] = t.UCC.map(code)
                money.append(t.dropna(subset=["category"]).groupby(["NEWID", "category"]).COST.sum().unstack().assign(file=f))
    # The first quarter of a year is published twice, at the end of one file and the start of the next.
    h = pd.concat(people).drop_duplicates("NEWID").set_index("NEWID")
    m = pd.concat(money).drop(columns="file")
    m = m[~m.index.duplicated()].reindex(h.index).fillna(0).clip(lower=0)
    h = h.join(m).reset_index()
    h["home"], h["wave"] = h.NEWID // 10, h.NEWID % 10
    h["quarter"] = h.QINTRVYR * 4 + (h.QINTRVMO - 1) // 3
    h["age"] = np.searchsorted(AGES, h.AGE_REF, side="right") - 1
    h = h.dropna(subset=["REGION"]).sort_values(["quarter", "FINCBTXM"])
    # Income as a national percentile, so 2015 dollars and 2024 dollars mean the same thing.
    w = h.groupby("quarter").FINLWT21
    h["rank"] = (w.cumsum() - h.FINLWT21 / 2) / w.transform("sum")
    h = h[["home", "wave", "quarter", "age", "rank", "REGION", "FINLWT21", *CATEGORIES]].rename(columns={"REGION": "region", "FINLWT21": "weight"})
    h.to_parquet(cache)
    return h


def targets(h, name):
    """Three things an advertiser can want: total spending, spending by new customers, spending about to be lost."""
    spend = h[["home", "wave", "quarter", "age", "rank", "region", "weight"]].assign(y=h[name])
    after = spend[["home", "wave", "y"]].assign(wave=lambda d: d.wave - 1).rename(columns={"y": "then"})
    pair = spend.merge(after, on=["home", "wave"])
    return {"profit": spend, "acquisition": pair.assign(y=pair.then.where(pair.y == 0, 0)), "retention": pair.assign(y=pair.y.where(pair.then == 0, 0))}


def design(age, rank, region):
    """Age bands, a smooth income curve for each age band, and regions."""
    age, rank, region = (np.asarray(v) for v in (age, rank, region))
    bands = (age[:, None] == np.arange(4)).astype(float)
    knots = np.column_stack([rank, *(np.maximum(rank - k, 0) for k in (0.25, 0.5, 0.75, 0.9))])
    by_age = np.hstack([bands[:, [i]] * rank[:, None] for i in range(4)])
    return np.hstack([bands, knots, by_age, (region[:, None] == np.arange(1, 5)).astype(float)])


def fit(d, alpha=1e-3):
    """Spending relative to the national average, as a penalised log-linear model (small groups borrow from large ones)."""
    w = d.weight / d.weight.mean()
    mean = np.average(d.y, weights=w)
    return PoissonRegressor(alpha=alpha, max_iter=2000).fit(design(d.age, d["rank"], d.region), d.y / mean, sample_weight=w)


def deviance(y, p, w):
    return float(np.average(2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / p), 0) - y + p), weights=w))


def score():
    """Fitted on interviews up to the end of 2015, tested on 2016. Deviance explained against the national average."""
    h = households()
    out = {}
    for name in CATEGORIES:
        out[name] = {}
        for goal, d in targets(h, name).items():
            if goal == "retention" and name in ONE_OFF:
                continue
            tr, te = d[d.quarter < 2016 * 4], d[d.quarter >= 2016 * 4]
            mean = np.average(tr.y, weights=tr.weight)
            p = fit(tr).predict(design(te.age, te["rank"], te.region)) * mean
            base, full = deviance(te.y, np.full(len(te), mean), te.weight), deviance(te.y, p, te.weight)
            out[name][goal] = round(1 - full / base, 4)
    return out


def cells():
    """Every mix of age band, income bracket and region, in the column order of census table B19037."""
    homes = geo.acs("b19037")
    cols = [[3 + 17 * a + i for i in range(16)] for a in range(4)]
    total = sum(homes[c].to_numpy() for c in cols)
    share = total.sum(0) / total.sum()
    rank = np.cumsum(share) - share / 2
    return homes[sum(cols, [])], np.repeat(np.arange(4), 16), np.tile(rank, 4)


def state_accounts():
    """Consumption by state and category in millions of dollars, latest year (Bureau of Economic Analysis)."""
    z = zipfile.ZipFile(geo.RAW / "sapce.zip")
    rows = list(csv.DictReader(io.StringIO(z.read("SAPCE4__ALL_AREAS_1997_2025.csv").decode("latin-1"))))
    d = pd.DataFrame([r for r in rows if (r["LineCode"] or "").strip().isdigit()])
    d["fips"], d["line"] = d.GeoFIPS.str.extract(r"(\d{5})")[0].str[:2], d.LineCode.astype(int)
    d["value"] = pd.to_numeric(d["2025"], errors="coerce")
    t = d[d.fips != "00"].pivot_table(index="fips", columns="line", values="value")
    return pd.DataFrame({n: t[c["bea"]].sum(axis=1) for n, c in CATEGORIES.items()}).loc[lambda t: t.index < "57"]


def ad_budgets():
    """Advertising as a share of sales, by industry (IRS corporation returns, 2023)."""
    import openpyxl  # only needed to read this one file
    rows = list(openpyxl.load_workbook(geo.RAW / "irs_23co51.xlsx", read_only=True).worksheets[0].iter_rows(values_only=True))
    line = lambda text: next(r for r in rows if str(r[0]).strip().lower().startswith(text))
    sales, ads = line("business receipts"), line("advertising")
    return {n: sum(ads[i] for i in c["irs"]) / sum(sales[i] for i in c["irs"]) for n, c in CATEGORIES.items()}


def county_spending(market):
    """Yearly dollars per county, category and goal, before and after matching state accounts.

    market: the table from geo.counties().
    """
    homes, age, rank = cells()
    region, state = market.USPS.map(REGION).loc[homes.index], homes.index.str[:2]
    accounts, h, raw, tuned = state_accounts(), households(), {}, {}
    for name in CATEGORIES:
        for goal, d in targets(h, name).items():
            if goal == "retention" and name in ONE_OFF:
                continue
            model, mean = fit(d), np.average(d.y, weights=d.weight) * 4
            value = np.zeros(len(homes))
            for r in range(1, 5):
                at = (region == r).to_numpy()
                value[at] = homes.to_numpy()[at] @ (model.predict(design(age, rank, np.full(64, r))) * mean)
            raw[goal, name] = pd.Series(value, homes.index)
            if goal == "profit":
                fix = accounts[name] * 1e6 / raw[goal, name].groupby(state).sum()
            tuned[goal, name] = raw[goal, name] * fix.loc[state].to_numpy()
    return pd.DataFrame(raw), pd.DataFrame(tuned), homes.sum(axis=1)
