"""Download Kansas winter wheat yield (USDA NASS QuickStats; statewide 1950-2025, per agricultural district
1950-2019, the last year NASS published district estimates) and May PDSI per climate division (NOAA nClimDiv),
1950-2025, into data/. NASS districts 10..90 are the same regions as NOAA climate divisions 1..9. Validates yield against harvested area x production and against the 2005-2025 series
already in data/kansas_wheat_yield.csv.

API key: env var NASS_API_KEY (on Windows, falls back to the user-level variable set with setx).
Usage: python fetch_kansas_1950.py
"""
import io
import json
import os
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"
Y0, Y1 = 1950, 2025


def nass_key():
    k = os.environ.get("NASS_API_KEY", "")
    if not k and sys.platform == "win32":
        k = subprocess.run(["powershell", "-NoProfile", "-Command",
                            "[Environment]::GetEnvironmentVariable('NASS_API_KEY','User')"],
                           capture_output=True, text=True).stdout.strip()
    if not k:
        sys.exit("NASS_API_KEY not set")
    return k


def nass(stat, unit, level="STATE"):
    q = dict(key=nass_key(), source_desc="SURVEY", sector_desc="CROPS", commodity_desc="WHEAT", class_desc="WINTER",
             statisticcat_desc=stat, unit_desc=unit, agg_level_desc=level, state_alpha="KS",
             reference_period_desc="YEAR", year__GE=str(Y0), year__LE=str(Y1), format="JSON")
    url = "https://quickstats.nass.usda.gov/api/api_GET/?" + urllib.parse.urlencode(q)
    with urllib.request.urlopen(url, timeout=60) as r:
        d = pd.DataFrame(json.load(r)["data"])
    d = d[d.prodn_practice_desc.eq("ALL PRODUCTION PRACTICES") & d.util_practice_desc.eq("ALL UTILIZATION PRACTICES")]
    v = pd.to_numeric(d.Value.str.replace(",", ""), errors="coerce")
    idx = d.year.astype(int) if level == "STATE" else pd.MultiIndex.from_arrays(
        [d.year.astype(int), d.asd_code.astype(int) // 10], names=["year", "division"])
    s = pd.Series(v.to_numpy(), index=idx).sort_index()
    s = s.loc[Y0:Y1]  # the API's year filter is not reliable (returned the current season too)
    assert not s.index.duplicated().any(), f"duplicate years for {stat}"
    return s


def pdsi_division(div):
    url = (f"https://www.ncei.noaa.gov/access/monitoring/climate-at-a-glance/divisional/time-series/"
           f"14{div:02d}/pdsi/1/5/{Y0}-{Y1}/data.csv")
    with urllib.request.urlopen(url, timeout=60) as r:
        t = r.read().decode()
    d = pd.read_csv(io.StringIO(t), comment="#")
    d.columns = ["date", "pdsi"]
    d = d[pd.to_numeric(d.date, errors="coerce").notna()]
    return pd.DataFrame(dict(year=d.date.astype(int) // 100, division=div, pdsi=d.pdsi.astype(float)))


def main():
    y = pd.DataFrame(dict(yield_bu_acre=nass("YIELD", "BU / ACRE"), harvested_acres=nass("AREA HARVESTED", "ACRES"),
                          production_bu=nass("PRODUCTION", "BU")))
    y.index.name = "year"
    assert y.index.min() == Y0 and y.index.max() == Y1 and len(y) == Y1 - Y0 + 1 and y.notna().all().all(), y
    implied = y.production_bu / y.harvested_acres
    assert ((implied - y.yield_bu_acre).abs() <= 0.51).all(), "yield != production / area"
    old = pd.read_csv(DATA / "kansas_wheat_yield.csv", comment="#").set_index("year").yield_bu_acre
    diff = (y.yield_bu_acre.loc[old.index] - old).abs().max()
    assert diff < 0.51, f"NASS disagrees with the 2005-2025 series by {diff}"
    with open(DATA / "kansas_wheat_yield_1950_2025.csv", "w", newline="") as f:
        f.write("# Kansas winter wheat, statewide. Source: USDA NASS QuickStats API (SURVEY, WHEAT WINTER, YIELD / "
                "AREA HARVESTED / PRODUCTION, agg level STATE), retrieved by fetch_kansas_1950.py.\n")
        y.to_csv(f)
    dl = "AGRICULTURAL DISTRICT"
    dd = pd.DataFrame(dict(yield_bu_acre=nass("YIELD", "BU / ACRE", dl), harvested_acres=nass("AREA HARVESTED", "ACRES", dl),
                           production_bu=nass("PRODUCTION", "BU", dl)))
    assert dd.notna().all().all() and len(dd) == 9 * 70 and dd.index.get_level_values(0).max() == 2019, dd.shape
    assert ((dd.production_bu / dd.harvested_acres - dd.yield_bu_acre).abs() <= 0.51).all(), "district yield != prod / area"
    agg = dd.groupby("year")[["production_bu", "harvested_acres"]].sum()
    rel = (agg.production_bu / y.production_bu.loc[agg.index] - 1).abs().max()
    assert rel < 0.005, f"districts do not add up to the state ({rel:.3%})"
    with open(DATA / "kansas_district_wheat_1950_2019.csv", "w", newline="") as f:
        f.write("# Kansas winter wheat per NASS agricultural district (division = asd_code / 10 = NOAA climate division). "
                "Source: USDA NASS QuickStats API (SURVEY, agg level AGRICULTURAL DISTRICT), retrieved by fetch_kansas_1950.py.\n")
        dd.to_csv(f)
    p = pd.concat([pdsi_division(k) for k in range(1, 10)])
    assert len(p) == 9 * (Y1 - Y0 + 1) and p.pdsi.notna().all() and (p.pdsi.abs() < 15).all()
    old = pd.read_csv(DATA / "kansas_division_may_pdsi_2005_2025.csv", comment="#")
    m = old.merge(p, on=["year", "division"])
    assert len(m) == len(old) and (m.pdsi_x - m.pdsi_y).abs().max() < 0.011, "PDSI disagrees with the 2005-2025 file"
    with open(DATA / "kansas_division_may_pdsi_1950_2025.csv", "w", newline="") as f:
        f.write("# Kansas climate divisions 1-9, May PDSI. Source: NOAA NCEI Climate at a Glance, divisional time series "
                "(nClimDiv), retrieved by fetch_kansas_1950.py.\n")
        p.to_csv(f, index=False)
    print(f"districts: {len(dd)} rows, sum vs state production max rel diff {rel:.2e}; yield {len(y)} years, max diff vs old series {diff:.2f} bu/ac; PDSI {len(p)} rows; "
          f"yield range {y.yield_bu_acre.min()}-{y.yield_bu_acre.max()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
