#!/usr/bin/env python3
import csv
import json
import os
import sys

import requests
from dotenv import dotenv_values

OUT_CSV = "data/census_county.csv"
URL = "https://api.census.gov/data/2023/acs/acs5"

GET_VARS = [
    "NAME",
    "B01003_001E",   # Total population
    "B01002_001E",   # Median age
    "B17001_002E",   # In poverty (count)
    "B19013_001E",   # Median household income
    "B25002_001E",   # Total housing units
    "B25064_001E",   # Median gross rent
    "B25010_001E",   # Average household size
]

COLUMNS = [
    "geography_name",
    "total_population",
    "median_household_age",
    "poverty_count",
    "median_household_income",
    "housing_units",
    "median_gross_rent",
    "avg_household_size",
]


def main():
    key = dotenv_values(".env").get("CENSUS_API_KEY")
    if not key:
        sys.exit("CENSUS_API_KEY not found in .env")
    params = {
        "get": ",".join(GET_VARS),
        "for": "county:*",
        "key": key,
    }
    resp = requests.get(URL, params=params, timeout=120)
    resp.raise_for_status()
    rows = json.loads(resp.text)
    header, data = rows[0], rows[1:]
    print(f"downloaded {len(data)} rows ({len(header)} cols)")
    numeric_idx = {name: i for i, name in enumerate(header)}
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for r in data:
            geo = r[numeric_idx["NAME"]]
            vals = [r[numeric_idx[v]] for v in GET_VARS[1:]]
            # numeric sanity check: all should be parseable floats
            parsed = []
            ok = True
            for v in vals:
                try:
                    parsed.append(float(v))
                except (TypeError, ValueError):
                    ok = False
                    break
            if not ok:
                print("skipping row with unparseable values:", geo)
                continue
            # ACS uses -666666666 to mark suppressed/not-available estimates
            for j, v in enumerate(parsed):
                if v <= -666666665:
                    parsed[j] = None
            if any(v is None for v in parsed):
                print("skipping row with suppressed values:", geo)
                continue
            # format integers to stable precision
            out = [geo]
            out.append(str(int(parsed[0])))
            out.append(f"{parsed[1]:.1f}")
            out.append(str(int(parsed[2])))
            out.append(str(int(parsed[3])))
            out.append(str(int(parsed[4])))
            out.append(str(int(parsed[5])))
            out.append(f"{parsed[6]:.2f}")
            writer.writerow(out)
    print("saved", OUT_CSV)


if __name__ == "__main__":
    main()
