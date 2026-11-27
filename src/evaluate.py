#!/usr/bin/env python3
"""Evaluate a synthetic CSV against a real CSV."""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

NUMERIC_COLUMNS = ["total_population", "median_household_age", "poverty_count",
                   "median_household_income", "housing_units",
                   "median_gross_rent", "avg_household_size"]
GEO_COLUMN = "geography_name"
COLUMNS = [GEO_COLUMN] + NUMERIC_COLUMNS


def parse_csv_rows(path):
    df = pd.read_csv(path, dtype={GEO_COLUMN: str})
    return df


def metrics_for(real_df, syn_df, per_column=True):
    """Compute a dict of metrics comparing syn_df against real_df."""
    out = {
        "real_rows": len(real_df),
        "synthetic_rows": len(syn_df),
    }
    # column-count / parse validity is handled by caller; here assume both frames exist
    n = min(len(real_df), len(syn_df))
    col_stats = {}
    for c in NUMERIC_COLUMNS:
        r = real_df[c].dropna().astype(float)
        s = syn_df[c].dropna().astype(float)
        if len(r) == 0 or len(s) == 0:
            continue
        r = r.values
        s = s.values
        ks = stats.ks_2samp(r, s)
        w = stats.wasserstein_distance(r, s) if hasattr(stats, "wasserstein_distance") else None
        # manual Wasserstein-1 (sorted quantile / rank average)
        if w is None:
            r_sorted = np.sort(r)
            s_sorted = np.sort(s)
            # mean absolute difference at common quantile grid
            grid = np.linspace(0.01, 0.99, 100)
            w = np.mean(np.abs(np.quantile(r, grid) - np.quantile(s, grid)))
        col_stats[c] = {
            "real_mean": float(np.mean(r)),
            "synth_mean": float(np.mean(s)),
            "mean_abs_diff": float(abs(np.mean(r) - np.mean(s))),
            "real_std": float(np.std(r)),
            "synth_std": float(np.std(s)),
            "std_abs_diff": float(abs(np.std(r) - np.std(s))),
            "ks_statistic": float(ks.statistic),
            "wasserstein": float(w),
            "synth_min": float(np.min(s)),
            "synth_max": float(np.max(s)),
            "real_min": float(np.min(r)),
            "real_max": float(np.max(r)),
        }
    out["columns"] = col_stats
    # mean KS across numeric columns
    ks_vals = [v["ks_statistic"] for v in col_stats.values()]
    out["mean_ks"] = float(np.mean(ks_vals)) if ks_vals else None
    # correlation matrix distance (Pearson)
    rc = real_df[NUMERIC_COLUMNS].corr(method="pearson")
    sc = syn_df[NUMERIC_COLUMNS].corr(method="pearson")
    rc_vals = rc.values
    sc_vals = sc.values
    out["correlation_frobenius_distance"] = float(
        np.sqrt(np.nanmean((rc_vals - sc_vals) ** 2))
    )
    out["correlation_real_frobenius"] = float(np.sqrt(np.nanmean(rc_vals ** 2)))
    out["pearson_max_abs_corr_error"] = float(np.nanmax(np.abs(rc_vals - sc_vals)))
    # memorization: exact row match (normalized)
    real_set = set(tuple(r) for r in real_df[[GEO_COLUMN] + NUMERIC_COLUMNS].astype(str).values.tolist())
    syn_set = set(tuple(r) for r in syn_df[[GEO_COLUMN] + NUMERIC_COLUMNS].astype(str).values.tolist())
    exact_matches = len(real_set & syn_set)
    out["exact_row_matches"] = exact_matches
    out["exact_match_rate"] = exact_matches / max(1, len(syn_set))
    # geography name overlap (names present in real data?)
    real_names = set(real_df[GEO_COLUMN].astype(str))
    syn_names = set(syn_df[GEO_COLUMN].astype(str))
    out["geography_name_overlap"] = len(real_names & syn_names)
    out["geography_names_real_in_synth"] = len(real_names & syn_names) / max(1, len(syn_names))
    # synthetic name uniqueness
    out["synthetic_unique_names"] = len(syn_names)
    out["synthetic_name_duplicates"] = len(syn_df) - len(syn_names)
    # marginal range sanity: fraction of synthetic values within real range
    inrange = 0
    total = 0
    for c in NUMERIC_COLUMNS:
        r_min, r_max = real_df[c].min(), real_df[c].max()
        s = syn_df[c].dropna()
        inrange += int(((s >= r_min) & (s <= r_max)).sum())
        total += len(s)
    out["fraction_within_real_range"] = inrange / max(1, total)
    return out


def print_table(real_df, syn_df, label=""):
    m = metrics_for(real_df, syn_df)
    print(f"=== {label} ===")
    print(f"rows: real={m['real_rows']} synth={m['synthetic_rows']}")
    print(f"mean_ks={m['mean_ks']:.4f}  corr_frob={m['correlation_frobenius_distance']:.4f}  "
          f"max_corr_err={m['pearson_max_abs_corr_error']:.4f}")
    print(f"exact_match_rate={m['exact_match_rate']:.4f}  geo_overlap={m['geography_names_real_in_synth']:.3f}  "
          f"within_range={m['fraction_within_real_range']:.4f}")
    for c, cs in m["columns"].items():
        print(f"  {c:28s} KS={cs['ks_statistic']:.3f}  W={cs['wasserstein']:,.1f}  "
              f"mean {cs['real_mean']:.1f}->{cs['synth_mean']:.1f}  std {cs['real_std']:.1f}->{cs['synth_std']:.1f}")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="data/census_county.csv")
    ap.add_argument("--synth", required=True)
    ap.add_argument("--label", default="synth")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    real_df = parse_csv_rows(args.real)
    syn_df = parse_csv_rows(args.synth)
    print_table(real_df, syn_df, args.label)
    m = metrics_for(real_df, syn_df)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(m, f, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
