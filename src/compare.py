#!/usr/bin/env python3
"""Compare anonymization techniques on validity + statistical fidelity."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats

NUMERIC_COLUMNS = ["total_population", "median_household_age", "poverty_count",
                   "median_household_income", "housing_units",
                   "median_gross_rent", "avg_household_size"]
GEO_COLUMN = "geography_name"
COLUMNS = [GEO_COLUMN] + NUMERIC_COLUMNS


def load_rows(path):
    df = pd.read_csv(path)
    return df


def summarize(real_df, syn_df, label):
    # normalize dtypes for comparison
    rc = real_df[NUMERIC_COLUMNS].apply(pd.to_numeric, errors="coerce")
    sc = syn_df[NUMERIC_COLUMNS].apply(pd.to_numeric, errors="coerce")
    real_names = set(real_df[GEO_COLUMN].astype(str))
    syn_names = set(syn_df[GEO_COLUMN].astype(str))
    real_rows = set(tuple(r) for r in real_df[COLUMNS].astype(str).values.tolist())
    syn_rows = set(tuple(r) for r in syn_df[COLUMNS].astype(str).values.tolist())
    ks = []
    wasser = []
    for c in NUMERIC_COLUMNS:
        r = rc[c].dropna().values.astype(float)
        s = sc[c].dropna().values.astype(float)
        if len(r) == 0 or len(s) == 0:
            continue
        ks.append(stats.ks_2samp(r, s).statistic)
        # manual Wasserstein-1 as mean absolute quantile diff on a grid
        grid = np.linspace(0.01, 0.99, 100)
        wasser.append(float(np.mean(np.abs(np.quantile(r, grid) - np.quantile(s, grid)))))
    mean_ks = float(np.mean(ks)) if ks else None
    mean_w = float(np.mean(wasser)) if wasser else None
    rc_corr = rc.corr().values
    sc_corr = sc.corr().values
    corr_frob = float(np.sqrt(np.nanmean((rc_corr - sc_corr) ** 2)))
    max_corr_err = float(np.nanmax(np.abs(rc_corr - sc_corr)))
    return {
        "label": label,
        "n_real_rows": len(real_df),
        "n_synth_rows": len(syn_df),
        "mean_ks": mean_ks,
        "mean_wasserstein": mean_w,
        "correlation_frobenius": corr_frob,
        "max_abs_corr_error": max_corr_err,
        "exact_row_match_rate": len(real_rows & syn_rows) / max(1, len(syn_rows)),
        "geography_names_in_synth": len(real_names & syn_names) / max(1, len(syn_names)),
        "synthetic_unique_names": len(syn_names),
        "within_real_range": None,
    }


def report(out, path=None):
    print(f"\n{'-'*78}")
    print(f"{out['label']}")
    print(f"  rows real={out['n_real_rows']} synth={out['n_synth_rows']}  "
          f"mean_ks={out['mean_ks']:.4f}  mean_wasserstein={out['mean_wasserstein']:,.2f}  "
          f"corr_frob={out['correlation_frobenius']:.4f}  max_corr_err={out['max_abs_corr_error']:.4f}")
    print(f"  exact_match={out['exact_row_match_rate']:.4f}  "
          f"geography_names_in_synth={out['geography_names_in_synth']:.3f}  "
          f"unique_synthetic_names={out['synthetic_unique_names']}")
    if path:
        with open(path, "w") as f:
            json.dump(out, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="data/census_county.csv")
    ap.add_argument("--synth", required=True)
    ap.add_argument("--label", default="synth")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    real_df = load_rows(args.real)
    syn_df = load_rows(args.synth)
    out = summarize(real_df, syn_df, args.label)
    report(out, args.out)


if __name__ == "__main__":
    main()
