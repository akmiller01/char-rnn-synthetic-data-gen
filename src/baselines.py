#!/usr/bin/env python3
"""Automatic anonymization techniques applied to the census CSV (same row count)."""
import numpy as np
import pandas as pd

NUMERIC_COLUMNS = ["total_population", "median_household_age", "poverty_count",
                   "median_household_income", "housing_units",
                   "median_gross_rent", "avg_household_size"]
GEO_COLUMN = "geography_name"
COLUMNS = [GEO_COLUMN] + NUMERIC_COLUMNS


def shuffle_names(df, seed=42):
    """Re-link the geography names to random rows (breaks name<->record binding)."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    out[GEO_COLUMN] = rng.permutation(df[GEO_COLUMN].values)
    return out


def column_shuffle(df, seed=42):
    """Shuffle each column independently across rows (incl. geography name).

    Preserves marginal distributions but destroys all cross-column correlation.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    out[GEO_COLUMN] = rng.permutation(out[GEO_COLUMN].values)
    for c in NUMERIC_COLUMNS:
        out[c] = rng.permutation(out[c].values)
    return out


def gaussian_noise(df, alpha=0.05, seed=42):
    """Add Gaussian noise to each numeric column (DP-ish, NOT true DP).

    sigma = alpha * std of the column.
    """
    rng = np.random.default_rng(seed)
    out = shuffle_names(df, seed)
    for c in NUMERIC_COLUMNS:
        std = df[c].std()
        out[c] = out[c] + rng.normal(0.0, alpha * std, size=len(df))
    # clip numeric columns to non-negative (census values are counts/dollars/ages)
    for c in NUMERIC_COLUMNS:
        out[c] = np.maximum(out[c], 0.0)
    # re-round integer-like columns to int
    for c in ["total_population", "poverty_count", "median_household_income",
              "housing_units", "median_gross_rent"]:
        out[c] = out[c].round().astype(int)
    out["median_household_age"] = out["median_household_age"].round(1)
    out["avg_household_size"] = out["avg_household_size"].round(2)
    return out


def k_anonymity_generalization(df, bins=10, seed=42):
    """Per-column quantile-binning generalization (attribute-wise k-anonymity).

    Each numeric column is binned into `bins` equal-frequency bins; each value is
    replaced by the median of its bin. Returns (out, min_k) where min_k is the
    smallest number of rows sharing the same generalization vector.
    """
    out = shuffle_names(df, seed)
    generalization_vectors = []
    for i, (_, row) in enumerate(out.iterrows()):
        vals = []
        for c in NUMERIC_COLUMNS:
            q = pd.qcut(out[c], q=bins, labels=False, duplicates="drop")
            vals.append((c, int(q.iloc[i])))
        generalization_vectors.append(tuple(vals))
    # compute min cell size
    from collections import Counter
    cell_counts = Counter(generalization_vectors)
    min_k = min(cell_counts.values()) if cell_counts else 0
    # replace each value with the median of its bin
    for c in NUMERIC_COLUMNS:
        q = pd.qcut(out[c], q=bins, labels=False, duplicates="drop")
        out[c] = out[c].groupby(q).transform("median")
    for c in ["total_population", "poverty_count", "median_household_income",
              "housing_units", "median_gross_rent"]:
        out[c] = out[c].round().astype(int)
    out["median_household_age"] = out["median_household_age"].round(1)
    out["avg_household_size"] = out["avg_household_size"].round(2)
    return out, min_k


def row_shuffle(df, seed=42):
    """Permute rows (bag-of-rows). Preserves row multiset exactly."""
    rng = np.random.default_rng(seed)
    return df.iloc[rng.permutation(len(df))].reset_index(drop=True)


if __name__ == "__main__":
    real = pd.read_csv("data/census_county.csv")
    out_dir = "results"
    import os
    os.makedirs(out_dir, exist_ok=True)
    for name, func in [
        ("shuffle", lambda: column_shuffle(real)),
        ("gaussian_noise_5pct", lambda: gaussian_noise(real, 0.05)),
        ("k_anonymity", lambda: k_anonymity_generalization(real, 10)[0]),
        ("row_permutation", lambda: row_shuffle(real)),
    ]:
        df = func()
        out = f"{out_dir}/baseline_{name}.csv"
        df.to_csv(out, index=False)
        print("saved", out, "rows:", len(df))
