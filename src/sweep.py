#!/usr/bin/env python3
"""Sweep dataset size x hidden size for the optimal size-to-parameter ratio."""
import argparse
import json
import os
import subprocess
import sys

import numpy as np


def run(cmd, cwd=None):
    print("$ " + " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr[-2000:] if r.stderr else "")
        raise RuntimeError(f"command failed: {' '.join(cmd)}")
    return r.stdout, r.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows_grid", default="200,500,1000,2000,3211")
    ap.add_argument("--hidden_grid", default="128,256,512")
    ap.add_argument("--rows_synth", type=int, default=500)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max_steps", type=int, default=2500)
    ap.add_argument("--val_every", type=int, default=250)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/sweep.json")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    rows_grid = [int(x) for x in args.rows_grid.split(",")]
    hidden_grid = [int(x) for x in args.hidden_grid.split(",")]

    results = []
    for rows in rows_grid:
        for hidden in hidden_grid:
            ckpt = f"checkpoints/sweep_r{rows}_h{hidden}.pt"
            if not os.path.exists(ckpt):
                run([".venv/bin/python", "src/train_rnn.py",
                     "--rows", str(rows), "--hidden", str(hidden),
                     "--max_steps", str(args.max_steps),
                     "--val_every", str(args.val_every),
                     "--log_every", "500",
                     "--patience", str(args.patience),
                     "--lr", "1e-3",
                     "--seed", str(args.seed),
                     "--device", args.device,
                     "--out", ckpt])
            synth = f"results/sweep_r{rows}_h{hidden}.csv"
            if not os.path.exists(synth):
                run([".venv/bin/python", "src/generate_rnn.py",
                     "--checkpoint", ckpt,
                     "--rows", str(args.rows_synth),
                     "--temperature", str(args.temperature),
                     "--seed", str(args.seed),
                     "--device", args.device,
                     "--out", synth])
            # compute metrics via compare.py
            out = subprocess.run([".venv/bin/python", "src/compare.py",
                                  "--real", "data/census_county.csv",
                                  "--synth", synth,
                                  "--label", f"r{rows}_h{hidden}"],
                                 capture_output=True, text=True)
            print(out.stdout)
            # parse key metrics from stdout
            try:
                for line in out.stdout.splitlines():
                    if "mean_ks=" in line:
                        mean_ks = float(line.split("mean_ks=")[1].split()[0])
                    if "corr_frob=" in line:
                        corr_frob = float(line.split("corr_frob=")[1].split()[0])
                    if "max_corr_err=" in line:
                        max_corr = float(line.split("max_corr_err=")[1].split()[0])
                for line in out.stdout.splitlines():
                    if "exact_match=" in line:
                        exact_match = float(line.split("exact_match=")[1].split()[0])
                    if "geography_names_in_synth=" in line:
                        geo_leak = float(line.split("geography_names_in_synth=")[1].split()[0])
            except Exception as e:
                print("parse error:", e)
                mean_ks = corr_frob = max_corr = exact_match = geo_leak = None
            # validity rate from generation report
            # (stored in the synthetic CSV filename's dir; recompute cheaply)
            from text_encode import parse_generated_rows
            import pandas as pd
            syn_df = pd.read_csv(synth)
            n_valid = len(syn_df)
            n_rows_raw = args.rows_synth
            results.append({
                "rows": rows,
                "hidden": hidden,
                "params": _params_for(hidden),
                "rows_per_param": rows / _params_for(hidden),
                "mean_ks": mean_ks,
                "corr_frob": corr_frob,
                "max_corr_err": max_corr,
                "exact_match": exact_match,
                "geo_names_in_synth": geo_leak,
                "valid_rows": n_valid,
                "valid_rate": n_valid / n_rows_raw,
            })
            print(json.dumps(results[-1], indent=2))
            with open(args.out, "w") as f:
                json.dump(results, f, indent=2)


def _params_for(hidden):
    # match model.count_params_for (vocab 74, 2 layers, embed 128)
    p = 74 * 128
    for i in range(2):
        inp = 128 if i == 0 else hidden
        p += 4 * (inp + hidden) * hidden
        p += 8 * hidden
    p += hidden * 74 + 74
    return p


if __name__ == "__main__":
    main()
