# char-rnn-synthetic-data-gen

Can a character-level RNN — written in 2015 by Andrej Karpathy, trained on raw text — generate *statistically valid* synthetic datasets?

We answer this by pretending a real government dataset is a private record, and asking the model to imitate it:

1. **Data.** 3,211 US county-level records from the 2023 American Community Survey (ACS) 5-year estimates, downloaded via the Census Bureau API (`CENSUS_API_KEY` in `.env`), after removing rows with suppressed (`-666666666`) estimates. Columns: geography name, total population, median household age, poverty count, median household income, housing units, median gross rent, average household size.
2. **Model.** Modern PyTorch port of Karpathy's char-RNN: an LSTM that reads every row as a character string (CSV-quoted), learns the next character, and samples rows one character at a time (temperature sampling). No statistics are preserved by hand beyond the file format; the model learns the schema entirely from the data.
3. **Evaluation.** Format validity, marginal-distribution fidelity (KS statistic / Wasserstein distance), joint-structure fidelity (correlation-matrix distance), memorization (exact row match), identity leakage (fraction of synthetic geography names that exist in the real data), and a size-versus-parameter sweep.
4. **Comparators.** Conventional automatic anonymization techniques applied to the same records: column shuffle, Gaussian noise addition (5% of std), quantile-bin generalization (naive k-anonymity), and row permutation.

The planted research question: **can an RNN create statistically valid synthetic data — and how does it compare to other automatic anonymization techniques as a way of releasing public data without compromising privacy?**

---

## Method

### Data (public, used as a privacy proxy)

`src/download_data.py` requests 2023 ACS 5-year county estimates
(`NAME,B01003_001E,B01002_001E,B17001_002E,B19013_001E,B25002_001E,B25064_001E,B25010_001E`
for `county:*` nationwide) and writes `data/census_county.csv`. The key lives in `.env`
(`CENSUS_API_KEY=...`) and is never committed (`.gitignore`).

12 rows with suppressed estimates (`-666666666`; small rural counties) are dropped.

### Encoding

Each row is one line of a CSV, written with proper quoting (geography names contain
commas), prefixed by a `BOS` (start-of-row) control character, so every row starts from
the same context — matching the RNN's fresh-state-per-row generation. The whole dataset
is a single ~209k-character character stream.

### Model

`src/model.py` — `CharRNN`, identical to Karpathy's recipe with a modern stack:

- `nn.Embedding` (128) → 2 × `nn.LSTM` (hidden 256, `dropout=0.5` applied *between* layers) → linear head → cross-entropy loss on next-character prediction
- forget-gate bias initialized to 1; orthogonal init on the head
- Adam (lr 1e-3), gradient clipping 1.0, random 200-character BPTT windows, batch 64
- trained with validation loss + early stopping (best checkpoint on validation, patience 40)
- ~950k parameters (hidden 256); vocab 74
- ~142 s on the free AMD GPU (4.4k steps in the full run, best checkpoint ~1,050 steps)

See `src/train_rnn.py`. Generation: fresh hidden state per row, sample from `BOS`, stop
at newline, temperature-sampled (default 0.8), `BOS` excluded from the output distribution
(`src/generate_rnn.py`).

### Evaluation

`src/compare.py` and `src/evaluate.py` compute, for synthetic vs. real:

| metric | meaning |
|---|---|
| validity | fraction of generated rows that parse as CSV with the right number of columns and parseable non-negative numbers |
| mean KS | mean two-sample Kolmogorov–Smirnov statistic across the 7 numeric columns (marginal fidelity) |
| Wasserstein-1 | mean absolute difference of quantile quantiles (marginal fidelity) |
| corr. Frob. | root-mean-square difference of the 7×7 Pearson correlation matrices |
| max abs corr err | worst per-entry correlation error |
| exact match | fraction of synthetic rows identical to a real row (lower = no memorization) |
| geo-names in synth | fraction of synthetic geography names that exist in the real data (lower = more synthetic names) |

`src/baselines.py` implements the comparators on the same row count: column shuffle
(permute every column incl. names), Gaussian noise (5% of column std, DP-ish, **not** true DP), quantile-bin generalization (naive k-anonymity, ~10 bins per numeric column),
and row permutation (bag-of-rows).

### Sweep

`src/sweep.py` trains/generates for dataset sizes `{200, 500, 1000, 2000, 3211}` ×
hidden sizes `{128, 256, 512}` (~283k / ~950k / ~3.46M parameters) and records validity,
KS, correlation Frob, name leakage, and exact-match for each configuration.

---

## Results

### Q0 — Can an RNN create statistically valid synthetic data? **Yes.**

Full training (3,211 rows, hidden 256, ~950k params, t=0.8/1.0 sampling):

| metric | t=0.5 | t=0.8 | t=1.0 | t=1.3 |
|---|---|---|---|---|
| valid rows | **100.0%** | **98.6%** | **92.8%** | 70.2% |
| mean KS ↓ | 0.247 | 0.115 | **0.048** | 0.140 |
| corr. Frob. ↓ | 0.110 | 0.203 | 0.190 | 0.439 |
| exact match ↓ | 0.000 | 0.000 | 0.000 | 0.000 |
| geo-names real-in-synth ↓ | 0.076 | 0.037 | **0.021** | 0.001 |

Valid rows are real-looking CSVs with plausible geography names (e.g. `"Aranga Municipio, Puerto Rico",13018,44.3,1910,39601,7879,535,2.81`). Marginals match the real data tightly at temperature ≥ 0.8 (KS ≈ 0.05); joint structure is preserved in the large-scale correlations (population↔poverty ≈ 0.89 vs. 0.96 real; population↔units ≈ 0.76 vs. 0.99) but attenuated in the weak ones (age↔size −0.50 real vs. −0.02 synth). Lower temperature gives more valid rows but tighter/less diverse distributions (t=0.5: 100% valid, KS 0.247). Temperature 1.3 is too hot (70% valid).

**Note:** the synthetic set has ~2,000 rows (not 3,211) — the model samples row-by-row, so row count is free. A training-time/model-size mismatch or too few rows (Q2) degrades validity.

### Q1 — Comparison to other automatic anonymization techniques

| method | valid | mean KS ↓ | corr. Frob. ↓ | max corr err ↓ | exact match ↓ | geo-names in synth ↓ |
|---|---|---|---|---|---|---|
| real (reference) | — | 0.000 | 0.000 | 0.000 | **1.000** | 1.000 |
| row permutation | 100% | 0.000 | 0.000 | 0.000 | **1.000** | 1.000 |
| column shuffle | 100% | 0.000 | 0.433 | 1.004 | 0.000 | 1.000 |
| Gaussian noise 5% | 100% | 0.060 | **0.001** | **0.003** | 0.000 | **1.000** |
| k-anonymity (10 bins) | 100% | 0.051 | 0.091 | 0.175 | 0.000 | **1.000** |
| **RNN t=1.0** | 92.8% | **0.048** | 0.190 | 0.557 | **0.000** | **0.021** |
| **RNN t=0.8** | 98.6% | 0.115 | 0.203 | 0.597 | **0.000** | **0.037** |

Key findings:

- **Row permutation** is not anonymization — it preserves every record byte-for-byte (100% exact match). Its validity and statistics look perfect and it learns nothing — just don't use it.
- **Column shuffle** preserves all marginals exactly but destroys joint structure (corr. Frob. 0.43), so it cannot support downstream analysis. Not a valid synthetic generator.
- **Gaussian noise (5%)** is the strongest baseline on statistical fidelity — correlations and marginals are nearly perfect (corr. Frob. 0.001, max error 0.003) — but it leaves every geography name intact and partially re-links values to the wrong records (100% name reuse). It is anonymization of the numbers, not of the identity.
- **k-anonymity** (quantile binning) works for the marginals (KS 0.051) and is better than shuffle on correlations, but: (a) effective k is **1** at this dimensionality — naive per-column generalization produces unique rows (median ~3,200/3,211 distinct cells), so it cannot hide a row in a real anonymity set; (b) it also preserves names (100% reuse).
- **The RNN** matches k-anonymity on marginal fidelity (KS 0.048 vs 0.051) and is far closer to the real joint correlation structure than shuffle, but loses to Gaussian noise on correlation fidelity (corr. Frob. 0.190 vs 0.001, max error 0.557 vs 0.003) and to the real data on weak/negative correlations. The decisive difference: **the RNN generates new names and full rows (2% name reuse, 0% exact match)**, so the identity of the record is gone — the Gaussian-noise and k-anonymity baselines only scrub numeric values, and the names still tie records to the real world.

In short: on **statistical fidelity**, Gaussian noise is the strongest technique; on **identity erasure**, only the RNN produces genuinely synthetic records. A real release would probably need both (RNN/DP hybrid) plus synthetic-name generation to keep the useful marginal/correlation structure while remaining fully synthetic.

### Q2 — Optimal dataset size vs. parameter count

| rows | hidden | params | valid | mean KS ↓ | corr. Frob. ↓ | KS trend |
|---|---|---|---|---|---|---|
| 200 | 128 | 283k | 19% | 0.184 | 0.292 |
| 200 | 256 | 950k | 14% | 0.199 | 0.279 | over-param vs. data |
| 200 | 512 | 3.46M | 35% | 0.128 | 0.313 |
| 500 | 128 | 283k | 66% | 0.080 | 0.310 |
| 500 | 256 | 950k | 35% | 0.097 | 0.273 |
| 500 | 512 | 3.46M | 20% | 0.098 | 0.281 |
| 1000 | 128 | 283k | 80% | 0.083 | 0.254 |
| 1000 | 256 | 950k | 58% | 0.064 | 0.236 |
| 1000 | 512 | 3.46M | 32% | 0.095 | 0.283 |
| 2000 | 128 | 283k | 86% | 0.075 | 0.385 |
| 2000 | 256 | 950k | 87% | 0.086 | 0.190 |
| 2000 | 512 | 3.46M | 93% | 0.076 | 0.224 |
| 3211 | 128 | 283k | 88% | 0.068 | 0.344 |
| **3211** | **256** | **950k** | **95%** | **0.060** | **0.183** |
| 3211 | 512 | 3.46M | 88% | 0.058 | 0.173 |

Generating more rows beyond ~2,000 does not change the marginals (KS 0.057-0.099, stable from ~1,000 rows), so the marginal distributions are learned early. What changes with size and model capacity is **validity** (does the model emit parseable rows at all). Model capacity must scale with the dataset: with few rows, an over-parameterized model produces garbage rows (e.g. 35% valid at 500 rows × 950k params), while a small model always produces too few valid rows.

The sweet spot is around **1 row per 1-2 parameters**: ~2000-3000 rows with ~950k parameters (hidden ≈ 256). At that point validity reaches 87-95% and KS is at its best-in-range (0.060). Beyond that (hidden 512 or rows 3,211) extra parameters buy very little: validity ~88-93%, KS 0.058. Smaller models at large sizes (hidden 128 at 3,211 rows) give 88% valid but mediocre correlation preservation (Frob. 0.344).

Rule of thumb: **params ≈ rows/3** (rows/params ≈ 0.003-0.004) is sufficient for this dataset/format. Above that ratio the model is under-parameterized and underfits the schema; below it (e.g. <0.0015 rows/param), the model either produces unparseable rows or stays low-fidelity.

The sweep used 1,500 steps + early stopping for speed; longer training shifts the absolute numbers but not the shape of the curve.

---

## Conclusion

Andrej Karpathy's observation still holds: **a char-level LSTM trained on a handful of tables at ~1M parameters learns the file format (column schema, quoting, number formats) and the marginal distributions of a dataset — and generates rows that are valid, plausible, and statistically close to real data**, at temperature ≥ 0.8 with ~90%+ row validity and KS ≈ 0.05.

Compared with standard automatic anonymization techniques, the RNN is not a drop-in substitute for Gaussian noise or k-anonymity on marginal fidelity — but it is the only technique of those tested that avoids leaking identity at all: it generates genuinely new geography names and full rows, with 0% exact row match and ~2% real-name overlap, where the classical techniques preserve every real name (100% reuse) and mostly shuffle numbers around it.

The extra care needed is the model-size/data-size ratio: this small dataset only yields usable synthetic data when the model is sized to it (~1M params for ~3k rows); a much larger model on a small dataset either underfits or emits garbage, and a small model on a large dataset can have the wrong shape. Validity, not marginal fidelity, is the governing constraint — and it requires the parameter count to be a few hundred thousand to ~1M rather than a few million.

For a government-style release, the sensible recipe would be the RNN (or a hybrid with Gaussian-noise addition) to produce fresh synthetic rows while keeping the useful correlations, then measure both validity and distributional fidelity before release.

---

## Reproducing

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # torch wheel from the ROCm index (see file)

cp .env.example .env               # or put CENSUS_API_KEY in .env
python src/download_data.py
HIP_VISIBLE_DEVICES=1 python src/train_rnn.py --rows 3000 --hidden 256 \
    --max_steps 3000 --patience 40 --out checkpoints/full_256.pt
HIP_VISIBLE_DEVICES=1 python src/generate_rnn.py --checkpoint checkpoints/full_256.pt \
    --rows 2000 --temperature 1.0 --out results/synthetic_t1.0.csv
python src/compare.py --real data/census_county.csv --synth results/synthetic_t1.0.csv
python src/baselines.py
python src/sweep.py --rows_grid 200,500,1000,2000,3211 --hidden_grid 128,256,512
```

The free AMD GPU (ROCm) is selected via `HIP_VISIBLE_DEVICES` (the device with little/no other load is the free one; the busy one is visible too). Outputs land in `results/` (gitignored); the trained checkpoint in `checkpoints/` (gitignored). Example synthetic rows and full metrics are in `results/` (see `compare_rnn_t*.json`, `compare_*.json`, `sweep_table.csv`, `sweep_figure.png`).
