#!/usr/bin/env python3
"""Helpers for turning the census dataframe into RNN training text and back."""
import csv
import io

BOS = "\x01"  # single control character, never appears in the census text


def rows_to_text(rows):
    """Encode an iterable of rows (list of values) as CSV text with proper quoting.

    Geography names contain commas, so QUOTE_MINIMAL is required.
    """
    out_io = io.StringIO()
    writer = csv.writer(out_io, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
    for row in rows:
        writer.writerow([str(v) for v in row])
    return out_io.getvalue()


def dataframe_to_text(df, columns=None):
    cols = columns or list(df.columns)
    rows = [list(r) for _, r in df[cols].iterrows()]
    return rows_to_text(rows)


def dataframe_to_text_with_bos(df, columns=None):
    """Each row prefixed with BOS: the generation context (BOS) is the same for every row."""
    lines = [line for line in dataframe_to_text(df, columns).splitlines(keepends=True) if line.strip()]
    return "".join(BOS + line for line in lines)


def without_bos(text):
    if text.startswith(BOS):
        return text[len(BOS):]
    return text


def text_to_rows(text):
    """Parse CSV-like text back into rows (one list per line)."""
    rows = []
    for row in csv.reader(io.StringIO(text)):
        if not row:
            continue
        rows.append(row)
    return rows


def parse_generated_rows(text, columns=None):
    """Parse generated text; return (rows, validity_report)."""
    cols = columns or ["geography_name", "total_population", "median_household_age",
                       "poverty_count", "median_household_income", "housing_units",
                       "median_gross_rent", "avg_household_size"]
    n_cols = len(cols)
    raw = text_to_rows(text)
    valid = 0
    mismatch = 0
    type_fail = 0
    parsed = []
    for row in raw:
        if len(row) != n_cols:
            mismatch += 1
            continue
        try:
            geo = row[0].strip()
            nums = [float(x) for x in row[1:]]
            if any((v != v) or v is None for v in nums):
                raise ValueError("NaN")
            if any(v < 0 for v in nums):
                raise ValueError("negative")
            if not geo:
                raise ValueError("empty geo")
        except ValueError:
            type_fail += 1
            continue
        parsed.append(row)
        valid += 1
    return parsed, {
        "total_lines": len(raw),
        "valid_rows": valid,
        "validity_rate": valid / max(1, len(raw)),
        "column_count_mismatch": mismatch,
        "type_parse_failure": type_fail,
    }


NUMERIC_COLUMNS = ["total_population", "median_household_age", "poverty_count",
                   "median_household_income", "housing_units",
                   "median_gross_rent", "avg_household_size"]
GEO_COLUMN = "geography_name"
