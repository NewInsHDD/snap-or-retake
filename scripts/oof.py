"""Report per-fold and pooled out-of-fold RMSE.

    python scripts/oof.py models/reference
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def rmse(rows: pd.DataFrame) -> float:
    return float(np.sqrt(np.mean((rows["pred"] - rows["usability"]) ** 2)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Score four validation prediction files")
    parser.add_argument("folder", type=Path, help="model folder containing four *_val.csv files")
    args = parser.parse_args()
    files = sorted(args.folder.glob("*_val.csv"))
    if len(files) != 4:
        parser.error(f"expected four *_val.csv files in {args.folder}, found {len(files)}")

    folds = []
    for path in files:
        rows = pd.read_csv(path)
        missing = {"pred", "usability", "eval_ok"} - set(rows.columns)
        if missing:
            parser.error(f"{path}: missing columns {', '.join(sorted(missing))}")
        rows = rows.loc[rows["eval_ok"] == 1].copy()
        if rows.empty:
            parser.error(f"{path}: no rows with eval_ok == 1")
        for column in ("pred", "usability"):
            rows[column] = pd.to_numeric(rows[column], errors="coerce")
            if not np.isfinite(rows[column].to_numpy()).all():
                parser.error(f"{path}: {column} contains missing, nonnumeric or infinite values")
        folds.append(rows)

    for path, rows in zip(files, folds):
        print(f"{path.name}: RMSE {rmse(rows):.4f} on {len(rows)}")
    pooled = pd.concat(folds, ignore_index=True)
    print(f"out-of-fold RMSE {rmse(pooled):.4f} on {len(pooled)} photographs")


if __name__ == "__main__":
    main()
