"""Average checked prediction files per image using fixed equal weights.

python scripts/blend_submissions.py first.csv second.csv --out submissions/blend.csv
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal
from pathlib import Path


def read(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["image_id", "usability"]:
            raise ValueError(f"Unexpected columns in {path}")
        rows = list(reader)
    ids = [row["image_id"] for row in rows]
    if not rows or len(ids) != len(set(ids)):
        raise ValueError(f"Empty file or duplicate IDs in {path}")
    for row in rows:
        value = Decimal(row["usability"])
        if not value.is_finite() or not 0 <= value <= 1:
            raise ValueError(f"Invalid prediction in {path}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("inputs", nargs="+", help="two or more CSVs with equal weights")
    parser.add_argument("--out", required=True)
    parser.add_argument("--sample", default="data/raw/sample_submission.csv")
    args = parser.parse_args()
    if len(args.inputs) < 2:
        parser.error("at least two input prediction files are required")
    inputs = [read(path) for path in args.inputs]
    with Path(args.sample).open(newline="", encoding="utf-8-sig") as stream:
        sample_ids = [row["image_id"] for row in csv.DictReader(stream)]
    ids = [row["image_id"] for row in inputs[0]]
    if ids != sample_ids or any([row["image_id"] for row in rows] != ids for rows in inputs):
        raise ValueError("Prediction IDs/order must match each other and the sample")
    out = Path(args.out)
    if out.resolve() in [Path(path).resolve() for path in args.inputs]:
        raise ValueError("Output must not overwrite an input")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "usability"])
        for rows in zip(*inputs):
            mean = sum((Decimal(row["usability"]) for row in rows), Decimal(0)) / len(inputs)
            writer.writerow([rows[0]["image_id"], format(mean, ".6f")])
    print(f"{len(ids)} rows -> {out}; fixed equal weights 1/{len(inputs)} per input")


if __name__ == "__main__":
    main()
