"""CLI runner for Day 2 Task 1: Pandas Data Pre-processing with clear input error handling."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessor import (
    InputValidationError,
    load_csv_dataset,
    preprocess_pipeline,
)


DEFAULT_NUMERIC = ["age", "annual_income_k", "credit_score", "tenure_years"]
DEFAULT_CATEGORICAL = ["region", "plan_tier", "channel"]


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for tabular preprocessing."""
    parser = argparse.ArgumentParser(
        description="Clean outliers, encode categoricals, and split tabular training data."
    )
    parser.add_argument(
        "--input",
        default=str(ROOT / "data" / "sample_training_data.csv"),
        help="Path to the input CSV dataset.",
    )
    parser.add_argument("--target", default="approved", help="Target column name.")
    parser.add_argument("--test-size", type=float, default=0.25, help="Fraction for test split (0 < x < 1).")
    parser.add_argument("--iqr", type=float, default=1.5, help="IQR fence multiplier (> 0).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split reproducibility.")
    parser.add_argument("--output-dir", default="", help="Optional directory to save train/test CSVs.")
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    """Execute preprocessing and print clear messages if any input is invalid."""
    args = parse_args(argv)
    try:
        df = load_csv_dataset(args.input)
        splits, summary = preprocess_pipeline(
            df=df,
            numeric_cols=DEFAULT_NUMERIC,
            categorical_cols=DEFAULT_CATEGORICAL,
            target_col=args.target,
            iqr_multiplier=args.iqr,
            test_size=args.test_size,
            random_state=args.seed,
        )
    except InputValidationError as exc:
        print(f"[INPUT ERROR] {exc}", file=sys.stderr)
        return 1

    print("=== Pandas Data Pre-processing Summary ===")
    print(f"Input rows            : {summary['input_rows']}")
    print(f"Encoded feature cols  : {summary['encoded_feature_count']}")
    print(f"Train / Test rows     : {summary['train_rows']} / {summary['test_rows']}")
    print("Outlier handling (IQR):")
    for col, stats in summary["outliers"].items():
        print(
            f"  - {col:<16}: clipped={int(stats['outliers_clipped'])}, "
            f"bounds=[{stats['lower_bound']:.2f}, {stats['upper_bound']:.2f}]"
        )
    print(f"Encoded columns       : {list(splits.x_train.columns)}")

    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        splits.x_train.assign(**{args.target: splits.y_train}).to_csv(out_dir / "train.csv", index=False)
        splits.x_test.assign(**{args.target: splits.y_test}).to_csv(out_dir / "test.csv", index=False)
        print(f"Saved train.csv and test.csv to: {out_dir}")

    print("PREPROCESSING CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
