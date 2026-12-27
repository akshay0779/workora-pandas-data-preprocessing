"""Unit tests for Pandas Data Pre-processing and invalid-input error handling."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from scripts.run_preprocessing import main as cli_main
from src.preprocessor import InputValidationError, load_csv_dataset, preprocess_pipeline

ROOT = Path(__file__).resolve().parents[1]


class TestPreprocessor(unittest.TestCase):
    """Validate cleaning, encoding, splitting, and clear input error messages."""

    def setUp(self) -> None:
        self.sample_df = load_csv_dataset(ROOT / "data" / "sample_training_data.csv")
        self.num_cols = ["age", "annual_income_k", "credit_score", "tenure_years"]
        self.cat_cols = ["region", "plan_tier", "channel"]

    def test_full_pipeline_succeeds_and_clips_outliers(self) -> None:
        splits, summary = preprocess_pipeline(
            self.sample_df,
            numeric_cols=self.num_cols,
            categorical_cols=self.cat_cols,
            target_col="approved",
            test_size=0.25,
            random_state=42,
        )
        self.assertEqual(summary["train_rows"] + summary["test_rows"], len(self.sample_df))
        self.assertFalse(splits.x_train.isna().any().any())
        self.assertFalse(splits.x_test.isna().any().any())
        self.assertGreaterEqual(int(summary["outliers"]["annual_income_k"]["outliers_clipped"]), 1)
        self.assertGreaterEqual(int(summary["outliers"]["age"]["outliers_clipped"]), 1)
        self.assertIn("region_north", splits.x_train.columns)

    def test_missing_file_raises_clear_message(self) -> None:
        with self.assertRaises(InputValidationError) as ctx:
            load_csv_dataset(ROOT / "data" / "does_not_exist.csv")
        self.assertIn("Input file not found", str(ctx.exception))

    def test_wrong_extension_and_empty_csv_messages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            txt_path = Path(tmp) / "bad.txt"
            txt_path.write_text("a,b\n1,2\n", encoding="utf-8")
            with self.assertRaises(InputValidationError) as ctx_ext:
                load_csv_dataset(txt_path)
            self.assertIn("Unsupported file type", str(ctx_ext.exception))

            empty_csv = Path(tmp) / "empty.csv"
            empty_csv.write_text("", encoding="utf-8")
            with self.assertRaises(InputValidationError) as ctx_empty:
                load_csv_dataset(empty_csv)
            self.assertIn("completely empty", str(ctx_empty.exception))

    def test_missing_columns_bad_dtype_and_bad_params(self) -> None:
        bad_cols = self.sample_df.drop(columns=["credit_score"])
        with self.assertRaises(InputValidationError) as ctx_col:
            preprocess_pipeline(bad_cols, self.num_cols, self.cat_cols, "approved")
        self.assertIn("Missing required column(s): ['credit_score']", str(ctx_col.exception))

        bad_dtype = self.sample_df.copy()
        bad_dtype["age"] = "not_a_number"
        with self.assertRaises(InputValidationError) as ctx_dtype:
            preprocess_pipeline(bad_dtype, self.num_cols, self.cat_cols, "approved")
        self.assertIn("contains non-numeric values", str(ctx_dtype.exception))

        with self.assertRaises(InputValidationError) as ctx_split:
            preprocess_pipeline(self.sample_df, self.num_cols, self.cat_cols, "approved", test_size=1.5)
        self.assertIn("Invalid test_size=1.5", str(ctx_split.exception))

        with self.assertRaises(InputValidationError) as ctx_iqr:
            preprocess_pipeline(self.sample_df, self.num_cols, self.cat_cols, "approved", iqr_multiplier=-1.0)
        self.assertIn("Invalid iqr_multiplier=-1.0", str(ctx_iqr.exception))

    def test_cli_returns_nonzero_on_invalid_input(self) -> None:
        exit_code = cli_main(["--input", str(ROOT / "data" / "missing.csv")])
        self.assertEqual(exit_code, 1)

    def test_notebook_syntax(self) -> None:
        nb = json.loads((ROOT / "notebooks" / "01_pandas_data_preprocessing.ipynb").read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]), filename=f"cell_{idx}")


if __name__ == "__main__":
    unittest.main()
