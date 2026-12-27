# [Day 2] Pandas Data Pre-processing — Workora AI Internship (Task 1)

This repository completes **Day 2 · Task 1: Pandas Data Pre-processing** for the Artificial Intelligence track. It pre-processes tabular training data, imputes missing values, cleans numeric outliers using IQR fences, encodes categorical features, splits datasets into train/test partitions, and validates all inputs with clear user-facing error messages.

## Project Structure
- `data/sample_training_data.csv` — Sample tabular dataset with missing values, categorical fields (`region`, `plan_tier`, `channel`), and numeric outliers.
- `src/preprocessor.py` — Validation (`InputValidationError`), IQR outlier cleaning, one-hot categorical encoding, and reproducible train/test splitting.
- `scripts/run_preprocessing.py` — CLI entry point that reports preprocessing results or prints a clear `[INPUT ERROR]` message (exit code `1`) on invalid inputs.
- `notebooks/01_pandas_data_preprocessing.ipynb` — Executed Jupyter Lab notebook demonstrating valid preprocessing and invalid-input error messages.
- `tests/test_preprocessor.py` — Unit tests verifying data cleaning, encoding, splitting, and all input validation checks.
- `environment.yml` & `requirements.txt` — Conda / pip dependencies.

---

## How to Run It

### 1. Set Up the Environment
```bash
git clone https://github.com/akshay0779/workora-pandas-data-preprocessing.git
cd workora-pandas-data-preprocessing

conda env create -f environment.yml
conda activate pandas-prep-env
python -m ipykernel install --user --name pandas-prep-env --display-name "Python (pandas-prep-env)"
```
*(Or via pip: `pip install -r requirements.txt`)*

### 2. Run the Pre-processing Pipeline
```bash
python scripts/run_preprocessing.py
```
Optional flags:
```bash
python scripts/run_preprocessing.py --input data/sample_training_data.csv --target approved --test-size 0.25 --iqr 1.5 --output-dir outputs
```

### 3. Test Invalid Input Handling
Passing a missing file, unsupported extension, or out-of-range `--test-size` prints a clear validation message:
```bash
python scripts/run_preprocessing.py --input missing.csv
python scripts/run_preprocessing.py --test-size 1.5
```

### 4. Run Unit Tests & Jupyter Lab
```bash
python -m unittest discover -s tests -v
jupyter lab notebooks/01_pandas_data_preprocessing.ipynb
```
