"""Module 1 (Part A): Clinical Data Validation & Cleaning Pipeline (FR-1.1, FR-1.2)."""

from pathlib import Path
from typing import Tuple
import pandas as pd

REQUIRED_COLUMNS = [
    "Patient_ID",
    "Age",
    "Biomarker_Level",
    "Pre_Existing_Conditions",
    "Vaccine_Dose_mcg",
    "Prior_Reaction_History",
    "Reaction_Score",
]

NUMERIC_COLS = ["Age", "Biomarker_Level", "Vaccine_Dose_mcg"]
CATEGORICAL_COL = "Prior_Reaction_History"
TARGET_COL = "Reaction_Score"


def validate_columns(df: pd.DataFrame) -> None:
    """FR-1.1: Raise a named ValueError if any of the 7 required columns are missing."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s) in patient dataset: {missing}")


def load_and_clean_patient_data(
    raw_path: str = "data/patient_records.csv",
    clean_out_path: str = "data/patient_records_clean.csv",
) -> Tuple[pd.DataFrame, dict]:
    """Load patient_records.csv safely (preserving literal 'None' category) and impute."""
    # keep_default_na=False prevents Pandas from turning valid 'None' history into NaN
    df = pd.read_csv(raw_path, keep_default_na=False)
    validate_columns(df)

    # Convert empty strings to proper NaN before numeric parsing and imputation
    df = df.replace("", pd.NA)
    for col in NUMERIC_COLS + ["Pre_Existing_Conditions", TARGET_COL]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    missing_before = {col: int(df[col].isna().sum()) for col in REQUIRED_COLUMNS}

    # FR-1.2: Impute missing Biomarker_Level (and any numeric) with column median
    biomarker_median = float(df["Biomarker_Level"].median())
    for col in NUMERIC_COLS:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # FR-1.2: Impute missing Prior_Reaction_History with column mode ('None')
    prior_mode = str(df[CATEGORICAL_COL].mode().iloc[0])
    df[CATEGORICAL_COL] = df[CATEGORICAL_COL].fillna(prior_mode).astype(str)

    # Ensure clean integer types for count/target columns
    df["Age"] = df["Age"].round().astype(int)
    df["Pre_Existing_Conditions"] = df["Pre_Existing_Conditions"].round().astype(int)
    df[TARGET_COL] = df[TARGET_COL].round().astype(int)

    # Strict FR-1.2 verification: zero nulls remaining
    total_nulls = int(df.isnull().sum().sum())
    assert total_nulls == 0, f"Cleaning failed: {total_nulls} nulls remain!"

    if clean_out_path:
        Path(clean_out_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(clean_out_path, index=False)

    audit = {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "missing_before": missing_before,
        "biomarker_median_used": round(biomarker_median, 4),
        "prior_reaction_mode_used": prior_mode,
        "missing_after": int(df.isnull().sum().sum()),
        "target_distribution": df[TARGET_COL].value_counts().to_dict(),
    }
    return df, audit


if __name__ == "__main__":
    clean_df, summary = load_and_clean_patient_data()
    print("=== Module 1 Data Cleaning Audit ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")