from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np

# -------------------------------------------------
# Paths (project-relative)
# -------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

CLEAN_CASES_PATH = DATA_DIR / "cases_clean.csv"
BENCHMARKS_PATH = DATA_DIR / "benchmarks.csv"
INVOICES_PATH = DATA_DIR / "invoices_raw.csv"  # optional / future


# -------------------------------------------------
# Helper functions
# -------------------------------------------------
def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalise column names:
    - remove newline + anything after it
    - strip spaces
    - lowercase
    - replace spaces with underscores
    """
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.replace(r"\n.*", "", regex=True)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )
    return df


def standardise_unknowns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert common placeholders to NaN across entire dataframe.
    """
    df = df.copy()
    return df.replace(
        {
            "unknown": np.nan,
            "Unknown": np.nan,
            "UNKNOWN": np.nan,
            "": np.nan,
            "n/a": np.nan,
            "N/A": np.nan,
            "na": np.nan,
            "NA": np.nan,
        }
    )


def coerce_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """
    Convert selected columns to numeric, coercing errors to NaN.
    Also removes commas from numbers (e.g., '12,000').
    """
    df = df.copy()
    for col in cols:
        if col in df.columns:
            series = df[col]
            series = series.astype(str).str.replace(",", "", regex=False)
            series = series.replace(["nan", "None"], np.nan)
            df[col] = pd.to_numeric(series, errors="coerce")
    return df


# -------------------------------------------------
# Load & clean CASES (pilot clean data)
# -------------------------------------------------
def load_clean_cases() -> pd.DataFrame:
    if not CLEAN_CASES_PATH.exists():
        raise FileNotFoundError(f"Missing file: {CLEAN_CASES_PATH}")

    df = pd.read_csv(CLEAN_CASES_PATH)
    df = normalise_columns(df)
    df = standardise_unknowns(df)

    df = coerce_numeric(df, cols=["total_cost_gbp", "floor_area_sqm"])

    # Flags that help filtering later
    if "floor_area_sqm" in df.columns:
        df["large_building_flag"] = df["floor_area_sqm"] > 1000

    if "total_cost_gbp" in df.columns:
        df["has_cost_flag"] = df["total_cost_gbp"].notna()

    return df


# -------------------------------------------------
# Load BENCHMARKS (validation only)
# -------------------------------------------------
def load_benchmarks() -> pd.DataFrame:
    if not BENCHMARKS_PATH.exists():
        raise FileNotFoundError(f"Missing file: {BENCHMARKS_PATH}")

    df = pd.read_csv(BENCHMARKS_PATH)
    df = normalise_columns(df)
    df = standardise_unknowns(df)

    df = coerce_numeric(df, cols=["typical_low", "typical_mid", "typical_high"])

    return df


# -------------------------------------------------
# Load INVOICES (future, optional)
# -------------------------------------------------
def load_invoices() -> pd.DataFrame | None:
    if not INVOICES_PATH.exists():
        return None

    df = pd.read_csv(INVOICES_PATH)
    df = normalise_columns(df)
    df = standardise_unknowns(df)

    # Use whichever numeric columns you later add
    numeric_candidates = [c for c in ["invoice_amount_gbp", "amount_gbp", "cost_gbp"] if c in df.columns]
    if numeric_candidates:
        df = coerce_numeric(df, cols=[numeric_candidates[0]])

    return df


# -------------------------------------------------
# Public interface
# -------------------------------------------------
def load_epc_data() -> dict[str, pd.DataFrame | None]:
    return {
        "cases_clean": load_clean_cases(),
        "benchmarks": load_benchmarks(),
        "invoices": load_invoices(),
    }
