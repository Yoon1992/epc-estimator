#!/usr/bin/env python3
"""
Bottom-up retrofit cost estimator (v1)

Reads:
  data/material_prices_raw.csv
  data/labour_rates_raw.csv
  data/install_assumptions.csv

Returns:
  - per-measure quantities
  - material costs
  - labour low/mid/high
  - totals low/mid/high

Assumptions:
  - For each measure_id, uses the "best default" material row by choosing the median unit cost (£ per unit).
  - For labour, uses the first matching row (or you can extend selection logic similarly).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd


# -----------------------------
# Inputs
# -----------------------------
@dataclass
class BottomUpInputs:
    floor_area_sqm: float
    property_type: str          # "house", "flat", "bungalow", "unknown"
    wall_type: str              # "cavity", "solid", "unknown"
    region: str = "england_non_london"  # optional, for future filtering


# -----------------------------
# Helpers
# -----------------------------
def _data_dir(base_dir: Optional[Path] = None) -> Path:
    here = Path(__file__).resolve().parent
    return (base_dir or here) / "data"


def _to_num(x: Any) -> float:
    """Robust numeric parse: handles commas, blanks, None."""
    if x is None:
        return float("nan")
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip()
    if s == "" or s.lower() in {"nan", "none", "unknown"}:
        return float("nan")
    s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _split_csv_list(s: Any) -> List[str]:
    if s is None:
        return []
    txt = str(s).strip()
    if txt == "" or txt.lower() in {"nan", "none"}:
        return []
    return [p.strip() for p in txt.split(",") if p.strip()]


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.replace(r"\n.*", "", regex=True)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )
    return df


# -----------------------------
# Loaders
# -----------------------------
def load_materials(data_dir: Optional[Path] = None) -> pd.DataFrame:
    p = _data_dir(data_dir) / "material_prices_raw.csv"
    df = pd.read_csv(p)
    df = _normalise_columns(df)

    # numeric coercions
    for c in ["pack_size_qty", "coverage_value", "price_gbp", "vat_included"]:
        if c in df.columns:
            df[c] = df[c].map(_to_num)

    # Clean units text
    for c in ["pack_size_unit", "coverage_unit", "region", "supplier", "material_name", "measure_id"]:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip()

    return df


def load_labour(data_dir: Optional[Path] = None) -> pd.DataFrame:
    p = _data_dir(data_dir) / "labour_rates_raw.csv"
    df = pd.read_csv(p)
    df = _normalise_columns(df)

    for c in ["low_gbp", "mid_gbp", "high_gbp", "assumed_crew_size", "assumed_days"]:
        if c in df.columns:
            df[c] = df[c].map(_to_num)

    for c in ["pricing_basis", "region", "labour_type", "measure_id"]:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip().str.lower()

    return df


def load_assumptions(data_dir: Optional[Path] = None) -> pd.DataFrame:
    p = _data_dir(data_dir) / "install_assumptions.csv"
    df = pd.read_csv(p)
    df = _normalise_columns(df)

    if "multiplier" in df.columns:
        df["multiplier"] = df["multiplier"].map(_to_num)

    if "applies_to_property_type" in df.columns:
        df["applies_to_property_type"] = df["applies_to_property_type"].astype(str)

    for c in ["base_quantity_basis", "value_unit", "measure_id"]:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip().str.lower()

    return df


# -----------------------------
# Selection logic
# -----------------------------
def choose_material_row(materials: pd.DataFrame, measure_id: str, region: Optional[str] = None) -> pd.Series:
    """
    Choose a default material product row for a measure.
    Strategy (v1): compute unit_cost = price_gbp / coverage_value and pick the MEDIAN unit_cost row.
    """
    sub = materials[materials["measure_id"].str.lower() == measure_id.lower()].copy()
    if sub.empty:
        raise ValueError(f"No material rows found for measure_id='{measure_id}' in material_prices_raw.csv")

    # Optional region filter (loose): try match first, else fallback to all
    if region and "region" in sub.columns:
        region = region.strip().lower()
        sub_r = sub[sub["region"].astype(str).str.strip().str.lower().isin({region, "national", "uk"})]
        if not sub_r.empty:
            sub = sub_r

    # unit cost
    sub["unit_cost"] = sub["price_gbp"] / sub["coverage_value"]
    sub = sub.dropna(subset=["unit_cost"])
    if sub.empty:
        raise ValueError(f"Material rows exist for '{measure_id}' but unit_cost could not be computed (check price_gbp/coverage_value).")

    # pick median
    sub = sub.sort_values("unit_cost")
    median_idx = sub.index[len(sub) // 2]
    return sub.loc[median_idx]


def choose_labour_row(labour: pd.DataFrame, measure_id: str, region: Optional[str] = None) -> pd.Series:
    """
    Choose a default labour row for a measure.
    Strategy (v1): take first match; prefer matching region/national if available.
    """
    sub = labour[labour["measure_id"].str.lower() == measure_id.lower()].copy()
    if sub.empty:
        raise ValueError(f"No labour rows found for measure_id='{measure_id}' in labour_rates_raw.csv")

    if region and "region" in sub.columns:
        region = region.strip().lower()
        sub_r = sub[sub["region"].astype(str).str.strip().str.lower().isin({region, "national", "uk"})]
        if not sub_r.empty:
            sub = sub_r

    return sub.iloc[0]


# -----------------------------
# Quantity logic
# -----------------------------
def compute_quantity(assumption_row: pd.Series, inp: BottomUpInputs) -> float:
    basis = str(assumption_row.get("base_quantity_basis", "")).strip().lower()
    mult = float(assumption_row.get("multiplier", 0.0))

    if basis == "floor_area_sqm":
        return inp.floor_area_sqm * mult

    if basis == "fixed_count":
        return mult

    raise ValueError(f"Unknown base_quantity_basis='{basis}' in install_assumptions.csv")


def applies_to_property(assumption_row: pd.Series, property_type: str) -> bool:
    allowed = _split_csv_list(assumption_row.get("applies_to_property_type", "all"))
    if not allowed or allowed == ["all"]:
        return True
    return property_type.strip().lower() in {a.lower() for a in allowed}


# -----------------------------
# Main estimator
# -----------------------------
def estimate_bottom_up(inp: BottomUpInputs, data_dir: Optional[Path] = None) -> Dict[str, Any]:
    materials = load_materials(data_dir)
    labour = load_labour(data_dir)
    assumptions = load_assumptions(data_dir)

    breakdown: List[Dict[str, Any]] = []
    totals = {"materials": 0.0, "labour_low": 0.0, "labour_mid": 0.0, "labour_high": 0.0}

    for _, a in assumptions.iterrows():
        measure_id = str(a["measure_id"]).strip().lower()

        # property applicability
        if not applies_to_property(a, inp.property_type):
            continue

        # wall logic: pick ONE wall insulation route
        if measure_id == "cavity_wall_insulation" and inp.wall_type != "cavity":
            continue
        if measure_id == "solid_wall_insulation" and inp.wall_type != "solid":
            continue

        qty = compute_quantity(a, inp)
        if qty <= 0:
            continue

        # material selection + cost
        mat_row = choose_material_row(materials, measure_id, region=inp.region)
        mat_unit_cost = float(mat_row["price_gbp"]) / float(mat_row["coverage_value"])
        material_cost = qty * mat_unit_cost

        # labour selection + cost
        lab_row = choose_labour_row(labour, measure_id, region=inp.region)
        pricing_basis = str(lab_row.get("pricing_basis", "")).strip().lower()

        low = float(lab_row.get("low_gbp", 0.0))
        mid = float(lab_row.get("mid_gbp", 0.0))
        high = float(lab_row.get("high_gbp", 0.0))

        if pricing_basis == "per_job":
            labour_low, labour_mid, labour_high = low, mid, high
            labour_unit = None
        else:
            labour_low, labour_mid, labour_high = qty * low, qty * mid, qty * high
            labour_unit = pricing_basis

        totals["materials"] += material_cost
        totals["labour_low"] += labour_low
        totals["labour_mid"] += labour_mid
        totals["labour_high"] += labour_high

        breakdown.append({
            "measure_id": measure_id,
            "quantity": round(qty, 2),
            "quantity_unit": str(a.get("value_unit", "")).strip().lower(),

            "material_product": str(mat_row.get("material_name", "")).strip(),
            "material_supplier": str(mat_row.get("supplier", "")).strip(),
            "material_unit_cost": round(mat_unit_cost, 4),
            "material_cost": round(material_cost, 2),

            "labour_pricing_basis": pricing_basis,
            "labour_unit_rate_low": low if pricing_basis != "per_job" else None,
            "labour_unit_rate_mid": mid if pricing_basis != "per_job" else None,
            "labour_unit_rate_high": high if pricing_basis != "per_job" else None,
            "labour_cost_low": round(labour_low, 2),
            "labour_cost_mid": round(labour_mid, 2),
            "labour_cost_high": round(labour_high, 2),
        })

    totals_out = {
        "materials": round(totals["materials"], 2),
        "low": round(totals["materials"] + totals["labour_low"], 2),
        "mid": round(totals["materials"] + totals["labour_mid"], 2),
        "high": round(totals["materials"] + totals["labour_high"], 2),
    }

    return {
        "inputs": {
            "floor_area_sqm": inp.floor_area_sqm,
            "property_type": inp.property_type,
            "wall_type": inp.wall_type,
            "region": inp.region,
        },
        "breakdown": breakdown,
        "totals": totals_out,
    }


# -----------------------------
# Optional CLI
# -----------------------------
def _gbp(x: float) -> str:
    return f"£{x:,.0f}"


if __name__ == "__main__":
    # quick local test:
    inp = BottomUpInputs(
        floor_area_sqm=120,
        property_type="house",
        wall_type="cavity",
        region="england_non_london",
    )
    out = estimate_bottom_up(inp)

    print("\n=== Bottom-up estimate (v1) ===")
    print("Inputs:", out["inputs"])
    print("\nTotals:")
    print("  Materials:", _gbp(out["totals"]["materials"]))
    print("  Low     :", _gbp(out["totals"]["low"]))
    print("  Mid     :", _gbp(out["totals"]["mid"]))
    print("  High    :", _gbp(out["totals"]["high"]))

    print("\nBreakdown:")
    for row in out["breakdown"]:
        print(
            f"- {row['measure_id']}: qty={row['quantity']} {row['quantity_unit']}, "
            f"mat={_gbp(row['material_cost'])}, "
            f"lab(mid)={_gbp(row['labour_cost_mid'])}"
        )
    print()
