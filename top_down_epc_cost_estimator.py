#!/usr/bin/env python3
"""
EPC Retrofit Cost Estimator (Rule-based v1 + optional calibration + data health)

Run locally:
  python epc_cost_estimator.py --property_type house --current_epc_band E --target_epc_band C \
    --floor_area_sqm 120 --region england_non_london --wall_type solid --calibrate

Notes:
- Rule-based measures + multipliers produce a benchmark estimate.
- If --calibrate is provided, we scale the mid estimate to match the median of
  your clean cases (cases_clean.csv), when available.
- Prints a small data health summary so you always know what your pilot data supports.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional

# Local loader (your module)
from data_loader import load_epc_data

Band = Literal["A", "B", "C", "D", "E", "F", "G"]
Region = Literal["london", "england_non_london", "scotland", "wales"]
PropertyType = Literal["house", "flat", "bungalow", "unknown"]
WallType = Literal["cavity", "solid", "unknown"]

BAND_TO_NUM: Dict[Band, int] = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7}

# Baseline benchmark costs (GBP) - you can update later from invoices/clean cases
MEASURE_COSTS: Dict[str, Dict[str, float]] = {
    "loft_insulation": {"low": 800, "mid": 1200, "high": 2000},
    "cavity_wall_insulation": {"low": 2000, "mid": 2700, "high": 3500},
    "solid_wall_insulation": {"low": 9000, "mid": 13000, "high": 18000},
    "floor_insulation": {"low": 2000, "mid": 4000, "high": 7000},
    "double_glazing": {"low": 5000, "mid": 8000, "high": 12000},
    "heat_pump": {"low": 12000, "mid": 16000, "high": 22000},
    "boiler_upgrade": {"low": 3000, "mid": 4000, "high": 5500},
    "airtightness": {"low": 1500, "mid": 3000, "high": 6000},
}

REGION_MULTIPLIER: Dict[Region, float] = {
    "london": 1.25,
    "england_non_london": 1.00,
    "scotland": 1.10,
    "wales": 1.05,
}

PROPERTY_MULTIPLIER: Dict[PropertyType, float] = {
    "house": 1.00,
    "flat": 0.90,
    "bungalow": 1.05,
    "unknown": 1.00,
}


@dataclass
class Inputs:
    property_type: PropertyType
    current_epc_band: Band
    target_epc_band: Band
    floor_area_sqm: float
    region: Region
    wall_type: WallType


def band_gap(current: Band, target: Band) -> int:
    return max(0, BAND_TO_NUM[current] - BAND_TO_NUM[target])


def area_multiplier(area: float) -> float:
    if area < 70:
        return 0.90
    if area < 120:
        return 1.00
    if area < 180:
        return 1.15
    return 1.30


def default_measures(gap: int, wall_type: WallType) -> List[str]:
    """
    Rule-based bundle.

    Key behaviour:
    - Always start with loft insulation (v1 assumption).
    - If wall_type is unknown, default to cavity insulation (cheaper, less risky)
      instead of forcing solid wall insulation.
    - For bigger EPC jumps, add floor/glazing/heat pump, then airtightness for deep retrofit.
    """
    measures: List[str] = []

    measures.append("loft_insulation")

    if wall_type == "solid":
        measures.append("solid_wall_insulation")
    else:
        measures.append("cavity_wall_insulation")  # cavity OR unknown

    if gap >= 2:
        measures.append("floor_insulation")
        measures.append("double_glazing")
        measures.append("heat_pump")

    if gap >= 3:
        measures.append("airtightness")

    return measures


def sum_costs(measures: List[str]) -> Dict[str, float]:
    totals = {"low": 0.0, "mid": 0.0, "high": 0.0}
    for m in measures:
        if m not in MEASURE_COSTS:
            raise ValueError(f"Unknown measure key: {m}")
        for k in totals:
            totals[k] += MEASURE_COSTS[m][k]
    return totals


def apply_multipliers(costs: Dict[str, float], inp: Inputs) -> Dict[str, float]:
    mult = area_multiplier(inp.floor_area_sqm) * REGION_MULTIPLIER[inp.region] * PROPERTY_MULTIPLIER[inp.property_type]
    return {k: v * mult for k, v in costs.items()}


def format_gbp(x: float) -> str:
    return f"£{x:,.0f}"


def print_data_health() -> None:
    """
    Prints a quick summary of what your pilot clean dataset supports right now.
    Never crashes the estimator if files are missing.
    """
    try:
        data = load_epc_data()
        df = data.get("cases_clean")
        if df is None:
            print("\n--- Data health ---")
            print("No cases_clean data loaded.")
            return

        n = len(df)
        n_cost = int(df["total_cost_gbp"].notna().sum()) if "total_cost_gbp" in df.columns else 0
        n_area = int(df["floor_area_sqm"].notna().sum()) if "floor_area_sqm" in df.columns else 0
        n_large = int(df["large_building_flag"].sum()) if "large_building_flag" in df.columns else 0

        print("\n--- Data health (cases_clean.csv) ---")
        print(f"Rows: {n}")
        print(f"Has numeric cost: {n_cost}")
        print(f"Has floor area:   {n_area}")
        print(f"Large building flagged (>1000 sqm): {n_large}")
    except Exception as e:
        print("\n--- Data health ---")
        print(f"Could not read data health due to: {e}")


def compute_calibration_scale(exclude_large_buildings: bool = True) -> Optional[float]:
    """
    Optional calibration: scales the mid-estimate so it matches the median total_cost_gbp
    from cases_clean.csv (when numeric costs exist).

    By default, excludes rows flagged as large buildings (>1000 sqm) from calibration
    to avoid mixing per-home vs whole-building/programme costs.

    Returns:
        scale factor (float) or None if insufficient data.
    """
    try:
        data = load_epc_data()
        df = data.get("cases_clean")
        if df is None or "total_cost_gbp" not in df.columns:
            return None

        work = df.copy()
        if exclude_large_buildings and "large_building_flag" in work.columns:
            work = work[~work["large_building_flag"]]

        costs = work["total_cost_gbp"].dropna()
        if len(costs) < 3:
            return None

        median_real = float(costs.median())

        # Reference "typical home" used to compute baseline mid estimate before scaling
        ref_inp = Inputs(
            property_type="house",
            current_epc_band="E",
            target_epc_band="C",
            floor_area_sqm=100.0,
            region="england_non_london",
            wall_type="cavity",
        )
        gap = band_gap(ref_inp.current_epc_band, ref_inp.target_epc_band)
        ref_measures = default_measures(gap, ref_inp.wall_type)
        ref_mid = apply_multipliers(sum_costs(ref_measures), ref_inp)["mid"]

        if ref_mid <= 0:
            return None

        return median_real / ref_mid

    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="EPC Retrofit Cost Estimator (Rule-based v1)")
    parser.add_argument("--property_type", choices=["house", "flat", "bungalow", "unknown"], default="house")
    parser.add_argument("--current_epc_band", choices=list(BAND_TO_NUM.keys()), required=True)
    parser.add_argument("--target_epc_band", choices=list(BAND_TO_NUM.keys()), default="C")
    parser.add_argument("--floor_area_sqm", type=float, required=True)
    parser.add_argument("--region", choices=["london", "england_non_london", "scotland", "wales"], required=True)
    parser.add_argument("--wall_type", choices=["cavity", "solid", "unknown"], default="unknown")
    parser.add_argument("--measures", type=str, default="", help="Optional comma-separated measures to override defaults")
    parser.add_argument("--calibrate", action="store_true", help="Scale results using median of clean cases (pilot)")
    parser.add_argument(
        "--no_health",
        action="store_true",
        help="Disable printing data health summary (cases_clean.csv).",
    )
    parser.add_argument(
        "--include_large_in_calibration",
        action="store_true",
        help="Include large building rows (>1000 sqm) when calibrating (NOT recommended).",
    )

    args = parser.parse_args()

    if not args.no_health:
        print_data_health()

    inp = Inputs(
        property_type=args.property_type,
        current_epc_band=args.current_epc_band,
        target_epc_band=args.target_epc_band,
        floor_area_sqm=args.floor_area_sqm,
        region=args.region,
        wall_type=args.wall_type,
    )

    gap = band_gap(inp.current_epc_band, inp.target_epc_band)

    if args.measures.strip():
        measures = [m.strip() for m in args.measures.split(",") if m.strip()]
    else:
        measures = default_measures(gap, inp.wall_type)

    base_costs = sum_costs(measures)
    final_costs = apply_multipliers(base_costs, inp)

    # Optional pilot calibration
    scale = None
    if args.calibrate:
        scale = compute_calibration_scale(exclude_large_buildings=not args.include_large_in_calibration)
        if scale is not None:
            final_costs = {k: v * scale for k, v in final_costs.items()}

    print("\n=== EPC Retrofit Cost Estimate (v1) ===")
    print(f"Property: {inp.property_type}, {inp.floor_area_sqm:.0f} sqm, region={inp.region}, wall={inp.wall_type}")
    print(f"EPC: {inp.current_epc_band} → {inp.target_epc_band} (band_gap={gap})")
    print("Measures:", ", ".join(measures))

    print("\nEstimated cost range:")
    print("  Low :", format_gbp(final_costs["low"]))
    print("  Mid :", format_gbp(final_costs["mid"]))
    print("  High:", format_gbp(final_costs["high"]))

    if args.calibrate:
        if scale is None:
            print("\nCalibration: ON (but insufficient clean numeric costs to scale safely).")
        else:
            print(f"\nCalibration: ON (scaled by factor {scale:.2f} using median of clean cases).")
            if not args.include_large_in_calibration:
                print("Calibration filter: excluded large buildings (>1000 sqm).")
            else:
                print("Calibration filter: included large buildings (>1000 sqm).")
    else:
        print("\nCalibration: OFF (benchmark-only).")

    print("\nNote: Rule-based v1. Benchmarks now; calibrate with invoices later.\n")


if __name__ == "__main__":
    main()
