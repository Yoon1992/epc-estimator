import os
import csv
import math
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import pandas as pd
from flask import Flask, request, render_template_string

from top_down_epc_cost_estimator import (
    Inputs,
    band_gap,
    default_measures,
    format_gbp,
)

# -----------------------------
# File paths
# -----------------------------
BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "data")

ASSUMPTIONS_CSV = os.path.join(DATA_DIR, "assumptions.csv")
MATERIAL_CSV = os.path.join(DATA_DIR, "material_prices_raw.csv")
LABOUR_CSV = os.path.join(DATA_DIR, "labour_rates_raw.csv")
SYSTEM_MULT_CSV = os.path.join(DATA_DIR, "system_multipliers.csv")
DELIVERY_UPLIFT_CSV = os.path.join(DATA_DIR, "delivery_uplift.csv")

LOG_PATH = os.path.join(BASE_DIR, "logs", "estimates_log.csv")

# -----------------------------
# Envelope factors
# -----------------------------
ENVELOPE_FACTORS = {
    "detached": 2.8,
    "semi": 2.2,
    "terrace": 1.8,
    "bungalow": 2.6,
    "flat_lowrise": 0.9,
    "flat_highrise": 0.6,
}

# Delivered cost-per-sqm caps (sanity layer)
CPS_CAPS = {
    "london": (500, 1300),
    "england_non_london": (350, 1000),
    "scotland": (350, 1000),
    "wales": (350, 1000),
}

# -----------------------------
# CSV loading (reload each request so you don't need restart)
# -----------------------------
def read_csv_safe(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.read_csv(path, sep="\t", encoding="utf-8-sig")


def load_all_data() -> Dict[str, pd.DataFrame]:
    return {
        "assumptions": read_csv_safe(ASSUMPTIONS_CSV),
        "materials": read_csv_safe(MATERIAL_CSV),
        "labour": read_csv_safe(LABOUR_CSV),
        "system_mult": read_csv_safe(SYSTEM_MULT_CSV),
        "uplift": read_csv_safe(DELIVERY_UPLIFT_CSV),
    }


# -----------------------------
# Helpers
# -----------------------------
def safe_float(x, default=0.0) -> float:
    try:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return float(default)
        s = str(x).replace(",", "").strip()
        if s == "":
            return float(default)
        return float(s)
    except Exception:
        return float(default)


def ceil_div(a: float, b: float) -> int:
    if b <= 0:
        return 0
    return int(math.ceil(a / b))


def parse_applies_to(s: str) -> List[str]:
    if s is None:
        return ["all"]
    ss = str(s).strip()
    if ss == "" or ss.lower() == "nan":
        return ["all"]
    return [t.strip() for t in ss.split(",") if t.strip()]


def compute_external_wall_area(floor_area: float, dwelling_form: str) -> float:
    factor = ENVELOPE_FACTORS.get(dwelling_form, 1.8)
    return float(floor_area) * float(factor)


def pick_row_by_region(df: pd.DataFrame, measure_id: str, region: str) -> Optional[pd.Series]:
    if df.empty or "measure_id" not in df.columns:
        return None
    cand = df.loc[df["measure_id"] == measure_id]
    if cand.empty:
        return None

    if "region" in cand.columns:
        exact = cand.loc[cand["region"] == region]
        if not exact.empty:
            return exact.iloc[0]
        nat = cand.loc[cand["region"].isin(["national", "uk", "UK", "National"])]
        if not nat.empty:
            return nat.iloc[0]

    return cand.iloc[0]


def get_system_multiplier(system_mult_df: pd.DataFrame, measure_id: str, band: str) -> float:
    if system_mult_df.empty:
        return 1.0
    row = system_mult_df.loc[system_mult_df["measure_id"] == measure_id]
    if row.empty:
        return 1.0
    col = {
        "low": "material_system_multiplier_low",
        "mid": "material_system_multiplier_mid",
        "high": "material_system_multiplier_high",
    }[band]
    return safe_float(row.iloc[0].get(col, 1.0), 1.0)


def get_delivery_uplift(uplift_df: pd.DataFrame, gap: int, band: str) -> float:
    if uplift_df.empty or "gap" not in uplift_df.columns:
        return {"low": 0.15, "mid": 0.25, "high": 0.35}[band]
    row = uplift_df.loc[uplift_df["gap"] == gap]
    if row.empty:
        return {"low": 0.15, "mid": 0.25, "high": 0.35}[band]
    col = {
        "low": "delivery_uplift_low",
        "mid": "delivery_uplift_mid",
        "high": "delivery_uplift_high",
    }[band]
    return safe_float(
        row.iloc[0].get(col, 0.25),
        {"low": 0.15, "mid": 0.25, "high": 0.35}[band],
    )


def material_component_cost(
    material_df: pd.DataFrame,
    measure_id: str,
    qty: float,
    qty_unit: str,
    region: str,
) -> Tuple[float, List[str]]:
    warnings: List[str] = []
    row = pick_row_by_region(material_df, measure_id, region)
    if row is None:
        warnings.append(f"Missing material price row for {measure_id}.")
        return 0.0, warnings

    coverage_value = safe_float(row.get("coverage_value", 0), 0)
    coverage_unit = str(row.get("coverage_unit", "")).strip().lower()
    price = safe_float(row.get("price_gbp", 0), 0)

    qty_unit_norm = str(qty_unit).strip().lower()

    if price <= 0:
        warnings.append(f"Material price is £0 or missing for {measure_id}.")
        return 0.0, warnings

    if coverage_value <= 0:
        packs = ceil_div(qty, 1.0)
        return packs * price, warnings

    if coverage_unit != qty_unit_norm:
        warnings.append(
            f"Unit mismatch for {measure_id} materials (coverage_unit={coverage_unit}, qty_unit={qty_unit_norm}). Using 1:1 pack assumption."
        )
        packs = ceil_div(qty, 1.0)
        return packs * price, warnings

    packs = ceil_div(qty, coverage_value)
    return packs * price, warnings


def labour_cost(
    labour_df: pd.DataFrame,
    measure_id: str,
    qty: float,
    band: str,
    region: str,
) -> Tuple[float, List[str]]:
    warnings: List[str] = []
    row = pick_row_by_region(labour_df, measure_id, region)
    if row is None:
        warnings.append(f"Missing labour rate row for {measure_id}.")
        return 0.0, warnings

    pricing_basis = str(row.get("pricing_basis", "")).strip().lower()
    rate = safe_float(
        row.get({"low": "low_gbp", "mid": "mid_gbp", "high": "high_gbp"}[band], 0),
        0,
    )

    if rate <= 0:
        warnings.append(f"Labour rate is £0 or missing for {measure_id} ({band}).")
        return 0.0, warnings

    if pricing_basis in ["per_sqm", "per_window", "per_system"]:
        return qty * rate, warnings
    if pricing_basis == "per_job":
        return rate, warnings

    warnings.append(f"Unknown pricing_basis '{pricing_basis}' for {measure_id}. Using qty * rate.")
    return qty * rate, warnings


def build_quantities(
    assumptions_df: pd.DataFrame,
    property_type: str,
    floor_area: float,
    external_wall_area: float,
    measures: List[str],
) -> Tuple[List[Dict], List[str]]:
    warnings: List[str] = []
    rows: List[Dict] = []

    if assumptions_df.empty:
        return [], ["assumptions.csv is missing or empty."]

    for _, r in assumptions_df.iterrows():
        measure_id = str(r.get("measure_id", "")).strip()
        if measure_id == "" or measure_id not in measures:
            continue

        applies = parse_applies_to(r.get("applies_to_property_type", "all"))
        if "all" not in applies and property_type not in applies:
            continue

        basis = str(r.get("base_quantity_basis", "")).strip()
        mult = safe_float(r.get("multiplier", 1.0), 1.0)
        unit = str(r.get("value_unit", "")).strip()

        if basis == "floor_area_sqm":
            basis_val = floor_area
        elif basis == "external_wall_area_sqm":
            basis_val = external_wall_area
        elif basis == "fixed_count":
            basis_val = 1.0
        else:
            warnings.append(
                f"Unknown base_quantity_basis '{basis}' for {measure_id}. Defaulting to floor_area_sqm."
            )
            basis_val = floor_area

        qty = float(basis_val) * float(mult)

        rows.append(
            {
                "measure_id": measure_id,
                "quantity": qty,
                "quantity_unit": unit,
                "basis": basis,
                "multiplier": mult,
            }
        )

    existing = {x["measure_id"] for x in rows}
    for m in measures:
        if m not in existing:
            warnings.append(f"Measure '{m}' not found in assumptions.csv (no quantity rule).")

    return rows, warnings


def caps_and_warnings(delivered_cost: float, floor_area: float, region: str) -> Tuple[float, List[str]]:
    warnings: List[str] = []
    capped = float(delivered_cost)

    if floor_area and floor_area > 0:
        cps = delivered_cost / floor_area
        low_cap, high_cap = CPS_CAPS.get(region, (350, 1000))

        if cps < low_cap:
            warnings.append(f"Estimate looks low (£{cps:,.0f}/sqm). Capped to £{low_cap}/sqm.")
            capped = low_cap * floor_area
        elif cps > high_cap:
            warnings.append(f"Estimate looks high (£{cps:,.0f}/sqm). Capped to £{high_cap}/sqm.")
            capped = high_cap * floor_area

    return capped, warnings


def logic_warnings(gap: int, wall_type: str, measures: List[str]) -> List[str]:
    w: List[str] = []
    if gap >= 3:
        has_wall = ("solid_wall_insulation" in measures) or ("cavity_wall_insulation" in measures)
        if not has_wall:
            w.append("Large EPC gap without wall insulation is often unrealistic. Consider adding wall insulation.")
    if wall_type == "solid" and "cavity_wall_insulation" in measures:
        w.append("Selected cavity wall insulation but wall type is solid. Check wall type.")
    if wall_type == "cavity" and "solid_wall_insulation" in measures:
        w.append("Selected solid wall insulation but wall type is cavity. Check wall type.")
    return w


def estimate_bottom_up_v2(
    data: Dict[str, pd.DataFrame],
    property_type: str,
    wall_type: str,
    region: str,
    floor_area: float,
    dwelling_form: str,
    gap: int,
    measures: List[str],
) -> Dict:
    warnings: List[str] = []

    assumptions_df = data["assumptions"]
    material_df = data["materials"]
    labour_df = data["labour"]
    system_mult_df = data["system_mult"]
    uplift_df = data["uplift"]

    external_wall_area = compute_external_wall_area(floor_area, dwelling_form)

    qty_rows, qty_warn = build_quantities(
        assumptions_df, property_type, floor_area, external_wall_area, measures
    )
    warnings.extend(qty_warn)

    breakdown: List[Dict] = []
    band_totals = {"low": 0.0, "mid": 0.0, "high": 0.0}
    band_uplifts = {b: get_delivery_uplift(uplift_df, gap, b) for b in ["low", "mid", "high"]}

    for row in qty_rows:
        measure_id = row["measure_id"]
        qty = row["quantity"]
        qty_unit = row["quantity_unit"]

        mat_component, mw = material_component_cost(material_df, measure_id, qty, qty_unit, region)
        warnings.extend(mw)

        sys_mult_low = get_system_multiplier(system_mult_df, measure_id, "low")
        sys_mult_mid = get_system_multiplier(system_mult_df, measure_id, "mid")
        sys_mult_high = get_system_multiplier(system_mult_df, measure_id, "high")

        mat_system_low = mat_component * sys_mult_low
        mat_system_mid = mat_component * sys_mult_mid
        mat_system_high = mat_component * sys_mult_high

        lab_low, lw1 = labour_cost(labour_df, measure_id, qty, "low", region)
        lab_mid, lw2 = labour_cost(labour_df, measure_id, qty, "mid", region)
        lab_high, lw3 = labour_cost(labour_df, measure_id, qty, "high", region)
        warnings.extend(lw1 + lw2 + lw3)

        tech_low = mat_system_low + lab_low
        tech_mid = mat_system_mid + lab_mid
        tech_high = mat_system_high + lab_high

        breakdown.append(
            {
                "measure_id": measure_id,
                "quantity": qty,
                "quantity_unit": qty_unit,
                "material_component_cost": mat_component,
                "material_system_low": mat_system_low,
                "material_system_mid": mat_system_mid,
                "material_system_high": mat_system_high,
                "labour_low": lab_low,
                "labour_mid": lab_mid,
                "labour_high": lab_high,
                "technical_low": tech_low,
                "technical_mid": tech_mid,
                "technical_high": tech_high,
            }
        )

        band_totals["low"] += tech_low
        band_totals["mid"] += tech_mid
        band_totals["high"] += tech_high

    delivered = {b: band_totals[b] * (1 + band_uplifts[b]) for b in ["low", "mid", "high"]}

    capped: Dict[str, float] = {}
    for b in ["low", "mid", "high"]:
        capped[b], cap_warn = caps_and_warnings(delivered[b], floor_area, region)
        if b == "mid":
            warnings.extend(cap_warn)

    warnings.extend(logic_warnings(gap, wall_type, measures))
    warnings = list(dict.fromkeys([x for x in warnings if x]))

    return {
        "external_wall_area_sqm": external_wall_area,
        "technical_totals": band_totals,
        "delivery_uplifts": band_uplifts,
        "delivered_totals": delivered,
        "totals_capped": capped,
        "breakdown": breakdown,
        "warnings": warnings,
    }


# -----------------------------
# Logging
# -----------------------------
def log_estimate(form, result):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    file_exists = os.path.exists(LOG_PATH)

    row = {
        "timestamp_utc": datetime.utcnow().isoformat(timespec="seconds"),
        "property_type": form["property_type"],
        "dwelling_form": form.get("dwelling_form", ""),
        "current_epc_band": form["current_epc_band"],
        "target_epc_band": form["target_epc_band"],
        "floor_area_sqm": form["floor_area_sqm"],
        "region": form["region"],
        "wall_type": form["wall_type"],
        "band_gap": result["gap"],
        "measures": result["measures"],
        "low_gbp": result["low"],
        "mid_gbp": result["mid"],
        "high_gbp": result["high"],
        "low_num": float(result["low"].replace("£", "").replace(",", "")),
        "mid_num": float(result["mid"].replace("£", "").replace(",", "")),
        "high_num": float(result["high"].replace("£", "").replace(",", "")),
        "external_wall_area_sqm": result.get("external_wall_area_sqm", ""),
        "delivery_uplift_low": result.get("delivery_uplift_low", ""),
        "delivery_uplift_mid": result.get("delivery_uplift_mid", ""),
        "delivery_uplift_high": result.get("delivery_uplift_high", ""),
        "warnings": " | ".join(result.get("warnings", []))[:2000],
    }

    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


# -----------------------------
# Flask app
# -----------------------------
app = Flask(__name__)

HTML = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>EPC Retrofit Cost Estimator</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">

  <style>
    :root{
      --bg:#f6f7fb;
      --card:#ffffff;
      --text:#111827;
      --muted:#6b7280;
      --line:#e5e7eb;
      --shadow:0 10px 30px rgba(17,24,39,.08);
      --red:#d4002a;
      --red2:#b60024;
      --chip:#f2f4f8;
      --warn-bg:#fff2cc;
      --warn-border:#ffd24d;
    }

    *{box-sizing:border-box}
    body{
      margin:0;
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial, "Apple Color Emoji","Segoe UI Emoji";
      color:var(--text);
      background:var(--bg);
    }

    .topbar{
      background:var(--card);
      border-bottom:1px solid var(--line);
      position:sticky; top:0; z-index:10;
    }
    .topbar-inner{
      max-width:1200px;
      margin:0 auto;
      padding:16px 18px;
      display:flex;
      align-items:center;
      justify-content:space-between;
      gap:16px;
    }
    .brand{
      display:flex; align-items:center; gap:10px;
      font-weight:800;
      letter-spacing:.2px;
    }
    .logo{
      width:34px; height:34px;
      border-radius:10px;
      background: linear-gradient(135deg, var(--red), #ff5a77);
      box-shadow: 0 10px 20px rgba(212,0,42,.25);
    }
    .subtitle{
      color:var(--muted);
      font-size:13px;
      margin-top:2px;
      font-weight:500;
    }
    .badge{
      display:inline-flex;
      align-items:center;
      gap:8px;
      padding:8px 10px;
      border:1px solid var(--line);
      border-radius:999px;
      background:#fff;
      color:var(--muted);
      font-size:12px;
      white-space:nowrap;
    }
    .dot{
      width:8px; height:8px; border-radius:99px;
      background: var(--red);
      box-shadow: 0 0 0 4px rgba(212,0,42,.12);
    }

    .wrap{
      max-width:1200px;
      margin:0 auto;
      padding:18px;
    }
    .grid{
      display:grid;
      grid-template-columns: 380px 1fr;
      gap:18px;
      align-items:start;
    }
    @media (max-width: 980px){
      .grid{grid-template-columns:1fr;}
    }

    .card{
      background:var(--card);
      border:1px solid var(--line);
      border-radius:16px;
      box-shadow: var(--shadow);
      overflow:hidden;
    }
    .card-h{
      padding:16px 16px 10px 16px;
      border-bottom:1px solid var(--line);
      background: #fff;
    }
    .card-h h3{
      margin:0;
      font-size:14px;
      letter-spacing:.2px;
    }
    .card-b{
      padding:16px;
    }

    label{
      display:block;
      font-size:12px;
      color:var(--muted);
      margin-bottom:6px;
      font-weight:600;
    }
    .field{
      margin-bottom:12px;
    }
    input, select{
      width:100%;
      padding:11px 12px;
      border:1px solid var(--line);
      border-radius:12px;
      background:#fff;
      font-size:14px;
      outline:none;
    }
    input:focus, select:focus{
      border-color: rgba(212,0,42,.45);
      box-shadow: 0 0 0 4px rgba(212,0,42,.10);
    }

    .btn{
      width:100%;
      padding:12px 14px;
      border:none;
      border-radius:12px;
      background:var(--red);
      color:#fff;
      font-weight:800;
      cursor:pointer;
      transition: .15s;
      box-shadow: 0 10px 20px rgba(212,0,42,.18);
    }
    .btn:hover{ background: var(--red2); transform: translateY(-1px); }
    .btn:active{ transform: translateY(0); }

    .hint{
      margin-top:10px;
      color:var(--muted);
      font-size:12px;
      line-height:1.4;
    }

    .chips{
      display:flex;
      flex-wrap:wrap;
      gap:8px;
      margin:0;
      padding:0;
      list-style:none;
    }
    .chip{
      display:inline-flex;
      align-items:center;
      gap:8px;
      background:var(--chip);
      border:1px solid #e9edf5;
      color:#334155;
      padding:7px 10px;
      border-radius:999px;
      font-size:12px;
      font-weight:700;
    }
    .chip .pill{
      background:#fff;
      border:1px solid var(--line);
      padding:2px 8px;
      border-radius:999px;
      font-weight:800;
      color:var(--red);
      font-size:11px;
    }

    .prices{
      display:grid;
      grid-template-columns: 1fr 1fr 1fr;
      gap:10px;
      margin-top:14px;
    }
    @media (max-width: 700px){
      .prices{grid-template-columns:1fr;}
    }
    .price{
      border:1px solid var(--line);
      border-radius:14px;
      padding:14px;
      background:#fff;
    }
    .price .k{
      color:var(--muted);
      font-size:12px;
      font-weight:700;
      margin-bottom:8px;
    }
    .price .v{
      font-size:22px;
      font-weight:900;
      letter-spacing:.2px;
    }
    .price.mid .v{ color:var(--red); }

    .meta{
      margin-top:10px;
      color:var(--muted);
      font-size:12px;
    }
    .meta b{ color:#111827; }

    .warn{
      margin-top:14px;
      background:var(--warn-bg);
      border:1px solid var(--warn-border);
      border-radius:14px;
      padding:12px 14px;
    }
    .warn h4{
      margin:0 0 6px 0;
      font-size:13px;
    }
    .warn ul{ margin:8px 0 0 18px; padding:0; }
    .warn li{ margin:6px 0; color:#3b3b3b; font-size:13px; }

    table{
      width:100%;
      border-collapse:separate;
      border-spacing:0;
      margin-top:14px;
      font-size:13px;
      overflow:hidden;
      border:1px solid var(--line);
      border-radius:14px;
      background:#fff;
    }
    thead th{
      text-align:left;
      padding:11px 12px;
      color:#334155;
      background:#fafbff;
      border-bottom:1px solid var(--line);
      font-size:12px;
    }
    tbody td{
      padding:11px 12px;
      border-bottom:1px solid #f0f2f7;
      vertical-align:top;
    }
    tbody tr:last-child td{ border-bottom:none; }
    td.num{ text-align:right; white-space:nowrap; }
    .measure{ font-weight:800; color:#111827; }
    .sub{ color:var(--muted); font-size:12px; margin-top:2px; }

    .footnote{
      margin-top:10px;
      color:var(--muted);
      font-size:12px;
      line-height:1.4;
    }
    .footnote .tag{
      display:inline-block;
      background:#fff;
      border:1px solid var(--line);
      border-radius:999px;
      padding:2px 8px;
      margin-right:6px;
      font-weight:800;
      color:#111827;
      font-size:11px;
    }
  </style>
</head>

<body>
  <div class="topbar">
    <div class="topbar-inner">
      <div>
        <div class="brand">
          <div class="logo"></div>
          <div>
            <div>EPC Retrofit Cost Estimator</div>
            <div class="subtitle">Bottom-up v2 • envelope proxy • system realism • delivery uplift • caps & warnings</div>
          </div>
        </div>
      </div>
      <div class="badge"><span class="dot"></span> Internal prototype (planning estimate)</div>
    </div>
  </div>

  <div class="wrap">
    <div class="grid">

      <div class="card">
        <div class="card-h"><h3>Property details</h3></div>
        <div class="card-b">
          <form method="post">
            <div class="field">
              <label>Property type</label>
              <select name="property_type">
                {% for v in ["house","flat","bungalow","unknown"] %}
                <option value="{{v}}" {% if form.property_type==v %}selected{% endif %}>{{v}}</option>
                {% endfor %}
              </select>
            </div>

            <div class="field">
              <label>Dwelling form (envelope proxy)</label>
              <select name="dwelling_form">
                {% for v in ["detached","semi","terrace","bungalow","flat_lowrise","flat_highrise"] %}
                <option value="{{v}}" {% if form.dwelling_form==v %}selected{% endif %}>{{v}}</option>
                {% endfor %}
              </select>
            </div>

            <div class="field">
              <label>Current EPC band</label>
              <select name="current_epc_band">
                {% for v in ["A","B","C","D","E","F","G"] %}
                <option value="{{v}}" {% if form.current_epc_band==v %}selected{% endif %}>{{v}}</option>
                {% endfor %}
              </select>
            </div>

            <div class="field">
              <label>Target EPC band</label>
              <select name="target_epc_band">
                {% for v in ["C","B","A"] %}
                <option value="{{v}}" {% if form.target_epc_band==v %}selected{% endif %}>{{v}}</option>
                {% endfor %}
              </select>
            </div>

            <div class="field">
              <label>Floor area (sqm)</label>
              <input name="floor_area_sqm" type="number" value="{{form.floor_area_sqm}}">
            </div>

            <div class="field">
              <label>Region</label>
              <select name="region">
                {% for v in ["london","england_non_london","scotland","wales"] %}
                <option value="{{v}}" {% if form.region==v %}selected{% endif %}>{{v}}</option>
                {% endfor %}
              </select>
            </div>

            <div class="field">
              <label>Wall type</label>
              <select name="wall_type">
                {% for v in ["cavity","solid","unknown"] %}
                <option value="{{v}}" {% if form.wall_type==v %}selected{% endif %}>{{v}}</option>
                {% endfor %}
              </select>
            </div>

            <button class="btn" type="submit">Estimate cost</button>

            <div class="hint">
              Estimates are planning-grade. Delivered prices vary with access, scaffolding, design,
              compliance (PAS2035), and installer availability.
            </div>
          </form>
        </div>
      </div>

      <div class="card">
        <div class="card-h"><h3>Estimate summary</h3></div>
        <div class="card-b">

          {% if result %}
            <ul class="chips">
              <li class="chip">EPC <span class="pill">{{result.current}} → {{result.target}}</span></li>
              <li class="chip">Gap <span class="pill">{{result.gap}}</span></li>
              <li class="chip">Area <span class="pill">{{result.floor_area_sqm}} sqm</span></li>
              <li class="chip">Form <span class="pill">{{result.dwelling_form}}</span></li>
              <li class="chip">Wall <span class="pill">{{result.wall_type}}</span></li>
              <li class="chip">External wall proxy <span class="pill">{{result.external_wall_area_sqm}} sqm</span></li>
            </ul>

            <div class="prices">
              <div class="price">
                <div class="k">Low</div>
                <div class="v">{{result.low}}</div>
              </div>
              <div class="price mid">
                <div class="k">Mid (most likely)</div>
                <div class="v">{{result.mid}}</div>
              </div>
              <div class="price">
                <div class="k">High</div>
                <div class="v">{{result.high}}</div>
              </div>
            </div>

            <div class="meta">
              Delivery uplift (Low / Mid / High): <b>+{{result.delivery_uplift_low}}</b> / <b>+{{result.delivery_uplift_mid}}</b> / <b>+{{result.delivery_uplift_high}}</b>
            </div>

            {% if result.warnings and result.warnings|length > 0 %}
              <div class="warn">
                <h4>Things to double-check</h4>
                <ul>
                  {% for w in result.warnings %}
                    <li>{{w}}</li>
                  {% endfor %}
                </ul>
              </div>
            {% endif %}

            {% if result.breakdown %}
              <div style="margin-top:18px; font-weight:900; font-size:14px;">Cost breakdown</div>
              <div class="footnote">
                <span class="tag">Technical</span> before delivery uplift (project overhead, design, compliance, access friction).
              </div>

              <table>
                <thead>
                  <tr>
                    <th>Measure</th>
                    <th class="num">Qty</th>
                    <th class="num">Material (component)</th>
                    <th class="num">Material (system, mid)</th>
                    <th class="num">Labour (mid)</th>
                    <th class="num">Technical (mid)</th>
                  </tr>
                </thead>
                <tbody>
                  {% for r in result.breakdown %}
                  <tr>
                    <td>
                      <div class="measure">{{ r.measure_id }}</div>
                      <div class="sub">Base qty × assumptions, then system realism + labour</div>
                    </td>
                    <td class="num">{{ "{:,.2f}".format(r.quantity) }} {{ r.quantity_unit }}</td>
                    <td class="num">£{{ "{:,.0f}".format(r.material_component_cost) }}</td>
                    <td class="num">£{{ "{:,.0f}".format(r.material_system_mid) }}</td>
                    <td class="num">£{{ "{:,.0f}".format(r.labour_mid) }}</td>
                    <td class="num"><b>£{{ "{:,.0f}".format(r.technical_mid) }}</b></td>
                  </tr>
                  {% endfor %}
                </tbody>
              </table>
            {% endif %}

          {% else %}
            <div class="meta">
              Enter the property details on the left, then click <b>Estimate cost</b>.
            </div>
          {% endif %}

        </div>
      </div>

    </div>
  </div>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    form = {
        "property_type": "house",
        "dwelling_form": "terrace",
        "current_epc_band": "E",
        "target_epc_band": "C",
        "floor_area_sqm": "120",
        "region": "england_non_london",
        "wall_type": "unknown",
    }
    result = None

    if request.method == "POST":
        form.update(request.form)

        # Safe default dwelling_form combos
        if form.get("property_type") == "flat" and form.get("dwelling_form") not in ["flat_lowrise", "flat_highrise"]:
            form["dwelling_form"] = "flat_lowrise"
        if form.get("property_type") in ["house", "bungalow"] and form.get("dwelling_form") in ["flat_lowrise", "flat_highrise"]:
            form["dwelling_form"] = "terrace"

        try:
            floor_area = float(form["floor_area_sqm"])
        except Exception:
            floor_area = 120.0

        inp_epc = Inputs(
            property_type=form["property_type"],
            current_epc_band=form["current_epc_band"],
            target_epc_band=form["target_epc_band"],
            floor_area_sqm=floor_area,
            region=form["region"],
            wall_type=form["wall_type"],
        )
        gap = band_gap(inp_epc.current_epc_band, inp_epc.target_epc_band)
        measures = default_measures(gap, inp_epc.wall_type)

        data = load_all_data()

        bu = estimate_bottom_up_v2(
            data=data,
            property_type=form["property_type"],
            wall_type=form["wall_type"],
            region=form["region"],
            floor_area=floor_area,
            dwelling_form=form["dwelling_form"],
            gap=gap,
            measures=measures,
        )

        totals = bu["totals_capped"]

        result = {
            "current": inp_epc.current_epc_band,
            "target": inp_epc.target_epc_band,
            "gap": gap,
            "measures": ", ".join(measures),
            "low": format_gbp(totals["low"]),
            "mid": format_gbp(totals["mid"]),
            "high": format_gbp(totals["high"]),
            "floor_area_sqm": int(floor_area),
            "dwelling_form": form["dwelling_form"],
            "wall_type": form["wall_type"],
            "external_wall_area_sqm": int(round(bu["external_wall_area_sqm"], 0)),
            "delivery_uplift_low": f"{int(round(bu['delivery_uplifts']['low']*100))}%",
            "delivery_uplift_mid": f"{int(round(bu['delivery_uplifts']['mid']*100))}%",
            "delivery_uplift_high": f"{int(round(bu['delivery_uplifts']['high']*100))}%",
            "breakdown": bu["breakdown"],
            "warnings": bu["warnings"],
        }

        log_estimate(form, result)

    return render_template_string(HTML, form=form, result=result)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "10000"))
    app.run(host="0.0.0.0", port=port, debug=False)
