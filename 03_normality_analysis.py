from __future__ import annotations

from pathlib import Path
import json
import re
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from _project_paths import FINAL_DATA, OUTPUT_ROOT, PEDAPATI_DIR

COGNITION_COLS = ["NVIQ", "VIQ", "iq_dev", "wj3"]
COGNITION_LABELS = {"NVIQ": "NVIQ", "VIQ": "VIQ", "iq_dev": "FSIQ", "wj3": "WJ3"}
BEHAVIOR_COLS = [
    "adams_anxiety", "adams_ocd", "scq_total", "abc_irritable",
    "abc_hyperactivity", "abc_speech", "abc_lethargy", "abc_stereotypy",
]
BEHAVIOR_LABELS = {
    "adams_anxiety": "ADAMS anxiety",
    "adams_ocd": "ADAMS OCD",
    "scq_total": "SCQ total",
    "abc_irritable": "ABC irritability",
    "abc_hyperactivity": "ABC hyperactivity",
    "abc_speech": "ABC speech",
    "abc_lethargy": "ABC lethargy",
    "abc_stereotypy": "ABC stereotypy",
}
GLOBAL_POWER_COLS = [
    "global_power_delta", "global_power_theta", "global_power_alpha1", "global_power_alpha2",
    "global_power_beta", "global_power_gamma1", "global_power_gamma2",
]
GLOBAL_POWER_LABELS = {
    "global_power_delta": "Delta",
    "global_power_theta": "Theta",
    "global_power_alpha1": "Alpha1",
    "global_power_alpha2": "Alpha2",
    "global_power_beta": "Beta",
    "global_power_gamma1": "Gamma1",
    "global_power_gamma2": "Gamma2",
}

def parse_numeric(value):
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).strip().replace(",", ".")
    if not text or text.lower() == "nan":
        return np.nan
    try:
        return float(text)
    except ValueError:
        candidate = re.sub(r"[^0-9eE+\-.]", "", text)
        try:
            return float(candidate)
        except ValueError:
            return np.nan

def load_final_dataset() -> pd.DataFrame:
    if not FINAL_DATA.exists():
        raise FileNotFoundError(
            f"Final dataset not found: {FINAL_DATA}. Run 01_data_preparation_and_feature_table.py first."
        )
    df = pd.read_csv(FINAL_DATA)
    for col in df.columns:
        if col in COGNITION_COLS or col in BEHAVIOR_COLS or col in GLOBAL_POWER_COLS or col.startswith("IAPF_") or col.startswith("AAC_"):
            df[col] = df[col].map(parse_numeric)
    return df

def fdr_correct(p_values):
    p = pd.Series(p_values, dtype="float64")
    out = pd.Series(np.nan, index=p.index, dtype="float64")
    mask = p.notna()
    if mask.any():
        out.loc[mask] = multipletests(p.loc[mask], method="fdr_bh")[1]
    return out

def rank_biserial_from_u(u_stat, n1, n2):
    return (2 * u_stat) / (n1 * n2) - 1


def shapiro_for_group(df, group_label, group_filter, variables, block):
    rows = []
    sub = df.loc[group_filter].copy()
    for col in variables:
        values = pd.to_numeric(sub[col], errors="coerce").dropna()
        if len(values) < 3 or values.nunique() < 3:
            stat, p = np.nan, np.nan
        else:
            sample = values if len(values) <= 5000 else values.sample(5000, random_state=42)
            stat, p = stats.shapiro(sample)
        rows.append({"block": block, "group": group_label, "variable": col, "n": len(values), "shapiro_w": stat, "p_value": p})
    return rows

def main():
    out_dir = OUTPUT_ROOT / "03_normality_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_final_dataset()
    iapf = [c for c in df.columns if c.startswith("IAPF_")]
    aac = [c for c in df.columns if c.startswith("AAC_")]
    blocks = {"cognition": COGNITION_COLS, "behaviour": BEHAVIOR_COLS, "global_power": GLOBAL_POWER_COLS, "IAPF": iapf, "AAC": aac}
    groups = {
        "TDC": df["group"].eq("TDC"),
        "FXS": df["group"].eq("FXS"),
        "Male within FXS": df["group"].eq("FXS") & df["sex_group"].eq("male"),
        "Female within FXS": df["group"].eq("FXS") & df["sex_group"].eq("female"),
    }
    rows = []
    for block, variables in blocks.items():
        for group_label, mask in groups.items():
            rows.extend(shapiro_for_group(df, group_label, mask, variables, block))
    results = pd.DataFrame(rows)
    results["fdr_p"] = results.groupby("block", group_keys=False)["p_value"].apply(fdr_correct)
    results["significant_fdr_0_05"] = results["fdr_p"].lt(0.05)
    results.to_csv(out_dir / "normality_shapiro_fdr_results.csv", index=False)
    print(f"Normality outputs written to: {out_dir}")

if __name__ == "__main__":
    main()
