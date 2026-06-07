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


def compare_sex(df, variable, diagnostic_group):
    sub = df[df["group"].eq(diagnostic_group)].copy()
    female = pd.to_numeric(sub.loc[sub["sex_group"].eq("female"), variable], errors="coerce").dropna()
    male = pd.to_numeric(sub.loc[sub["sex_group"].eq("male"), variable], errors="coerce").dropna()
    if len(female) < 3 or len(male) < 3:
        return None
    u, p = stats.mannwhitneyu(female, male, alternative="two-sided")
    return {
        "diagnostic_group": diagnostic_group, "variable": variable,
        "n_female": len(female), "n_male": len(male),
        "mean_female": female.mean(), "mean_male": male.mean(),
        "median_female": female.median(), "median_male": male.median(),
        "u_statistic": u, "p_value": p,
        "rank_biserial_male_minus_female": rank_biserial_from_u(u, len(female), len(male)),
    }

def main():
    out_dir = OUTPUT_ROOT / "06_group_comparisons_sex"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_final_dataset()
    variables = COGNITION_COLS + BEHAVIOR_COLS + GLOBAL_POWER_COLS + [c for c in df.columns if c.startswith("IAPF_") or c.startswith("AAC_")]
    rows = []
    for group in ["FXS", "TDC"]:
        rows.extend(compare_sex(df, v, group) for v in variables)
    results = pd.DataFrame([r for r in rows if r is not None])
    results["fdr_p"] = results.groupby("diagnostic_group", group_keys=False)["p_value"].apply(fdr_correct)
    results["significant_fdr_0_05"] = results["fdr_p"].lt(0.05)
    results.to_csv(out_dir / "sex_group_comparisons_mannwhitney_fdr_results.csv", index=False)
    print(f"Sex group-comparison outputs written to: {out_dir}")

if __name__ == "__main__":
    main()
