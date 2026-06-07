from __future__ import annotations

from pathlib import Path
import json
import re
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from _project_paths import FEATURE_DIR, FINAL_DATA, OUTPUT_ROOT, PEDAPATI_DIR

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

def read_csv_auto(path: Path, **kwargs) -> pd.DataFrame:
    """Read comma- or semicolon-separated CSV files used in the project."""
    df = pd.read_csv(path, **kwargs)
    if df.shape[1] == 1:
        first_line = path.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
        if ";" in first_line:
            df = pd.read_csv(path, sep=";", **kwargs)
    return df

def load_final_dataset() -> pd.DataFrame:
    if not FINAL_DATA.exists():
        raise FileNotFoundError(
            f"Final dataset not found: {FINAL_DATA}. Run 01_data_preparation_and_feature_table.py first."
        )
    df = read_csv_auto(FINAL_DATA)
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


def build_global_power() -> pd.DataFrame:
    power = read_csv_auto(PEDAPATI_DIR / "Figure2e_SourceData.csv")
    power["band"] = power["label"].str.lower()
    power["feature_id"] = "global_power_" + power["band"]
    return power.pivot(index="eegid", columns="feature_id", values="value").reset_index().rename_axis(None, axis=1)

def build_iapf(atlas: pd.DataFrame) -> pd.DataFrame:
    iapf = read_csv_auto(PEDAPATI_DIR / "commbio_IAPF_src.csv").rename(columns={"Electrode": "labelclean"})
    iapf["peakFreq"] = pd.to_numeric(iapf["peakFreq"], errors="coerce")
    iapf = iapf.merge(atlas[["labelclean", "region"]].drop_duplicates(), on="labelclean", how="left")
    global_mean = iapf.groupby("eegid", as_index=False)["peakFreq"].mean().rename(columns={"peakFreq": "value"})
    global_mean["feature_id"] = "IAPF_global"
    regional = iapf.groupby(["eegid", "region"], as_index=False)["peakFreq"].mean().rename(columns={"peakFreq": "value"})
    regional["feature_id"] = "IAPF_" + regional["region"].astype(str)
    long_df = pd.concat([global_mean[["eegid", "feature_id", "value"]], regional[["eegid", "feature_id", "value"]]])
    return long_df.pivot(index="eegid", columns="feature_id", values="value").reset_index().rename_axis(None, axis=1)

def build_aac(atlas: pd.DataFrame) -> pd.DataFrame:
    aac = read_csv_auto(PEDAPATI_DIR / "commbio_AAC_68node.csv").rename(columns={"label": "labelclean"})
    aac["value"] = pd.to_numeric(aac["value"], errors="coerce")
    aac = aac.merge(atlas[["labelclean", "RSN"]].drop_duplicates(), on="labelclean", how="left")
    grouped = aac.groupby(["eegid", "powertype", "lowerband", "upperband", "RSN"], as_index=False)["value"].mean()
    grouped["feature_id"] = (
        "AAC_" + grouped["powertype"].astype(str) + "_" + grouped["lowerband"].astype(str)
        + "_" + grouped["upperband"].astype(str) + "_" + grouped["RSN"].astype(str)
    )
    return grouped.pivot(index="eegid", columns="feature_id", values="value").reset_index().rename_axis(None, axis=1)

def main():
    out_dir = FEATURE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    clinical = read_csv_auto(PEDAPATI_DIR / "commbio_clinicalmeasures.csv")
    clinical["age_years"] = clinical["visitage"]
    clinical["sex_group"] = clinical["sex"].map({"Female": "female", "Male": "male"})
    clinical["mosaic_group"] = clinical["mosaic"].map({2: "full_mutation", 3: "mosaic"})
    atlas = read_csv_auto(PEDAPATI_DIR / "commbio_DkAtlasRegionRsnMni.csv")
    combined = clinical.merge(build_global_power(), on="eegid", how="inner")
    combined = combined.merge(build_iapf(atlas), on="eegid", how="inner")
    combined = combined.merge(build_aac(atlas), on="eegid", how="inner")
    combined.to_csv(out_dir / "phaseeeg_pedapati_usable_features_all.csv", index=False)
    combined[combined["group"].eq("FXS")].to_csv(out_dir / "phaseeeg_pedapati_usable_features_fxs.csv", index=False)
    combined[combined["group"].eq("TDC")].to_csv(out_dir / "phaseeeg_pedapati_usable_features_tdc.csv", index=False)
    inventory = pd.DataFrame([
        {"block": "cognition", "n_features": len(COGNITION_COLS)},
        {"block": "behaviour", "n_features": len(BEHAVIOR_COLS)},
        {"block": "global_power", "n_features": len(GLOBAL_POWER_COLS)},
        {"block": "IAPF", "n_features": len([c for c in combined.columns if c.startswith("IAPF_")])},
        {"block": "AAC", "n_features": len([c for c in combined.columns if c.startswith("AAC_")])},
    ])
    inventory.to_csv(out_dir / "final_feature_inventory.csv", index=False)
    print(f"Final participant-level dataset written to: {out_dir}")

if __name__ == "__main__":
    main()
