from __future__ import annotations

from pathlib import Path
import json
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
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

from sklearn.preprocessing import PowerTransformer

def shapiro_p(values):
    values = pd.Series(values).dropna()
    if len(values) < 3 or values.nunique() < 3:
        return np.nan
    return stats.shapiro(values).pvalue

def shapiro_w_p(values):
    values = pd.Series(values).dropna()
    if len(values) < 3 or values.nunique() < 3:
        return np.nan, np.nan
    stat, p_value = stats.shapiro(values)
    return float(stat), float(p_value)

def normality_rows(df, groups, blocks, stage):
    rows = []
    for block, variables in blocks.items():
        for group_label, mask in groups.items():
            for col in variables:
                values = pd.to_numeric(df.loc[mask, col], errors="coerce").dropna()
                stat, p_value = shapiro_w_p(values)
                rows.append(
                    {
                        "stage": stage,
                        "block": block,
                        "group": group_label,
                        "variable": col,
                        "n": int(len(values)),
                        "shapiro_w": stat,
                        "p_value": p_value,
                    }
                )
    out = pd.DataFrame(rows)
    out["fdr_p"] = out.groupby(["block", "group"], group_keys=False)["p_value"].apply(fdr_correct)
    out["significant_fdr_0_05"] = out["fdr_p"].lt(0.05)
    return out

def transformed_values_for_group(df, mask, col, transform):
    values = pd.to_numeric(df.loc[mask, col], errors="coerce")
    if not transform:
        return values.dropna()
    non_missing = values.notna()
    if non_missing.sum() < 3 or values[non_missing].nunique() < 3:
        return values.dropna()
    pt = PowerTransformer(method="yeo-johnson", standardize=False)
    transformed = pd.Series(np.nan, index=values.index, dtype="float64")
    transformed.loc[non_missing] = pt.fit_transform(values.loc[non_missing].to_numpy().reshape(-1, 1)).ravel()
    return transformed.dropna()

def after_rows_by_group(df, groups, blocks, selected):
    rows = []
    for block, variables in blocks.items():
        for group_label, mask in groups.items():
            for col in variables:
                should_transform = (block, group_label, col) in selected
                values = transformed_values_for_group(df, mask, col, should_transform)
                stat, p_value = shapiro_w_p(values)
                rows.append(
                    {
                        "stage": "after",
                        "block": block,
                        "group": group_label,
                        "variable": col,
                        "n": int(len(values)),
                        "shapiro_w": stat,
                        "p_value": p_value,
                        "transformed_selectively": bool(should_transform),
                    }
                )
    out = pd.DataFrame(rows)
    out["fdr_p"] = out.groupby(["block", "group"], group_keys=False)["p_value"].apply(fdr_correct)
    out["significant_fdr_0_05"] = out["fdr_p"].lt(0.05)
    return out

def write_group_specific_transformed_values(df, groups, selected, out_dir):
    rows = []
    for block, group_label, col in sorted(selected):
        mask = groups[group_label]
        values = pd.to_numeric(df.loc[mask, col], errors="coerce")
        non_missing = values.notna()
        if non_missing.sum() < 3 or values[non_missing].nunique() < 3:
            continue
        pt = PowerTransformer(method="yeo-johnson", standardize=False)
        transformed = pd.Series(np.nan, index=values.index, dtype="float64")
        transformed.loc[non_missing] = pt.fit_transform(values.loc[non_missing].to_numpy().reshape(-1, 1)).ravel()
        for idx, value in transformed.dropna().items():
            rows.append(
                {
                    "group": group_label,
                    "block": block,
                    "variable": col,
                    "participant_id": df.loc[idx, "participant_id"] if "participant_id" in df.columns else idx,
                    "transformed_value": float(value),
                }
            )
    pd.DataFrame(rows).to_csv(out_dir / "group_specific_transformed_values_long.csv", index=False)

def make_heatmap(results, block, labels, variable_order, out_path, title):
    groups_order = ["TDC", "FXS", "Male within FXS", "Female within FXS"]
    subset = results[(results["stage"].eq("after")) & (results["block"].eq(block))].copy()
    subset["label"] = subset["variable"].map(labels).fillna(subset["variable"])
    subset["plot_value"] = -np.log10(subset["fdr_p"])
    matrix = subset.pivot_table(index="label", columns="group", values="plot_value").reindex(
        index=variable_order,
        columns=groups_order,
    )
    sig = subset.pivot_table(index="label", columns="group", values="significant_fdr_0_05", aggfunc="first").reindex(
        index=variable_order,
        columns=groups_order,
    )
    fig, ax = plt.subplots(figsize=(8, max(3.6, 0.42 * len(variable_order))), dpi=160)
    sns.heatmap(
        matrix,
        cmap="YlOrRd",
        vmin=0,
        vmax=max(2.3, float(np.nanmax(matrix.values)) if np.isfinite(matrix.values).any() else 2.3),
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "-log10(FDR-adjusted p-value)"},
        ax=ax,
    )
    for i, variable in enumerate(variable_order):
        for j, group in enumerate(groups_order):
            if bool(sig.loc[variable, group]) if pd.notna(sig.loc[variable, group]) else False:
                ax.text(j + 0.5, i + 0.5, "*", ha="center", va="center", color="black", fontsize=11, fontweight="bold")
    ax.set_title(title)
    ax.set_xlabel("Group")
    ax.set_ylabel("Cognitive variable" if block == "cognition" else "Variable")
    ax.set_xticklabels(["Control", "FXS", "Male within FXS", "Female within FXS"])
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def main():
    out_dir = OUTPUT_ROOT / "11_yeo_johnson_transformation_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_final_dataset()
    iapf = [c for c in df.columns if c.startswith("IAPF_")]
    aac = [c for c in df.columns if c.startswith("AAC_")]
    blocks = {
        "cognition": COGNITION_COLS,
        "behaviour": BEHAVIOR_COLS,
        "global_power": GLOBAL_POWER_COLS,
        "IAPF": iapf,
        "AAC": aac,
    }
    groups = {
        "TDC": df["group"].eq("TDC"),
        "FXS": df["group"].eq("FXS"),
        "Male within FXS": df["group"].eq("FXS") & df["sex_group"].eq("male"),
        "Female within FXS": df["group"].eq("FXS") & df["sex_group"].eq("female"),
    }
    before = normality_rows(df, groups, blocks, "before")
    selected = set(
        zip(
            before.loc[before["significant_fdr_0_05"], "block"],
            before.loc[before["significant_fdr_0_05"], "group"],
            before.loc[before["significant_fdr_0_05"], "variable"],
        )
    )
    after = after_rows_by_group(df, groups, blocks, selected)
    results = pd.concat([before, after], ignore_index=True)
    results.to_csv(out_dir / "yeo_johnson_normality_before_after.csv", index=False)
    pd.DataFrame(
        [
            {"block": block, "group": group, "transformed_variable": variable}
            for block, group, variable in sorted(selected)
        ]
    ).to_csv(out_dir / "variables_selected_for_yeo_johnson.csv", index=False)
    write_group_specific_transformed_values(df, groups, selected, out_dir)
    make_heatmap(
        results,
        "cognition",
        COGNITION_LABELS,
        ["VIQ", "NVIQ", "FSIQ", "WJ3"],
        out_dir / "cognition_normality_after_selective_heatmap.png",
        "Cognition normality across groups after selective transformation",
    )
    make_heatmap(
        results,
        "behaviour",
        BEHAVIOR_LABELS,
        list(BEHAVIOR_LABELS.values()),
        out_dir / "behaviour_normality_after_selective_heatmap.png",
        "Behaviour normality across groups after selective transformation",
    )
    make_heatmap(
        results,
        "global_power",
        GLOBAL_POWER_LABELS,
        list(GLOBAL_POWER_LABELS.values()),
        out_dir / "global_power_normality_after_selective_heatmap.png",
        "Global power normality across groups after selective transformation",
    )
    make_heatmap(
        results,
        "IAPF",
        {},
        iapf,
        out_dir / "iapf_normality_after_selective_heatmap.png",
        "IAPF normality across groups after selective transformation",
    )
    print(f"Yeo-Johnson outputs written to: {out_dir}")

if __name__ == "__main__":
    main()
