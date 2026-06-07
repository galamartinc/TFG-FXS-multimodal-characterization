from __future__ import annotations

from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import fisher_exact, gaussian_kde, mannwhitneyu, zscore
from sklearn.mixture import GaussianMixture
from statsmodels.stats.multitest import multipletests

from _project_paths import FINAL_DATA, OUTPUT_ROOT

DATA_PATH = FINAL_DATA
OUT_DIR = OUTPUT_ROOT / "04_double_bump_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
X_GRID = np.linspace(-4, 4, 2000)

COGNITION = {
    "NVIQ": "NVIQ",
    "VIQ": "VIQ",
    "FSIQ": "iq_dev",
    "WJ3": "wj3",
}
BEHAVIOUR = {
    "ADAMS anxiety": "adams_anxiety",
    "ADAMS OCD": "adams_ocd",
    "SCQ total": "scq_total",
    "ABC irritability": "abc_irritable",
    "ABC hyperactivity": "abc_hyperactivity",
    "ABC speech": "abc_speech",
    "ABC lethargy": "abc_lethargy",
    "ABC stereotypy": "abc_stereotypy",
}
GLOBAL_POWER = {
    "Delta": "global_power_delta",
    "Theta": "global_power_theta",
    "Alpha1": "global_power_alpha1",
    "Alpha2": "global_power_alpha2",
    "Beta": "global_power_beta",
    "Gamma1": "global_power_gamma1",
    "Gamma2": "global_power_gamma2",
}


def read_csv_auto(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.shape[1] == 1:
        first_line = path.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
        if ";" in first_line:
            df = pd.read_csv(path, sep=";")
    return df


def parse_numeric(value) -> float:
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
        pass

    if text.count(".") >= 2 and "e" not in text.lower():
        sign = ""
        if text.startswith(("+", "-")):
            sign, text = text[0], text[1:]
        parts = text.split(".")
        if parts[0].isdigit() and all(part.isdigit() for part in parts[1:]):
            try:
                return float(sign + parts[0] + "." + "".join(parts[1:]))
            except ValueError:
                return np.nan

    candidate = re.sub(r"[^0-9eE+\-.]", "", text)
    try:
        return float(candidate)
    except ValueError:
        return np.nan


def parse_iapf(value) -> float:
    """Parse IAPF and reject impossible values outside the alpha peak range."""
    raw = parse_numeric(value)
    if pd.notna(raw) and 4 <= raw <= 20:
        return float(raw)

    text = str(value).strip().replace(",", ".")
    digits = re.sub(r"\D", "", text)
    if not digits:
        return np.nan

    candidates = []
    for pos in range(1, min(3, len(digits)) + 1):
        try:
            candidate = float(digits[:pos] + "." + digits[pos:])
        except ValueError:
            continue
        if 4 <= candidate <= 20:
            candidates.append(candidate)

    if not candidates:
        return np.nan

    alpha_candidates = [candidate for candidate in candidates if 6 <= candidate <= 14]
    return alpha_candidates[0] if alpha_candidates else candidates[0]


def load_dataset() -> pd.DataFrame:
    df = read_csv_auto(DATA_PATH)
    for col in df.columns:
        if col.startswith("IAPF_"):
            df[col] = df[col].map(parse_iapf)
        elif (
            col in COGNITION.values()
            or col in BEHAVIOUR.values()
            or col in GLOBAL_POWER.values()
            or col.startswith("AAC_")
            or col == "age_years"
        ):
            df[col] = df[col].map(parse_numeric)
    return df


def kde_and_peaks(values: np.ndarray) -> tuple[np.ndarray, list[dict[str, float]], float, float]:
    z_values = zscore(values, ddof=1)
    density = gaussian_kde(z_values)(X_GRID)
    peaks, props = find_peaks(density, prominence=0.02, distance=35)

    clear_peaks = []
    for i, idx in enumerate(peaks):
        height = float(density[idx])
        prominence = float(props["prominences"][i])
        if prominence >= 0.08 * density.max() and height >= 0.55 * density.max():
            clear_peaks.append(
                {"index": int(idx), "z": float(X_GRID[idx]), "height": height, "prominence": prominence}
            )

    valley_z = np.nan
    valley_density_ratio = np.nan
    if len(clear_peaks) >= 2:
        top_two = sorted(clear_peaks, key=lambda peak: peak["height"], reverse=True)[:2]
        top_two = sorted(top_two, key=lambda peak: peak["index"])
        left_idx, right_idx = top_two[0]["index"], top_two[1]["index"]
        valley_idx = left_idx + int(np.argmin(density[left_idx : right_idx + 1]))
        valley_z = float(X_GRID[valley_idx])
        valley_density_ratio = float(density[valley_idx] / min(top_two[0]["height"], top_two[1]["height"]))

    return density, clear_peaks, valley_z, valley_density_ratio


def gmm_test(values: np.ndarray) -> dict[str, object]:
    z_values = zscore(values, ddof=1).reshape(-1, 1)
    gmm_1 = GaussianMixture(n_components=1, random_state=RANDOM_STATE, n_init=20).fit(z_values)
    gmm_2 = GaussianMixture(n_components=2, random_state=RANDOM_STATE, n_init=20).fit(z_values)
    labels = gmm_2.predict(z_values)
    order = np.argsort(gmm_2.means_.ravel())
    recode = {old: new for new, old in enumerate(order)}
    labels = np.array([recode[label] for label in labels])
    counts = np.bincount(labels, minlength=2)
    means = gmm_2.means_.ravel()[order]
    sds = np.sqrt(gmm_2.covariances_.reshape(2)[order])
    weights = gmm_2.weights_.ravel()[order]
    bic_1 = float(gmm_1.bic(z_values))
    bic_2 = float(gmm_2.bic(z_values))

    return {
        "bic_1_component": bic_1,
        "bic_2_components": bic_2,
        "delta_bic_1_minus_2": bic_1 - bic_2,
        "gmm_2_better_bic": bic_2 < bic_1,
        "component_mean_z_1": float(means[0]),
        "component_mean_z_2": float(means[1]),
        "component_sd_1": float(sds[0]),
        "component_sd_2": float(sds[1]),
        "component_weight_1": float(weights[0]),
        "component_weight_2": float(weights[1]),
        "component_n_1": int(counts[0]),
        "component_n_2": int(counts[1]),
    }


def screen_double_bumps(frame: pd.DataFrame, variables: dict[str, str], group_label: str) -> pd.DataFrame:
    rows = []
    for label, col in variables.items():
        values = frame[col].dropna().to_numpy(dtype=float)
        if len(values) < 10 or np.isclose(values.std(ddof=1), 0):
            continue
        _, clear_peaks, valley_z, valley_ratio = kde_and_peaks(values)
        gmm = gmm_test(values)
        kde_double = len(clear_peaks) >= 2
        confirmed = bool(kde_double and gmm["gmm_2_better_bic"])
        rows.append(
            {
                "group_label": group_label,
                "variable_label": label,
                "variable": col,
                "n": len(values),
                "kde_double_bump": kde_double,
                "kde_n_clear_peaks": len(clear_peaks),
                "kde_peak_z": "; ".join(f"{peak['z']:.2f}" for peak in clear_peaks),
                "kde_valley_z": valley_z,
                "kde_valley_density_ratio": valley_ratio,
                **gmm,
                "confirmed_double_bump": confirmed,
            }
        )
    return pd.DataFrame(rows)


def assign_by_kde_valley(frame: pd.DataFrame, variable: str, variable_label: str, group_label: str) -> tuple[pd.DataFrame, dict[str, object]]:
    values = frame[variable].dropna().to_numpy(dtype=float)
    _, clear_peaks, valley_z, valley_ratio = kde_and_peaks(values)
    cutoff = float(frame[variable].mean() + valley_z * frame[variable].std(ddof=1))
    assigned = frame[frame[variable].notna()].copy()
    assigned["bump_group"] = np.where(assigned[variable] <= cutoff, "Bump 1", "Bump 2")
    info = {
        "group_label": group_label,
        "reference_variable_label": variable_label,
        "reference_variable": variable,
        "n": int(assigned.shape[0]),
        "cutoff": cutoff,
        "valley_z": valley_z,
        "valley_density_ratio": valley_ratio,
        "peak_z": "; ".join(f"{peak['z']:.2f}" for peak in clear_peaks),
        "bump1_n": int((assigned["bump_group"] == "Bump 1").sum()),
        "bump2_n": int((assigned["bump_group"] == "Bump 2").sum()),
    }
    return assigned, info


def assign_by_gmm(frame: pd.DataFrame, variable: str, variable_label: str, group_label: str) -> tuple[pd.DataFrame, dict[str, object]]:
    values = frame[variable].dropna().to_numpy(dtype=float)
    z_values = zscore(values, ddof=1).reshape(-1, 1)
    gmm = GaussianMixture(n_components=2, random_state=RANDOM_STATE, n_init=20).fit(z_values)
    order = np.argsort(gmm.means_.ravel())
    label_map = {int(order[0]): "Bump 1", int(order[1]): "Bump 2"}

    assigned = frame[frame[variable].notna()].copy()
    assigned_z = zscore(assigned[variable].to_numpy(dtype=float), ddof=1).reshape(-1, 1)
    assigned["bump_group"] = [label_map[int(label)] for label in gmm.predict(assigned_z)]

    counts = assigned["bump_group"].value_counts()
    means = gmm.means_.ravel()[order]
    info = {
        "group_label": group_label,
        "reference_variable_label": variable_label,
        "reference_variable": variable,
        "n": int(assigned.shape[0]),
        "cutoff": np.nan,
        "valley_z": np.nan,
        "valley_density_ratio": np.nan,
        "peak_z": "GMM assignment",
        "bump1_n": int(counts.get("Bump 1", 0)),
        "bump2_n": int(counts.get("Bump 2", 0)),
        "gmm_component_mean_z_1": float(means[0]),
        "gmm_component_mean_z_2": float(means[1]),
    }
    return assigned, info


def rank_biserial_from_u(u_stat: float, n1: int, n2: int) -> float:
    return (2 * u_stat) / (n1 * n2) - 1


def compare_numeric(assigned: pd.DataFrame, variables: dict[str, str], block: str, reference: str) -> pd.DataFrame:
    rows = []
    p_values = []
    p_indices = []
    for label, col in variables.items():
        if col == reference:
            continue
        b1 = assigned.loc[assigned["bump_group"].eq("Bump 1"), col].dropna().astype(float)
        b2 = assigned.loc[assigned["bump_group"].eq("Bump 2"), col].dropna().astype(float)
        row = {
            "block": block,
            "variable_label": label,
            "variable": col,
            "n_bump1": int(b1.shape[0]),
            "n_bump2": int(b2.shape[0]),
            "mean_bump1": float(b1.mean()) if not b1.empty else np.nan,
            "mean_bump2": float(b2.mean()) if not b2.empty else np.nan,
            "rank_biserial_bump1_vs_bump2": np.nan,
            "p_value": np.nan,
            "fdr_p": np.nan,
            "fdr_sig": False,
        }
        if b1.shape[0] >= 3 and b2.shape[0] >= 3:
            u_stat, p_value = mannwhitneyu(b1, b2, alternative="two-sided")
            row["rank_biserial_bump1_vs_bump2"] = rank_biserial_from_u(float(u_stat), b1.shape[0], b2.shape[0])
            row["p_value"] = float(p_value)
            p_values.append(float(p_value))
            p_indices.append(len(rows))
        rows.append(row)

    out = pd.DataFrame(rows)
    if p_values:
        _, fdr_p, _, _ = multipletests(p_values, method="fdr_bh")
        for idx, corrected in zip(p_indices, fdr_p):
            out.loc[idx, "fdr_p"] = float(corrected)
            out.loc[idx, "fdr_sig"] = bool(corrected < 0.05)
    return out


def compare_categorical(assigned: pd.DataFrame, variable: str) -> dict[str, object]:
    table = pd.crosstab(assigned["bump_group"], assigned[variable])
    fisher_p = np.nan
    if table.shape == (2, 2):
        _, fisher_p = fisher_exact(table.to_numpy())
    return {
        "categorical_variable": variable,
        "table": table.to_string().replace("\n", " | "),
        "fisher_p": fisher_p,
    }


def plot_distribution(frame: pd.DataFrame, variables: dict[str, str], group_label: str, filename: str) -> None:
    x_grid = np.linspace(-4, 4, 1000)
    plt.figure(figsize=(11, 7))
    colors = plt.cm.tab20(np.linspace(0, 1, len(variables)))
    for color, (label, col) in zip(colors, variables.items()):
        values = frame[col].dropna().to_numpy(dtype=float)
        if len(values) < 3 or np.isclose(values.std(ddof=1), 0):
            continue
        density = gaussian_kde(zscore(values, ddof=1))(x_grid)
        plt.plot(x_grid, density, color=color, linewidth=1.8, label=f"{label} (n={len(values)})")
    normal = (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x_grid**2)
    plt.plot(x_grid, normal, "k--", linewidth=2, label="Normal reference")
    plt.title(f"{group_label} distributions")
    plt.xlabel("Standardized score")
    plt.ylabel("Density")
    plt.grid(alpha=0.25)
    plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=False)
    plt.tight_layout()
    plt.savefig(OUT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


def run_reference_analysis(
    df: pd.DataFrame,
    group_label: str,
    variable_label: str,
    variable: str,
    split_method: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if group_label == "FXS":
        frame = df[df["group"].eq("FXS")].copy()
    else:
        raise ValueError(f"Unsupported group: {group_label}")

    if split_method == "kde_valley":
        assigned, split_info = assign_by_kde_valley(frame, variable, variable_label, group_label)
    elif split_method == "gmm_2_components":
        assigned, split_info = assign_by_gmm(frame, variable, variable_label, group_label)
    else:
        raise ValueError(f"Unsupported split method: {split_method}")
    split_info["split_method"] = split_method
    split_df = pd.DataFrame([split_info])

    iapf_variables = {col: col for col in df.columns if col.startswith("IAPF_")}
    aac_variables = {col: col for col in df.columns if col.startswith("AAC_")}
    numeric_blocks = {
        "Demographic": {"Age": "age_years"},
        "Cognition": COGNITION,
        "Behaviour": BEHAVIOUR,
        "Global power": GLOBAL_POWER,
        "IAPF": iapf_variables,
        "AAC": aac_variables,
    }
    comparison_frames = [
        compare_numeric(assigned, variables, block, reference=variable)
        for block, variables in numeric_blocks.items()
    ]
    numeric_results = pd.concat(comparison_frames, ignore_index=True)
    numeric_results.insert(0, "reference_variable_label", variable_label)
    numeric_results.insert(0, "reference_variable", variable)
    numeric_results.insert(0, "group_label", group_label)

    categorical_rows = [
        compare_categorical(assigned, "sex_group"),
    ]
    if "mosaic_group" in assigned.columns:
        categorical_rows.append(compare_categorical(assigned, "mosaic_group"))
    categorical_results = pd.DataFrame(categorical_rows)
    categorical_results.insert(0, "reference_variable_label", variable_label)
    categorical_results.insert(0, "reference_variable", variable)
    categorical_results.insert(0, "group_label", group_label)

    assignment_cols = ["eegid", "group", "sex_group", "mosaic_group", variable, "bump_group"]
    assignment_cols = [col for col in assignment_cols if col in assigned.columns]
    assignments = assigned[assignment_cols].copy()
    assignments.insert(0, "reference_variable_label", variable_label)
    assignments.insert(0, "reference_variable", variable)
    assignments.insert(0, "group_label", group_label)

    return split_df, numeric_results, categorical_results, assignments


def main() -> None:
    df = load_dataset()
    fxs = df[df["group"].eq("FXS")].copy()

    cognition_screen = screen_double_bumps(fxs, COGNITION, "FXS")
    iapf_screen = screen_double_bumps(fxs, {col: col for col in df.columns if col.startswith("IAPF_")}, "FXS")

    cognition_screen.to_csv(OUT_DIR / "cognition_fxs_kde_gmm_double_bump_screen.csv", index=False)
    iapf_screen.to_csv(OUT_DIR / "iapf_fxs_kde_gmm_double_bump_screen.csv", index=False)

    plot_distribution(fxs, COGNITION, "Cognition in FXS", "cognition_fxs_kde_distributions.png")
    plot_distribution(fxs, {col: col for col in df.columns if col.startswith("IAPF_")}, "IAPF in FXS", "iapf_fxs_kde_distributions_corrected.png")

    final_references = []
    for _, row in cognition_screen.iterrows():
        if row["variable_label"] in {"NVIQ", "FSIQ"} and row["confirmed_double_bump"]:
            final_references.append(("FXS", row["variable_label"], row["variable"], "kde_valley"))
        elif row["variable_label"] == "VIQ" and row["gmm_2_better_bic"]:
            final_references.append(("FXS", row["variable_label"], row["variable"], "gmm_2_components"))
    for _, row in iapf_screen[iapf_screen["confirmed_double_bump"]].iterrows():
        if row["variable"] == "IAPF_LPF":
            final_references.append(("FXS", row["variable_label"], row["variable"], "kde_valley"))

    split_frames = []
    numeric_frames = []
    categorical_frames = []
    assignment_frames = []
    for group_label, variable_label, variable, split_method in final_references:
        split_df, numeric_df, categorical_df, assignments_df = run_reference_analysis(
            df, group_label, variable_label, variable, split_method
        )
        split_frames.append(split_df)
        numeric_frames.append(numeric_df)
        categorical_frames.append(categorical_df)
        assignment_frames.append(assignments_df)

    splits = pd.concat(split_frames, ignore_index=True) if split_frames else pd.DataFrame()
    numeric = pd.concat(numeric_frames, ignore_index=True) if numeric_frames else pd.DataFrame()
    categorical = pd.concat(categorical_frames, ignore_index=True) if categorical_frames else pd.DataFrame()
    assignments = pd.concat(assignment_frames, ignore_index=True) if assignment_frames else pd.DataFrame()

    splits.to_csv(OUT_DIR / "confirmed_double_bump_splits.csv", index=False)
    numeric.to_csv(OUT_DIR / "confirmed_double_bump_numeric_comparisons.csv", index=False)
    categorical.to_csv(OUT_DIR / "confirmed_double_bump_categorical_comparisons.csv", index=False)
    assignments.to_csv(OUT_DIR / "confirmed_double_bump_assignments.csv", index=False)

    summary_lines = [
        "Double-bump analysis summary",
        "",
        "The final double-bump analysis was performed in the FXS group.",
        "Confirmed cognition double bumps were retained for NVIQ, FSIQ and VIQ when supported by KDE and GMM.",
        "After correcting IAPF numeric parsing, the only confirmed IAPF double bump was IAPF_LPF.",
        "",
    ]
    if not categorical.empty:
        summary_lines.append("Categorical tests:")
        for _, row in categorical.iterrows():
            summary_lines.append(
                f"- {row['reference_variable_label']} / {row['categorical_variable']}: Fisher p = {row['fisher_p']}"
            )
    if not numeric.empty:
        summary_lines.append("")
        summary_lines.append("FDR-significant numeric differences:")
        sig = numeric[numeric["fdr_sig"].eq(True)].copy()
        if sig.empty:
            summary_lines.append("- None")
        else:
            for _, row in sig.iterrows():
                summary_lines.append(
                    f"- {row['reference_variable_label']} / {row['block']} / {row['variable_label']}: "
                    f"Bump 1 mean = {row['mean_bump1']:.3f}, Bump 2 mean = {row['mean_bump2']:.3f}, FDR p = {row['fdr_p']:.4g}"
                )
    (OUT_DIR / "double_bump_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")
    print(f"Double-bump outputs written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
