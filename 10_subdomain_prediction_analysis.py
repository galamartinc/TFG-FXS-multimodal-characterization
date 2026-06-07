from __future__ import annotations

from pathlib import Path
import json
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from _project_paths import FINAL_DATA, OUTPUT_ROOT

DATA_PATH = FINAL_DATA
OUT_DIR = OUTPUT_ROOT / "10_subdomain_prediction_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42
OUTER_CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
INNER_CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

BEHAVIOR = {
    "ADAMS anxiety": "adams_anxiety", "ADAMS OCD": "adams_ocd", "SCQ total": "scq_total",
    "ABC irritability": "abc_irritable", "ABC hyperactivity": "abc_hyperactivity",
    "ABC speech": "abc_speech", "ABC lethargy": "abc_lethargy", "ABC stereotypy": "abc_stereotypy",
}
COGNITION = {"NVIQ": "NVIQ", "VIQ": "VIQ", "FSIQ": "iq_dev", "WJ3": "wj3"}
GLOBAL_POWER = ["global_power_delta", "global_power_theta", "global_power_alpha1", "global_power_alpha2", "global_power_beta", "global_power_gamma1", "global_power_gamma2"]

def read_csv_auto(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.shape[1] == 1:
        first_line = path.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
        if ";" in first_line:
            df = pd.read_csv(path, sep=";")
    return df

def parse_iapf_value(value) -> float:
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        x = float(value)
        return x if 4 <= x <= 20 else np.nan
    text = str(value).strip().replace(",", ".")
    try:
        x = float(text)
        return x if 4 <= x <= 20 else np.nan
    except ValueError:
        pass
    digits = re.sub(r"\D", "", text)
    if not digits:
        return np.nan
    candidates = []
    for pos in range(1, min(3, len(digits)) + 1):
        try:
            x = float(digits[:pos] + "." + digits[pos:])
        except ValueError:
            continue
        if 4 <= x <= 20:
            candidates.append(x)
    if not candidates:
        return np.nan
    alpha_candidates = [x for x in candidates if 6 <= x <= 14]
    return alpha_candidates[0] if alpha_candidates else candidates[0]

def coerce_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if col.startswith("IAPF_"):
            df[col] = df[col].map(parse_iapf_value)
        elif (
            col in BEHAVIOR.values()
            or col in COGNITION.values()
            or col.startswith("global_power_")
            or col.startswith("AAC_")
        ):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

def preprocessor(cols):
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), cols)
    ])

def positive_score(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return model.decision_function(x)

def run_nested(df, target_col, feature_name, cols, model_name, estimator, param_grid):
    x = df[cols].apply(pd.to_numeric, errors="coerce")
    y = df[target_col].astype(int)
    rows = []
    for fold, (train_idx, test_idx) in enumerate(OUTER_CV.split(x, y), start=1):
        pipe = Pipeline([("preprocess", preprocessor(cols)), ("clf", estimator)])
        search = GridSearchCV(pipe, param_grid=param_grid, scoring="roc_auc", cv=INNER_CV, n_jobs=-1, refit=True, error_score="raise")
        search.fit(x.iloc[train_idx], y.iloc[train_idx])
        pred = search.best_estimator_.predict(x.iloc[test_idx])
        score = positive_score(search.best_estimator_, x.iloc[test_idx])
        rows.append({
            "feature_set": feature_name, "model": model_name, "outer_fold": fold, "n_features": len(cols),
            "accuracy": accuracy_score(y.iloc[test_idx], pred),
            "balanced_accuracy": balanced_accuracy_score(y.iloc[test_idx], pred),
            "roc_auc": roc_auc_score(y.iloc[test_idx], score),
            "f1": f1_score(y.iloc[test_idx], pred),
            "best_params": json.dumps(search.best_params_, sort_keys=True),
        })
    return rows

def summarize(rows, filename):
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / filename.replace("summary", "outer_fold_metrics"), index=False)
    summary = df.groupby(["feature_set", "model", "n_features"], sort=False).agg(
        accuracy=("accuracy", "mean"), balanced_accuracy=("balanced_accuracy", "mean"),
        roc_auc=("roc_auc", "mean"), f1=("f1", "mean"), n_completed_outer_folds=("outer_fold", "count")
    ).reset_index()
    summary.to_csv(OUT_DIR / filename, index=False)
    return summary

def main():
    df = coerce_feature_columns(read_csv_auto(DATA_PATH))
    if "target_fxs" not in df:
        df["target_fxs"] = df["group"].eq("FXS").astype(int)
    sex_df = df[df["group"].eq("FXS") & df["sex_group"].isin(["female", "male"])].copy()
    sex_df["target_female"] = sex_df["sex_group"].eq("female").astype(int)
    iapf = [c for c in df.columns if c.startswith("IAPF_")]
    aac = [c for c in df.columns if c.startswith("AAC_")]

    rows = []
    for label, col in BEHAVIOR.items():
        rows += run_nested(df, "target_fxs", label, [col], "hist_gradient_boosting", HistGradientBoostingClassifier(random_state=RANDOM_STATE), {
            "clf__learning_rate": [0.03, 0.1], "clf__max_depth": [None, 3, 5], "clf__max_leaf_nodes": [15, 31], "clf__min_samples_leaf": [5, 10]
        })
    for label, col in COGNITION.items():
        rows += run_nested(df, "target_fxs", label, [col], "logreg_l1", LogisticRegression(penalty="l1", solver="saga", max_iter=5000, random_state=RANDOM_STATE), {"clf__C": [0.01, 0.1, 1.0, 10.0]})
    for label, cols in {"Global power": GLOBAL_POWER, "IAPF": iapf, "AAC": aac}.items():
        rows += run_nested(df, "target_fxs", label, cols, "lda", LinearDiscriminantAnalysis(), {"clf__solver": ["lsqr"], "clf__shrinkage": ["auto", 0.1, 0.3, 0.5, 0.7, 0.9]})
    diagnostic_summary = summarize(rows, "diagnostic_subdomain_summary.csv")

    rows = []
    for label, col in BEHAVIOR.items():
        rows += run_nested(sex_df, "target_female", label, [col], "gaussian_nb", GaussianNB(), {})
        rows += run_nested(sex_df, "target_female", label, [col], "lda", LinearDiscriminantAnalysis(), {"clf__solver": ["lsqr"], "clf__shrinkage": ["auto", 0.1, 0.3, 0.5, 0.7, 0.9]})
    for label, col in COGNITION.items():
        rows += run_nested(sex_df, "target_female", label, [col], "gaussian_nb", GaussianNB(), {})
        rows += run_nested(sex_df, "target_female", label, [col], "knn", KNeighborsClassifier(), {"clf__n_neighbors": [3, 5, 9, 15], "clf__weights": ["uniform", "distance"], "clf__p": [1, 2]})
        rows += run_nested(sex_df, "target_female", label, [col], "lda", LinearDiscriminantAnalysis(), {"clf__solver": ["lsqr"], "clf__shrinkage": ["auto", 0.1, 0.3, 0.5, 0.7, 0.9]})
        rows += run_nested(sex_df, "target_female", label, [col], "elastic_net", LogisticRegression(penalty="elasticnet", solver="saga", max_iter=5000, random_state=RANDOM_STATE), {"clf__C": [0.01, 0.1, 1.0, 10.0], "clf__l1_ratio": [0.2, 0.5, 0.8]})
    for label, cols in {"Global power": GLOBAL_POWER, "IAPF": iapf, "AAC": aac, "All EEG": GLOBAL_POWER + iapf + aac}.items():
        rows += run_nested(sex_df, "target_female", label, cols, "elastic_net", LogisticRegression(penalty="elasticnet", solver="saga", max_iter=5000, random_state=RANDOM_STATE), {"clf__C": [0.01, 0.1, 1.0, 10.0], "clf__l1_ratio": [0.2, 0.5, 0.8]})
    sex_summary = summarize(rows, "sex_subdomain_summary.csv")
    print(f"Subdomain outputs written to: {OUT_DIR}")

if __name__ == "__main__":
    main()
