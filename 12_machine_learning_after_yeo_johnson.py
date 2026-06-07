from __future__ import annotations

"""
Final clean machine-learning pipeline for the TFG.

This script is a cleaned, self-contained version of the final classification
analyses reported in the document. It explicitly contains:

- the random seed used in the analyses
- the nested cross-validation setup
- the final feature-set definitions
- the preprocessing pipelines
- the model definitions
- the optional selective Yeo-Johnson reanalysis for normality-sensitive models

Important correction:
SBS NVZ and SBS VZ are not included in the Behaviour feature set. They are
Stanford-Binet-derived z scores related to NVIQ and VIQ, so the final behaviour
block only contains ADAMS, SCQ and ABC variables.
"""

import argparse
import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import shapiro
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, StandardScaler
from sklearn.svm import SVC

from _project_paths import FINAL_DATA, ML_OUTPUT_DIR


warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ---------------------------------------------------------------------------
# Reproducibility constants
# ---------------------------------------------------------------------------

RANDOM_STATE = 42
N_SPLITS_OUTER = 5
N_SPLITS_INNER = 5
INNER_SCORING = "roc_auc"
N_JOBS = -1

OUTER_CV = StratifiedKFold(
    n_splits=N_SPLITS_OUTER,
    shuffle=True,
    random_state=RANDOM_STATE,
)

INNER_CV = StratifiedKFold(
    n_splits=N_SPLITS_INNER,
    shuffle=True,
    random_state=RANDOM_STATE,
)


OUTPUT_DIR = ML_OUTPUT_DIR
DIAGNOSTIC_DATA = FINAL_DATA
SEX_DATA = FINAL_DATA


# ---------------------------------------------------------------------------
# Final feature blocks
# ---------------------------------------------------------------------------

COGNITION_COLS = [
    "NVIQ",
    "VIQ",
    "iq_dev",  # Reported as FSIQ in the written document.
    "wj3",
]

BEHAVIOR_COLS = [
    "adams_anxiety",
    "adams_ocd",
    "scq_total",
    "abc_irritable",
    "abc_hyperactivity",
    "abc_speech",
    "abc_lethargy",
    "abc_stereotypy",
]

EXCLUDED_FROM_FINAL_BEHAVIOR = [
    "sbs_nvz",
    "sbs_vz",
]

FINAL_FEATURE_SET_ORDER = [
    "Behaviour",
    "Cognition",
    "Behaviour and Cognition",
    "EEG",
    "All",
    "Behaviour and EEG",
    "Cognition and EEG",
]


def get_eeg_cols(df: pd.DataFrame) -> list[str]:
    """Return the final EEG feature columns used in the machine-learning block."""
    return [
        col
        for col in df.columns
        if col.startswith("global_power_")
        or col.startswith("IAPF_")
        or col.startswith("AAC_")
    ]


def define_feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    """Define the final feature sets used in the TFG machine-learning results."""
    eeg_cols = get_eeg_cols(df)
    return {
        "Behaviour": BEHAVIOR_COLS,
        "Cognition": COGNITION_COLS,
        "Behaviour and Cognition": BEHAVIOR_COLS + COGNITION_COLS,
        "EEG": eeg_cols,
        "All": BEHAVIOR_COLS + COGNITION_COLS + eeg_cols,
        "Behaviour and EEG": BEHAVIOR_COLS + eeg_cols,
        "Cognition and EEG": COGNITION_COLS + eeg_cols,
    }


def validate_feature_sets(df: pd.DataFrame, feature_sets: dict[str, list[str]]) -> None:
    """Fail early if a feature set contains a column not present in the data."""
    missing = {
        feature_set: [col for col in cols if col not in df.columns]
        for feature_set, cols in feature_sets.items()
    }
    missing = {key: value for key, value in missing.items() if value}
    if missing:
        raise ValueError(f"Missing predictors in input table: {missing}")

    for bad_col in EXCLUDED_FROM_FINAL_BEHAVIOR:
        if bad_col in feature_sets["Behaviour"]:
            raise ValueError(f"{bad_col} must not be included in Behaviour.")


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def build_preprocessor(
    feature_cols: list[str],
    transform_cols: set[str] | None = None,
) -> ColumnTransformer:
    """
    Build the sklearn preprocessing pipeline.

    Numeric variables:
    - median imputation
    - optional Yeo-Johnson transformation for selected variables
    - z-score standardization

    Categorical variables:
    - most-frequent imputation
    - one-hot encoding

    The transformer is fitted inside each training fold because it is part of
    the sklearn Pipeline used by GridSearchCV.
    """
    transform_cols = transform_cols or set()

    categorical_cols = [col for col in feature_cols if col == "sex_group"]
    numeric_cols = [col for col in feature_cols if col not in categorical_cols]

    transformed_numeric_cols = [col for col in numeric_cols if col in transform_cols]
    plain_numeric_cols = [col for col in numeric_cols if col not in transform_cols]

    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if transformed_numeric_cols:
        transformed_numeric_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("yeo_johnson", PowerTransformer(method="yeo-johnson", standardize=False)),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num_transformed", transformed_numeric_pipe, transformed_numeric_cols))

    if plain_numeric_cols:
        plain_numeric_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num_plain", plain_numeric_pipe, plain_numeric_cols))

    if categorical_cols:
        categorical_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        drop="if_binary",
                        sparse_output=False,
                    ),
                ),
            ]
        )
        transformers.append(("cat", categorical_pipe, categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------

def get_model_specs() -> dict[str, dict[str, object]]:
    """Return the final model list and hyperparameter grids."""
    return {
        "dummy_most_frequent": {
            "estimator": DummyClassifier(strategy="most_frequent"),
            "param_grid": {},
        },
        "gaussian_nb": {
            "estimator": GaussianNB(),
            "param_grid": {},
        },
        "hist_gradient_boosting": {
            "estimator": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "clf__learning_rate": [0.03, 0.1],
                "clf__max_depth": [None, 3, 5],
                "clf__max_leaf_nodes": [15, 31],
                "clf__min_samples_leaf": [5, 10],
            },
        },
        "knn": {
            "estimator": KNeighborsClassifier(),
            "param_grid": {
                "clf__n_neighbors": [3, 5, 9, 15],
                "clf__weights": ["uniform", "distance"],
                "clf__p": [1, 2],
            },
        },
        "lda": {
            "estimator": LinearDiscriminantAnalysis(),
            "param_grid": {
                "clf__solver": ["lsqr"],
                "clf__shrinkage": ["auto", 0.1, 0.3, 0.5, 0.7, 0.9],
            },
        },
        "qda": {
            "estimator": QuadraticDiscriminantAnalysis(),
            "param_grid": {
                "clf__reg_param": [0.0, 0.1, 0.3, 0.5],
            },
        },
        "logreg_l1": {
            "estimator": LogisticRegression(
                penalty="l1",
                solver="saga",
                max_iter=5000,
                random_state=RANDOM_STATE,
            ),
            "param_grid": {
                "clf__C": [0.01, 0.1, 1.0, 10.0],
            },
        },
        "logreg_l2": {
            "estimator": LogisticRegression(
                penalty="l2",
                solver="lbfgs",
                max_iter=5000,
                random_state=RANDOM_STATE,
            ),
            "param_grid": {
                "clf__C": [0.01, 0.1, 1.0, 10.0],
            },
        },
        "logreg_elasticnet": {
            "estimator": LogisticRegression(
                penalty="elasticnet",
                solver="saga",
                max_iter=5000,
                random_state=RANDOM_STATE,
            ),
            "param_grid": {
                "clf__C": [0.01, 0.1, 1.0, 10.0],
                "clf__l1_ratio": [0.2, 0.5, 0.8],
            },
        },
        "mlp": {
            "estimator": MLPClassifier(
                max_iter=1500,
                early_stopping=True,
                random_state=RANDOM_STATE,
            ),
            "param_grid": {
                "clf__hidden_layer_sizes": [(50,), (100,), (50, 25)],
                "clf__alpha": [0.0001, 0.001, 0.01],
                "clf__learning_rate_init": [0.001, 0.01],
            },
        },
        "ridge_classifier": {
            "estimator": RidgeClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "clf__alpha": [0.1, 1.0, 10.0, 100.0],
            },
        },
        "svm_rbf": {
            "estimator": SVC(
                kernel="rbf",
                probability=True,
                random_state=RANDOM_STATE,
            ),
            "param_grid": {
                "clf__C": [0.1, 1.0, 10.0],
                "clf__gamma": ["scale", 0.01, 0.1],
            },
        },
    }


NORMALITY_SENSITIVE_MODELS = {"gaussian_nb", "lda", "qda"}


# ---------------------------------------------------------------------------
# Normality transformation variable selection
# ---------------------------------------------------------------------------

def benjamini_hochberg(p_values: list[float]) -> np.ndarray:
    """Return Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(p, np.nan, dtype=float)
    finite = np.isfinite(p)
    if not finite.any():
        return adjusted

    p_finite = p[finite]
    order = np.argsort(p_finite)
    ranked = p_finite[order]
    n = len(ranked)
    adjusted_ranked = ranked * n / np.arange(1, n + 1)
    adjusted_ranked = np.minimum.accumulate(adjusted_ranked[::-1])[::-1]
    adjusted_ranked = np.clip(adjusted_ranked, 0, 1)

    out_finite = np.empty_like(p_finite)
    out_finite[order] = adjusted_ranked
    adjusted[finite] = out_finite
    return adjusted


def group_masks_for_normality(df: pd.DataFrame, task_name: str) -> dict[str, pd.Series]:
    """Define the groups used to select variables for Yeo-Johnson transformation."""
    if task_name == "FXS_vs_TDC":
        group_upper = df["group"].astype(str).str.upper()
        return {
            "Control": group_upper.ne("FXS"),
            "FXS": group_upper.eq("FXS"),
        }

    if task_name == "FXS_Female_vs_Male":
        sex = df["sex_group"].astype(str).str.strip().str.lower()
        return {
            "FXS": pd.Series(True, index=df.index),
            "Male within FXS": sex.eq("male"),
            "Female within FXS": sex.eq("female"),
        }

    raise ValueError(f"Unknown task name: {task_name}")


def select_yeo_johnson_columns(
    df: pd.DataFrame,
    task_name: str,
    candidate_cols: list[str],
    alpha: float = 0.05,
) -> tuple[set[str], pd.DataFrame]:
    """
    Select variables for Yeo-Johnson transformation.

    A variable is selected if it shows significant Shapiro-Wilk deviation from
    normality after FDR correction in at least one relevant group.
    """
    rows: list[dict[str, object]] = []
    selected: set[str] = set()
    group_masks = group_masks_for_normality(df, task_name)

    for group_name, mask in group_masks.items():
        group_rows: list[dict[str, object]] = []
        for col in candidate_cols:
            values = pd.to_numeric(df.loc[mask, col], errors="coerce").dropna()
            if len(values) < 3:
                stat = np.nan
                p_value = np.nan
            else:
                stat, p_value = shapiro(values)
            group_rows.append(
                {
                    "task": task_name,
                    "group": group_name,
                    "variable": col,
                    "n": int(len(values)),
                    "shapiro_w": float(stat) if np.isfinite(stat) else np.nan,
                    "p_value": float(p_value) if np.isfinite(p_value) else np.nan,
                }
            )

        adjusted = benjamini_hochberg([row["p_value"] for row in group_rows])
        for row, fdr_p in zip(group_rows, adjusted):
            row["fdr_p"] = float(fdr_p) if np.isfinite(fdr_p) else np.nan
            row["selected_for_transform"] = bool(np.isfinite(fdr_p) and fdr_p < alpha)
            if row["selected_for_transform"]:
                selected.add(str(row["variable"]))
            rows.extend(group_rows)

    return selected, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Nested cross-validation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TaskConfig:
    task_name: str
    input_path: Path
    target_col: str
    positive_label_name: str


TASKS = [
    TaskConfig(
        task_name="FXS_vs_TDC",
        input_path=DIAGNOSTIC_DATA,
        target_col="target_fxs",
        positive_label_name="FXS",
    ),
    TaskConfig(
        task_name="FXS_Female_vs_Male",
        input_path=SEX_DATA,
        target_col="target_female",
        positive_label_name="Female",
    ),
]


def read_csv_auto(path: Path, **kwargs) -> pd.DataFrame:
    """Read the final participant table whether it is comma- or semicolon-separated."""
    df = pd.read_csv(path, **kwargs)
    if df.shape[1] == 1:
        first_line = path.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
        if ";" in first_line:
            df = pd.read_csv(path, sep=";", **kwargs)
    return df


def parse_iapf_value(value) -> float:
    """Parse IAPF values and keep only physiologically plausible alpha-range values."""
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
    """Ensure final feature columns are numeric before entering sklearn pipelines."""
    df = df.copy()
    for col in df.columns:
        if col.startswith("IAPF_"):
            df[col] = df[col].map(parse_iapf_value)
        elif (
            col in COGNITION_COLS
            or col in BEHAVIOR_COLS
            or col.startswith("global_power_")
            or col.startswith("AAC_")
        ):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_task_data(task: TaskConfig) -> pd.DataFrame:
    """Load one ML task table and create the binary target."""
    df = coerce_feature_columns(read_csv_auto(task.input_path).copy())
    if task.task_name == "FXS_vs_TDC":
        df = df[df["group"].astype(str).str.upper().isin(["FXS", "TDC"])].copy()
        df[task.target_col] = (df["group"].astype(str).str.upper() == "FXS").astype(int)
    elif task.task_name == "FXS_Female_vs_Male":
        df = df[
            (df["group"].astype(str).str.upper() == "FXS")
            & (df["sex_group"].astype(str).str.lower().isin(["female", "male"]))
        ].copy()
        df[task.target_col] = (
            df["sex_group"].astype(str).str.strip().str.lower() == "female"
        ).astype(int)
    else:
        raise ValueError(f"Unknown task name: {task.task_name}")
    return df


def get_positive_scores(estimator: Pipeline, x_test: pd.DataFrame) -> np.ndarray:
    """Return continuous positive-class scores for ROC-AUC."""
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(x_test)[:, 1]
    if hasattr(estimator, "decision_function"):
        return estimator.decision_function(x_test)
    raise AttributeError("Estimator has neither predict_proba nor decision_function.")


def run_nested_cv_for_combination(
    *,
    df: pd.DataFrame,
    target_col: str,
    feature_set_name: str,
    feature_cols: list[str],
    model_name: str,
    model_spec: dict[str, object],
    transform_cols: set[str] | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], str | None]:
    """Run one model by feature-set combination using nested stratified CV."""
    fold_rows: list[dict[str, object]] = []
    pred_rows: list[dict[str, object]] = []
    param_rows: list[dict[str, object]] = []
    error_message: str | None = None

    x = df.loc[:, feature_cols].copy()
    y = df[target_col].copy()
    ids = df["eegid"].astype(str).tolist() if "eegid" in df.columns else df.index.astype(str).tolist()

    for fold_idx, (train_idx, test_idx) in enumerate(OUTER_CV.split(x, y), start=1):
        x_train = x.iloc[train_idx]
        x_test = x.iloc[test_idx]
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        preprocess = build_preprocessor(feature_cols, transform_cols=transform_cols)
        pipeline = Pipeline(
            steps=[
                ("preprocess", preprocess),
                ("clf", model_spec["estimator"]),
            ]
        )

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=model_spec["param_grid"],
            scoring=INNER_SCORING,
            cv=INNER_CV,
            n_jobs=N_JOBS,
            refit=True,
            error_score="raise",
        )

        try:
            search.fit(x_train, y_train)
            best_model = search.best_estimator_
            y_pred = best_model.predict(x_test)
            y_score = get_positive_scores(best_model, x_test)

            fold_rows.append(
                {
                    "feature_set": feature_set_name,
                    "model": model_name,
                    "outer_fold": fold_idx,
                    "roc_auc": roc_auc_score(y_test, y_score),
                    "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
                    "f1": f1_score(y_test, y_pred),
                    "accuracy": accuracy_score(y_test, y_pred),
                    "n_train": int(len(train_idx)),
                    "n_test": int(len(test_idx)),
                    "best_inner_score": float(search.best_score_),
                    "status": "ok",
                }
            )

            for idx, true_label, pred_label, score in zip(test_idx, y_test, y_pred, y_score):
                pred_rows.append(
                    {
                        "feature_set": feature_set_name,
                        "model": model_name,
                        "outer_fold": fold_idx,
                        "eegid": ids[idx],
                        "y_true": int(true_label),
                        "y_pred": int(pred_label),
                        "score_positive_class": float(score),
                    }
                )

            param_rows.append(
                {
                    "feature_set": feature_set_name,
                    "model": model_name,
                    "outer_fold": fold_idx,
                    "best_params": json.dumps(search.best_params_, sort_keys=True),
                }
            )

        except Exception as exc:
            error_message = f"{type(exc).__name__}: {exc}"
            fold_rows.append(
                {
                    "feature_set": feature_set_name,
                    "model": model_name,
                    "outer_fold": fold_idx,
                    "roc_auc": np.nan,
                    "balanced_accuracy": np.nan,
                    "f1": np.nan,
                    "accuracy": np.nan,
                    "n_train": int(len(train_idx)),
                    "n_test": int(len(test_idx)),
                    "best_inner_score": np.nan,
                    "status": f"failed: {error_message}",
                }
            )
            break

    return fold_rows, pred_rows, param_rows, error_message


def aggregate_results(fold_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate outer-fold metrics."""
    rows: list[dict[str, object]] = []
    if fold_df.empty:
        return pd.DataFrame()

    for (feature_set, model), group in fold_df.groupby(["feature_set", "model"], sort=False):
        ok = group[group["status"] == "ok"].copy()
        complete = len(ok) == N_SPLITS_OUTER
        rows.append(
            {
                "feature_set": feature_set,
                "model": model,
                "mean_roc_auc": ok["roc_auc"].mean() if not ok.empty else np.nan,
                "sd_roc_auc": ok["roc_auc"].std(ddof=1) if len(ok) > 1 else np.nan,
                "mean_balanced_accuracy": ok["balanced_accuracy"].mean() if not ok.empty else np.nan,
                "mean_f1": ok["f1"].mean() if not ok.empty else np.nan,
                "mean_accuracy": ok["accuracy"].mean() if not ok.empty else np.nan,
                "n_completed_outer_folds": int(len(ok)),
                "status": "complete" if complete else "failed_or_partial",
            }
        )
    return pd.DataFrame(rows)


def make_accuracy_table(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Return a feature-set by task table of mean accuracy values."""
    table = summary_df.pivot_table(
        index="feature_set",
        columns="task",
        values="mean_accuracy",
        aggfunc="first",
    )
    table = table.reindex(FINAL_FEATURE_SET_ORDER)
    return table


def save_configuration(
    *,
    out_dir: Path,
    feature_sets: dict[str, list[str]],
    model_names: list[str],
) -> None:
    """Write an explicit machine-learning configuration file."""
    config = {
        "random_state": RANDOM_STATE,
        "outer_cv": {
            "type": "StratifiedKFold",
            "n_splits": N_SPLITS_OUTER,
            "shuffle": True,
            "random_state": RANDOM_STATE,
        },
        "inner_cv": {
            "type": "StratifiedKFold",
            "n_splits": N_SPLITS_INNER,
            "shuffle": True,
            "random_state": RANDOM_STATE,
            "scoring": INNER_SCORING,
        },
        "preprocessing": {
            "numeric": ["median imputation", "optional Yeo-Johnson", "z-score standardization"],
            "categorical": ["most-frequent imputation", "one-hot encoding"],
            "pipeline": "sklearn Pipeline with ColumnTransformer",
        },
        "cognition_cols": COGNITION_COLS,
        "behavior_cols_final_no_sbs": BEHAVIOR_COLS,
        "excluded_from_behavior": EXCLUDED_FROM_FINAL_BEHAVIOR,
        "feature_sets": feature_sets,
        "models": model_names,
        "final_tasks": [task.task_name for task in TASKS],
        "positive_classes": {
            "FXS_vs_TDC": "FXS",
            "FXS_Female_vs_Male": "Female",
        },
    }
    (out_dir / "00_final_ml_configuration.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )


def run_task(
    *,
    task: TaskConfig,
    model_names: list[str],
    use_selective_yeo_johnson: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run all selected models and feature sets for one task."""
    df = load_task_data(task)
    feature_sets = define_feature_sets(df)
    validate_feature_sets(df, feature_sets)

    all_candidate_cols = sorted({col for cols in feature_sets.values() for col in cols})
    transform_cols: set[str] = set()
    normality_df = pd.DataFrame()

    if use_selective_yeo_johnson:
        transform_cols, normality_df = select_yeo_johnson_columns(
            df=df,
            task_name=task.task_name,
            candidate_cols=[col for col in all_candidate_cols if col != "sex_group"],
        )

    model_specs = get_model_specs()
    fold_rows: list[dict[str, object]] = []
    pred_rows: list[dict[str, object]] = []
    param_rows: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []
    metadata_rows: list[dict[str, object]] = []

    for feature_set_name in FINAL_FEATURE_SET_ORDER:
        feature_cols = feature_sets[feature_set_name]
        transformed_here = sorted(col for col in feature_cols if col in transform_cols)
        metadata_rows.append(
            {
                "task": task.task_name,
                "feature_set": feature_set_name,
                "n_predictors": len(feature_cols),
                "n_transformed": len(transformed_here),
                "predictors": json.dumps(feature_cols),
                "transformed_predictors": json.dumps(transformed_here),
            }
        )

        for model_name in model_names:
            print(f"[{task.task_name}] {feature_set_name} - {model_name}")
            rows, preds, params, error_message = run_nested_cv_for_combination(
                df=df,
                target_col=task.target_col,
                feature_set_name=feature_set_name,
                feature_cols=feature_cols,
                model_name=model_name,
                model_spec=model_specs[model_name],
                transform_cols=transform_cols if use_selective_yeo_johnson else None,
            )
            fold_rows.extend(rows)
            pred_rows.extend(preds)
            param_rows.extend(params)

            if error_message is not None:
                errors.append(
                    {
                        "task": task.task_name,
                        "feature_set": feature_set_name,
                        "model": model_name,
                        "error": error_message,
                    }
                )

    fold_df = pd.DataFrame(fold_rows)
    prediction_df = pd.DataFrame(pred_rows)
    params_df = pd.DataFrame(param_rows)
    errors_df = pd.DataFrame(errors)
    metadata_df = pd.DataFrame(metadata_rows)
    summary_df = aggregate_results(fold_df)

    for frame in [fold_df, prediction_df, params_df, summary_df]:
        if not frame.empty:
            frame.insert(0, "task", task.task_name)

    return fold_df, prediction_df, params_df, errors_df, metadata_df, normality_df, summary_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run final TFG machine-learning analyses with clean no-SBS feature sets."
    )
    parser.add_argument(
        "--mode",
        choices=["baseline", "yeo-johnson", "both", "describe-only"],
        default="yeo-johnson",
        help=(
            "baseline runs the final models without Yeo-Johnson; "
            "yeo-johnson reruns GNB, LDA and QDA with selective Yeo-Johnson; "
            "both runs both analyses; describe-only only writes configuration files."
        ),
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional subset of baseline models to run. Ignored in yeo-johnson mode.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Output directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    example_df = load_task_data(TASKS[0]).head(5)
    feature_sets = define_feature_sets(example_df)
    model_specs = get_model_specs()

    final_baseline_model_names = [
        "dummy_most_frequent",
        "gaussian_nb",
        "hist_gradient_boosting",
        "knn",
        "lda",
        "qda",
        "logreg_l1",
        "logreg_l2",
        "logreg_elasticnet",
        "mlp",
        "ridge_classifier",
        "svm_rbf",
    ]

    if args.models is not None:
        unknown = sorted(set(args.models) - set(model_specs))
        if unknown:
            raise ValueError(f"Unknown model names: {unknown}")
        final_baseline_model_names = args.models

    save_configuration(
        out_dir=out_dir,
        feature_sets=feature_sets,
        model_names=final_baseline_model_names,
    )

    if args.mode == "describe-only":
        print(f"Wrote configuration to: {out_dir / '00_final_ml_configuration.json'}")
        return

    runs: list[tuple[str, list[str], bool]] = []
    if args.mode in {"baseline", "both"}:
        runs.append(("baseline", final_baseline_model_names, False))
    if args.mode in {"yeo-johnson", "both"}:
        runs.append(("selective_yeo_johnson", sorted(NORMALITY_SENSITIVE_MODELS), True))

    for run_name, model_names, use_yj in runs:
        run_dir = out_dir / run_name
        run_dir.mkdir(parents=True, exist_ok=True)

        fold_frames = []
        pred_frames = []
        param_frames = []
        error_frames = []
        metadata_frames = []
        normality_frames = []
        summary_frames = []

        for task in TASKS:
            fold_df, pred_df, params_df, errors_df, metadata_df, normality_df, summary_df = run_task(
                task=task,
                model_names=model_names,
                use_selective_yeo_johnson=use_yj,
            )
            fold_frames.append(fold_df)
            pred_frames.append(pred_df)
            param_frames.append(params_df)
            error_frames.append(errors_df)
            metadata_frames.append(metadata_df)
            if not normality_df.empty:
                normality_frames.append(normality_df)
            summary_frames.append(summary_df)

        fold_all = pd.concat(fold_frames, ignore_index=True)
        pred_all = pd.concat([x for x in pred_frames if not x.empty], ignore_index=True)
        param_all = pd.concat([x for x in param_frames if not x.empty], ignore_index=True)
        metadata_all = pd.concat(metadata_frames, ignore_index=True)
        summary_all = pd.concat(summary_frames, ignore_index=True)

        fold_all.to_csv(run_dir / "fold_metrics.csv", index=False)
        pred_all.to_csv(run_dir / "predictions.csv", index=False)
        param_all.to_csv(run_dir / "best_params_by_fold.csv", index=False)
        metadata_all.to_csv(run_dir / "feature_set_metadata.csv", index=False)
        summary_all.to_csv(run_dir / "model_summary.csv", index=False)
        make_accuracy_table(summary_all).to_csv(run_dir / "accuracy_table.csv")

        if any(not x.empty for x in error_frames):
            pd.concat(error_frames, ignore_index=True).to_csv(run_dir / "model_errors.csv", index=False)

        if normality_frames:
            pd.concat(normality_frames, ignore_index=True).to_csv(
                run_dir / "normality_selection_for_yeo_johnson.csv",
                index=False,
            )

        print(f"Wrote {run_name} outputs to: {run_dir}")


if __name__ == "__main__":
    main()
