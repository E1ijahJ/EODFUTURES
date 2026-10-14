"""Shared modelling/evaluation helpers for the XGBoost notebooks
(`notebooks/direction_xgboost.ipynb`, `notebooks/volatility_regime.ipynb`).

Moved verbatim out of the original `notebooks/xgboostnotebook.ipynb` so both
notebooks run exactly the same feature selection, model configuration,
evaluation protocols, and significance tests — one copy of the logic, no
drift between notebooks.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    matthews_corrcoef,
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

# Engineered feature tables (technical/calendar/cross-asset/macro features +
# targets), one row per trading day per asset — built by src/generateFeatures.py.
FEATURES_DIR = Path(__file__).resolve().parent.parent / "data" / "features"


def load_feature_frames() -> dict[str, pd.DataFrame]:
    """Load the ES/NQ/CL feature parquets, keyed by asset name."""
    return {
        "ES": pd.read_parquet(FEATURES_DIR / "es_features.parquet"),
        "NQ": pd.read_parquet(FEATURES_DIR / "nq_features.parquet"),
        "CL": pd.read_parquet(FEATURES_DIR / "cl_features.parquet"),
    }


# ---------------------------------------------------------------------------
# Feature selection
# ---------------------------------------------------------------------------

BASE_FEATURES = [
    "return_1d",
    "log_return_1d",
    "return_lag_1",
    "return_lag_2",
    "return_lag_3",
    "return_lag_5",
    "momentum_3d",
    "momentum_5d",
    "momentum_10d",
    "close_to_sma_5",
    "close_to_sma_10",
    "close_to_sma_20",
    "z_close_to_sma_5",
    "z_close_to_sma_10",
    "z_close_to_sma_20",
    "volatility_5d",
    "volatility_10d",
    "volatility_20d",
    "skew_10d",
    "skew_20d",
    "kurt_10d",
    "kurt_20d",
    "high_low_range",
    "open_close_range",
    "overnight_gap",
    "rsi_14",
    "macd_hist_pct",
    "bb_width",
    "bb_percent_b",
    "atr_pct",
    "volume_change",
    "volume_ratio_5",
    "volume_lag_1",
    "volume_lag_2",
    "volume_lag_3",
    "obv_change_5d",
    "day_of_week",
    "day_of_month",
    "month",
    "turn_of_month",
]

# Shared across all three assets, merged in by generateFeatures.py
SHARED_CROSS_FEATURES = ["es_nq_spread"]
MACRO_FEATURES = ["vix_change_1d", "tnx_change_1d"]

TARGET = "target_direction"

ALL_ASSETS = ["es", "nq", "cl"]


def get_features_for_asset(df: pd.DataFrame, asset_name: str) -> list[str]:
    """Cross-asset column names differ per asset (e.g. ES has nq_return_1d/
    cl_return_1d/corr20_es_nq/corr20_es_cl), so build the feature list
    dynamically instead of hardcoding it per asset. Matched by exact expected
    names, not a substring/suffix check — a suffix check on "_return_1d"
    would also match log_return_1d (duplicate) and target_return_1d (label
    leakage!)."""
    other_return_cols = [f"{other}_return_1d" for other in ALL_ASSETS if other != asset_name and f"{other}_return_1d" in df.columns]
    corr_cols = [c for c in df.columns if c.startswith(f"corr20_{asset_name}_")]
    return BASE_FEATURES + other_return_cols + corr_cols + SHARED_CROSS_FEATURES + MACRO_FEATURES


# ---------------------------------------------------------------------------
# Scoring + model configuration
# ---------------------------------------------------------------------------

def evaluate_predictions(y_true, y_prob, label: str, baseline_pred=None, baseline_name: str = "always-up") -> dict:
    """Shared scoring for both the static-split and walk-forward approaches,
    and for both the direction and volatility-regime targets.

    Threshold is fixed at 0.5; ROC-AUC/PR-AUC/Brier/log loss are
    threshold-independent and are the primary signal.

    `baseline_pred` is the comparison baseline's binary predictions. It
    defaults to all-ones ("always up"), which is the right baseline for the
    direction target. For the volatility target the right baseline is
    volatility *persistence*, not a constant — pass it explicitly there."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob > 0.5).astype(int)

    if baseline_pred is None:
        baseline_pred = np.ones(len(y_true), dtype=int)
    baseline_pred = np.asarray(baseline_pred).astype(int)

    acc = accuracy_score(y_true, y_pred)
    baseline_acc = accuracy_score(y_true, baseline_pred)
    baseline_mcc = matthews_corrcoef(y_true, baseline_pred)
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    brier = brier_score_loss(y_true, y_prob)
    logloss = log_loss(y_true, y_prob, labels=[0, 1])
    mcc = matthews_corrcoef(y_true, y_pred)

    print(label)
    print(f"Accuracy:                  {acc:.4f}")
    print(f"Baseline ({baseline_name}) acc:  {baseline_acc:.4f}")
    print(f"Baseline ({baseline_name}) MCC:  {baseline_mcc:.4f}")
    print(f"ROC-AUC:                   {roc_auc:.4f}")
    print(f"PR-AUC:                    {pr_auc:.4f}")
    print(f"Brier score:               {brier:.4f}")
    print(f"Log loss:                  {logloss:.4f}")
    print(f"MCC:                       {mcc:.4f}")
    print()
    print(confusion_matrix(y_true, y_pred))
    print()
    print(classification_report(y_true, y_pred))

    return {
        "label": label,
        "n_obs": len(y_true),
        "accuracy": acc,
        "baseline_name": baseline_name,
        "baseline_accuracy": baseline_acc,
        "baseline_mcc": baseline_mcc,
        "edge_over_baseline": acc - baseline_acc,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "log_loss": logloss,
        "mcc": mcc,
    }


def make_xgb_model() -> XGBClassifier:
    return XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        tree_method="hist",
    )


# ---------------------------------------------------------------------------
# Evaluation protocols
# ---------------------------------------------------------------------------

def train_xgb_static_split(
    df: pd.DataFrame,
    asset_name: str,
    features: list[str],
    target: str = TARGET,
    baseline_col: str | None = None,
    baseline_name: str = "always-up",
):
    """Single frozen train/test split (train < 2023, test >= 2023) — kept only
    as a comparison baseline against the walk-forward approach below.

    `baseline_col`, if given, names a column of binary baseline predictions
    to score alongside the model (used by the volatility target, where the
    meaningful baseline is persistence rather than a constant)."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    df[features] = df[features].replace([np.inf, -np.inf], np.nan)
    required = features + [target] + ([baseline_col] if baseline_col else [])
    df = df.dropna(subset=required).reset_index(drop=True)

    train_df = df[df["date"] < "2023-01-01"]
    test_df = df[df["date"] >= "2023-01-01"]

    model = make_xgb_model()
    model.fit(train_df[features], train_df[target])

    y_prob = model.predict_proba(test_df[features])[:, 1]
    baseline_pred = test_df[baseline_col].to_numpy() if baseline_col else None
    metrics = evaluate_predictions(
        test_df[target], y_prob, f"{asset_name} — static split", baseline_pred, baseline_name
    )

    test_results = test_df.copy()
    test_results["xgb_prob_up"] = y_prob

    return model, test_results, metrics


def run_walk_forward(
    df: pd.DataFrame,
    asset_name: str,
    features: list[str],
    target: str = TARGET,
    retrain_freq: str = "MS",
    test_start: str = "2023-01-01",
    baseline_col: str | None = None,
    baseline_name: str = "always-up",
    model_fn=make_xgb_model,
    label_suffix: str = "",
):
    """Expanding-window walk-forward evaluation: retrain on all data available
    up to the start of each month, predict only that month, then roll forward.
    At prediction time the model has only ever trained on strictly earlier
    data (same no-lookahead property the lag/shift features already have),
    but — unlike the static split — it keeps learning from newly elapsed
    history as the test period progresses instead of staying frozen.

    `model_fn` lets the same protocol run a simpler model (e.g. logistic
    regression) as a fairly-trained comparison baseline — same windows, same
    features-or-subset, same no-lookahead discipline."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    df[features] = df[features].replace([np.inf, -np.inf], np.nan)
    required = features + [target] + ([baseline_col] if baseline_col else [])
    df = df.dropna(subset=required).reset_index(drop=True)

    boundaries = list(pd.date_range(start=test_start, end=df["date"].max(), freq=retrain_freq))
    boundaries.append(df["date"].max() + pd.Timedelta(days=1))  # sentinel end, inclusive of the last partial window

    oos_frames = []
    models = []

    for window_start, window_end in zip(boundaries[:-1], boundaries[1:]):
        train_window = df[df["date"] < window_start]
        test_window = df[(df["date"] >= window_start) & (df["date"] < window_end)]

        if train_window.empty or test_window.empty:
            continue

        model = model_fn()
        model.fit(train_window[features], train_window[target])

        y_prob = model.predict_proba(test_window[features])[:, 1]

        result = test_window.copy()
        result["xgb_prob_up"] = y_prob
        oos_frames.append(result)
        models.append(model)

    oos_results = pd.concat(oos_frames).sort_values("date").reset_index(drop=True)
    baseline_pred = oos_results[baseline_col].to_numpy() if baseline_col else None
    metrics = evaluate_predictions(
        oos_results[target],
        oos_results["xgb_prob_up"],
        f"{asset_name} — walk-forward ({len(models)} monthly retrains){label_suffix}",
        baseline_pred,
        baseline_name,
    )

    # Only tree models expose feature_importances_; a pipeline/linear baseline won't.
    if hasattr(models[0], "feature_importances_"):
        avg_importance = pd.Series(
            np.mean([m.feature_importances_ for m in models], axis=0), index=features
        ).sort_values(ascending=False)
    else:
        avg_importance = None

    return models, oos_results, metrics, avg_importance


# ---------------------------------------------------------------------------
# Statistical significance testing
#
# ~750 out-of-sample rows per asset means a point estimate like
# "ROC-AUC = 0.519" is not on its own distinguishable from noise.
# All computed directly from predictions already produced — no retraining.
# ---------------------------------------------------------------------------

METRIC_FNS = {
    "roc_auc": lambda y_true, y_prob: roc_auc_score(y_true, y_prob),
    "mcc": lambda y_true, y_prob: matthews_corrcoef(y_true, (y_prob > 0.5).astype(int)),
}


def permutation_test_metric(y_true, y_prob, metric_fn, n_permutations: int = 5000, block_size: int = 1, random_state: int = 42):
    """Shuffle the true labels (optionally in contiguous blocks, to respect
    day-to-day autocorrelation in returns) and recompute metric_fn against
    the fixed predicted probabilities each time. Returns (observed,
    null_stats, p_value) where p_value is one-sided (upper tail, since
    higher ROC-AUC/MCC = better)."""
    rng = np.random.default_rng(random_state)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n = len(y_true)

    observed = metric_fn(y_true, y_prob)
    null_stats = np.empty(n_permutations)

    if block_size == 1:
        for i in range(n_permutations):
            permuted = rng.permutation(y_true)
            null_stats[i] = metric_fn(permuted, y_prob)
    else:
        n_blocks = int(np.ceil(n / block_size))
        blocks = [y_true[b * block_size:(b + 1) * block_size] for b in range(n_blocks)]
        for i in range(n_permutations):
            order = rng.permutation(n_blocks)
            permuted = np.concatenate([blocks[b] for b in order])[:n]
            null_stats[i] = metric_fn(permuted, y_prob)

    p_value = (np.sum(null_stats >= observed) + 1) / (n_permutations + 1)
    return observed, null_stats, p_value


def bootstrap_ci_metric(y_true, y_prob, metric_fn, n_bootstrap: int = 5000, ci: float = 0.95, random_state: int = 42):
    """Resample (prediction, actual) pairs with replacement to quantify
    sampling uncertainty around the observed metric. Returns (lower, upper)."""
    rng = np.random.default_rng(random_state)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n = len(y_true)

    boot_stats = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        boot_stats[i] = metric_fn(y_true[idx], y_prob[idx])

    lower = np.percentile(boot_stats, (1 - ci) / 2 * 100)
    upper = np.percentile(boot_stats, (1 + ci) / 2 * 100)
    return lower, upper


def paired_bootstrap_diff(y_true, y_score_model, y_score_baseline, metric_fn, n_bootstrap: int = 5000, ci: float = 0.95, random_state: int = 42):
    """Paired bootstrap on the DIFFERENCE metric(model) - metric(baseline),
    resampling the same row indices for both so the comparison stays paired.

    This is the test that matters whenever a non-trivial baseline exists (as
    with the volatility target, where recent-volatility features are already
    a strong predictor). "Model beats random" and "model beats the obvious
    baseline" are very different claims, and only the second justifies the
    model.

    Returns (observed_diff, ci_lower, ci_upper, p_value) where p_value is the
    one-sided bootstrap proportion of resamples with diff <= 0."""
    rng = np.random.default_rng(random_state)
    y_true = np.asarray(y_true)
    y_score_model = np.asarray(y_score_model)
    y_score_baseline = np.asarray(y_score_baseline)
    n = len(y_true)

    observed_diff = metric_fn(y_true, y_score_model) - metric_fn(y_true, y_score_baseline)

    diffs = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:  # degenerate resample, metric undefined
            diffs[i] = np.nan
            continue
        diffs[i] = metric_fn(yt, y_score_model[idx]) - metric_fn(yt, y_score_baseline[idx])

    diffs = diffs[~np.isnan(diffs)]
    lower = np.percentile(diffs, (1 - ci) / 2 * 100)
    upper = np.percentile(diffs, (1 + ci) / 2 * 100)
    p_value = (np.sum(diffs <= 0) + 1) / (len(diffs) + 1)
    return observed_diff, lower, upper, p_value


# ---------------------------------------------------------------------------
# Volatility-regime target (used by volatility_regime.ipynb and src/predict.py)
# ---------------------------------------------------------------------------

TARGET_VOL = "target_vol_regime"


def add_vol_modeling_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Derived columns for the volatility task, built from data already in the
    feature parquet. All are known as of day t — no lookahead.

    The label is `|r_{t+1}| > vol_threshold_20_t`, so the natural predictors
    are "recent volatility measured RELATIVE TO that same threshold". Each
    raw vol estimate is divided by the threshold to put it on the label's own
    scale — an absolute vol level says nothing without knowing the bar it has
    to clear."""
    df = df.copy()
    thr = df["vol_threshold_20"]

    df["abs_return_1d"] = df["return_1d"].abs()
    df["abs_return_ratio"] = df["abs_return_1d"] / thr       # yesterday-only persistence
    df["vol5_ratio"] = df["volatility_5d"] / thr
    df["vol10_ratio"] = df["volatility_10d"] / thr
    df["vol20_ratio"] = df["volatility_20d"] / thr
    df["atr_ratio"] = df["atr_pct"] / thr
    df["bbwidth_ratio"] = df["bb_width"] / thr

    # Trivial rule: "tomorrow is big iff today was big (vs the recent norm)"
    df["persistence_pred"] = (df["abs_return_ratio"] > 1).astype(int)
    return df


# The simple baseline's feature set: the vol-ratio family, chosen by
# construction (every "recent vol estimate / threshold" column we have), NOT
# by picking whichever scored best on the test set — that would be exactly
# the test-set tuning this notebook avoids elsewhere.
VOL_SIMPLE_FEATURES = [
    "abs_return_ratio",
    "vol5_ratio",
    "vol10_ratio",
    "vol20_ratio",
    "atr_ratio",
    "bbwidth_ratio",
]

VOL_EXTRA_FEATURES = VOL_SIMPLE_FEATURES


def get_vol_features_for_asset(df: pd.DataFrame, asset_name: str) -> list[str]:
    """Full feature set for XGBoost: the same stationary columns as the
    direction task, PLUS the vol-ratio family. Handing the model everything
    the simple baseline gets is the fair test — a win then has to come from
    information beyond recent volatility, not from rediscovering it."""
    return get_features_for_asset(df, asset_name) + VOL_EXTRA_FEATURES


def make_logreg_model():
    """Simple baseline model. Linear, needs scaling (trees don't). Trained
    walk-forward on identical windows to XGBoost, so the only difference
    being tested is model complexity + feature breadth."""
    return Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_feature_importance(importances: pd.Series, title: str = "Feature Importance", top_n: int = 15) -> pd.Series:
    top = importances.head(top_n)

    plt.figure(figsize=(10, 6))
    plt.barh(top.index, top.values)
    plt.gca().invert_yaxis()
    plt.title(title)
    plt.xlabel("Average importance across walk-forward windows")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.show()

    return top
