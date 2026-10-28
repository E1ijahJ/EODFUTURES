"""Daily prediction pipeline: predict tomorrow's direction and volatility
regime for ES/NQ/CL from today's close, log the prediction, and fill in what
actually happened on later runs.

Run once per trading day after ~18:00 America/New_York:

    python src/predict.py             # refresh data, resolve, predict, log
    python src/predict.py --report    # scorecard on resolved predictions

Models follow the notebooks' walk-forward protocol exactly: predictions dated
in month M use models trained on all labeled rows dated before M-01. They're
trained on the first run of each month, saved under models/{YYYY-MM}/, and
reused for the rest of that month.

Verification / backtest replay (writes nothing):

    python src/predict.py --as-of 2025-06-16 --data-dir data/processed --dry-run
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from generateFeatures import ASSETS, build_feature_frames, load_processed
from market_data import fetch_daily
from model_eval import (
    TARGET,
    TARGET_VOL,
    VOL_SIMPLE_FEATURES,
    add_vol_modeling_columns,
    evaluate_predictions,
    get_features_for_asset,
    get_vol_features_for_asset,
    make_logreg_model,
    make_xgb_model,
)

ROOT = Path(__file__).resolve().parent.parent
LIVE_DIR = ROOT / "data" / "live"
MODELS_DIR = ROOT / "models"
LOG_PATH = ROOT / "data" / "predictions" / "prediction_log.csv"

TICKERS = {
    "ES=F": "es",
    "NQ=F": "nq",
    "CL=F": "cl",
    "^VIX": "vix",
    "^TNX": "tnx",
}
START = "2015-01-01"

MARKET_TZ = ZoneInfo("America/New_York")
# Before this hour (ET), a bar dated today is still a partial session.
SESSION_COMPLETE_HOUR = 18

# Columns legitimately NaN on the newest row (no next-day close yet). Its
# target_direction / target_vol_regime are 0, NOT NaN — `(NaN > 0).astype(int)`
# — so target_return_1d is the only reliable "unlabeled" marker.
UNLABELED_COLS = ["target_return_1d", "target_abs_return_1d"]

LOG_COLUMNS = [
    "asset", "as_of_date", "predicted_at",
    "close", "vol_threshold_20",
    "model_month", "train_end_date", "n_train_rows", "git_commit",
    "dir_prob_up", "dir_pred",
    "vol_prob_xgb", "vol_pred_xgb", "vol_prob_logreg", "vol_pred_logreg", "persistence_pred",
    "actual_date", "actual_close", "actual_return", "actual_direction", "actual_vol_regime",
    "dir_correct", "vol_xgb_correct", "vol_logreg_correct", "resolved_at",
]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def refresh_live_data(now_et: datetime) -> None:
    """Download full history through today into data/live/, using the same
    `{name}_daily_clean.parquet` naming as data/processed/ so the research
    loader works unchanged."""
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    end = (now_et.date() + timedelta(days=1)).isoformat()  # yfinance end is exclusive

    for ticker, name in TICKERS.items():
        df = fetch_daily(ticker, name, START, end)
        if now_et.hour < SESSION_COMPLETE_HOUR:
            df = df[df["date"].dt.date < now_et.date()]
        df.to_parquet(LIVE_DIR / f"{name}_daily_clean.parquet", index=False)
        print(f"  {name}: {len(df)} rows through {df['date'].max().date()}")


def load_inputs(data_dir: Path, as_of: pd.Timestamp | None):
    """Raw asset frames + VIX/TNX, optionally truncated to `as_of` (inclusive)
    to replay a past day exactly as it would have looked then."""
    names = ASSETS + ["vix", "tnx"]
    frames = {name: load_processed(name, data_dir) for name in names}
    if as_of is not None:
        frames = {name: df[df["date"] <= as_of].reset_index(drop=True) for name, df in frames.items()}
    raw = {name: frames[name] for name in ASSETS}
    return raw, frames["vix"], frames["tnx"]


def split_labeled_and_latest(frame: pd.DataFrame):
    """Return (labeled, latest_row).

    `labeled` reproduces data/features/{asset}_features.parquet exactly
    (inf→NaN, drop any NaN row) plus the vol-ratio columns, i.e. the same
    frame the notebooks train on. `latest_row` is the newest row if it's a
    valid prediction row (unlabeled, every feature present), else None."""
    frame = frame.replace([np.inf, -np.inf], np.nan)
    labeled = add_vol_modeling_columns(frame.dropna().reset_index(drop=True))

    last = frame.iloc[[-1]]
    if not last["target_return_1d"].isna().all():
        return labeled, None  # can't happen: shift(-1) always leaves the last row unlabeled
    if last.drop(columns=UNLABELED_COLS).isna().any(axis=None):
        return labeled, None
    latest = add_vol_modeling_columns(last).reset_index(drop=True)
    return labeled, latest


# ---------------------------------------------------------------------------
# Models (monthly, saved)
# ---------------------------------------------------------------------------

def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def model_specs(labeled: pd.DataFrame, asset: str) -> dict:
    """The three models per asset, mirroring the notebooks' configurations."""
    return {
        "dir_xgb": {"features": get_features_for_asset(labeled, asset), "target": TARGET,
                    "baseline_col": None, "model_fn": make_xgb_model},
        "vol_xgb": {"features": get_vol_features_for_asset(labeled, asset), "target": TARGET_VOL,
                    "baseline_col": "persistence_pred", "model_fn": make_xgb_model},
        "vol_logreg": {"features": VOL_SIMPLE_FEATURES, "target": TARGET_VOL,
                       "baseline_col": "persistence_pred", "model_fn": make_logreg_model},
    }


def train_one(labeled: pd.DataFrame, spec: dict, cutoff: pd.Timestamp):
    """Same preprocessing as run_walk_forward: inf→NaN on features, drop rows
    missing features/target/baseline, train on everything dated < cutoff."""
    features, target, baseline_col = spec["features"], spec["target"], spec["baseline_col"]
    df = labeled.copy()
    df["date"] = pd.to_datetime(df["date"])
    df[features] = df[features].replace([np.inf, -np.inf], np.nan)
    required = features + [target] + ([baseline_col] if baseline_col else [])
    df = df.dropna(subset=required).reset_index(drop=True)

    train = df[df["date"] < cutoff]
    if train.empty:
        raise ValueError(f"No training rows before {cutoff.date()}")

    model = spec["model_fn"]()
    model.fit(train[features], train[target])
    return model, {"n_train_rows": int(len(train)), "train_end_date": str(train["date"].max().date())}


def save_models(model_dir: Path, models: dict, meta: dict) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    for key, model in models.items():
        if isinstance(model, XGBClassifier):
            model.save_model(model_dir / f"{key}.json")
        else:
            joblib.dump(model, model_dir / f"{key}.joblib")
    (model_dir / "meta.json").write_text(json.dumps(meta, indent=2))


def load_models(model_dir: Path, specs: dict):
    """Load a month's saved models; None if missing or the feature lists no
    longer match what the current code would build."""
    meta_path = model_dir / "meta.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    models = {}
    for key, spec in specs.items():
        if meta["models"].get(key, {}).get("features") != list(spec["features"]):
            print(f"  [{model_dir.parent.name}/{model_dir.name}] {key} feature list changed — retraining")
            return None
        if (model_dir / f"{key}.json").exists():
            model = XGBClassifier()
            model.load_model(model_dir / f"{key}.json")
        elif (model_dir / f"{key}.joblib").exists():
            model = joblib.load(model_dir / f"{key}.joblib")
        else:
            return None
        models[key] = model
    return models, meta


def get_month_models(labeled: pd.DataFrame, asset: str, as_of_date: pd.Timestamp,
                     models_dir: Path, persist: bool):
    month = as_of_date.strftime("%Y-%m")
    cutoff = pd.Timestamp(as_of_date.year, as_of_date.month, 1)
    specs = model_specs(labeled, asset)
    model_dir = models_dir / month / asset

    loaded = load_models(model_dir, specs) if persist else None
    if loaded is not None:
        return loaded[0], loaded[1]

    models, meta = {}, {"month": month, "train_cutoff": str(cutoff.date()),
                        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "git_commit": git_commit(), "models": {}}
    for key, spec in specs.items():
        models[key], info = train_one(labeled, spec, cutoff)
        meta["models"][key] = {"features": list(spec["features"]), **info}
    if persist:
        save_models(model_dir, models, meta)
        print(f"  trained + saved {asset.upper()} models for {month} "
              f"(train rows < {cutoff.date()}: {meta['models']['dir_xgb']['n_train_rows']})")
    return models, meta


# ---------------------------------------------------------------------------
# Log
# ---------------------------------------------------------------------------

def read_log(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    log = pd.read_csv(path, dtype={"asset": str, "as_of_date": str, "actual_date": str,
                                    "git_commit": str, "model_month": str})
    # Outcome columns are all-NaN floats until resolved; make them object so
    # resolve_log can write dates/ints into them (pandas 3 rejects dtype changes).
    outcome_cols = LOG_COLUMNS[LOG_COLUMNS.index("actual_date"):]
    return log.astype({c: object for c in outcome_cols})


def write_log(log: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    log = log[LOG_COLUMNS].sort_values(["as_of_date", "asset"]).reset_index(drop=True)
    log.to_csv(path, index=False)


def resolve_log(log: pd.DataFrame, raw: dict[str, pd.DataFrame], now_utc: str) -> list[int]:
    """Fill outcomes for unresolved rows whose next trading day is now in the
    data. Uses the close and threshold stored at prediction time with the same
    formulas as add_target / add_volatility_target."""
    resolved = []
    for idx, row in log[log["actual_date"].isna()].iterrows():
        asset_df = raw[row["asset"]]
        later = asset_df[asset_df["date"] > pd.Timestamp(row["as_of_date"])]
        if later.empty:
            continue
        nxt = later.iloc[0]
        actual_return = nxt["close"] / row["close"] - 1
        actual_direction = int(actual_return > 0)
        actual_vol = int(abs(actual_return) > row["vol_threshold_20"])
        log.loc[idx, ["actual_date", "actual_close", "actual_return", "actual_direction",
                      "actual_vol_regime", "dir_correct", "vol_xgb_correct",
                      "vol_logreg_correct", "resolved_at"]] = [
            str(nxt["date"].date()), float(nxt["close"]), float(actual_return),
            actual_direction, actual_vol,
            int(row["dir_pred"] == actual_direction),
            int(row["vol_pred_xgb"] == actual_vol),
            int(row["vol_pred_logreg"] == actual_vol),
            now_utc,
        ]
        resolved.append(idx)
    return resolved


# ---------------------------------------------------------------------------
# Main flows
# ---------------------------------------------------------------------------

def run(args) -> None:
    now_et = datetime.now(MARKET_TZ)
    now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    as_of = pd.Timestamp(args.as_of) if args.as_of else None
    data_dir = Path(args.data_dir) if args.data_dir else LIVE_DIR
    persist = not args.dry_run

    if args.data_dir is None and as_of is None:
        print(f"Refreshing live data ({now_et:%Y-%m-%d %H:%M} ET)...")
        refresh_live_data(now_et)

    raw, vix_df, tnx_df = load_inputs(data_dir, as_of)
    frames = build_feature_frames(raw, vix_df, tnx_df)

    log = read_log(args.log)
    resolved_idx = resolve_log(log, raw, now_utc)

    new_rows = []
    for asset in ASSETS:
        labeled, latest = split_labeled_and_latest(frames[asset])
        if latest is None:
            print(f"  {asset.upper()}: newest row ({frames[asset]['date'].iloc[-1].date()}) "
                  f"has missing features — skipped")
            continue

        as_of_date = pd.Timestamp(latest["date"].iloc[0])
        key = (asset, str(as_of_date.date()))
        if ((log["asset"] == key[0]) & (log["as_of_date"] == key[1])).any():
            print(f"  {asset.upper()}: already predicted for {key[1]} — skipped")
            continue

        models, meta = get_month_models(labeled, asset, as_of_date, args.models_dir, persist)
        probs = {k: float(models[k].predict_proba(latest[meta["models"][k]["features"]])[:, 1][0])
                 for k in models}

        new_rows.append({
            "asset": asset,
            "as_of_date": key[1],
            "predicted_at": now_utc,
            "close": float(latest["close"].iloc[0]),
            "vol_threshold_20": float(latest["vol_threshold_20"].iloc[0]),
            "model_month": meta["month"],
            "train_end_date": meta["models"]["dir_xgb"]["train_end_date"],
            "n_train_rows": meta["models"]["dir_xgb"]["n_train_rows"],
            "git_commit": meta["git_commit"],
            "dir_prob_up": probs["dir_xgb"],
            "dir_pred": int(probs["dir_xgb"] > 0.5),
            "vol_prob_xgb": probs["vol_xgb"],
            "vol_pred_xgb": int(probs["vol_xgb"] > 0.5),
            "vol_prob_logreg": probs["vol_logreg"],
            "vol_pred_logreg": int(probs["vol_logreg"] > 0.5),
            "persistence_pred": int(latest["persistence_pred"].iloc[0]),
        })

    if resolved_idx:
        print("\nResolved:")
        cols = ["asset", "as_of_date", "actual_date", "actual_return", "dir_prob_up", "dir_correct",
                "vol_prob_xgb", "actual_vol_regime", "vol_xgb_correct", "vol_logreg_correct"]
        print(log.loc[resolved_idx, cols].to_string(index=False))

    if new_rows:
        new = pd.DataFrame(new_rows)
        print("\nPredictions for the next session:")
        print(new[["asset", "as_of_date", "close", "dir_prob_up", "dir_pred",
                   "vol_prob_xgb", "vol_prob_logreg", "persistence_pred"]].to_string(index=False))
        log = pd.concat([log, new], ignore_index=True) if len(log) else new
    else:
        print("\nNo new predictions.")

    if persist:
        if new_rows or resolved_idx:
            write_log(log.reindex(columns=LOG_COLUMNS), args.log)
            print(f"\nLog updated: {args.log}")
    else:
        print("\n(dry run — nothing written)")


def report(args) -> None:
    log = read_log(args.log)
    done = log[log["actual_date"].notna()]
    print(f"{len(log)} predictions logged, {len(done)} resolved.\n")
    if done.empty:
        return

    rows = []
    for asset, g in done.groupby("asset"):
        rows.append({
            "asset": asset.upper(),
            "n": len(g),
            "dir_acc": g["dir_correct"].mean(),
            "always_up_acc": g["actual_direction"].mean(),
            "vol_xgb_acc": g["vol_xgb_correct"].mean(),
            "vol_logreg_acc": g["vol_logreg_correct"].mean(),
            "persistence_acc": (g["persistence_pred"] == g["actual_vol_regime"]).mean(),
        })
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    for asset, g in done.groupby("asset"):
        if len(g) < 30:
            continue
        y_dir = g["actual_direction"].astype(int)
        y_vol = g["actual_vol_regime"].astype(int)
        print()
        if y_dir.nunique() == 2:
            evaluate_predictions(y_dir, g["dir_prob_up"], f"{asset.upper()} — live direction")
        if y_vol.nunique() == 2:
            evaluate_predictions(y_vol, g["vol_prob_xgb"], f"{asset.upper()} — live vol (XGB)",
                                 g["persistence_pred"], "persistence")
            evaluate_predictions(y_vol, g["vol_prob_logreg"], f"{asset.upper()} — live vol (logreg)",
                                 g["persistence_pred"], "persistence")
    if (done.groupby("asset").size() < 30).any():
        print("\n(ROC-AUC/Brier/MCC shown per asset once it has ≥30 resolved predictions)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", action="store_true", help="print scorecard of resolved predictions and exit")
    parser.add_argument("--as-of", help="replay as of this date (YYYY-MM-DD); data after it is ignored")
    parser.add_argument("--data-dir", help="read *_daily_clean.parquet from here instead of refreshing data/live/")
    parser.add_argument("--dry-run", action="store_true", help="don't write the log or save models")
    parser.add_argument("--log", type=Path, default=LOG_PATH, help="prediction log path")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR, help="saved models root")
    args = parser.parse_args()

    if args.report:
        report(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
