from pathlib import Path
import pandas as pd
import numpy as np

PROCESSED_DIR = Path("data/processed")
FEATURES_DIR = Path("data/features")

ASSETS = ["es", "nq", "cl"]
MACRO_ASSETS = ["vix", "tnx"]


def load_processed(name: str, processed_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    """Load a cleaned daily series (asset or macro) from data/processed/
    (or another directory using the same `{name}_daily_clean.parquet` naming,
    e.g. data/live/ for the prediction pipeline)."""
    input_path = Path(processed_dir) / f"{name}_daily_clean.parquet"

    if not input_path.exists():
        raise FileNotFoundError(f"Missing file: {input_path}")

    df = pd.read_parquet(input_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def add_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-asset price/volume-derived features. No cross-asset or macro joins here."""
    df = df.copy()

    # Basic returns
    df["return_1d"] = df["close"].pct_change()
    df["log_return_1d"] = np.log(df["close"] / df["close"].shift(1))

    # Lagged returns
    df["return_lag_1"] = df["return_1d"].shift(1)
    df["return_lag_2"] = df["return_1d"].shift(2)
    df["return_lag_3"] = df["return_1d"].shift(3)
    df["return_lag_5"] = df["return_1d"].shift(5)

    # Rolling momentum
    df["momentum_3d"] = df["close"] / df["close"].shift(3) - 1
    df["momentum_5d"] = df["close"] / df["close"].shift(5) - 1
    df["momentum_10d"] = df["close"] / df["close"].shift(10) - 1

    # Moving averages
    df["sma_5"] = df["close"].rolling(window=5).mean()
    df["sma_10"] = df["close"].rolling(window=10).mean()
    df["sma_20"] = df["close"].rolling(window=20).mean()

    # Distance from moving averages (pct and z-scored)
    df["close_to_sma_5"] = df["close"] / df["sma_5"] - 1
    df["close_to_sma_10"] = df["close"] / df["sma_10"] - 1
    df["close_to_sma_20"] = df["close"] / df["sma_20"] - 1

    std_5 = df["close"].rolling(window=5).std()
    std_10 = df["close"].rolling(window=10).std()
    std_20 = df["close"].rolling(window=20).std()
    df["z_close_to_sma_5"] = (df["close"] - df["sma_5"]) / std_5
    df["z_close_to_sma_10"] = (df["close"] - df["sma_10"]) / std_10
    df["z_close_to_sma_20"] = (df["close"] - df["sma_20"]) / std_20

    # Rolling volatility
    df["volatility_5d"] = df["return_1d"].rolling(window=5).std()
    df["volatility_10d"] = df["return_1d"].rolling(window=10).std()
    df["volatility_20d"] = df["return_1d"].rolling(window=20).std()

    # Rolling skew/kurtosis of returns
    df["skew_10d"] = df["return_1d"].rolling(window=10).skew()
    df["skew_20d"] = df["return_1d"].rolling(window=20).skew()
    df["kurt_10d"] = df["return_1d"].rolling(window=10).kurt()
    df["kurt_20d"] = df["return_1d"].rolling(window=20).kurt()

    # Intraday / overnight structure
    df["high_low_range"] = (df["high"] - df["low"]) / df["close"]
    df["open_close_range"] = (df["close"] - df["open"]) / df["open"]
    df["overnight_gap"] = df["open"] / df["close"].shift(1) - 1

    # RSI(14)
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()
    rs = avg_gain / avg_loss
    df["rsi_14"] = 100 - (100 / (1 + rs))

    # MACD(12, 26, 9)
    ema_fast = df["close"].ewm(span=12, adjust=False).mean()
    ema_slow = df["close"].ewm(span=26, adjust=False).mean()
    df["macd_line"] = ema_fast - ema_slow
    df["macd_signal"] = df["macd_line"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd_line"] - df["macd_signal"]
    # Price-normalized version: macd_hist is in price units and drifts with
    # the asset's price regime just like the raw SMAs, so it's not usable
    # as-is across a long, expanding training window.
    df["macd_hist_pct"] = df["macd_hist"] / df["close"]

    # Bollinger Bands (20d, 2 std)
    bb_upper = df["sma_20"] + 2 * std_20
    bb_lower = df["sma_20"] - 2 * std_20
    df["bb_width"] = (bb_upper - bb_lower) / df["sma_20"]
    df["bb_percent_b"] = (df["close"] - bb_lower) / (bb_upper - bb_lower)

    # ATR(14)
    prev_close = df["close"].shift(1)
    true_range = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    df["atr_14"] = true_range.rolling(window=14).mean()
    # Price-normalized version, same rationale as macd_hist_pct above.
    df["atr_pct"] = df["atr_14"] / df["close"]

    # Volume features
    if "volume" in df.columns:
        df["volume_change"] = df["volume"].pct_change()
        df["volume_sma_5"] = df["volume"].rolling(window=5).mean()
        df["volume_ratio_5"] = df["volume"] / df["volume_sma_5"]
        df["volume_lag_1"] = df["volume_change"].shift(1)
        df["volume_lag_2"] = df["volume_change"].shift(2)
        df["volume_lag_3"] = df["volume_change"].shift(3)

        # On-balance volume
        direction = np.sign(df["close"].diff()).fillna(0)
        df["obv"] = (direction * df["volume"]).cumsum()
        df["obv_change_5d"] = df["obv"].pct_change(periods=5)

    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_month"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    # Turn-of-month effect: last trading day of the month or first few days of the next
    df["turn_of_month"] = ((df["date"].dt.is_month_end) | (df["date"].dt.day <= 3)).astype(int)
    return df


def add_cross_asset_features(df: pd.DataFrame, asset_name: str, returns_wide: pd.DataFrame) -> pd.DataFrame:
    """Merge in other assets' same-day returns, a rolling correlation, and an
    ES/NQ return spread shared across all three assets as a risk-regime signal."""
    df = df.copy()
    others = [a for a in ASSETS if a != asset_name]

    for other in others:
        other_returns = returns_wide[[other]].reset_index().rename(columns={other: f"{other}_return_1d"})
        df = df.merge(other_returns, on="date", how="left")
        df[f"corr20_{asset_name}_{other}"] = df["return_1d"].rolling(window=20).corr(df[f"{other}_return_1d"])

    if "es" in returns_wide.columns and "nq" in returns_wide.columns:
        spread_df = returns_wide[["es", "nq"]].reset_index()
        spread_df["es_nq_spread"] = spread_df["es"] - spread_df["nq"]
        df = df.merge(spread_df[["date", "es_nq_spread"]], on="date", how="left")

    return df


def add_macro_features(df: pd.DataFrame, vix_df: pd.DataFrame, tnx_df: pd.DataFrame) -> pd.DataFrame:
    """Left-merge VIX/TNX level + 1d change onto the asset frame, forward-filling
    the (rare) days where the macro series' calendar doesn't match the asset's."""
    df = df.copy()

    def _prep_macro(macro_df: pd.DataFrame, prefix: str) -> pd.DataFrame:
        m = macro_df[["date", "close"]].copy()
        m = m.rename(columns={"close": f"{prefix}_close"})
        m[f"{prefix}_change_1d"] = m[f"{prefix}_close"].pct_change()
        return m

    vix_feat = _prep_macro(vix_df, "vix")
    tnx_feat = _prep_macro(tnx_df, "tnx")

    df = df.merge(vix_feat, on="date", how="left")
    df = df.merge(tnx_feat, on="date", how="left")

    macro_cols = ["vix_close", "vix_change_1d", "tnx_close", "tnx_change_1d"]
    df[macro_cols] = df[macro_cols].ffill()

    return df


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Next-day direction target, computed last so it only depends on the
    asset's own close regardless of what's been merged in above."""
    df = df.copy()
    df["target_return_1d"] = df["close"].shift(-1) / df["close"] - 1
    df["target_direction"] = (df["target_return_1d"] > 0).astype(int)
    return df


def add_volatility_target(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Volatility-regime target: will tomorrow's move be larger than what's
    been typical over the trailing `window` days? Threshold is an adaptive
    rolling median of trailing |return_1d| (not a fixed cutoff), so the
    label stays balanced (~50/50 by construction, same as a median split)
    and adapts to each asset's own regime the same way the price-normalized
    features already do. window=20 matches the existing longest rolling
    window used elsewhere (sma_20, volatility_20d, corr20, bb 20d), so this
    doesn't introduce a new warm-up/row-loss floor beyond what's already
    there. Additive alongside target_direction/target_return_1d — doesn't
    replace them."""
    df = df.copy()
    df["target_abs_return_1d"] = df["target_return_1d"].abs()
    df["vol_threshold_20"] = df["return_1d"].abs().rolling(window=window).median()
    df["target_vol_regime"] = (df["target_abs_return_1d"] > df["vol_threshold_20"]).astype(int)
    return df


def build_feature_frames(raw_frames: dict[str, pd.DataFrame], vix_df: pd.DataFrame, tnx_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Full feature + label construction for every asset, BEFORE any NaN
    dropping. The most recent row of each asset is kept here even though its
    labels are undefined (no next-day close yet) — the prediction pipeline
    needs that row. Note its target_direction/target_vol_regime come out as
    0 rather than NaN (`(NaN > 0).astype(int)`); target_return_1d is the
    column that's actually NaN."""
    tech_frames = {name: add_technical_features(df) for name, df in raw_frames.items()}

    # Wide table of same-day returns, aligned by date, for cross-asset features
    returns_wide = pd.DataFrame({
        name: tech_frames[name].set_index("date")["return_1d"] for name in ASSETS
    })

    frames = {}
    for asset in ASSETS:
        df = tech_frames[asset]
        df = add_calendar_features(df)
        df = add_cross_asset_features(df, asset, returns_wide)
        df = add_macro_features(df, vix_df, tnx_df)
        df = add_target(df)
        df = add_volatility_target(df)
        frames[asset] = df

    return frames


def main() -> None:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    raw_frames = {name: load_processed(name) for name in ASSETS}
    vix_df = load_processed("vix")
    tnx_df = load_processed("tnx")

    frames = build_feature_frames(raw_frames, vix_df, tnx_df)

    for asset in ASSETS:
        df = frames[asset]

        # Drop rows with missing values created by rolling windows / shifts
        df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

        output_path = FEATURES_DIR / f"{asset}_features.parquet"
        df.to_parquet(output_path, index=False)

        print(f"\nProcessed {asset.upper()}")
        print(f"Saved features to: {output_path}")
        print(f"Rows: {len(df)}")
        print(df.head())
        print(df.tail())


if __name__ == "__main__":
    main()
