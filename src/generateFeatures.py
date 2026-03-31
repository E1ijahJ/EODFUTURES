from pathlib import Path
import pandas as pd
import numpy as np

PROCESSED_DIR = Path("data/processed")
FEATURES_DIR = Path("data/features")

FEATURES_DIR.mkdir(parents=True, exist_ok=True)

ASSETS = ["es", "nq", "cl"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Ensure sorted by date
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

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

    # Distance from moving averages
    df["close_to_sma_5"] = df["close"] / df["sma_5"] - 1
    df["close_to_sma_10"] = df["close"] / df["sma_10"] - 1
    df["close_to_sma_20"] = df["close"] / df["sma_20"] - 1

    # Rolling volatility
    df["volatility_5d"] = df["return_1d"].rolling(window=5).std()
    df["volatility_10d"] = df["return_1d"].rolling(window=10).std()
    df["volatility_20d"] = df["return_1d"].rolling(window=20).std()

    # Intraday structure
    df["high_low_range"] = (df["high"] - df["low"]) / df["close"]
    df["open_close_range"] = (df["close"] - df["open"]) / df["open"]

    # Volume feautes 
    if "volume" in df.columns:
        df["volume_change"] = df["volume"].pct_change()
        df["volume_sma_5"] = df["volume"].rolling(window=5).mean()
        df["volume_ratio_5"] = df["volume"] / df["volume_sma_5"]
        df["volume_lag_1"] = df["volume_change"].shift(1)
        df["volume_lag_2"] = df["volume_change"].shift(2)
        df["volume_lag_3"] = df["volume_change"].shift(3)


    # Target: next-day direction
    df["target_return_1d"] = df["close"].shift(-1) / df["close"] - 1
    df["target_direction"] = (df["target_return_1d"] > 0).astype(int)

    return df


def process_asset(asset_name: str) -> None:
    input_path = PROCESSED_DIR / f"{asset_name}_daily_clean.parquet"
    output_path = FEATURES_DIR / f"{asset_name}_features.parquet"

    if not input_path.exists():
        raise FileNotFoundError(f"Missing file: {input_path}")

    df = pd.read_parquet(input_path)
    df = add_features(df)

    # Drop rows with missing values created by rolling windows / shifts
    df = df.dropna().reset_index(drop=True)

    df.to_parquet(output_path, index=False)

    print(f"\nProcessed {asset_name.upper()}")
    print(f"Saved features to: {output_path}")
    print(f"Rows: {len(df)}")
    print(df.head())
    print(df.tail())


def main() -> None:
    for asset in ASSETS:
        process_asset(asset)


if __name__ == "__main__":
    main()