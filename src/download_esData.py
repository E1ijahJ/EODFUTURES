from pathlib import Path
import pandas as pd
import yfinance as yf

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Start with ES=F first. If needed later, compare with I1:ESF-Y.CME.
TICKERS = {
    "ES=F": "es",
    "NQ=F": "nq",
    "CL=F": "cl"
}
START = "2015-01-01"
END = "2026-02-28"


def main() -> None:
   for ticker, name in TICKERS.items(): 
    
        df = yf.download(
            ticker,
            start=START,
            end=END,
            interval="1d",
            auto_adjust=False,
            progress=False,
        )

        if df.empty:
            raise ValueError(f"No data returned for {ticker}")

        # Flatten column
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0] for col in df.columns]

        df = df.reset_index()
        df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

        # Keep only common OHLCV columns if present
        keep_cols = [c for c in ["date", "open", "high", "low", "close", "adj_close", "volume"] if c in df.columns]
        df = df[keep_cols].copy()

        # Basic cleaning
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)

        df["ticker"] = name

        # Save raw and processed versions
        raw_path = RAW_DIR / f"{name}_daily_raw.parquet"
        processed_path = PROCESSED_DIR / f"{name}_daily_clean.parquet"

        df.to_parquet(raw_path, index=False)
        df.to_parquet(processed_path, index=False)

        print(f"Saved {len(df)} rows")
        print(f"Raw: {raw_path}")
        print(f"Processed: {processed_path}")
        print(df.head())
        print(df.tail())


if __name__ == "__main__":
    main()