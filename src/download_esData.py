from pathlib import Path
import pandas as pd

from market_data import fetch_daily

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
    
        df = fetch_daily(ticker, name, START, END)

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