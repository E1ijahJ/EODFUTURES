import pandas as pd
import yfinance as yf


def fetch_daily(ticker: str, name: str, start: str, end: str) -> pd.DataFrame:
    """Download daily OHLCV for one yfinance ticker and apply the project's
    standard cleaning (flattened lowercase columns, OHLCV only, sorted,
    de-duplicated dates, `ticker` column = short name). Shared by the
    research download scripts and the live prediction pipeline. `end` is
    exclusive, per yfinance."""
    df = yf.download(
        ticker,
        start=start,
        end=end,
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

    return df
