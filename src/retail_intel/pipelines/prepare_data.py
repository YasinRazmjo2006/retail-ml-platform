"""Run the data preparation pipeline: load -> clean -> parquet."""

from pathlib import Path

from retail_intel.data.loader import load_raw
from retail_intel.data.preprocessing import clean

OUT_FILE = Path("data/processed/transactions.parquet")


def main() -> None:
    print("[1/3] Loading raw data...")
    df_raw = load_raw()
    print(f"      {len(df_raw):,} rows x {df_raw.shape[1]} cols")

    print("[2/3] Cleaning...")
    df = clean(df_raw)
    dropped = len(df_raw) - len(df)
    print(f"      {len(df):,} rows after cleaning ({dropped:,} dropped)")

    print("[3/3] Saving to parquet...")
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_FILE, index=False)
    print(f"      Saved: {OUT_FILE}")

    print()
    print("Summary:")
    print(f"  customers : {df['customer_id'].nunique():,}")
    print(f"  products  : {df['stock_code'].nunique():,}")
    print(f"  invoices  : {df['invoice_no'].nunique():,}")
    print(f"  date range: {df['invoice_date'].min()} -> {df['invoice_date'].max()}")
    print(f"  revenue   : {df['total_price'].sum():,.2f}")


if __name__ == "__main__":
    main()
