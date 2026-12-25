"""Load the raw Online Retail dataset and standardize its schema."""
from pathlib import Path

import pandas as pd

RAW_FILE = Path('data/raw/Online Retail.xlsx')

COLUMNS = {
    'InvoiceNo': 'invoice_no',
    'StockCode': 'stock_code',
    'Description': 'description',
    'Quantity': 'quantity',
    'InvoiceDate': 'invoice_date',
    'UnitPrice': 'unit_price',
    'CustomerID': 'customer_id',
    'Country': 'country',
}


def load_raw(path: Path = RAW_FILE) -> pd.DataFrame:
    """Read Online Retail.xlsx and normalize column names."""
    if not path.exists():
        raise FileNotFoundError(
            f'Raw file not found: {path}. '
            'Download it from UCI and place it in data/raw/.'
        )
    df = pd.read_excel(
        path,
        dtype={'InvoiceNo': str, 'StockCode': str},
    )
    df = df.rename(columns=COLUMNS)
    df['invoice_date'] = pd.to_datetime(df['invoice_date'])
    return df
