# src/data_loader.py
from pathlib import Path
import pandas as pd

def load_csv(path: str, date_col: str = "week_start", parse_dates=True, sort=True):
    df = pd.read_csv(path)
    if parse_dates and date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])
    if sort and date_col in df.columns:
        df = df.sort_values(date_col).reset_index(drop=True)
    return df
