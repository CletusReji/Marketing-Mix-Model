# src/preprocess.py
import numpy as np
import pandas as pd

def basic_checks(df):
    print("Rows:", len(df))
    print("Columns:", df.columns.tolist())
    print("Missing per column:\n", df.isna().sum())
    print("Zero spend counts (per column):")
    spend_cols = [c for c in df.columns if 'spend' in c or c.lower().endswith('_spend')]
    for c in spend_cols:
        print(c, (df[c]==0).sum())

def fill_basic(df, fill_method='ffill'):
    """Forward-fill then backfill, then replace remaining NaN with 0."""
    df = df.copy()
    # use .ffill() and .bfill() to avoid FutureWarning
    df = df.ffill().bfill().fillna(0)
    return df

def log_transform(df, cols):
    df = df.copy()
    for c in cols:
        df[c + "_log1p"] = np.log1p(df[c].astype(float))
    return df

def add_time_features(df, date_col='week'):
    df = df.copy()
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])
        df['weekofyear'] = df[date_col].dt.isocalendar().week.astype(int)
        df['year'] = df[date_col].dt.year
        df['week_sin'] = np.sin(2 * np.pi * df['weekofyear'] / 52)
        df['week_cos'] = np.cos(2 * np.pi * df['weekofyear'] / 52)
        df['trend'] = (df[date_col] - df[date_col].min()).dt.days
    return df

def detect_zero_spend_runs(df, spend_cols=None, min_run_length=4):
    """Return a dict of columns -> list of (start_idx, end_idx, length) for runs of zeros >= min_run_length."""
    df = df.copy()
    spend_cols = spend_cols or [c for c in df.columns if 'spend' in c or c.lower().endswith('_spend')]
    runs = {}
    for c in spend_cols:
        runs[c] = []
        is_zero = (df[c] == 0).astype(int).values
        start = None
        for i, v in enumerate(is_zero):
            if v == 1 and start is None:
                start = i
            if v == 0 and start is not None:
                length = i - start
                if length >= min_run_length:
                    runs[c].append((start, i-1, length))
                start = None
        # handle tail-run
        if start is not None:
            length = len(is_zero) - start
            if length >= min_run_length:
                runs[c].append((start, len(is_zero)-1, length))
    return runs
