# src/features.py
import pandas as pd

def create_lags(df, cols, lags=[1,2,3,4], date_col=None):
    df = df.copy()
    for c in cols:
        for l in lags:
            df[f"{c}_lag{l}"] = df[c].shift(l)
    if date_col:
        df = df.dropna().reset_index(drop=True)
    return df

def rolling_averages(df, cols, windows=[4,8]):
    df = df.copy()
    for c in cols:
        for w in windows:
            df[f"{c}_ma{w}"] = df[c].rolling(window=w, min_periods=1).mean()
    return df

def interaction_features(df, left, right):
    df = df.copy()
    df[f"{left}_x_{right}"] = df[left] * df[right]
    return df
