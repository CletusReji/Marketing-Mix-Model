# run_stage1.py
import yaml
from pathlib import Path
import pandas as pd
import numpy as np
from src.data_loader import load_csv
from src.preprocess import basic_checks, fill_basic, log_transform, add_time_features
from src.features import create_lags, rolling_averages
from src.utils_cv import expanding_time_splits
from src.models.stage1_google import train_stage1, predict
from src.metrics import evaluate_regression
from src.persistence import save_model
import joblib

def main():
    cfg = yaml.safe_load(open("config.yaml"))
    df = load_csv(cfg["data_path"], date_col=cfg.get("date_col","week_start"))
    basic_checks(df)
    df = fill_basic(df)
    # choose social cols from config
    social = cfg["social_cols"]
    google = cfg["google_col"]
    # create lags for social cols and google
    df = create_lags(df, social + [google], lags=cfg.get("lags",[1,2,3]))
    df = rolling_averages(df, social + [google], windows=cfg.get("rolling_windows",[4]))
    df = add_time_features(df, date_col=cfg.get("date_col","week_start"))
    df = df.dropna().reset_index(drop=True)
    # Stage1 features: social lags + rolling averages + time features
    feat_cols = []
    for s in social:
        feat_cols += [c for c in df.columns if c.startswith(s+"_lag") or c.startswith(s+"_ma")]
    feat_cols += ["week_sin","week_cos","trend"]
    X = df[feat_cols]
    y = df[google]
    n = len(df)
    # simple expanding CV and train final model on all data
    params = cfg.get("model_params", {}).get("xgb", {})
    model = train_stage1(X, y, params=params)
    # save model and predictions
    save_model(model, "artifacts/stage1_google.joblib")
    df["google_hat"] = model.predict(X)
    df.to_csv("artifacts/stage1_predictions.csv", index=False)
    print("Saved stage1 model and predictions.")

if __name__ == "__main__":
    main()
