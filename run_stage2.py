# run_stage2.py
import yaml
import pandas as pd
from src.persistence import load_model, save_model
from src.metrics import evaluate_regression
from src.models.stage2_revenue import train_stage2_xgb, train_stage2_ridge
from src.data_loader import load_csv
from src.preprocess import fill_basic, add_time_features
from src.features import create_lags, rolling_averages
from src.utils_cv import expanding_time_splits

def main():
    cfg = yaml.safe_load(open("config.yaml"))
    # If stage1 predictions exist, load them; else compute them first (user should run run_stage1 beforehand).
    df = pd.read_csv("artifacts/stage1_predictions.csv", parse_dates=[cfg.get("date_col","week_start")])
    df = fill_basic(df)
    # Build features for revenue model. Use google_hat, direct levers, price, promo, followers, time features.
    direct = cfg["direct_levers"]
    feat_cols = ["google_hat"] + direct + [cfg["price_col"], cfg["promo_col"], cfg["followers_col"], "week_sin", "week_cos", "trend"]
    # drop rows with missing feature values
    df = df.dropna(subset=feat_cols + [cfg["target_col"]]).reset_index(drop=True)
    X = df[feat_cols]
    y = df[cfg["target_col"]]
    params = cfg.get("model_params", {}).get("xgb", {})
    # train final model on full data
    model = train_stage2_xgb(X, y, params=params)
    save_model(model, "artifacts/stage2_revenue.joblib")
    df["revenue_hat"] = model.predict(X)
    evals = evaluate_regression(y, df["revenue_hat"])
    print("Evaluation on training data:", evals)
    df.to_csv("artifacts/stage2_predictions.csv", index=False)
    print("Saved stage2 model and predictions.")

if __name__ == "__main__":
    main()
