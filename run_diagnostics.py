# run_diagnostics.py
import os
import yaml
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from src.metrics import evaluate_regression
from src.preprocess import add_time_features, fill_basic

sns.set(style="whitegrid", rc={"figure.dpi": 150})

ARTIFACTS = "artifacts"
PLOTS = os.path.join(ARTIFACTS, "plots")
os.makedirs(PLOTS, exist_ok=True)

def load_stage2_outputs(cfg):
    pred_path = os.path.join(ARTIFACTS, "stage2_predictions.csv")
    if not os.path.exists(pred_path):
        raise FileNotFoundError(f"{pred_path} not found. Run run_stage2.py first.")
    df = pd.read_csv(pred_path, parse_dates=[cfg.get("date_col","week")])
    return df

def plot_actual_vs_pred(df, date_col, target_col="revenue"):
    plt.figure(figsize=(10,4))
    plt.plot(df[date_col], df[target_col], label="Actual", linewidth=1.5)
    plt.plot(df[date_col], df["revenue_hat"], label="Predicted", linewidth=1.2)
    plt.legend()
    plt.title("Actual vs Predicted Revenue (full-sample)")
    plt.xlabel("Date")
    plt.ylabel(target_col)
    fpath = os.path.join(PLOTS, "actual_vs_predicted_revenue.png")
    plt.tight_layout()
    plt.savefig(fpath)
    plt.close()
    print("Saved:", fpath)

def plot_residuals_over_time(df, date_col, target_col="revenue"):
    df["residual"] = df[target_col] - df["revenue_hat"]
    plt.figure(figsize=(10,3))
    plt.plot(df[date_col], df["residual"], marker='o', linestyle='-', markersize=3)
    plt.axhline(0, color='k', linewidth=0.8)
    plt.title("Residuals over time")
    plt.xlabel("Date")
    plt.ylabel("Residual")
    fpath = os.path.join(PLOTS, "residuals_over_time.png")
    plt.tight_layout()
    plt.savefig(fpath)
    plt.close()
    print("Saved:", fpath)

def plot_residual_histogram(df):
    plt.figure(figsize=(6,4))
    sns.histplot(df["residual"], kde=True)
    plt.title("Residual distribution")
    fpath = os.path.join(PLOTS, "residual_histogram.png")
    plt.tight_layout()
    plt.savefig(fpath)
    plt.close()
    print("Saved:", fpath)

def shap_explain(stage2_model_path, df, feature_cols, sample_frac=0.5):
    model = joblib.load(stage2_model_path)
    model.set_params(device='cuda')
    X = df[feature_cols].copy()
    # sample to speed up SHAP if dataset is large
    if sample_frac < 1.0:
        Xs = X.sample(frac=sample_frac, random_state=42)
    else:
        Xs = X
    explainer = shap.Explainer(model.predict, Xs)  # model-agnostic; uses KernelExplainer for blackbox if needed
    shap_values = explainer(Xs)
    # summary plot
    plt.figure(figsize=(8,6))
    shap.plots.bar(shap_values, show=False)
    fpath = os.path.join(PLOTS, "shap_summary_bar.png")
    plt.savefig(fpath, bbox_inches='tight')
    plt.close()
    print("Saved:", fpath)
    # dependence for top features (top 4)
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    top_idx = np.argsort(mean_abs)[-4:][::-1]
    top_features = [Xs.columns[i] for i in top_idx]
    for feat in top_features:
        plt.figure(figsize=(6,4))
        shap.plots.scatter(shap_values[:, feat], color=shap_values[:, feat].values, show=False)
        plt.title(f"SHAP dependence: {feat}")
        fpath = os.path.join(PLOTS, f"shap_dependence_{feat}.png")
        plt.savefig(fpath, bbox_inches='tight')
        plt.close()
        print("Saved:", fpath)

def cv_summary(cfg):
    s1 = os.path.join(ARTIFACTS, "stage1_predictions.csv")
    s2 = os.path.join(ARTIFACTS, "stage2_predictions.csv")
    for path in [s1, s2]:
        if os.path.exists(path):
            df = pd.read_csv(path)
            print(f"\nCV summary for {os.path.basename(path)}:")
            print(df.describe().T)
        else:
            print(f"{path} not found. Run CV first.")

def run_all():
    cfg = yaml.safe_load(open("config.yaml"))
    df = load_stage2_outputs(cfg)
    df = fill_basic(df)
    df = add_time_features(df, date_col=cfg.get("date_col","week"))
    date_col = cfg.get("date_col","week")
    # plots
    plot_actual_vs_pred(df, date_col, target_col=cfg.get("target_col","revenue"))
    plot_residuals_over_time(df, date_col, target_col=cfg.get("target_col","revenue"))
    plot_residual_histogram(df)
    # CV summaries
    cv_summary(cfg)
    # SHAP explainability
    feat_cols = ["google_hat"] + cfg.get("direct_levers", []) + [cfg.get("price_col"), cfg.get("promo_col"), cfg.get("followers_col"), "week_sin", "week_cos", "trend"]
    shap_model_path = os.path.join(ARTIFACTS, "stage2_revenue.joblib")
    if os.path.exists(shap_model_path):
        try:
            shap_explain(shap_model_path, df, feat_cols, sample_frac=0.5)
        except Exception as e:
            print("SHAP failed (fallback):", e)
            print("Try installing latest shap or run shap on CPU.")
    else:
        print("Stage2 model not found at", shap_model_path)

if __name__ == "__main__":
    run_all()
