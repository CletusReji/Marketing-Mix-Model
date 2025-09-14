import os
import joblib
import yaml
import pandas as pd
import matplotlib.pyplot as plt

def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def run_price_sensitivity(df, model, price_col="average_price", steps=[-0.1, -0.05, 0, 0.05, 0.1]):
    results = []
    base = df.copy()
    X_base = base[model.get_booster().feature_names]
    for step in steps:
        X_mod = X_base.copy()
        X_mod[price_col] = X_mod[price_col] * (1 + step)
        preds = model.predict(X_mod)
        results.append({
            "price_change_pct": step * 100,
            "avg_predicted_revenue": preds.mean()
        })
    return pd.DataFrame(results)

def run_promo_sensitivity(df, model, promo_col="promotions"):
    results = []
    base = df.copy()
    X_base = base[model.get_booster().feature_names]
    for val in [0, 1]:
        X_mod = X_base.copy()
        X_mod[promo_col] = val
        preds = model.predict(X_mod)
        results.append({
            "promo_flag": val,
            "avg_predicted_revenue": preds.mean()
        })
    return pd.DataFrame(results)

def plot_sensitivity(df, x_col, y_col, title, save_path):
    plt.figure(figsize=(6,4))
    plt.plot(df[x_col], df[y_col], marker="o")
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")

if __name__ == "__main__":
    print("Running: run_sensitivity.py")
    cfg = load_config("config.yaml")
    df = pd.read_csv("artifacts/stage2_predictions.csv")
    model = joblib.load("artifacts/stage2_revenue.joblib")
    os.makedirs("artifacts/sensitivity", exist_ok=True)
    os.makedirs("artifacts/plots", exist_ok=True)
    df_price = run_price_sensitivity(df, model, price_col=cfg.get("price_col", "average_price"))
    df_price.to_csv("artifacts/sensitivity/price_sensitivity.csv", index=False)
    plot_sensitivity(df_price, "price_change_pct", "avg_predicted_revenue",
                     "Price Sensitivity Curve", "artifacts/plots/price_sensitivity_curve.png")
    df_promo = run_promo_sensitivity(df, model, promo_col=cfg.get("promo_col", "promotions"))
    df_promo.to_csv("artifacts/sensitivity/promo_sensitivity.csv", index=False)
    plot_sensitivity(df_promo, "promo_flag", "avg_predicted_revenue",
                     "Promotion Sensitivity Curve", "artifacts/plots/promo_sensitivity_curve.png")
    print("Sensitivity analysis complete.")
