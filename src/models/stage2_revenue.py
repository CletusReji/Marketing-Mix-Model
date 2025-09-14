# src/models/stage2_revenue.py
from xgboost import XGBRegressor
from sklearn.linear_model import Ridge

def build_xgb_model(params=None):
    """Build XGBRegressor with GPU if available."""
    params = params or {}
    gpu_params = params.copy()
    gpu_params.update({"tree_method": "hist", "device": "cuda"})
    try:
        return XGBRegressor(**gpu_params)
    except Exception:
        cpu_params = params.copy()
        cpu_params.pop("tree_method", None)
        cpu_params.pop("device", None)
        return XGBRegressor(**cpu_params)

def train_stage2_xgb(X_train, y_train, X_val=None, y_val=None, params=None):
    """Train Stage2 Revenue model (mediated features → Revenue)."""
    params = params or {}
    model = build_xgb_model(params)

    fit_kwargs = {}
    if X_val is not None and y_val is not None:
        if "early_stopping_rounds" in params:
            fit_kwargs["early_stopping_rounds"] = params["early_stopping_rounds"]
        fit_kwargs["eval_set"] = [(X_val, y_val)]
        fit_kwargs["verbose"] = False

    model.fit(X_train, y_train, **fit_kwargs)
    return model

def train_stage2_ridge(X_train, y_train, alpha=1.0):
    """Fallback linear model for interpretability."""
    model = Ridge(alpha=alpha)
    model.fit(X_train, y_train)
    return model
