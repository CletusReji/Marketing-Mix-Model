# MMM (Marketing Mix Modeling) with Mediation Assumption — Short Write-up

**Project**: Model weekly Revenue with a mediation assumption: social/display → Google spend → Revenue.  
**Data**: 2 years weekly marketing + price + promotional + revenue data (file: `data/Assessment 2 - MMM Weekly.csv`).  
**Repo**: see `README.md` for reproducible run instructions. All artifacts saved in `artifacts/`.

---

## 1. Data preparation

### Key steps
- **Parsing & sorting:** Weekly csv loaded (`week` parsed to `datetime`) and sorted by date.
- **Seasonality & trend:**
  - `weekofyear` computed and encoded cyclically as `week_sin` and `week_cos` to model yearly seasonality with continuity between weeks 52 and 1.
  - `trend` computed as days since first week to capture long-term growth or decline.
- **Missing / zero-spend handling:**
  - Missing values filled using forward-fill then back-fill and finally replaced by zero (`.ffill().bfill().fillna(0)`) to avoid spurious gaps.
  - A helper `detect_zero_spend_runs()` flags multi-week zero-spend runs (≥ 4 weeks) per channel to surface potential channel shutdowns/off-seasons for manual review.
- **Feature engineering & transforms:**
  - Lags: created 1–4 week lags for media channels to capture delayed effects.
  - Rolling averages: 4- and 8-week moving averages to smooth noisy media signals.
  - Log1p transforms for spend variables are available if you want to model diminishing returns explicitly; primary pipeline uses XGBoost (tree-based) which can learn nonlinearity without mandatory log transforms.
  - Interaction candidates (e.g., `promotions * spend`) can be added if you want explicit promo × media lift tests.
- **Design matrix:** Stage 1 uses social lags + moving averages + time features to predict Google. Stage 2 uses `google_hat` (Stage 1 prediction), direct levers (emails, SMS), price, promotions, followers and time features.

---

## 2. Modeling approach

### Two-stage, mediation-aware architecture
- **Stage 1 (mediator model):** `google_spend ~ social_spends + time_features + lags/ma`.  
  - Purpose: estimate `google_hat` — the portion of Google spend explained by social/display activity (social → google).
  - Rationale: social/display often stimulate search intent, so a portion of Google spend is mediated by social.
- **Stage 2 (outcome model):** `revenue ~ google_hat + direct_levers + price + promotions + followers + time_features`.  
  - Crucially, raw social variables are **excluded** here to enforce the mediation assumption (social → revenue operates via google_hat).
  - This blocks the direct social→revenue path and produces causal estimates consistent with the assumed DAG.

### Algorithms & hyperparameters
- **Primary model:** XGBoost (`XGBRegressor`) for both stages — chosen for:
  - ability to capture nonlinearities and diminishing returns,
  - robustness to feature scales and moderate collinearity,
  - fast GPU-enabled training available in your environment.
- **Baseline / interpretable fallback:** Ridge regression (L2) for Stage 2 to provide coefficient-based interpretability.
- **Defaults & tuning:**
  - Defaults (in `config.yaml`): `n_estimators=1000`, `learning_rate=0.05`, `max_depth=6`, `early_stopping_rounds=50`.
  - Early stopping is used **only during CV folds** (we strip `early_stopping_rounds` if no validation set exists for final training).
  - Recommendation: run a modest grid search or Optuna with time-aware CV for `learning_rate`, `max_depth`, `min_child_weight` and `subsample`.

### Feature selection & regularization
- Tree model: built-in regularization (via max_depth, lambda/alpha) and feature importance/SHAP used to identify weak predictors.
- For linear baselines: Ridge L2 regularization used; `alpha` tuned by CV.

---

## 3. Causal framing and leakage avoidance

### Explicit mediator treatment
- **Operationalization:** Stage 1 produces `google_hat = f(social, time, lags)`; Stage 2 consumes `google_hat` and *not* raw social variables. This encodes the structural assumption social → google → revenue.
- **Why this matters:** If social also had a direct effect (brand-building), including raw social in Stage 2 would conflate mediated and direct effects; by using `google_hat` we measure what flows through Google.
- **Extensions if assumption is uncertain:**
  - Add social residuals (social − predicted_social→google contribution) into Stage 2 to estimate any remaining direct effect.
  - Use 2SLS / IV: treat social variables as instruments for Google to get a formal causal estimate of Google→Revenue (I can add `run_2sls.py` if desired).

### Back-door and leakage controls
- Include `trend`, `week_sin/week_cos` and `followers` as controls to block simple confounders that influence both social/Google and Revenue.
- **Validation:** time-aware expanding/window CV ensures no look-ahead. No future revenue features are included in predictors.

---

## 4. Diagnostics

### Out-of-sample performance
- Use the saved CSVs: `artifacts/stage1_cv_results.csv` and `artifacts/stage2_cv_results.csv`. These contain per-fold metrics (RMSE, MAE, MAPE, R²).
- **How to report:** compute the mean ± std across folds for RMSE and R² and include them in the report.

> **Training (in-sample) example from run:** Stage2 in-sample evaluation printed:
> - RMSE ≈ **0.619**, MAE ≈ **0.162**, MAPE ≈ **0.500** (50%), R² ≈ **≈ 1.0** (overfitting risk indicated).  
> _Important_: use CV numbers (above CSVs) instead of in-sample metrics as the primary evaluation.

### Residual analysis
- `artifacts/plots/residuals_over_time.png` — check residuals are centered and show no remaining seasonal pattern. Long drifts indicate missing features or structural shifts.
- `artifacts/plots/residual_histogram.png` — examine tail behavior and heteroskedasticity.

### Stability checks (time-aware)
- Expanding-window CV is implemented (`src/utils_cv.py`) — this respects chronology and prevents look-ahead leakage.
- To check stability: vary `n_splits` and `test_size_weeks` and compare fold metrics; inspect change in feature importance / SHAP across folds (we recommend saving fold models).

### Explainability & sensitivity
- SHAP is used to interpret the Stage 2 model. Example outputs are in `artifacts/plots/shap_summary_bar.png` and `artifacts/plots/shap_dependence_*.png`.
  - From your run, top drivers were `trend`, `social_followers`, `sms_send` and `week_cos`.
- Sensitivity analysis:
  - `artifacts/sensitivity/price_sensitivity.csv` — predicted revenue averages after ± price shocks. Plot:`artifacts/plots/price_sensitivity_curve.png`.
  - `artifacts/sensitivity/promo_sensitivity.csv` — predicted revenue when `promotions` = 0 vs 1. Plot:`artifacts/plots/promo_sensitivity_curve.png`.

**How to turn sensitivity into business metrics**
- Compute %∆revenue for a +1% price change using predicted means → yields a price elasticity estimate.
- Compute incremental predicted revenue when toggling `promotions` → approximate promo lift and compare to promo cost.

---

## 5. Insights & recommendations (how to defend them)

### Example insights (tailor with your CV/sensitivity numbers)
- **Organic/trend lift:** `trend` was a top SHAP driver → baseline growth explains a large portion of revenue growth. Recommendation: quantify base vs. incremental (report percent of total predicted revenue attributable to trend).
- **Followers & brand equity:** `social_followers` is an important predictor — organic reach and brand equity matter in addition to paid media.
- **Direct vs mediated paid media:** the Two-Stage design suggests a substantive portion of social/display influence operates *through* Google (search). Recommendation: evaluate budget trade-offs — shifting some social spend to content that drives search intent can increase Google-driven conversions.
- **Promotions:** sensitivity plots show promotions cause measurable revenue uplifts (insert `promo_sensitivity.csv` numbers). Recommendation: run A/B or controlled promo experiments during low-variance weeks to confirm uplift estimates and measure net revenue after promo costs.
- **Price sensitivity:** if the price sensitivity curve shows significant revenue declines for small price increases, avoid high immediate price increases; instead consider value-add promotions or targeted price tests.

### Risks & caveats
- **Collinearity:** media channels are correlated; Stage 1 mitigates correlated paths by absorbing social into `google_hat`, but residual collinearity may still distort marginal effects.
- **Mediator assumption validity:** if social has direct brand effects (not through search), the pure-mediator model understates direct social value. Consider adding social residuals or a partial mediation model to test for direct effects.
- **External shocks:** holidays, supply issues, or campaign creatives can cause outlier weeks not captured by aggregated weekly features — flag and treat these as exceptions rather than model failures.

---

## Reproducibility & deliverables checklist

**Repo (what to include in the submission)**
- `src/` (all scripts)
- `run_full_pipeline.py`, `run_stage1.py`, `run_stage2.py`
- `run_diagnostics.py`, `run_sensitivity.py`
- `config.yaml` & `requirements.txt`
- `data/Assessment 2 - MMM Weekly.csv` (or a small sanitized sample)
- `artifacts/` containing:
  - `stage1_cv_results.csv`, `stage2_cv_results.csv`
  - `stage1_predictions.csv`, `stage2_predictions.csv`
  - `stage1_google.joblib`, `stage2_revenue.joblib`
  - `plots/` (actual vs pred, residuals, SHAP, sensitivity)
  - `sensitivity/` (price & promo CSVs)
- `writeup.md` (this file)

**How to run**
1. `python -m venv .venv && source .venv/bin/activate`
2. `pip install -r requirements.txt`
3. `python run_full_pipeline.py` (stage1 + stage2 + CV)
4. `python run_diagnostics.py` (plots + SHAP)
5. `python run_sensitivity.py` (price/promo sensitivity)
6. Inspect `artifacts/` for outputs to include in the submission.

---

## Final notes & where to insert your numeric results
1. Open `artifacts/stage2_cv_results.csv` — compute mean ± std of RMSE and R² across folds. Replace the placeholders in the “Diagnostics” section of your final report with those figures.
2. Open `artifacts/sensitivity/price_sensitivity.csv` and `promo_sensitivity.csv` and paste computed %∆revenue or mean predicted revenue numbers into the “Insights & recommendations” section to make business claims defensible.

---

## If you want me to continue
I can:
- (A) Add a `run_2sls.py` implementing IV/2SLS (Google instrumented by social) and produce formal causal coefficients.  
- (B) Add a time-series hyperparameter tuning script (Optuna) using expanding-window CV.  
- (C) Build a small one-page stakeholder slide (markdown or pdf) summarizing top 5 findings.

Pick A/B/C or say “do all” and I’ll produce the code and slides next.
