# How to reproduce (short)
1. Create venv and install dependencies:
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt

2. Update `config.yaml` to ensure column names match CSV.

3. Run full pipeline:
   python run_full_pipeline.py

4. Diagnostics & sensitivity:
   python run_diagnostics.py
   python run_sensitivity.py

5. Collect artifacts from `artifacts/` for submission:
   - stage*_cv_results.csv (CV metrics)
   - artifacts/plots/ (pngs)
   - artifacts/sensitivity/ (csvs)
   - writeup.md
