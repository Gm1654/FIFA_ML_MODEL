# Streamlit Cloud Deployment

1. In Streamlit Cloud, open the app settings.
2. Go to Advanced Settings.
3. Set Python version to `3.12`.
4. Make sure the app points to:
   - Main file: `app.py`
   - Requirements file: `requirements.txt`
   - App folder: `AI/fifa2026-predictor/`
5. Redeploy the app.

Use **Redeploy** instead of only rebooting. Rebooting can reuse the old Python/package environment, while redeploying rebuilds dependencies from `requirements.txt`.

The saved model may have been created with a different scikit-learn version. If Streamlit Cloud cannot load the existing `models/best_model.pkl`, the app rebuilds the same model from the CSV files and saves a compatible pickle.
