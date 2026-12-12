# CarWorth EG

> Know the fair price of any used car in Egypt in 10 seconds, so you never overpay or underprice.

**Problem:** used-car prices in Egypt are hard to judge, so buyers overpay and sellers misprice.
**Data:** 35,394 Egyptian car listings from Dubizzle, Hatla2ee and ContactCars (add dataset link and license). Asking prices, not sale prices.
**Approach:** 10-point data audit and decision log, scikit-learn Pipeline (scaling + one-hot), log-price target, 8 models compared with 5-fold CV, tuning with RandomizedSearchCV, one final test.
**Results (test set, 7,077 cars):** tuned Gradient Boosting, MAE EGP 213,290, typical error (median) 9.6%, R² 0.82, 69% of estimates within 15% (rule-of-thumb baseline: 48%). The app shows a likely range of about ±20.5%, which covered 80% of test cars.
**App / demo video:** add your link here.
**Author:** your name

## How to run
```bash
pip install -r requirements.txt
streamlit run app/app.py
```
To retrain: run `notebooks/project.ipynb` (Kaggle or Colab) with `Egypt_Used_Cars_clean.csv`, then copy `model.joblib`, `meta.json` and `results.json` from its `models/` folder into this repo's `models/` folder. Random seed: 42.
