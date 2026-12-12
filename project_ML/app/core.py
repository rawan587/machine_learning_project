"""Pure-Python logic for CarWorth EG (no Streamlit here, so it is easy to test)."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "model.joblib"
META_PATH = ROOT / "models" / "meta.json"

CURRENT_YEAR = 2027  # must match the notebook (dataset reference year)

# What the user types in (also the CSV columns for batch mode).
RAW_FEATURES = ["year", "kilometers", "make", "model", "transmission", "fuel_type",
                "body_type", "exterior_color", "condition", "payment_options"]
# What the saved Pipeline was trained on: raw inputs + the engineered feature, same order as the notebook.
FEATURES = ["year", "kilometers", "km_per_year", "make", "model", "transmission", "fuel_type",
            "body_type", "exterior_color", "condition", "payment_options"]

DEFAULT_TYPICAL_ERROR = 0.15


def add_features(d: pd.DataFrame) -> pd.DataFrame:
    """Same feature engineering as the notebook (kilometers per year of age)."""
    d = d.copy()
    d["km_per_year"] = d["kilometers"] / (CURRENT_YEAR - d["year"]).clip(lower=1)
    return d


def load_pipeline():
    return joblib.load(MODEL_PATH)


def load_meta(pipe) -> dict:
    """Read models/meta.json; if it is missing, rebuild dropdown options from the pipeline's encoder."""
    meta = {}
    if META_PATH.exists():
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    if "options" not in meta:
        meta["options"] = options_from_pipeline(pipe)
    meta.setdefault("models_by_make", {})
    meta.setdefault("year_min", 1990)
    meta.setdefault("year_max", CURRENT_YEAR)
    meta.setdefault("km_max", 500_000)
    meta.setdefault("typical_error_pct", DEFAULT_TYPICAL_ERROR)
    return meta


def options_from_pipeline(pipe) -> dict:
    pre = pipe.named_steps["preprocessor"]
    for _name, transformer, cols in pre.transformers_:
        if hasattr(transformer, "categories_"):
            return {c: sorted(map(str, cats)) for c, cats in zip(cols, transformer.categories_)}
    return {}


def predict_price(pipe, df: pd.DataFrame) -> np.ndarray:
    """Predict in EGP from raw inputs. Clipped at 0 as a safety net."""
    X = add_features(df)[FEATURES]
    return np.clip(pipe.predict(X), 0, None)


def price_band(price: float, typical_error: float):
    return max(price * (1 - typical_error), 0.0), price * (1 + typical_error)


def verdict(asking: float, estimate: float, typical_error: float):
    """Compare an asking price with the estimate. Returns (label, streamlit_kind, advice)."""
    tol = max(typical_error, 0.10)
    ratio = asking / estimate if estimate > 0 else np.inf
    gap = asking - estimate
    if ratio < 1 - tol:
        return ("Below market", "success",
                f"The asking price is about EGP {abs(gap):,.0f} under our estimate. "
                "Buyer: inspect the car carefully and move fast, or ask why it is cheap. "
                "Seller: you may be leaving money on the table.")
    if ratio > 1 + tol:
        return ("Above market", "warning",
                f"The asking price is about EGP {gap:,.0f} over our estimate. "
                "Buyer: negotiate toward the estimate or compare other listings. "
                "Seller: expect a slow sale unless the car has something special.")
    return ("Fair price", "info",
            "The asking price is in line with similar listings. "
            "Buyer: negotiate a small discount. Seller: list at this level to sell quickly.")


def sanity_warnings(year: int, km: float, price: float):
    w = []
    age = max(CURRENT_YEAR - year, 1)
    if km / age > 60_000:
        w.append("Mileage per year is very high for this car's age. Double-check the kilometers.")
    if km < 1_000 and age > 3:
        w.append("Very low kilometers for an older car. The estimate may be unreliable.")
    if price < 20_000:
        w.append("The estimate is very low. This combination is rare in the data, so treat it with caution.")
    return w


def validate_batch(df: pd.DataFrame):
    return [c for c in RAW_FEATURES if c not in df.columns]
