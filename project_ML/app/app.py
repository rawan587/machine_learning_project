import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent))
import core  # noqa: E402

st.set_page_config(page_title="CarWorth EG", page_icon="🚗", layout="centered")

st.title("🚗 CarWorth EG")
st.caption("Know the fair price of any used car in Egypt in 10 seconds, "
           "so you never overpay or underprice.")


@st.cache_resource
def load_all():
    pipe = core.load_pipeline()
    return pipe, core.load_meta(pipe)


if not core.MODEL_PATH.exists():
    st.error("Model file not found: `models/model.joblib`.")
    st.info("Run the notebook to the last cell, then copy `model.joblib` and `meta.json` "
            "from its `models/` folder into this repo's `models/` folder.")
    st.stop()

pipe, meta = load_all()
opt = meta["options"]
typ = float(meta["typical_error_pct"])
range_pct = float(meta.get("range_pct_80", min(2 * typ, 0.5)))  # about 8 in 10 test cars fell inside this band


def pick(label, col, preferred=None):
    """Selectbox with a sensible default; a column with a single value is filled in silently."""
    values = opt.get(col, [])
    if len(values) == 1:
        return values[0]
    idx = values.index(preferred) if preferred in values else 0
    return st.selectbox(label, values, index=idx)


tab_single, tab_batch, tab_about = st.tabs(["Estimate one car", "Batch (CSV)", "About"])

# ---------------- Single estimate ----------------
with tab_single:
    st.subheader("Describe the car")
    c1, c2 = st.columns(2)
    with c1:
        make = pick("Make", "make", "Toyota")
        models_for_make = meta["models_by_make"].get(make) or opt["model"]
        model_name = st.selectbox("Model", models_for_make)
        y_min, y_max = int(meta["year_min"]), int(meta["year_max"])
        year = st.slider("Year", y_min, y_max, min(max(2018, y_min), y_max))
        km_cap = int(meta["km_max"]) * 2
        km = st.number_input("Kilometers", min_value=0, max_value=km_cap,
                             value=min(80_000, km_cap), step=5_000)
        condition = pick("Condition", "condition", "Used")
    with c2:
        transmission = pick("Transmission", "transmission", "Automatic")
        fuel = pick("Fuel type", "fuel_type", "Benzine")
        body = pick("Body type", "body_type", "Sedan")
        color = pick("Color", "exterior_color", "White")
        payment = pick("Payment option", "payment_options", "Cash")

    asking = st.number_input("Asking price in EGP (optional, to check if it is a good deal)",
                             min_value=0, value=0, step=10_000)

    if st.button("Estimate price", type="primary"):
        row = pd.DataFrame([{
            "year": int(year), "kilometers": float(km), "make": make, "model": model_name,
            "transmission": transmission, "fuel_type": fuel, "body_type": body,
            "exterior_color": color, "condition": condition, "payment_options": payment,
        }])
        price = float(core.predict_price(pipe, row)[0])
        low, high = core.price_band(price, range_pct)

        st.metric("Estimated fair price", f"EGP {price:,.0f}")
        st.write(f"Likely range: **EGP {low:,.0f} to EGP {high:,.0f}** "
                 f"(in our tests about 8 in 10 cars were priced inside a band like this; "
                 f"the typical miss was about {typ:.0%}).")

        for w in core.sanity_warnings(int(year), float(km), price):
            st.warning(w)

        if asking > 0:
            label, kind, advice = core.verdict(float(asking), price, typ)
            getattr(st, kind)(f"**{label}.** {advice}")
        else:
            st.info("**What to do next:** sellers, list near the estimate to sell faster. "
                    "Buyers, use the range as your negotiation window. "
                    "Enter an asking price above to get a deal verdict.")

# ---------------- Batch ----------------
with tab_batch:
    st.subheader("Price many cars at once")
    st.write("Upload a CSV with these columns: " + ", ".join(f"`{c}`" for c in core.RAW_FEATURES))
    first_make = opt["make"][0]
    template = pd.DataFrame([{
        "year": 2018, "kilometers": 80000, "make": first_make,
        "model": (meta["models_by_make"].get(first_make) or opt["model"])[0],
        "transmission": opt["transmission"][0], "fuel_type": opt["fuel_type"][0],
        "body_type": opt["body_type"][0], "exterior_color": opt["exterior_color"][0],
        "condition": opt["condition"][0], "payment_options": opt["payment_options"][0],
    }])
    st.download_button("Download CSV template", template.to_csv(index=False),
                       "carworth_template.csv", "text/csv")
    up = st.file_uploader("Your CSV", type="csv")
    if up is not None:
        data = pd.read_csv(up)
        missing = core.validate_batch(data)
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        else:
            try:
                out = data.copy()
                out["estimated_price_egp"] = core.predict_price(pipe, data).round(0)
                st.dataframe(out)
                st.download_button("Download predictions", out.to_csv(index=False),
                                   "carworth_predictions.csv", "text/csv")
            except Exception as e:  # bad types or empty cells in the CSV
                st.error(f"Could not price this file. Check for empty cells or text in numeric columns. ({e})")

# ---------------- About ----------------
with tab_about:
    st.subheader("About CarWorth EG")
    n_rows = meta.get("n_rows")
    share = meta.get("share_within_15pct")
    r2 = meta.get("r2")
    rows_txt = f" ({n_rows:,} listings after cleaning)" if n_rows else ""
    srcs = meta.get("sources") or ["Dubizzle"]
    sources_txt = ", ".join(x.title() for x in srcs)
    share_txt = f" About {share:.0%} of test estimates were within 15% of the listed price." if share else ""
    r2_txt = f" (R² = {r2:.2f})" if r2 else ""
    st.markdown(f"""
**Data.** Egyptian car listings from {sources_txt}{rows_txt}. These are **asking prices**, not final sale prices.

**Model.** {meta.get("model_name", "A regression model")}, inside a scikit-learn Pipeline (scaling and one-hot encoding).
It uses year, kilometers, kilometers per year, make, model, transmission, fuel, body type, color, condition and payment option.

**How good is it?** On cars it had never seen, the typical miss was about **{typ:.0%}** of the listed price{r2_txt}.{share_txt} The "likely range" is wider (about ±{range_pct:.0%}) so that it covers about 8 in 10 cars.

**Limitations.**
- Learned from asking prices, which are usually higher than the price a deal closes at.
- It does not see trim level, accident history or the real condition of the car.
- Rare makes and models, and very old or very new cars, are less reliable.
- Listings reflect the market when the data was collected, so prices drift over time.

Use it as a negotiation guide, not as a valuation certificate.
""")
