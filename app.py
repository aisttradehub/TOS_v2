import streamlit as st
import pandas as pd
import numpy as np
import joblib
import lightgbm as lgb

st.set_page_config(page_title="Daily Stock Signals", layout="wide")
st.title("Daily Stock Signals")

@st.cache_resource
def load_models():
    artifacts = joblib.load("model_artifacts.pkl")
    booster = lgb.Booster(model_file=artifacts["lgb_model_path"])
    return booster, artifacts

@st.cache_data
def load_data():
    return pd.read_csv("data_today.csv")

def main():
    booster, artifacts = load_models()

    logit_model = artifacts["logit_model"]
    FEATURE_COLS = artifacts["FEATURE_COLS"]
    LINEAR_FEATURES = artifacts["LINEAR_FEATURES"]
    p95_mark_volume = artifacts["p95_mark_volume"]
    p95_total_mark = artifacts["p95_total_mark"]

    df = load_data().copy()

    # Inference
    df["Tree_Prob"] = booster.predict(df[FEATURE_COLS])
    df["Mark_Volume"] = np.clip(df["Mark_Volume"] / p95_mark_volume, 0, 1)
    df["Total_Mark"] = np.clip(df["Total_Mark"] / p95_total_mark, 0, 1)
    df["Final_Prob"] = logit_model.predict_proba(df[LINEAR_FEATURES])[:, 1]

    result = (
        df.groupby("Ticker")
        .agg(
            mean_prob=("Final_Prob", "mean"),
            count_signal=("Final_Prob", "count")
        )
        .sort_values("mean_prob", ascending=False)
    )

    st.subheader("Top Signals Today")
    st.dataframe(result.head(20), use_container_width=True)

if __name__ == "__main__":
    main()
