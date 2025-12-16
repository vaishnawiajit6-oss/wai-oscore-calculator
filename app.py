import io
import numpy as np
import pandas as pd
import streamlit as st

# ---------------- PAGE SETUP ----------------
st.set_page_config(page_title="Ohlson O-Score Calculator", layout="wide")
st.title("Ohlson O-Score Calculator")

# ---------------- FILE UPLOAD (ONLY ONCE) ----------------
uploaded = st.file_uploader("Upload CSV", type=["csv"], key="oscore_csv")

# ---------------- O-SCORE FUNCTION ----------------
def compute_oscore(r):

    def to_num(x):
        return float(str(x).replace(",", "").strip())

    TA = to_num(r["TA"])
    TL = to_num(r["TL"])
    CA = to_num(r["CA"])
    CL = to_num(r["CL"])
    NI = to_num(r["NI"])
    NI_prev = to_num(r["NI_prev"])
    FFO = to_num(r["FFO"])

    if TA <= 0 or CA <= 0 or TL <= 0:
        return np.nan, np.nan

    WC_TA = (CA - CL) / TA
    CL_CA = CL / CA
    TL_TA = TL / TA
    NI_TA = NI / TA
    FFO_TL = FFO / TL
    CHGNI = (NI - NI_prev) / abs(NI_prev) if NI_prev != 0 else 0

    oscore = (
        -1.32
        - 1.43 * WC_TA
        + 0.076 * CL_CA
        - 1.72 * TL_TA
        - 2.37 * NI_TA
        - 1.83 * FFO_TL
        + 0.285 * CHGNI
    )

    prob = 1 / (1 + np.exp(-oscore))
    return oscore, prob

# ---------------- MAIN LOGIC ----------------
if uploaded is not None:
    uploaded.seek(0)
    data = uploaded.getvalue()

    if data is None or len(data) == 0:
        st.error("Uploaded file is empty.")
        st.stop()

    df = pd.read_csv(io.BytesIO(data), encoding="utf-8-sig")

    required = ["company","year","TA","TL","CA","CL","NI","NI_prev","FFO"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        st.error(f"Missing columns: {missing}")
        st.stop()

    results = df.apply(lambda r: compute_oscore(r), axis=1, result_type="expand")
    df["O_score"] = results[0]
    df["O_probability"] = results[1]

    def risk_bucket(p):
        if p < 0.05:
            return "Low Risk"
        elif p < 0.20:
            return "Medium Risk"
        else:
            return "High Risk"

    df["Risk_Bucket"] = df["O_probability"].apply(risk_bucket)

    st.subheader("Computed Results")
    st.dataframe(df, use_container_width=True)

    st.download_button(
        "Download Results CSV",
        df.to_csv(index=False).encode("utf-8"),
        file_name="oscore_results.csv",
        mime="text/csv"
    )
