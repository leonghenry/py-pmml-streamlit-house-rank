import os
import shutil
from pathlib import Path

import pandas as pd
import streamlit as st
from pypmml import Model

st.set_page_config(
    page_title="Classification: Ranking of a House",
    page_icon="🏠",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
PMML_PATH = BASE_DIR / "LogReg_Rank_House_PMML.pmml"

INPUT_COLUMNS = [
    "Lot Area",
    "Year Built",
    "Bsmt Qual",
    "Bsmt Cond",
    "Electrical",
    "Garage Finish",
    "Garage Qual",
    "Fireplace Qual",
]

CATEGORICAL_OPTIONS = {
    "Bsmt Qual":      ["TA", "Gd", "Ex", "Fa", "NA", "Po"],
    "Bsmt Cond":      ["Gd", "TA", "Po", "Fa", "NA", "Ex"],
    "Electrical":     ["SBrkr", "FuseA", "FuseF", "FuseP", "Mix"],
    "Garage Finish":  ["Fin", "Unf", "RFn", "NA"],
    "Garage Qual":    ["TA", "Fa", "NA", "Gd", "Ex", "Po"],
    "Fireplace Qual": ["Gd", "NA", "TA", "Po", "Ex", "Fa"],
}


def configure_java():
    if os.environ.get("JAVA_HOME"):
        return
    # fall back to locating java on PATH (works on Linux/Streamlit Cloud after packages.txt installs JDK)
    java_path = shutil.which("java")
    if java_path:
        java_home = Path(java_path).resolve().parent.parent
        os.environ["JAVA_HOME"] = str(java_home)
        os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + str(java_home / "bin")
    else:
        st.warning("Java was not detected. Install a JDK/JRE so pypmml can load the PMML model.")


@st.cache_resource
def load_model():
    configure_java()
    if not PMML_PATH.exists():
        raise FileNotFoundError(f"PMML model not found: {PMML_PATH}")
    return Model.load(str(PMML_PATH))


# ── Main page ────────────────────────────────────────────────────────────────

st.title("Classification: Ranking of a House")

st.write(
    "This app uses a pre-trained PMML logistic regression model to classify a house as "
    "**Low** or **High** rank based on a small set of property characteristics."
)

st.markdown("### What it does")
st.write(
    "Given a house profile, the model scores the combination of structural and quality "
    "features and returns a predicted rank category."
)

st.markdown("### Parameters & output")
st.write(
    "| Parameter | Type | Description |\n"
    "|-----------|------|-------------|\n"
    "| Lot Area | Numeric | Total lot size in square feet (model range: 1 300 – 215 245) |\n"
    "| Year Built | Numeric | Original construction year (model range: 1872 – 2010) |\n"
    "| Bsmt Qual | Dropdown | Basement height/quality (Ex, Gd, TA, Fa, Po, NA) |\n"
    "| Bsmt Cond | Dropdown | Basement general condition |\n"
    "| Electrical | Dropdown | Electrical system type |\n"
    "| Garage Finish | Dropdown | Interior garage finish |\n"
    "| Garage Qual | Dropdown | Garage quality |\n"
    "| Fireplace Qual | Dropdown | Fireplace quality |\n\n"
    "**Output:** the predicted class — `High` or `Low`."
)

st.info(
    "**Example 1 — High rank:** Lot Area 12 000, Year Built 2003, Bsmt Qual Gd, Bsmt Cond TA, "
    "Electrical SBrkr, Garage Finish Fin, Garage Qual Gd, Fireplace Qual Gd.  \n"
    "**Example 2 — Low rank:** Lot Area 4 500, Year Built 1958, Bsmt Qual Fa, Bsmt Cond Fa, "
    "Electrical FuseF, Garage Finish Unf, Garage Qual Fa, Fireplace Qual NA."
)

# ── Sidebar inputs ───────────────────────────────────────────────────────────

with st.sidebar:
    st.header("House Inputs")

    lot_area = st.number_input("Lot Area", min_value=1000, max_value=500000, value=8500, step=100)
    year_built = st.number_input("Year Built", min_value=1800, max_value=2030, value=2005, step=1)

    bsmt_qual     = st.selectbox("Bsmt Qual",      CATEGORICAL_OPTIONS["Bsmt Qual"])
    bsmt_cond     = st.selectbox("Bsmt Cond",      CATEGORICAL_OPTIONS["Bsmt Cond"])
    electrical    = st.selectbox("Electrical",     CATEGORICAL_OPTIONS["Electrical"])
    garage_finish = st.selectbox("Garage Finish",  CATEGORICAL_OPTIONS["Garage Finish"])
    garage_qual   = st.selectbox("Garage Qual",    CATEGORICAL_OPTIONS["Garage Qual"])
    fireplace_qual = st.selectbox("Fireplace Qual", CATEGORICAL_OPTIONS["Fireplace Qual"])

    execute = st.button("Execute", type="primary", use_container_width=True)

# ── Prediction ───────────────────────────────────────────────────────────────

if execute:
    try:
        model = load_model()

        input_values = {
            "Lot Area":       int(lot_area),
            "Year Built":     int(year_built),
            "Bsmt Qual":      bsmt_qual,
            "Bsmt Cond":      bsmt_cond,
            "Electrical":     electrical,
            "Garage Finish":  garage_finish,
            "Garage Qual":    garage_qual,
            "Fireplace Qual": fireplace_qual,
        }

        input_frame = pd.DataFrame([input_values])[INPUT_COLUMNS]
        prediction = model.predict(input_frame)

        if hasattr(prediction, "iloc"):
            result_value = str(prediction.iloc[0])
        elif isinstance(prediction, (list, tuple)):
            result_value = str(prediction[0])
        else:
            result_value = str(prediction)

        if result_value.lower() == "high":
            st.success(f"Predicted classification: **{result_value}**")
        else:
            st.info(f"Predicted classification: **{result_value}**")

        st.subheader("Submitted house profile")
        st.dataframe(input_frame, use_container_width=True)

    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.caption("Make sure Java is installed and the PMML file is in the same folder as this script.")
else:
    st.caption("Fill in the inputs on the left and press **Execute** to classify the house.")