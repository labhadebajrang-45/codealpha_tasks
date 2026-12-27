from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

from src.data_loader import load_dataset

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"
RESULTS_PATH = ROOT / "reports" / "model_comparison.csv"

st.set_page_config(page_title="Disease Prediction - Educational Demo", page_icon="🧪")
st.title("🧪 Disease Prediction from Medical Data")
st.warning(
    "EDUCATIONAL DEMO ONLY — This app is not a medical diagnostic tool. "
    "Do not use its predictions for healthcare decisions or enter real patient data."
)

X, y, target_names, description = load_dataset()
st.caption("Dataset: Wisconsin Diagnostic Breast Cancer (built into scikit-learn)")
st.write(
    "This demonstration compares machine-learning classifiers on a public benchmark "
    "dataset. The output is a model classification, not a diagnosis."
)

if RESULTS_PATH.exists():
    st.subheader("Model comparison")
    results = pd.read_csv(RESULTS_PATH)
    st.dataframe(results, use_container_width=True)
else:
    st.info("Train the models first by running: python src\\train.py")

if MODEL_PATH.exists():
    model = joblib.load(MODEL_PATH)
    st.subheader("Try an example from the benchmark dataset")
    st.write("Choose a row from the built-in dataset to see how the saved model classifies it.")
    row_index = st.slider("Example row", 0, len(X) - 1, 0)
    example = X.iloc[[row_index]]
    st.dataframe(example, use_container_width=True)
    if st.button("Run educational model example", type="primary"):
        predicted = int(model.predict(example)[0])
        label = target_names[predicted]
        st.write(f"Model classification: **{label}**")
        if hasattr(model, "predict_proba"):
            probability = float(model.predict_proba(example)[0][predicted])
            st.write(f"Model score for this class: **{probability:.1%}**")
        st.caption(
            "This is a benchmark demonstration only. It is not a medical result "
            "and should not guide any health decision."
        )
else:
    st.info("The trained model is not available yet. Run `python src\\train.py` first.")

with st.expander("About the dataset and limitations"):
    st.write(
        "The Wisconsin Diagnostic Breast Cancer dataset is a public benchmark. "
        "Its features are computed from digitized images of breast mass samples. "
        "It does not represent every patient or clinical setting."
    )
    st.write(
        "A high test score does not prove clinical validity, fairness, or safety. "
        "This project is intended only for machine-learning education."
    )
