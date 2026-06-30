import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


def render_confusion_matrix(cm):
    labels = [0, 1]
    df_cm = pd.DataFrame(cm, index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"])
    st.dataframe(df_cm, use_container_width=True)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "diabetes_model.joblib"
FEATURES_PATH = BASE_DIR / "feature_names.json"
COMPARISON_PATH = BASE_DIR / "comparison_results.json"

st.set_page_config(page_title="Diabetes Risk Predictor", page_icon="🩺", layout="centered")


@st.cache_resource
def load_data():
    bundle = joblib.load(MODEL_PATH)
    feature_columns = json.loads(FEATURES_PATH.read_text(encoding="utf-8"))
    comparison = json.loads(COMPARISON_PATH.read_text(encoding="utf-8"))
    return bundle, feature_columns, comparison


bundle, feature_columns, comparison = load_data()
accuracy = bundle.get("accuracy", 0.0)
model_name = bundle.get("model_name", "model")
all_models = bundle.get("models", {})
comparison_df = pd.DataFrame(comparison)
comparison_df["accuracy"] = comparison_df["accuracy"].astype(float).round(4)
confusion_matrix = bundle.get("confusion_matrix", [[0, 0], [0, 0]])

st.title("Diabetes Risk Classification")
st.write(f"Best preprocessing variant: {model_name} with validation accuracy: {accuracy:.2%}")

st.subheader("Comparison of preprocessing techniques")
st.dataframe(comparison_df.sort_values("accuracy", ascending=False), use_container_width=True)
st.bar_chart(comparison_df.set_index("name")["accuracy"])

st.subheader("Confusion matrix")
render_confusion_matrix(confusion_matrix)

st.write("Enter the patient details below to estimate the diabetes class.")
technique_names = list(all_models.keys()) if all_models else [model_name]
selected_name = st.selectbox(
    "Choose preprocessing technique",
    technique_names,
    index=technique_names.index(model_name) if model_name in technique_names else 0,
)
model = all_models.get(selected_name, bundle["model"])

inputs = {}
for col in feature_columns:
    if col == "preg_count":
        inputs[col] = st.number_input("Pregnancies", min_value=0, max_value=20, value=3, step=1)
    elif col == "glucose_concentration":
        inputs[col] = st.number_input("Glucose concentration", min_value=0.0, max_value=300.0, value=120.0, step=1.0)
    elif col == "diastolic_bp":
        inputs[col] = st.number_input("Diastolic blood pressure", min_value=0.0, max_value=200.0, value=70.0, step=1.0)
    elif col == "triceps_skin_fold_thickness":
        inputs[col] = st.number_input("Triceps skin fold thickness", min_value=0.0, max_value=200.0, value=20.0, step=1.0)
    elif col == "two_hr_serum_insulin":
        inputs[col] = st.number_input("2-hour serum insulin", min_value=0.0, max_value=1000.0, value=80.0, step=1.0)
    elif col == "bmi":
        inputs[col] = st.number_input("BMI", min_value=0.0, max_value=80.0, value=30.0, step=0.1)
    elif col == "diabetes_pedi":
        inputs[col] = st.number_input("Diabetes pedigree function", min_value=0.0, max_value=3.0, value=0.5, step=0.001)
    elif col == "age":
        inputs[col] = st.number_input("Age", min_value=1, max_value=120, value=30, step=1)

if st.button("Predict"):
    sample_df = pd.DataFrame([inputs])
    prediction = int(model.predict(sample_df)[0])
    probability = model.predict_proba(sample_df)[0][1]

    if prediction == 1:
        st.error("Prediction: High risk of diabetes")
    else:
        st.success("Prediction: Low risk of diabetes")

    st.metric("Probability of diabetes", f"{probability * 100:.1f}%")
    st.caption("This app compares several preprocessing variants before making the prediction.")
