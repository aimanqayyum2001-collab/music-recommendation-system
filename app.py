

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(
    page_title="AI Powered IDS",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ AI Powered Intrusion Detection System")
st.write("Detect normal and attack network traffic using Random Forest.")

# Load trained model and feature names
@st.cache_resource
def load_model():
    model = joblib.load("ids_random_forest.pkl")
    features = joblib.load("feature_names.pkl")
    return model, features

try:
    model, features = load_model()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

st.success(f"Random Forest Model Loaded | Total Features: {len(features)}")

# Upload dataset
st.header("1. Upload Network Traffic Dataset")

uploaded_file = st.file_uploader(
    "Upload your CSV file",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Please upload your network traffic CSV file.")
    st.stop()

try:
    try:
        df = pd.read_csv(uploaded_file)
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file, encoding="latin1")

    df.columns = df.columns.str.strip().str.replace("\ufeff", "", regex=False)

    missing = [f for f in features if f not in df.columns]

    if missing:
        st.error("Some required model features are missing:")
        st.write(missing)
        st.stop()

    X = df[features].copy()

    for col in features:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

except Exception as e:
    st.error(f"Dataset reading error: {e}")
    st.stop()

st.success("Dataset uploaded successfully!")

st.write("Dataset shape:", df.shape)
st.write("Total model features:", len(features))

with st.expander("View dataset preview"):
    st.dataframe(df.head(10), use_container_width=True)

# Original dataset prediction
try:
    original_predictions = model.predict(X)
except Exception as e:
    st.error(f"Prediction error: {e}")
    st.stop()

def get_counts(predictions):
    normal = int(np.sum(np.array(predictions) == 0))
    attack = int(np.sum(np.array(predictions) == 1))
    return normal, attack

original_normal, original_attack = get_counts(original_predictions)

st.header("2. Original Detection Summary")

c1, c2, c3 = st.columns(3)
c1.metric("Total Traffic", len(X))
c2.metric("Normal Traffic", original_normal)
c3.metric("Attack Traffic", original_attack)

st.subheader("Original Prediction Results")

result_df = X.copy()
result_df["Prediction"] = original_predictions
result_df["Traffic Status"] = [
    "Normal" if p == 0 else "Attack"
    for p in original_predictions
]

st.dataframe(result_df.head(10), use_container_width=True)

# Interactive manual testing
st.header("3. Interactive Traffic Testing")

st.write(
    "First traffic row ki values automatically load hain. "
    "Values change karo aur modified traffic detect karo."
)

st.caption(
    "Model 70 features use karta hai. Neeche har feature ki value editable hai."
)

with st.form("manual_testing_form"):
    st.subheader("Edit Network Traffic Features")

    edited_values = {}

    for start in range(0, len(features), 2):
        cols = st.columns(2)

        for j in range(start, min(start + 2, len(features))):
            feature = features[j]
            default_value = float(X.iloc[0][feature])

            with cols[j - start]:
                edited_values[feature] = st.number_input(
                    feature,
                    value=default_value,
                    key=f"feature_{j}",
                    format="%.6f"
                )

    submitted = st.form_submit_button(
        "Detect Modified Traffic",
        type="primary",
        use_container_width=True
    )

if submitted:
    # Replace first row with edited values
    modified_X = X.copy()

    for feature in features:
        modified_X.loc[modified_X.index[0], feature] = edited_values[feature]

    # Predict modified dataset
    modified_predictions = model.predict(modified_X)

    new_normal, new_attack = get_counts(modified_predictions)

    # Prediction for edited traffic row
    single_row = pd.DataFrame(
        [[edited_values[f] for f in features]],
        columns=features
    )

    single_prediction = model.predict(single_row)[0]

    st.header("4. Modified Traffic Prediction")

    if single_prediction == 0:
        st.success("NORMAL TRAFFIC DETECTED")
    else:
        st.error("ATTACK TRAFFIC DETECTED")

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(single_row)[0]
        confidence = float(max(probabilities)) * 100
        st.metric("Prediction Confidence", f"{confidence:.2f}%")

    st.subheader("Before vs After Changes")

    a, b, c = st.columns(3)

    a.metric("Total Traffic", len(X))

    b.metric(
        "Normal Traffic",
        new_normal,
        delta=new_normal - original_normal
    )

    c.metric(
        "Attack Traffic",
        new_attack,
        delta=new_attack - original_attack
    )

    st.write("### Modified Prediction Results")

    modified_result = modified_X.copy()
    modified_result["Prediction"] = modified_predictions
    modified_result["Traffic Status"] = [
        "Normal" if p == 0 else "Attack"
        for p in modified_predictions
    ]

    st.dataframe(
        modified_result.head(10),
        use_container_width=True
    )

    csv_data = modified_result.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Modified Prediction Results",
        data=csv_data,
        file_name="modified_ids_predictions.csv",
        mime="text/csv"
    )

st.header("5. About Project")
st.write(
    "This system uses a trained Random Forest classifier "
    "to identify normal and malicious network traffic. "
    "It supports CSV-based detection and interactive feature testing."
)

