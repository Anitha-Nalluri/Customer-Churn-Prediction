import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Load saved files
model = joblib.load("churn_model.pkl")
model_columns = joblib.load("model_columns.pkl")
encoders = joblib.load("encoders.pkl")

# Dashboard heading
st.title("📊 Customer Churn Prediction Dashboard")

st.markdown("""
This Machine Learning application predicts whether a customer
is likely to leave a telecom service.
""")

st.divider()

st.subheader("👤 Customer Information")

user_input = {}

col1, col2 = st.columns(2)

for index, column in enumerate(model_columns):

    with (col1 if index % 2 == 0 else col2):

        if column in encoders:
            options = list(encoders[column].classes_)

            selected_value = st.selectbox(
                column,
                options
            )

            user_input[column] = encoders[column].transform(
                [selected_value]
            )[0]

        else:
            user_input[column] = st.number_input(
                column,
                min_value=0.0,
                value=0.0
            )

st.divider()

if st.button("🔍 Predict Customer Churn", use_container_width=True):

    input_data = pd.DataFrame(
        [user_input],
        columns=model_columns
    )

    prediction = model.predict(input_data)[0]

    target_encoder = encoders["Churn"]

    result = target_encoder.inverse_transform(
        [prediction]
    )[0]

    probability = 0

    if hasattr(model, "predict_proba"):
        churn_value = target_encoder.transform(["Yes"])[0]
        churn_index = list(model.classes_).index(churn_value)

        probability = model.predict_proba(input_data)[0][churn_index]

    st.subheader("📈 Prediction Results")

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        if result == "Yes":
            st.error("⚠️ Customer is likely to leave")
        else:
            st.success("✅ Customer is likely to stay")

    with result_col2:
        st.metric(
            "Churn Probability",
            f"{probability * 100:.2f}%"
        )

    st.progress(float(probability))

    st.caption("Churn probability estimated by the Random Forest model.")