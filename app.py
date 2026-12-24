import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="🔍",
    layout="wide"
)

# Load saved model files
@st.cache_resource
def load_models():
    model = joblib.load("random_forest.pkl")
    scaler = joblib.load("scaler.pkl")
    feature_names = joblib.load("feature_names.pkl")

    return model, scaler, feature_names


model, scaler, feature_names = load_models()

# Application title
st.title("Credit Card Fraud Detection")
st.write(
    "Upload a transaction dataset to identify "
    "potentially fraudulent transactions."
)

# CSV upload
uploaded_file = st.file_uploader(
    "Upload Transaction CSV",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        data = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Dataset")
        st.write(f"Total transactions: {len(data)}")

        # Remove actual labels before prediction
        actual_labels = None

        if "Class" in data.columns:
            actual_labels = data["Class"]
            data = data.drop(columns=["Class"])

        # Validate required features
        missing_columns = [
            col for col in feature_names
            if col not in data.columns
        ]

        if missing_columns:
            st.error(
                f"Missing required columns: {missing_columns}"
            )

        elif data[feature_names].isnull().any().any():
            st.error("Your dataset contains missing values.")

        else:
            # Arrange features in training order
            X = data[feature_names].copy()

            # Ensure all features are numeric
            X = X.apply(pd.to_numeric, errors="coerce")

            if X.isnull().any().any():
                st.error("Some feature values are not numeric.")

            else:
                # Apply the saved scaler
                X[["Amount", "Time"]] = scaler.transform(
                    X[["Amount", "Time"]]
                )

                # Generate predictions
                predictions = model.predict(X)

                probabilities = model.predict_proba(X)[:, 1]

                # Calculate accuracy if actual labels are available
                if actual_labels is not None:
                    accuracy = (predictions == actual_labels).mean() * 100
                    st.metric("Prediction Accuracy", f"{accuracy:.2f}%")

                # Create results
                results = data.copy()

                results["Prediction"] = [
                    "Fraud" if p == 1 else "Legitimate"
                    for p in predictions
                ]

                results["Fraud Probability"] = probabilities

                # Display summary
                fraud_count = int((predictions == 1).sum())
                legitimate_count = int((predictions == 0).sum())

                st.subheader("Prediction Summary")

                col1, col2, col3 = st.columns(3)

                col1.metric("Total Transactions", len(data))
                col2.metric("Fraud Detected", fraud_count)
                col3.metric("Legitimate", legitimate_count)

                # Display results
                st.subheader("Transaction Results")
                st.dataframe(results, use_container_width=True)

                # Download predictions
                csv = results.to_csv(index=False).encode("utf-8")

                st.download_button(
                    label="Download Prediction Results",
                    data=csv,
                    file_name="fraud_detection_results.csv",
                    mime="text/csv"
                )

    except Exception as e:
        st.error(f"An error occurred: {e}")
