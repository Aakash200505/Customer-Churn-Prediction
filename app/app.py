import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# 2. LOAD MODEL AND PREPROCESSING OBJECTS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

# Load model comparison results
comparison_path = BASE_DIR / "outputs" / "model_comparison.csv"

model_results = pd.read_csv(comparison_path)

final_model = joblib.load(
    BASE_DIR / "models" / "final_churn_model.pkl"
)

encoder = joblib.load(
    BASE_DIR / "models" / "encoder.pkl"
)

scaler = joblib.load(
    BASE_DIR / "models" / "scaler.pkl"
)

preprocessed_data = joblib.load(
    BASE_DIR / "models" / "preprocessed_data.pkl"
)

model = final_model["model"]
threshold = final_model["threshold"]

training_columns = preprocessed_data["X_train"].columns
# ==========================================
# MODEL PERFORMANCE DATA
# ==========================================

X_test = preprocessed_data["X_test"]
y_test = preprocessed_data["y_test"]

y_test_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_test_pred)
precision = precision_score(y_test, y_test_pred)
recall = recall_score(y_test, y_test_pred)
f1 = f1_score(y_test, y_test_pred)

cm = confusion_matrix(y_test, y_test_pred)

numerical_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

categorical_features = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]

# ==========================================
# 3. APPLICATION HEADER
# ==========================================

st.title("📊 Customer Churn Prediction")

st.write(
    "An intelligent machine learning application "
    "to predict customer churn and support customer retention."
)

st.info(
    "Enter customer information below to analyze "
    "the likelihood of customer churn."
)

# ==========================================
# 4. CUSTOMER INFORMATION
# ==========================================

st.header("👤 Customer Information")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    senior_citizen = st.selectbox(
        "Senior Citizen",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    partner = st.selectbox(
        "Partner",
        ["Yes", "No"]
    )

    dependents = st.selectbox(
        "Dependents",
        ["Yes", "No"]
    )

with col2:
    tenure = st.number_input(
        "Tenure (Months)",
        min_value=0,
        max_value=72,
        value=12
    )

    monthly_charges = st.number_input(
        "Monthly Charges ($)",
        min_value=0.0,
        value=70.0
    )

    total_charges = st.number_input(
        "Total Charges ($)",
        min_value=0.0,
        value=840.0
    )

# ==========================================
# 5. INTERNET AND PHONE SERVICES
# ==========================================

st.header("📱 Internet and Phone Services")

col3, col4 = st.columns(2)

with col3:
    phone_service = st.selectbox(
        "Phone Service",
        ["Yes", "No"]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["No", "Yes", "No phone service"]
    )

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    online_security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )

    online_backup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )

with col4:
    device_protection = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"]
    )

    tech_support = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )

    streaming_tv = st.selectbox(
        "Streaming TV",
        ["Yes", "No", "No internet service"]
    )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"]
    )

# ==========================================
# 6. CONTRACT AND BILLING INFORMATION
# ==========================================

st.header("💳 Contract and Billing Information")

col5, col6 = st.columns(2)

with col5:
    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

with col6:
    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

# ==========================================
# 7. PREDICTION
# ==========================================

st.divider()

if st.button(
    "🔍 Predict Customer Churn",
    type="primary",
    use_container_width=True
):

    customer_data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }])

    # ======================================
    # 8. PREPROCESS CUSTOMER DATA
    # ======================================

    customer_encoded = encoder.transform(
        customer_data[categorical_features]
    )

    encoded_columns = encoder.get_feature_names_out(
        categorical_features
    )

    customer_encoded_df = pd.DataFrame(
        customer_encoded,
        columns=encoded_columns,
        index=customer_data.index
    )

    customer_numerical_df = customer_data[
        numerical_features
    ].copy()

    customer_final = pd.concat(
        [customer_numerical_df, customer_encoded_df],
        axis=1
    )

    customer_final = customer_final[training_columns]

    customer_final[numerical_features] = scaler.transform(
        customer_final[numerical_features]
    )

    # ======================================
    # 9. PREDICT CHURN
    # ======================================

    churn_probability = model.predict_proba(
        customer_final
    )[0][1]

    if churn_probability >= threshold:
        prediction = "Churn"
    else:
        prediction = "No Churn"

    # ======================================
    # 10. DISPLAY CUSTOMER SUMMARY
    # ======================================

    st.divider()
    st.header("📋 Customer Summary")

    summary_col1, summary_col2, summary_col3 = st.columns(3)

    summary_col1.metric("Contract", contract)
    summary_col2.metric("Tenure", f"{tenure} months")
    summary_col3.metric("Monthly Charges", f"${monthly_charges:.2f}")

    # ======================================
    # 11. DISPLAY PREDICTION RESULT
    # ======================================

    st.header("📊 Prediction Result")

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        st.metric(
            "Churn Probability",
            f"{churn_probability * 100:.2f}%"
        )

    with result_col2:
        st.metric(
            "Decision Threshold",
            f"{threshold * 100:.0f}%"
        )

    if prediction == "Churn":
        st.error(
            "⚠️ This customer is likely to churn."
        )
    else:
        st.success(
            "✅ This customer is likely to stay."
        )

    st.progress(float(churn_probability))

    st.caption(
        "The probability is the model's estimated likelihood "
        "of churn, not a guarantee of future behavior."
    )

    # ======================================
    # 12. RETENTION RECOMMENDATIONS
    # ======================================

    st.header("💡 Customer Retention Recommendations")

    recommendations = []

    if contract == "Month-to-month":
        recommendations.append(
            "Offer a suitable one-year or two-year contract plan."
        )

    if tenure <= 12:
        recommendations.append(
            "Provide onboarding support and an introductory loyalty offer."
        )

    if online_security == "No" and internet_service != "No":
        recommendations.append(
            "Offer an online security package."
        )

    if tech_support == "No" and internet_service != "No":
        recommendations.append(
            "Offer a technical support package."
        )

    if payment_method == "Electronic check":
        recommendations.append(
            "Explain the convenience of automatic payment options."
        )

    if recommendations:
        for recommendation in recommendations:
            st.write("•", recommendation)
    else:
        st.write(
            "Continue providing good service and monitor "
            "customer satisfaction."
        )

    # ======================================
    # 13. FINAL MESSAGE
    # ======================================

    st.divider()

    st.caption(
        "Customer Churn Prediction | Machine Learning Project"
    )
# ==========================================
# 12. MODEL PERFORMANCE DASHBOARD
# ==========================================

st.divider()

st.header("📊 Model Performance Dashboard")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
col2.metric("Precision", f"{precision * 100:.2f}%")
col3.metric("Recall", f"{recall * 100:.2f}%")
col4.metric("F1 Score", f"{f1 * 100:.2f}%")
# ==========================================
# CONFUSION MATRIX
# ==========================================

st.subheader("Confusion Matrix")

fig, ax = plt.subplots(figsize=(4, 3))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Stayed", "Churned"],
    yticklabels=["Stayed", "Churned"],
    ax=ax
)

ax.set_title("Customer Churn Confusion Matrix")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    st.pyplot(fig, use_container_width=True)

plt.close(fig)
# Model Comparison Chart
st.divider()
st.subheader("📈 Model Comparison")

fig, ax = plt.subplots(figsize=(8, 4))

model_results.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score"]
].plot(kind="bar", ax=ax)

ax.set_ylim(0, 1)
ax.set_ylabel("Score")
ax.set_title("Performance Comparison of ML Models")
ax.tick_params(axis="x", rotation=0)
ax.legend(loc="lower right")

fig.tight_layout()

chart_col1, chart_col2, chart_col3 = st.columns([1, 3, 1])

with chart_col2:
    st.pyplot(fig, use_container_width=True)

plt.close(fig)
# Feature Importance
st.divider()
st.subheader("🔍 Top 10 Features Influencing Churn")

feature_names = (
    numerical_features
    + list(encoder.get_feature_names_out(categorical_features))
)

coefficients = model.coef_[0]

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": coefficients
})

feature_importance["Absolute Importance"] = (
    feature_importance["Importance"].abs()
)

top_features = feature_importance.nlargest(
    10, "Absolute Importance"
).sort_values("Importance")

fig, ax = plt.subplots(figsize=(8, 5))

ax.barh(
    top_features["Feature"],
    top_features["Importance"]
)

ax.set_xlabel("Model Coefficient")
ax.set_title("Top 10 Features Influencing Churn")
ax.axvline(0, linewidth=1)

fig.tight_layout()
st.pyplot(fig, use_container_width=True)
plt.close(fig)