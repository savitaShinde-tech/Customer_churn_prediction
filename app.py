import streamlit as st
import pandas as pd
import joblib
import tensorflow as tf
import plotly.express as px

st.set_page_config(page_title="Customer Churn App", page_icon="📊", layout="wide")

# Load Models & Data
@st.cache_resource
def load_models():
    ml = joblib.load('models/ml_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    nlp = joblib.load('models/nlp_model.pkl')
    tfidf = joblib.load('models/tfidf_vectorizer.pkl')
    dl = tf.keras.models.load_model('models/dl_churn_model.keras')
    return ml, scaler, nlp, tfidf, dl

df = pd.read_csv('Data/dataset_churn.csv')
ml_model, scaler, nlp_model, tfidf, dl_model = load_models()

# 1. Title & Simple KPIs
st.title("📊 Customer Churn Dashboard")

c1, c2, c3 = st.columns(3)
c1.metric("Total Customers", f"{len(df):,}")
c2.metric("Churn Rate", f"{(df['Churn'] == 'Yes').mean() * 100:.1f}%")
c3.metric("Avg Monthly Bill", f"₹{df['MonthlyCharges'].mean():,.2f}")

# 2. One Clean Chart
st.plotly_chart(
    px.histogram(df, x="Contract", color="Churn", barmode="group", title="Churn by Contract Type"),
    use_container_width=True
)

st.divider()

# 3. Simple Churn & Feedback Predictor
st.subheader("🔮 Check Customer Churn Risk")

col1, col2, col3 = st.columns(3)
tenure = col1.slider("Tenure (Months)", 0, 72, 12)
contract = col2.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
monthly = col3.number_input("Monthly Bill (₹)", 100.0, 10000.0, 500.0)

feedback = st.text_input("Customer Feedback (NLP)", "Internet speed is slow and bill is high.")

if st.button("Predict Churn", type="primary"):
    # Prepare input with default values for remaining columns
    row = pd.DataFrame([{
        'gender': 1, 'SeniorCitizen': 0, 'Partner': 0, 'Dependents': 0,
        'tenure': tenure, 'PhoneService': 1, 'MultipleLines': 0,
        'InternetService': 1, 'OnlineSecurity': 0, 'OnlineBackup': 0,
        'DeviceProtection': 0, 'TechSupport': 0, 'StreamingTV': 0, 'StreamingMovies': 0,
        'Contract': {"Month-to-month": 0, "One year": 1, "Two year": 2}[contract],
        'PaperlessBilling': 1, 'PaymentMethod': 2,
        'MonthlyCharges': monthly,
        'TotalCharges': tenure * monthly
    }])

    scaled = scaler.transform(row)
    ml_risk = float(ml_model.predict_proba(scaled)[0][1])
    dl_risk = float(dl_model.predict(scaled, verbose=0)[0][0])
    nlp_risk = float(nlp_model.predict_proba(tfidf.transform([feedback]))[0][1])

    r1, r2, r3 = st.columns(3)
    r1.metric("ML Risk", f"{ml_risk*100:.1f}%")
    r2.metric("Deep Learning Risk", f"{dl_risk*100:.1f}%")
    r3.metric("NLP Feedback Risk", f"{nlp_risk*100:.1f}%")

    if (ml_risk + dl_risk) / 2 > 0.5:
        st.error("⚠️ High Risk Of Customer may Churn.")
    else:
        st.success("✅ Low Risk of Customer will likely To stay.")

