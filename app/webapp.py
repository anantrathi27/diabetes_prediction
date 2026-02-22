import streamlit as st
import numpy as np
import joblib

# --- Advanced Styling: large attribute text & spinner button fix ---
st.markdown("""
<style>
html, body, [class*="css"]  {
    font-family: 'Roboto', sans-serif;
}
.stApp { background: #25475e !important; }
.form-card {
    background: rgba(255,255,255,0.96);
    border-radius: 18px !important;
    padding: 2em 2.5em 1em 2.5em;
    margin: 0 auto 2em auto;
    box-shadow: 0 8px 24px #8bc0d944;
    border: 1.5px solid #bae6f5;
}
/* INCREASE LABEL FONT SIZE + LIGHT COLOR + BOLD */
.stNumberInput label, label, .css-1cpxqw2, .css-1y4p8pa {
    color: #f6f2fa !important;
    font-weight: 700;
    font-size: 1.22em !important;
    margin-bottom: 0.3em;
    letter-spacing: 0.01em;
}
/* ENLARGE input, make the box wide/rounded, match spinner height to box */
.stNumberInput input {
    padding: 12px 20px !important;
    font-size: 1.19em !important;
    background: #23272f12;
    border-radius: 12px !important;
    min-height: 48px;
    height: 48px !important;
}
/* Style for the -/+ buttons (spinners) */
.st-egb8qb {
    min-width: 44px !important;
    min-height: 48px !important;
    height: 48px !important;
    font-size: 1.21em !important;
    background: #2670e3;
    border-radius: 10px !important;
    color: #fff !important;
    margin: 0 6px !important;
    box-shadow: 0 2px 4px #01284926;
}
.st-egb8qb:hover {
    filter: brightness(1.17);
    background: #3bd2fc;
}

.custom-predict-card {
    margin: 2em auto 1em auto;
    text-align: center;
    max-width: 570px;
    border-radius: 15px;
    background: rgba(255,255,255,0.93);
    padding: 1.25em 1.5em 1em 1.5em;
    box-shadow: 0 6px 24px #9eddea5a;
}
hr {border-top: 1.5px solid #0096b5;}
footer, .css-12oz5g7 { background: transparent !important; }
</style>
""", unsafe_allow_html=True)

# --- Model Loading ---
model = joblib.load("models/diabetes_model.pkl")
scaler = joblib.load("models/scaler.pkl")
st.image("app/image.jpg", ...)
st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺", layout="centered")

def reset_form():
    for k in ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", 
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]:
        st.session_state[k] = 0

# --- Top Image ---
st.image("image.jpg", use_container_width=True)

# --- Title & Description ---
st.markdown("""
    <h1 style='text-align: center; margin-top:-0.15em; color:#ecf0f6; text-shadow:1px 1px 7px #25475e;'>🩺 Diabetes Prediction WEBSITE</h1>
    <h4 style='text-align: center; color: #f9c784; font-weight: 500; margin-bottom:2.2em;'>Enter your medical data below to instantly estimate your diabetes risk</h4>
""", unsafe_allow_html=True)

with st.container():
    st.markdown('<div class="form-card">', unsafe_allow_html=True)
    with st.form("diabetes_form"):
        col1, col2 = st.columns([1,1])

        Pregnancies = col1.number_input("Pregnancies", min_value=0, max_value=20, step=1, format="%d", key="Pregnancies")
        Glucose = col1.number_input("Glucose (mg/dL)", min_value=0, max_value=200, step=1, format="%d", key="Glucose")
        BloodPressure = col1.number_input("Blood Pressure (mm Hg)", min_value=0, max_value=140, step=1, format="%d", key="BloodPressure")
        SkinThickness = col1.number_input("Skin Thickness (mm)", min_value=0, max_value=99, step=1, format="%d", key="SkinThickness")
        Age = col1.number_input("Age (years)", min_value=0, max_value=100, step=1, format="%d", key="Age")
        Insulin = col2.number_input("Insulin (mu U/ml)", min_value=0, max_value=800, step=1, format="%d", key="Insulin")
        BMI = col2.number_input("BMI", min_value=0.0, max_value=70.0, step=0.1, format="%.1f", key="BMI")
        DiabetesPedigreeFunction = col2.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=2.5, step=0.01, format="%.2f", key="DiabetesPedigreeFunction")

        col_predict, col_reset = st.columns([2, 1])
        submitted = col_predict.form_submit_button("🚑 Predict Diabetes Risk")
        reset = col_reset.form_submit_button("🔄 Reset", on_click=reset_form)
    st.markdown('</div>', unsafe_allow_html=True)

if submitted:
    BMI_Age = BMI * Age / 100
    Glucose_BMI = Glucose * BMI / 100

    feature_vector = np.array([[Pregnancies, Glucose, BloodPressure, SkinThickness,
                               Insulin, BMI, DiabetesPedigreeFunction, Age,
                               BMI_Age, Glucose_BMI]])
    features_scaled = scaler.transform(feature_vector)
    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0][1]

    st.markdown('<div class="custom-predict-card">', unsafe_allow_html=True)
    result_color = "#c10020" if prediction == 1 else "#087e08"
    result_icon = "🚨" if prediction == 1 else "✅"
    result_text = "High chance of diabetes" if prediction == 1 else "Low chance of diabetes"
    st.markdown(
        f"<h2 style='color:{result_color};'>{result_icon} {result_text}</h2>", unsafe_allow_html=True)
    st.markdown(
        f"<h4 style='color:{result_color};margin-top:-0.8em;'>Predicted chance: {probability:.2%}</h4>", unsafe_allow_html=True)
    if probability < 0.25:
        st.info("Your predicted risk is low. Keep up healthy habits! 🥗🏃‍♂️")
    elif probability < 0.55:
        st.warning("Your predicted risk is moderate. Regular check-ups and a healthy lifestyle are advised.")
    else:
        st.error("Your risk is high. Please consult your doctor for professional medical advice.")
    st.markdown("""
    <hr><div style="color: #034155; background: rgba(255,255,255,0.8); font-size:15px; border-radius:10px; padding:8px;">
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("""
    <br>
    <div style="text-align: center; color: #ecf0f6; background: rgba(44,58,74,0.98); border-radius:10px; padding:10px; margin-bottom:0.2em;"
    </div>
""", unsafe_allow_html=True)
