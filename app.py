import streamlit as st
import pandas as pd
import joblib

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# ---------------- Custom CSS ----------------
st.markdown("""
<style>
.stApp {
    background-color: #0b1d2a;
    color: #ffffff;
}

h1, h2, h3 {
    color: #f0f8ff;
    text-align: center;
}

.stButton>button {
    background-color: #1f77b4;
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-size: 18px;
}

.stButton>button:hover {
    background-color: #145a86;
}

.stSlider, .stSelectbox, .stNumberInput {
    background-color: #102a43;
    border-radius: 10px;
    padding: 10px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- Load ML Artifacts ----------------
model = joblib.load("titanic_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_order = joblib.load("feature_order.pkl")

# ---------------- Title & Image ----------------
st.title("🚢 Titanic Survival Prediction")

st.image(
    "https://upload.wikimedia.org/wikipedia/commons/f/fd/RMS_Titanic_3.jpg",
    use_container_width=True
)

st.write("Enter passenger details to predict survival.")

# ---------------- Input Section ----------------
st.markdown("## Passenger Information")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 0, 80, 25)
    sex = st.selectbox("Sex", ["Male", "Female"])
    pclass = st.selectbox("Passenger Class", [1, 2, 3])

with col2:
    fare = st.number_input("Fare", min_value=0.0, value=10.0)
    sibsp = st.number_input("Siblings/Spouses aboard", min_value=0, value=0)
    parch = st.number_input("Parents/Children aboard", min_value=0, value=0)

embarked = st.selectbox(
    "Port of Embarkation",
    ["Southampton", "Cherbourg", "Queenstown"]
)

# ---------------- Encoding ----------------
sex_encoded = 1 if sex == "Female" else 0
embarked_Q = 1 if embarked == "Queenstown" else 0
embarked_S = 1 if embarked == "Southampton" else 0

# ---------------- Build Input Data ----------------
input_data = pd.DataFrame([{
    "Age": age,
    "Fare": fare,
    "Sex": sex_encoded,
    "Pclass": pclass,
    "SibSp": sibsp,
    "Parch": parch,
    "Embarked_Q": embarked_Q,
    "Embarked_S": embarked_S
}])

# Enforce correct feature order
input_data = input_data[feature_order]

# Scale numeric features
input_data[["Age", "Fare"]] = scaler.transform(input_data[["Age", "Fare"]])

# ---------------- Prediction ----------------
st.markdown("---")

if st.button("Predict Survival"):
    prob = model.predict_proba(input_data)[0][1]

    st.markdown("## Prediction Result")
    st.progress(int(prob * 100))
    st.write(f"**Survival Probability:** {prob:.2f}")

    if prob >= 0.5:
        st.success("This passenger is likely to SURVIVE")
    else:
        st.error("This passenger is NOT likely to survive")

# ---------------- Explanation Section ----------------
st.markdown("## How the model thinks")

st.write("""
- Female passengers generally had higher survival chances  
- Higher passenger class increased survival probability  
- Higher fare often indicates better location on ship  
- Age influenced survival, but not alone  
""")
