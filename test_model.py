import joblib
import pandas as pd

# Load artifacts
model = joblib.load("titanic_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_order = joblib.load("feature_order.pkl")

# Create raw input (human-friendly)
sample = pd.DataFrame([{
    "Age": 22,
    "Fare": 7.25,
    "Sex": 0,        # male
    "Pclass": 3,
    "SibSp": 0,
    "Parch": 0,
    "Embarked_Q": 0,
    "Embarked_S": 1
}])

# Reorder columns EXACTLY as training
sample = sample[feature_order]

# Scale numeric columns
sample[["Age", "Fare"]] = scaler.transform(sample[["Age", "Fare"]])

# Predict
prediction = model.predict(sample)

print("Prediction:", prediction)
