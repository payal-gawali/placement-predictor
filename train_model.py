# train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# Load dataset
df = pd.read_csv("dataset.csv")
print("Loaded dataset:", df.shape)

TARGET = "PlacementStatus"

df[TARGET] = df[TARGET].map({
    "Placed": 1,
    "NotPlaced": 0
})

FEATURES = [
    "CGPA",
    "Internships",
    "Projects",
    "Workshops/Certifications",
    "AptitudeTestScore",
    "SoftSkillsRating",
    "SSC_Marks",
    "HSC_Marks"
]

X = df[FEATURES].fillna(0)
y = df[TARGET].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

model = LogisticRegression(max_iter=300)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# --- SAVE ONLY MODEL ---
joblib.dump(model, "model/placement_model.joblib")
print("Model saved to model/placement_model.joblib")
