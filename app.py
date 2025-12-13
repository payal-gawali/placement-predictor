from flask import Flask, render_template, request, jsonify
import numpy as np
import joblib

app = Flask(__name__)

# Load model directly (your file contains only the model)
model = joblib.load("model/placement_model.joblib")

# Features used during training (must match EXACT order)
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


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Extract values from HTML form
        data = [
            float(request.form.get("CGPA")),
            float(request.form.get("Internships")),
            float(request.form.get("Projects")),
            float(request.form.get("Workshops")),
            float(request.form.get("AptitudeTestScore")),
            float(request.form.get("SoftSkillsRating")),
            float(request.form.get("SSC_Marks")),
            float(request.form.get("HSC_Marks"))
        ]

        final_input = np.array(data).reshape(1, -1)
        prediction = model.predict(final_input)[0]

        result = "Placed 😄" if prediction == 1 else "Not Placed 😞"

        return render_template("index.html", prediction_text=f"Predicted Result: {result}")

    except Exception as e:
        return f"Error: {e}"


@app.route("/predict_api", methods=["POST"])
def predict_api():
    """
    POSTMAN endpoint:
    URL: http://127.0.0.1:5000/predict_api
    Body (JSON):
    {
        "CGPA": 8.2,
        "Internships": 1,
        "Projects": 2,
        "Workshops": 3,
        "AptitudeTestScore": 78,
        "SoftSkillsRating": 3,
        "SSC_Marks": 88,
        "HSC_Marks": 75
    }
    """

    data = request.json

    try:
        values = [float(data[f]) for f in FEATURES]
        final_input = np.array(values).reshape(1, -1)
        prediction = model.predict(final_input)[0]

        return jsonify({
            "prediction": int(prediction),
            "result": "Placed" if prediction == 1 else "Not Placed"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

import os

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))


