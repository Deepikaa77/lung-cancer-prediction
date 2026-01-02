from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model and scaler
model = joblib.load("knn_lung_cancer_model.pkl")
scaler = joblib.load("scaler.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        # Collect input data from form
        features = [
            int(request.form["gender"]),
            int(request.form["age"]),
            int(request.form["smoking"]),
            int(request.form["yellow_fingers"]),
            int(request.form["anxiety"]),
            int(request.form["peer_pressure"]),
            int(request.form["chronic_disease"]),
            int(request.form["fatigue"]),
            int(request.form["allergy"]),
            int(request.form["wheezing"]),
            int(request.form["alcohol"]),
            int(request.form["coughing"]),
            int(request.form["shortness_breath"]),
            int(request.form["swallowing"]),
            int(request.form["chest_pain"])
        ]

        features = np.array(features).reshape(1, -1)
        features = scaler.transform(features)

        result = model.predict(features)

        prediction = "Lung Cancer Detected" if result[0] == 1 else "No Lung Cancer"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)

