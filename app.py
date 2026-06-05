from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        features = pd.DataFrame([{
            "Pregnancies": data["Pregnancies"],
            "Glucose": data["Glucose"],
            "BloodPressure": data["BloodPressure"],
            "SkinThickness": data["SkinThickness"],
            "Insulin": data["Insulin"],
            "BMI": data["BMI"],
            "DiabetesPedigreeFunction": data["DiabetesPedigreeFunction"],
            "Age": data["Age"]
        }])

        prediction = int(model.predict(features)[0])

        probability = float(
            model.predict_proba(features)[0][1]
        )

        return jsonify({
            "prediction": prediction,
            "risk_probability": round(probability, 4),
            "risk_level":
                "High Risk"
                if prediction == 1
                else "Low Risk"
        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        })


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )