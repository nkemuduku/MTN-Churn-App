import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

# The deployed app uses the notebook's final pipeline artifact.
# The older random_forest_model.pkl is a legacy experiment artifact and is not used here.
MODEL_PATH = "model.pkl"
MODEL_INPUTS = [
    "Gender",
    "State",
    "MTN Device",
    "Subscription Plan",
    "Age",
    "AvgMonthlySpend",
    "Customer Tenure in months",
    "Data Usage",
]
NUMERIC_FIELDS = {
    "Age",
    "AvgMonthlySpend",
    "Customer Tenure in months",
    "Data Usage",
}
model = None
model_load_error = None


def load_model():
    global model, model_load_error
    if model is None and model_load_error is None:
        try:
            model = joblib.load(MODEL_PATH)
        except Exception as exc:
            model_load_error = str(exc)
    return model


@app.route("/")
def home():
    load_model()
    return render_template(
        "home.html",
        prediction_text=None,
        probability_text=None,
        form_values={},
        model_inputs=MODEL_INPUTS,
        model_error=model_load_error,
    )


def build_input_frame(source):
    row = {}
    for field in MODEL_INPUTS:
        raw_value = source.get(field, "")
        if isinstance(raw_value, str):
            raw_value = raw_value.strip()

        if raw_value in ("", None):
            raise ValueError(f"{field} is required.")

        if field in NUMERIC_FIELDS:
            row[field] = float(raw_value)
        else:
            row[field] = raw_value

    return pd.DataFrame([row])


@app.route("/predict", methods=["POST"])
def predict():
    try:
        current_model = load_model()
        if current_model is None:
            raise RuntimeError(
                model_load_error
                or "Model could not be loaded. Check your saved pipeline and dependencies."
            )

        features = build_input_frame(request.form)
        prediction = int(current_model.predict(features)[0])
        probability = float(current_model.predict_proba(features)[0][1])
        prediction_label = "Churn" if prediction == 1 else "No Churn"

        return render_template(
            "home.html",
            prediction_text=f"Prediction: {prediction_label}",
            probability_text=f"Churn Probability: {probability:.2%}",
            form_values=request.form.to_dict(),
            model_inputs=MODEL_INPUTS,
            model_error=model_load_error,
        )
    except Exception as exc:
        return render_template(
            "home.html",
            prediction_text=f"Error: {exc}",
            probability_text=None,
            form_values=request.form.to_dict(),
            model_inputs=MODEL_INPUTS,
            model_error=model_load_error,
        )


@app.route("/predict_api", methods=["POST"])
def predict_api():
    try:
        current_model = load_model()
        if current_model is None:
            raise RuntimeError(
                model_load_error
                or "Model could not be loaded. Check your saved pipeline and dependencies."
            )

        data = request.get_json() or {}
        features = build_input_frame(data)
        prediction = int(current_model.predict(features)[0])
        probability = float(current_model.predict_proba(features)[0][1])

        return jsonify(
            {
                "prediction": prediction,
                "prediction_label": "Churn" if prediction == 1 else "No Churn",
                "churn_probability": probability,
                "model_inputs": MODEL_INPUTS,
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc), "required_inputs": MODEL_INPUTS}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

