from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, render_template_string, request

# ==============================================================================
# Lab 12: Machine Learning Application - Flask Single-Page Web App
# Uses the saved Linear Regression model from Lab 11
# Model file: student_performance_model.joblib
# Target: Performance Index (Regression)
# ==============================================================================

app = Flask(__name__)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "student_performance_model.joblib"

# Load the saved model ONCE when the server starts
model = joblib.load(MODEL_PATH)

# Exact feature order expected by the trained model
FEATURE_COLUMNS = [
    "Hours Studied",
    "Previous Scores",
    "Extracurricular Activities",
    "Sleep Hours",
    "Sample Question Papers Practiced",
]

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Student Performance Predictor - Lab 12</title>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background-color: #f4f6f9;
            margin: 0;
            padding: 30px 15px;
            color: #1f2937;
        }
        .container {
            max-width: 520px;
            margin: 0 auto;
            background: #ffffff;
            padding: 28px 32px;
            border-radius: 10px;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.08);
        }
        h1 {
            margin-top: 0;
            font-size: 22px;
            color: #1b365d;
            text-align: center;
        }
        p.subtitle {
            font-size: 13px;
            color: #555;
            text-align: center;
            margin-bottom: 22px;
        }
        label {
            display: block;
            font-weight: 600;
            font-size: 14px;
            margin-bottom: 5px;
            margin-top: 14px;
        }
        input, select {
            width: 100%;
            padding: 9px 11px;
            font-size: 14px;
            border: 1px solid #cbd5e1;
            border-radius: 6px;
            box-sizing: border-box;
        }
        input:focus, select:focus {
            outline: none;
            border-color: #2563eb;
        }
        button {
            width: 100%;
            margin-top: 22px;
            padding: 11px;
            background-color: #1b365d;
            color: #ffffff;
            font-size: 15px;
            font-weight: 600;
            border: none;
            border-radius: 6px;
            cursor: pointer;
        }
        button:hover {
            background-color: #274c82;
        }
        .result-box {
            margin-top: 20px;
            padding: 14px 16px;
            border-radius: 6px;
            background-color: #ecfdf5;
            border: 1px solid #10b981;
            color: #065f46;
            text-align: center;
        }
        .result-box strong {
            font-size: 20px;
            display: block;
            margin-top: 4px;
        }
        .error-box {
            margin-top: 20px;
            padding: 12px 15px;
            border-radius: 6px;
            background-color: #fef2f2;
            border: 1px solid #ef4444;
            color: #991b1b;
            font-size: 14px;
        }
        .note {
            margin-top: 18px;
            font-size: 12px;
            color: #6b7280;
            text-align: center;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>Student Performance Predictor</h1>
        <p class="subtitle">Lab 12 &mdash; Flask Web App using Lab 11 Linear Regression Model</p>

        <form method="POST" action="/">
            <label for="hours_studied">Hours Studied (1 - 12)</label>
            <input type="text" id="hours_studied" name="hours_studied" placeholder="e.g. 7"
                   value="{{ form_data.get('hours_studied', '') }}" required>

            <label for="previous_scores">Previous Scores (0 - 100)</label>
            <input type="text" id="previous_scores" name="previous_scores" placeholder="e.g. 85"
                   value="{{ form_data.get('previous_scores', '') }}" required>

            <label for="extracurricular">Extracurricular Activities</label>
            <select id="extracurricular" name="extracurricular" required>
                <option value="1" {% if form_data.get('extracurricular') == '1' %}selected{% endif %}>Yes (1)</option>
                <option value="0" {% if form_data.get('extracurricular') == '0' %}selected{% endif %}>No (0)</option>
            </select>

            <label for="sleep_hours">Sleep Hours (1 - 12)</label>
            <input type="text" id="sleep_hours" name="sleep_hours" placeholder="e.g. 7"
                   value="{{ form_data.get('sleep_hours', '') }}" required>

            <label for="sample_papers">Sample Question Papers Practiced (0 - 20)</label>
            <input type="text" id="sample_papers" name="sample_papers" placeholder="e.g. 5"
                   value="{{ form_data.get('sample_papers', '') }}" required>

            <button type="submit">Predict Performance Index</button>
        </form>

        {% if prediction is not none %}
            <div class="result-box">
                Estimated Performance Index
                <strong>{{ prediction }}</strong>
            </div>
        {% endif %}

        {% if error %}
            <div class="error-box">
                <strong>Input Error:</strong> {{ error }}
            </div>
        {% endif %}

        <p class="note">
            Note: Predictions are statistical model estimates generated by a Linear Regression model,
            not guaranteed academic outcomes.
        </p>
    </div>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error = None
    form_data = {}

    if request.method == "POST":
        form_data = request.form.to_dict()
        try:
            # Parse and validate numeric inputs
            hours_studied = float(request.form.get("hours_studied", "").strip())
            previous_scores = float(request.form.get("previous_scores", "").strip())
            extracurricular = int(request.form.get("extracurricular", "").strip())
            sleep_hours = float(request.form.get("sleep_hours", "").strip())
            sample_papers = float(request.form.get("sample_papers", "").strip())

            # Range validation checks
            if not (0 <= hours_studied <= 24):
                raise ValueError("Hours Studied must be between 0 and 24.")
            if not (0 <= previous_scores <= 100):
                raise ValueError("Previous Scores must be between 0 and 100.")
            if extracurricular not in (0, 1):
                raise ValueError("Extracurricular Activities must be Yes (1) or No (0).")
            if not (0 <= sleep_hours <= 24):
                raise ValueError("Sleep Hours must be between 0 and 24.")
            if not (0 <= sample_papers <= 50):
                raise ValueError("Sample Question Papers Practiced must be between 0 and 50.")

            # Build single-row DataFrame matching exact training feature order
            input_df = pd.DataFrame(
                [[
                    hours_studied,
                    previous_scores,
                    extracurricular,
                    sleep_hours,
                    sample_papers,
                ]],
                columns=FEATURE_COLUMNS,
            )

            # Predict using the loaded model
            pred_value = model.predict(input_df)[0]
            prediction = f"{pred_value:.2f}"

        except ValueError as e:
            error = str(e) if str(e) else "Please enter valid numeric values in all fields."
        except Exception:
            error = "Could not generate a prediction. Please check your inputs and try again."

    return render_template_string(
        HTML_TEMPLATE,
        prediction=prediction,
        error=error,
        form_data=form_data,
    )


if __name__ == "__main__":
    app.run(debug=True)
