from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "best_titanic_pipeline.joblib"

# Load the complete saved pipeline ONCE when the server starts
pipeline = joblib.load(MODEL_PATH)

FEATURE_COLUMNS = ["Pclass", "Age", "SibSp", "Parch", "Fare", "Sex", "Embarked"]

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Titanic Survival Predictor - Lab 13</title>
    <style>
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #f4f6f9; margin: 0; padding: 30px 15px; color: #1f2937; }
        .container { max-width: 540px; margin: 0 auto; background: #ffffff; padding: 28px 32px; border-radius: 10px; box-shadow: 0 4px 16px rgba(0, 0, 0, 0.08); }
        h1 { margin-top: 0; font-size: 22px; color: #1b365d; text-align: center; }
        p.subtitle { font-size: 13px; color: #555; text-align: center; margin-bottom: 22px; }
        label { display: block; font-weight: 600; font-size: 14px; margin-bottom: 5px; margin-top: 13px; }
        input, select { width: 100%; padding: 9px 11px; font-size: 14px; border: 1px solid #cbd5e1; border-radius: 6px; box-sizing: border-box; }
        button { width: 100%; margin-top: 22px; padding: 11px; background-color: #1b365d; color: #ffffff; font-size: 15px; font-weight: 600; border: none; border-radius: 6px; cursor: pointer; }
        button:hover { background-color: #274c82; }
        .result-survived { margin-top: 20px; padding: 14px 16px; border-radius: 6px; background-color: #ecfdf5; border: 1px solid #10b981; color: #065f46; text-align: center; }
        .result-not-survived { margin-top: 20px; padding: 14px 16px; border-radius: 6px; background-color: #fef3c7; border: 1px solid #f59e0b; color: #92400e; text-align: center; }
        .result-survived strong, .result-not-survived strong { font-size: 19px; display: block; margin-top: 4px; }
        .error-box { margin-top: 20px; padding: 12px 15px; border-radius: 6px; background-color: #fef2f2; border: 1px solid #ef4444; color: #991b1b; font-size: 14px; }
        .note { margin-top: 18px; font-size: 12px; color: #6b7280; text-align: center; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Titanic Survival Predictor</h1>
        <p class="subtitle">Lab 13 &mdash; Flask Web App using Saved Best Classification Pipeline</p>
        <form method="POST" action="/">
            <label for="pclass">Passenger Class (Pclass)</label>
            <select id="pclass" name="pclass" required>
                <option value="1" {% if form_data.get('pclass') == '1' %}selected{% endif %}>1st Class</option>
                <option value="2" {% if form_data.get('pclass') == '2' %}selected{% endif %}>2nd Class</option>
                <option value="3" {% if form_data.get('pclass') == '3' %}selected{% endif %}>3rd Class</option>
            </select>

            <label for="sex">Sex</label>
            <select id="sex" name="sex" required>
                <option value="female" {% if form_data.get('sex') == 'female' %}selected{% endif %}>Female</option>
                <option value="male" {% if form_data.get('sex') == 'male' %}selected{% endif %}>Male</option>
            </select>

            <label for="age">Age (0 - 100)</label>
            <input type="text" id="age" name="age" placeholder="e.g. 28" value="{{ form_data.get('age', '') }}" required>

            <label for="sibsp">Siblings / Spouses Aboard (SibSp)</label>
            <input type="text" id="sibsp" name="sibsp" placeholder="e.g. 0" value="{{ form_data.get('sibsp', '') }}" required>

            <label for="parch">Parents / Children Aboard (Parch)</label>
            <input type="text" id="parch" name="parch" placeholder="e.g. 0" value="{{ form_data.get('parch', '') }}" required>

            <label for="fare">Ticket Fare (0 - 600)</label>
            <input type="text" id="fare" name="fare" placeholder="e.g. 50.0" value="{{ form_data.get('fare', '') }}" required>

            <label for="embarked">Port of Embarkation (Embarked)</label>
            <select id="embarked" name="embarked" required>
                <option value="S" {% if form_data.get('embarked') == 'S' %}selected{% endif %}>Southampton (S)</option>
                <option value="C" {% if form_data.get('embarked') == 'C' %}selected{% endif %}>Cherbourg (C)</option>
                <option value="Q" {% if form_data.get('embarked') == 'Q' %}selected{% endif %}>Queenstown (Q)</option>
            </select>

            <button type="submit">Predict Survival</button>
        </form>

        {% if prediction is not none %}
            {% if prediction == 1 %}
                <div class="result-survived">Estimated Outcome<strong>Survived (1)</strong></div>
            {% else %}
                <div class="result-not-survived">Estimated Outcome<strong>Did Not Survive (0)</strong></div>
            {% endif %}
        {% endif %}

        {% if error %}
            <div class="error-box"><strong>Input Error:</strong> {{ error }}</div>
        {% endif %}

        <p class="note">Note: Predictions are historical machine-learning estimates based on Titanic passenger data, not certain outcomes about any real person.</p>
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
            pclass = int(request.form.get("pclass", "").strip())
            sex = request.form.get("sex", "").strip().lower()
            age = float(request.form.get("age", "").strip())
            sibsp = int(request.form.get("sibsp", "").strip())
            parch = int(request.form.get("parch", "").strip())
            fare = float(request.form.get("fare", "").strip())
            embarked = request.form.get("embarked", "").strip().upper()

            if pclass not in (1, 2, 3): raise ValueError("Passenger Class must be 1, 2, or 3.")
            if sex not in ("male", "female"): raise ValueError("Sex must be 'male' or 'female'.")
            if not (0 <= age <= 100): raise ValueError("Age must be between 0 and 100.")
            if not (0 <= sibsp <= 15): raise ValueError("SibSp must be between 0 and 15.")
            if not (0 <= parch <= 15): raise ValueError("Parch must be between 0 and 15.")
            if not (0 <= fare <= 600): raise ValueError("Fare must be between 0 and 600.")
            if embarked not in ("S", "C", "Q"): raise ValueError("Embarked must be S, C, or Q.")

            input_df = pd.DataFrame([[pclass, age, sibsp, parch, fare, sex, embarked]], columns=FEATURE_COLUMNS)
            prediction = int(pipeline.predict(input_df)[0])
        except ValueError as e:
            error = str(e) if str(e) else "Please enter valid values in all fields."
        except Exception:
            error = "Could not generate a prediction. Please check your inputs and try again."
    return render_template_string(HTML_TEMPLATE, prediction=prediction, error=error, form_data=form_data)

if __name__ == "__main__":
    app.run(debug=True)