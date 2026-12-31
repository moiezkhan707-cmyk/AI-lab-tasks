from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# ==============================================================================
# Lab 11: Machine Learning - Data Splitting, Model Training and Evaluation
# Dataset: Same processed dataset from Lab 10 (Student_Performance_Cleaned.csv)
# Target: Performance Index (numeric -> Regression task)
# ==============================================================================

base_dir = Path(__file__).parent
data_path = base_dir / "Student_Performance_Cleaned.csv"
model_path = base_dir / "student_performance_model.joblib"

# 1. Load the cleaned dataset from Lab 10
df = pd.read_csv(data_path)

# 2. Separate input features (X) and prediction target (y)
target_col = "Performance Index"
X = df.drop(columns=[target_col])
y = df[target_col]

print("=== 1. DATASET & TARGET ===")
print(f"Dataset shape  : {df.shape}")
print(f"Features (X)   : {list(X.columns)}")
print(f"Target (y)     : {target_col} (dtype: {y.dtype} -> Regression Task)")

# 3. 80/20 Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n=== 2. TRAIN-TEST SPLIT (80/20) ===")
print(f"X_train shape  : {X_train.shape}")
print(f"X_test shape   : {X_test.shape}")
print(f"y_train shape  : {y_train.shape}")
print(f"y_test shape   : {y_test.shape}")

# 4. Choose and Train Model (Linear Regression for numeric target)
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Predict on the held-out test set
y_pred = model.predict(X_test)

# 6. Evaluate Model using Regression Metrics (MAE, RMSE, R-squared)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n=== 3. MODEL EVALUATION (HELD-OUT TEST SET) ===")
print(f"Model Used     : Linear Regression")
print(f"MAE            : {mae:.4f}")
print(f"RMSE           : {rmse:.4f}")
print(f"R-squared (R2) : {r2:.4f}")

# Compare first 5 actual vs predicted values
print("\n=== 4. SAMPLE PREDICTIONS (ACTUAL vs PREDICTED) ===")
comparison = pd.DataFrame({
    "Actual": y_test.iloc[:5].values,
    "Predicted": np.round(y_pred[:5], 2)
})
print(comparison.to_string(index=False))

# 7. Save the trained model using joblib
joblib.dump(model, model_path)
print(f"\n=== 5. MODEL SAVED ===")
print(f"Saved model to : {model_path.name}")

# 8. Verify loading the saved model and making a prediction
loaded_model = joblib.load(model_path)
sample_input = X_test.iloc[[0]]
sample_pred = loaded_model.predict(sample_input)[0]
print(f"Verification   : Reloaded model predicted {sample_pred:.2f} (Actual: {y_test.iloc[0]})")
