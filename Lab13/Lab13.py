from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# ==============================================================================
# Lab 13: Revision of Machine Learning (Titanic Survival Classification)
# Dataset: Kaggle Titanic train.csv
# Source: https://www.kaggle.com/competitions/titanic/data
# Target: Survived (0 = Did not survive, 1 = Survived)
# ==============================================================================

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "train.csv"
MODEL_PATH = BASE_DIR / "best_titanic_pipeline.joblib"

# 1. Load dataset and inspect structure
df = pd.read_csv(DATA_PATH)

print("=== 1. FIRST 5 ROWS: df.head() ===")
print(df.head())

print("\n=== 2. LAST 5 ROWS: df.tail() ===")
print(df.tail())

print("\n=== 3. SHAPE & COLUMNS ===")
print(f"Shape   : {df.shape}")
print(f"Columns : {list(df.columns)}")

print("\n=== 4. DATA TYPES ===")
print(df.dtypes)

print("\n=== 5. MISSING VALUES COUNT ===")
print(df.isnull().sum())

print("\n=== 6. DUPLICATE ROWS ===")
print(f"Exact duplicate rows: {df.duplicated().sum()}")

# 2. Basic EDA: Target distribution & 2 feature relationships
print("\n=== 7. EDA: TARGET DISTRIBUTION (Survived) ===")
print(df["Survived"].value_counts())
print((df["Survived"].value_counts(normalize=True) * 100).round(2).astype(str) + "%")

print("\n=== 8. EDA: SURVIVAL RATE BY SEX ===")
print((df.groupby("Sex")["Survived"].mean() * 100).round(2).astype(str) + "%")

print("\n=== 9. EDA: SURVIVAL RATE BY PCLASS ===")
print((df.groupby("Pclass")["Survived"].mean() * 100).round(2).astype(str) + "%")

# 3. Feature / Target selection (excluding PassengerId, Name, Ticket, Cabin)
target_col = "Survived"
numeric_features = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
categorical_features = ["Sex", "Embarked"]
feature_cols = numeric_features + categorical_features

X = df[feature_cols].copy()
y = df[target_col].copy()

print("\n=== 10. SELECTED FEATURES & TARGET ===")
print(f"Target (y)   : {target_col}")
print(f"Features (X) : {feature_cols}")

# 4. Stratified 80/20 Train-Test Split (BEFORE fitting preprocessing to avoid data leakage)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\n=== 11. STRATIFIED TRAIN-TEST SPLIT (80/20) ===")
print(f"X_train shape: {X_train.shape} | y_train shape: {y_train.shape}")
print(f"X_test shape : {X_test.shape}  | y_test shape : {y_test.shape}")

# 5. Preprocessing Pipeline (fitted strictly on training data inside each model pipeline)
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features),
])

# 6. Define the 4 classification models with consistent preprocessing
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM (RBF Kernel)": SVC(kernel="rbf", C=1.0, random_state=42),
}

# 7. Train and evaluate all 4 models on the same stratified test split
results = []
trained_pipelines = {}

for name, clf in models.items():
    pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", clf),
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results.append({"Model": name, "Test Accuracy": acc, "Accuracy (%)": round(acc * 100, 2)})
    trained_pipelines[name] = pipe

results_df = pd.DataFrame(results).sort_values(by="Test Accuracy", ascending=False).reset_index(drop=True)

print("\n=== 12. MODEL COMPARISON TABLE (TEST SET ACCURACY) ===")
print(results_df.to_string(index=False))

best_model_name = results_df.iloc[0]["Model"]
best_accuracy = results_df.iloc[0]["Accuracy (%)"]
best_pipeline = trained_pipelines[best_model_name]

print(f"\nBest Model Selected : {best_model_name} ({best_accuracy}% test accuracy)")

print("\n=== 13. CLASSIFICATION REPORT FOR BEST MODEL ===")
best_preds = best_pipeline.predict(X_test)
print(classification_report(y_test, best_preds, target_names=["Did Not Survive (0)", "Survived (1)"]))

# 8. Save the complete best-performing pipeline (preprocessing + classifier)
joblib.dump(best_pipeline, MODEL_PATH)
print(f"=== 14. SAVED BEST PIPELINE ===")
print(f"Saved to: {MODEL_PATH.name}")

# Verify reload prediction
reloaded = joblib.load(MODEL_PATH)
sample_pred = reloaded.predict(X_test.iloc[[0]])[0]
# print(f"Reload check -> Predicted: {sample_pred} | Actual: {y_test.iloc[0]}")