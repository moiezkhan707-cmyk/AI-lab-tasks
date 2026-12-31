import pandas as pd

# Load the Kaggle Student Performance dataset (downloaded CSV)
# Source: https://www.kaggle.com/datasets/nikhil7280/student-performance-multiple-linear-regression
# File name: Student_Performance.csv

df = pd.read_csv("Student_Performance.csv")

print("=== First 5 Rows: df.head() ===")
print(df.head())

print("\n=== Last 5 Rows: df.tail() ===")
print(df.tail())

print("\n=== Dataset Shape (Rows, Columns) ===")
print(df.shape)

print("\n=== Column Names ===")
print(list(df.columns))

print("\n=== Prediction Target & Candidate Features ===")
target_column = "Performance Index"
feature_columns = [col for col in df.columns if col != target_column]

print(f"Selected Target (y) : {target_column}")
print(f"Input Features (X)  : {feature_columns}")

print("\n=== Basic Sanity Check (Missing Values) ===")
print(df.isnull().sum())
