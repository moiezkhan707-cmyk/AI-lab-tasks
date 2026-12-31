from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# ==============================================================================
# Lab 10: Machine Learning - Data Exploration (EDA) and Pre-Processing
# Dataset: Same as Lab 9 (Student_Performance.csv)
# Target: Performance Index
# ==============================================================================

# Load raw dataset (using Path so it works whether run from root or Lab10 folder)
base_dir = Path(__file__).parent
raw_csv = base_dir / "Student_Performance.csv"
processed_csv = base_dir / "Student_Performance_Cleaned.csv"
plot_path = base_dir / "eda_performance_distribution.png"

df = pd.read_csv(raw_csv)

# ------------------------------------------------------------------------------
# PART 1: EXPLORATORY DATA ANALYSIS (EDA)
# ------------------------------------------------------------------------------
print("=== 1. DATASET SHAPE & COLUMNS ===")
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

print("\n=== 2. DATAFRAME INFO (df.info()) ===")
df.info()

print("\n=== 3. DESCRIPTIVE STATISTICS (df.describe()) ===")
print(df.describe())

print("\n=== 4. CATEGORICAL VALUE COUNTS ===")
print(df["Extracurricular Activities"].value_counts())

print("\n=== 5. MISSING VALUES & DUPLICATES CHECK ===")
print("Missing values per column:")
print(df.isnull().sum())
dup_count = df.duplicated().sum()
print(f"\nExact duplicate rows found: {dup_count}")

# ------------------------------------------------------------------------------
# PART 2: VISUALIZATION (AT LEAST ONE SUITABLE PLOT)
# ------------------------------------------------------------------------------
plt.figure(figsize=(8, 5))
plt.hist(df["Performance Index"], bins=20, color="#2E86AB", edgecolor="black", alpha=0.85)
plt.title("Distribution of Student Performance Index")
plt.xlabel("Performance Index")
plt.ylabel("Number of Students")
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(plot_path, dpi=150)
print(f"\nSaved EDA plot to: {plot_path.name}")
plt.close()

# ------------------------------------------------------------------------------
# PART 3: PRE-PROCESSING (ON A CLEANED COPY — RAW FILE UNCHANGED)
# ------------------------------------------------------------------------------
df_clean = df.copy()
rows_before = len(df_clean)

# 1. Remove exact duplicate rows (if present)
df_clean = df_clean.drop_duplicates().reset_index(drop=True)
rows_after_dups = len(df_clean)

# 2. Handle missing values (median for numeric, mode for categorical)
for col in df_clean.columns:
    if df_clean[col].isnull().sum() > 0:
        if df_clean[col].dtype == "object":
            df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])
        else:
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())

# 3. Encode categorical column ('Yes' -> 1, 'No' -> 0) and ensure integer type
df_clean["Extracurricular Activities"] = (
    df_clean["Extracurricular Activities"]
    .str.strip()
    .map({"Yes": 1, "No": 0})
    .astype(int)
)

# 4. Correct obvious data type: Performance Index is stored as float (e.g., 91.0)
#    Convert to int if all values are whole numbers
if (df_clean["Performance Index"] % 1 == 0).all():
    df_clean["Performance Index"] = df_clean["Performance Index"].astype(int)

# 5. Feature / Target separation verification
target_col = "Performance Index"
X = df_clean.drop(columns=[target_col])
y = df_clean[target_col]

# Save cleaned dataset (keeping raw file separate and untouched)
df_clean.to_csv(processed_csv, index=False)

print("\n=== 6. PRE-PROCESSING SUMMARY ===")
print(f"Rows before cleaning        : {rows_before}")
print(f"Duplicate rows removed      : {rows_before - rows_after_dups}")
print(f"Rows after cleaning         : {len(df_clean)}")
print(f"Encoded column dtype        : {df_clean['Extracurricular Activities'].dtype}")
print(f"Target column dtype         : {df_clean['Performance Index'].dtype}")
print(f"Feature matrix X shape      : {X.shape}")
print(f"Target vector y shape       : {y.shape}")
print(f"Saved cleaned dataset to    : {processed_csv.name}")

print("\n=== FIRST 5 ROWS OF CLEANED DATA ===")
print(df_clean.head())
