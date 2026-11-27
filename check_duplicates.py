import pandas as pd

# Load dataset
data = pd.read_csv("data/stressData.csv")

print("Dataset shape:", data.shape)

# ---------------------------------------------------------
# 1. Exact duplicate rows
# ---------------------------------------------------------

duplicate_rows = data.duplicated().sum()

print("\n" + "=" * 60)
print("EXACT DUPLICATE ROWS")
print("=" * 60)

print("Number of duplicate rows:", duplicate_rows)

print(
    "Percentage of duplicate rows:",
    round((duplicate_rows / len(data)) * 100, 2),
    "%"
)


# ---------------------------------------------------------
# 2. Duplicate input records
# ---------------------------------------------------------

# Remove the target column
features = data.drop(columns=["Stress_Level"])

# Remove Stress_Score if it exists
if "Stress_Score" in features.columns:
    features = features.drop(columns=["Stress_Score"])

duplicate_features = features.duplicated().sum()

print("\n" + "=" * 60)
print("DUPLICATE INPUT RECORDS")
print("=" * 60)

print("Number of duplicate input records:", duplicate_features)

print(
    "Percentage:",
    round((duplicate_features / len(data)) * 100, 2),
    "%"
)


# ---------------------------------------------------------
# 3. Check whether duplicate inputs have different labels
# ---------------------------------------------------------

combined = data.copy()

if "Stress_Score" in combined.columns:
    combined = combined.drop(columns=["Stress_Score"])

grouped = combined.groupby(
    list(features.columns)
)["Stress_Level"].nunique()

conflicting_records = (grouped > 1).sum()

print("\n" + "=" * 60)
print("CONFLICTING DUPLICATE INPUTS")
print("=" * 60)

print(
    "Input combinations having different stress labels:",
    conflicting_records
)