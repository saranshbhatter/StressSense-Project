import pandas as pd

# Load dataset
data = pd.read_csv("data/stressData.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)

# ---------------------------------------------------------
# 1. Check numerical features
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("AVERAGE NUMERICAL VALUES BY STRESS LEVEL")
print("=" * 60)

numerical_columns = data.select_dtypes(
    exclude=["object"]
).columns.tolist()

# Remove Stress_Score if it exists
if "Stress_Score" in numerical_columns:
    numerical_columns.remove("Stress_Score")

for column in numerical_columns:

    print("\n", column)

    result = data.groupby("Stress_Level")[column].mean()

    print(result)


# ---------------------------------------------------------
# 2. Check categorical features
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("CATEGORICAL FEATURE DISTRIBUTION")
print("=" * 60)

categorical_columns = data.select_dtypes(
    include=["object"]
).columns.tolist()

# Remove target
if "Stress_Level" in categorical_columns:
    categorical_columns.remove("Stress_Level")

for column in categorical_columns:

    print("\n" + "-" * 50)
    print(column)
    print("-" * 50)

    table = pd.crosstab(
        data[column],
        data["Stress_Level"],
        normalize="index"
    ) * 100

    print(table.round(2))


# ---------------------------------------------------------
# 3. Check target distribution
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("STRESS LEVEL DISTRIBUTION")
print("=" * 60)

print(data["Stress_Level"].value_counts())

print("\nPercentage:")
print(
    (data["Stress_Level"].value_counts(normalize=True) * 100)
    .round(2)
)