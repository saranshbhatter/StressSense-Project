

import pandas as pd

# Load dataset
data = pd.read_csv("data/stressData.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)

# Select numerical columns
numeric_data = data.select_dtypes(include=["int64", "float64"])

# Remove Stress_Score because we already know it directly relates
# to Stress_Level
if "Stress_Score" in numeric_data.columns:
    numeric_data = numeric_data.drop(columns=["Stress_Score"])

# Convert Stress_Level to numbers
stress_mapping = {
    "Low": 0,
    "Medium": 1,
    "High": 2
}

data["Stress_Level_Number"] = data["Stress_Level"].map(stress_mapping)

# Add target to numerical data
numeric_data["Stress_Level"] = data["Stress_Level_Number"]

# Calculate correlations
correlations = numeric_data.corr()["Stress_Level"].drop(
    "Stress_Level"
)

# Sort by absolute strength
correlations = correlations.reindex(
    correlations.abs().sort_values(ascending=False).index
)

print("\n" + "=" * 60)
print("FEATURE CORRELATION WITH STRESS LEVEL")
print("=" * 60)

for feature, correlation in correlations.items():
    print(f"{feature}: {correlation:.4f}")