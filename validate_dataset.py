import pandas as pd

df = pd.read_csv("data/stressData.csv")

print("\n========== DATASET VALIDATION ==========")

print("\n1. Dataset Shape:")
print(df.shape)

print("\n2. Column Names:")
print(df.columns.tolist())

print("\n3. Missing Values:")
print(df.isnull().sum())

print("\n4. Exact Duplicate Rows:")
print(df.duplicated().sum())

print("\n5. Stress Level Distribution:")
print(df["Stress_Level"].value_counts())

print("\n6. Data Types:")
print(df.dtypes)

print("\n7. Numerical Feature Summary:")
print(df.describe())

print("\n8. Categorical Feature Values:")
for column in df.select_dtypes(include="object").columns:
    print(f"\n{column}:")
    print(df[column].value_counts())

print("\n========== VALIDATION COMPLETE ==========")