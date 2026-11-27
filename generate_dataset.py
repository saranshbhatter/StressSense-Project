
import numpy as np
import pandas as pd
from pathlib import Path

# Reproducible synthetic development dataset
rng = np.random.default_rng(42)
N = 1200

user_types = rng.choice(
    ["Student", "Employee", "Faculty", "Other Adult"],
    size=N,
    p=[0.35, 0.30, 0.15, 0.20]
)

# Generate realistic-looking demographic ranges for testing
age = []
for role in user_types:
    if role == "Student":
        age.append(rng.integers(18, 30))
    elif role == "Faculty":
        age.append(rng.integers(25, 62))
    elif role == "Employee":
        age.append(rng.integers(21, 61))
    else:
        age.append(rng.integers(18, 71))

age = np.array(age)

gender = rng.choice(
    ["Female", "Male", "Other", "Prefer not to say"],
    N,
    p=[0.48, 0.47, 0.02, 0.03]
)

# Lifestyle factors
sleep_hours = np.round(
    np.clip(rng.normal(6.8, 1.2, N), 3, 10), 1
)
exercise_sessions_per_week = rng.integers(0, 11, N)
screen_time_hours = np.round(
    np.clip(rng.normal(6.2, 2.3, N), 1, 15), 1
)
social_media_hours = np.round(
    np.clip(rng.normal(2.5, 1.4, N), 0, 8), 1
)

# Self-reported factors
anxiety_rating = rng.integers(1, 11, N)
social_support = rng.integers(1, 6, N)
peer_pressure = rng.integers(1, 6, N)
financial_stress = rng.integers(1, 6, N)
health_concern = rng.integers(1, 6, N)

# Role-related factors
study_work_hours = []
deadlines_or_exams = []
responsibility_load = []

for role in user_types:
    if role == "Student":
        hours = rng.normal(5.0, 2.0)
    elif role == "Employee":
        hours = rng.normal(8.0, 1.8)
    elif role == "Faculty":
        hours = rng.normal(7.0, 2.0)
    else:
        hours = rng.normal(5.0, 2.5)

    study_work_hours.append(round(float(np.clip(hours, 0, 14)), 1))
    deadlines_or_exams.append(int(rng.integers(0, 6)))
    responsibility_load.append(int(rng.integers(1, 6)))

study_work_hours = np.array(study_work_hours)
deadlines_or_exams = np.array(deadlines_or_exams)
responsibility_load = np.array(responsibility_load)

# Create a noisy synthetic score for demonstration only.
# These are NOT real survey-derived or clinically validated labels.
score = (
    0.65 * (7 - sleep_hours)
    + 0.18 * (screen_time_hours - 6)
    + 0.42 * (responsibility_load - 3)
    + 0.28 * (deadlines_or_exams - 2)
    + 0.50 * (anxiety_rating - 5.5)
    + 0.30 * (peer_pressure - 3)
    + 0.32 * (financial_stress - 3)
    + 0.24 * (health_concern - 3)
    - 0.48 * (social_support - 3)
    - 0.18 * (exercise_sessions_per_week - 3)
    + rng.normal(0, 1.65, N)
)

low_threshold, high_threshold = np.quantile(score, [1/3, 2/3])

stress_level = np.where(
    score < low_threshold,
    "Low",
    np.where(score < high_threshold, "Moderate", "High")
)

# Assemble the training dataset
df = pd.DataFrame({
    "user_type": user_types,
    "age": age,
    "gender": gender,
    "sleep_hours": sleep_hours,
    "exercise_sessions_per_week": exercise_sessions_per_week,
    "screen_time_hours": screen_time_hours,
    "social_media_hours": social_media_hours,
    "anxiety_rating": anxiety_rating,
    "social_support": social_support,
    "peer_pressure": peer_pressure,
    "financial_stress": financial_stress,
    "health_concern": health_concern,
    "study_work_hours": study_work_hours,
    "deadlines_or_exams_next_week": deadlines_or_exams,
    "responsibility_load": responsibility_load,
    "stress_level": stress_level
})

# Save without overwriting the old dataset
output_path = Path("data/stresssense_synthetic_dataset.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_path, index=False)

print("StressSense synthetic dataset created successfully!")
print("File:", output_path.resolve())
print("Dataset shape:", df.shape)
print("\nMissing values:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())
print("\nUser type distribution:")
print(df["user_type"].value_counts())
print("\nStress level distribution:")
print(df["stress_level"].value_counts())
print("\nFirst five records:")
print(df.head().to_string(index=False))

print(
    "\nIMPORTANT: This is synthetic development data, "
    "not real participant data or validated stress labels."
)
