
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

MODEL_PATH = Path("models/stresssense_model.pkl")
OUTPUT_DIR = Path("models")
OUTPUT_DIR.mkdir(exist_ok=True)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Trained model not found. Run train_model.py first."
    )

# Load the trained model artifact
artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
model_name = artifact["model_name"]

if model_name != "Logistic Regression":
    raise ValueError(
        "This initial explanation script is designed for Logistic "
        "Regression. The saved model is: " + model_name
    )

# Access the trained Logistic Regression classifier
classifier = model.named_steps["classifier"]
preprocessor = model.named_steps["preprocessor"]

feature_names = preprocessor.get_feature_names_out()
class_labels = classifier.classes_

# Extract coefficients for each class
coefficient_table = pd.DataFrame(
    classifier.coef_,
    columns=feature_names,
    index=class_labels
)

# Save all coefficients for further inspection
csv_path = OUTPUT_DIR / "xai_feature_coefficients.csv"
coefficient_table.to_csv(csv_path)

print("\nStressSense: Explainable AI")
print("=" * 60)
print("Model:", model_name)
print("\nInterpretation:")
print(
    "Positive coefficients increase the model's score for a class; "
    "negative coefficients decrease it, holding other encoded "
    "features constant."
)

# Display the strongest positive and negative coefficients per class
for label in class_labels:
    print(f"\nClass: {label}")

    class_coefficients = coefficient_table.loc[label].sort_values()

    print("\nFeatures most negatively associated with this class score:")
    print(class_coefficients.head(8).round(3).to_string())

    print("\nFeatures most positively associated with this class score:")
    print(class_coefficients.tail(8).sort_values(
        ascending=False
    ).round(3).to_string())

# Plot coefficient values for each class
for label in class_labels:
    sorted_coefficients = coefficient_table.loc[label].sort_values()
    selected = pd.concat([
        sorted_coefficients.head(7),
        sorted_coefficients.tail(7)
    ]).drop_duplicates()

    # Remove preprocessing prefixes to make labels easier to read
    selected.index = [
        name.replace("numeric__", "").replace("categorical__", "")
        for name in selected.index
    ]

    plt.figure(figsize=(10, 6))
    selected.sort_values().plot(kind="barh")
    plt.axvline(0, linewidth=1)
    plt.title(f"StressSense XAI: Logistic Regression — {label}")
    plt.xlabel("Model coefficient")
    plt.ylabel("Input feature")
    plt.tight_layout()

    image_path = OUTPUT_DIR / f"xai_coefficients_{label.lower()}.png"
    plt.savefig(image_path, dpi=150)
    plt.close()

    print("\nSaved chart:", image_path.resolve())

print("\nSaved coefficient table:", csv_path.resolve())
print(
    "\nImportant: these explanations describe model behavior on "
    "synthetic data. They do not establish causes of real-world stress."
)
