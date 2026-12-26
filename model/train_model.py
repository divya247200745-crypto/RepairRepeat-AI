
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# STEP 1: Load cleaned dataset

data = pd.read_csv(
    "dataset/cleaned_repair_data.csv"
)

print("Dataset loaded successfully!")
print("Total records:", len(data))

# STEP 2: Separate input and output

X = data.drop(columns=["recurrence"])

y = data["recurrence"]

# STEP 3: Define feature columns

categorical_features = ["failure_type"]

numeric_features = [
    "machine_age",
    "previous_repairs",
    "days_since_last_repair",
    "failure_frequency",
    "same_component_replaced",
    "repair_duration",
    "maintenance_quality"
]

# STEP 4: Convert categorical data

preprocessor = ColumnTransformer(
    transformers=[
        (
            "category",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numbers",
            "passthrough",
            numeric_features
        )
    ]
)

# STEP 5: Create Random Forest model

model = Pipeline([
    ("preprocessor", preprocessor),
    (
        "classifier",
        RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced"
        )
    )
])

# STEP 6: Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# STEP 7: Train the model

print("\nTraining Random Forest Model...")

model.fit(X_train, y_train)

print("Model training completed!")

# STEP 8: Make predictions

predictions = model.predict(X_test)

# STEP 9: Evaluate the model

print("\nMODEL EVALUATION")

print("Accuracy:",
      accuracy_score(y_test, predictions))

print("Precision:",
      precision_score(
          y_test, predictions, zero_division=0
      ))

print("Recall:",
      recall_score(
          y_test, predictions, zero_division=0
      ))

print("F1 Score:",
      f1_score(
          y_test, predictions, zero_division=0
      ))

print("\nClassification Report:")

print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("\nConfusion Matrix:")

print(confusion_matrix(y_test, predictions))

# STEP 10: Save trained model

joblib.dump(
    model,
    "model/recurrence_model.pkl"
)

print("\nTrained model saved successfully!")
print("File: model/recurrence_model.pkl")