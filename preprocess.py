
import pandas as pd

# Step 1: Load the dataset
data = pd.read_csv("dataset/repair_data.csv")

print("Original Dataset:")
print(data.head())

# Step 2: Display dataset information
print("\nDataset Information:")
print(data.info())

# Step 3: Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Step 4: Remove duplicate records
data = data.drop_duplicates()

# Step 5: Remove records without recurrence labels
data = data.dropna(subset=["recurrence"])

# Step 6: Fill missing numerical values
numeric_columns = data.select_dtypes(
    include=["number"]
).columns

for column in numeric_columns:
    if column != "recurrence":
        data[column] = data[column].fillna(
            data[column].median()
        )

# Step 7: Fill missing failure types
data["failure_type"] = data["failure_type"].fillna(
    "Unknown"
)

# Step 8: Save cleaned dataset
data.to_csv(
    "dataset/cleaned_repair_data.csv",
    index=False
)

print("\nData preprocessing completed successfully!")
print("Cleaned dataset saved.")
print("Total records:", len(data))