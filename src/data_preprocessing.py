import pandas as pd
import os

RAW_FOLDER = "data/raw"
PROCESSED_FOLDER = "data/processed"

csv_files = [f for f in os.listdir(RAW_FOLDER) if f.endswith(".csv")]

print("Found CSV files:")
for f in csv_files:
    print("-", f)

if len(csv_files) == 0:
    print("❌ No CSV files found")
    exit()

df_list = []

for file in csv_files:
    file_path = os.path.join(RAW_FOLDER, file)
    df = pd.read_csv(file_path)
    df_list.append(df)

print("✅ All CSV files loaded")

# 🔹 Merge
merged_df = pd.concat(df_list, ignore_index=True)
print("Merged shape before cleaning:", merged_df.shape)

# 🔹 Fill missing values (IMPORTANT FIX)
for col in merged_df.columns:
    if merged_df[col].dtype == "object":
        merged_df[col] = merged_df[col].fillna("Unknown")
    else:
        merged_df[col] = merged_df[col].fillna(0)

# 🔹 Encode categorical columns
for col in merged_df.columns:
    if merged_df[col].dtype == "object":
        merged_df[col] = merged_df[col].astype("category").cat.codes

print("Merged shape after cleaning:", merged_df.shape)

# 🔹 Save cleaned data
output_path = os.path.join(PROCESSED_FOLDER, "cleaned_data.csv")
merged_df.to_csv(output_path, index=False)

print("🎉 SUCCESS!")
print("Cleaned CSV saved at:", output_path)
