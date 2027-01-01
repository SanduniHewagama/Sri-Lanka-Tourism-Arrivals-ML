import pandas as pd

# 1. Load the raw CSV
df = pd.read_csv("raw_tourism.csv")
print("Original shape:", df.shape)
print("Missing values before:\n", df.isnull().sum())

# 2. Clean column names & remove duplicates
df.columns = df.columns.str.strip()
df = df.drop_duplicates()

# 3. Clean text columns (remove extra spaces)
df["month"] = df["month"].astype(str).str.strip()
df["originCountry"] = df["originCountry"].astype(str).str.strip()

# 4. Convert month names to numbers (January=1, February=2, etc.)
month_map = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12
}
df["month"] = df["month"].map(month_map)

# 5. Drop rows with missing values in key columns & fill any other missing numbers with median
df = df.dropna(subset=["month", "originCountry", "totalCount"])
num_cols = df.select_dtypes(include=["number"]).columns
for col in num_cols:
    if df[col].isnull().sum() > 0:
        df[col] = df[col].fillna(df[col].median())

# 6. Keep only valid non-negative tourist counts
df = df[df["totalCount"] >= 0]

print("\nCleaned shape:", df.shape)
print("Missing values after:\n", df.isnull().sum())

# 7. Save cleaned dataset
df.to_csv("sri_lanka_tourism_cleaned.csv", index=False)
print("\nSaved sri_lanka_tourism_cleaned.csv successfully!")