import pandas as pd


df = pd.read_csv("raw_tourism.csv")
print("Original shape:", df.shape)
print("Missing values before:\n", df.isnull().sum())


df.columns = df.columns.str.strip()
df = df.drop_duplicates()


df["month"] = df["month"].astype(str).str.strip()
df["originCountry"] = df["originCountry"].astype(str).str.strip()


month_map = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12
}
df["month"] = df["month"].map(month_map)


df = df.dropna(subset=["month", "originCountry", "totalCount"])
num_cols = df.select_dtypes(include=["number"]).columns
for col in num_cols:
    if df[col].isnull().sum() > 0:
        df[col] = df[col].fillna(df[col].median())


df = df[df["totalCount"] >= 0]

print("\nCleaned shape:", df.shape)
print("Missing values after:\n", df.isnull().sum())


df.to_csv("sri_lanka_tourism_cleaned.csv", index=False)
print("\nSaved sri_lanka_tourism_cleaned.csv successfully!")