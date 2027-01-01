import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from catboost import CatBoostRegressor

# 1. Load cleaned dataset
df = pd.read_csv("sri_lanka_tourism_cleaned.csv")

# 2. Separate features (X) and target (y)
target = "totalCount"
X = df.drop(columns=[target])
y = df[target]

# One-hot encode text column (originCountry)
X = pd.get_dummies(X, columns=["originCountry"], drop_first=False)

# Save exact column names and country list for the Streamlit app
model_columns = list(X.columns)
countries = sorted(df["originCountry"].unique().tolist())

# 3. Train/test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Baseline Model: Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)

print("--- Baseline: Linear Regression ---")
print(f"MAE:  {mean_absolute_error(y_test, lr_preds):.2f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, lr_preds)):.2f}")
print(f"R2:   {r2_score(y_test, lr_preds):.4f}")

# 5. Complex Model: CatBoost Regressor with Hyperparameter Tuning
cat = CatBoostRegressor(random_state=42, verbose=0)
param_grid = {
    "depth": [4, 6, 8],
    "learning_rate": [0.05, 0.1],
    "iterations": [300, 500]
}
grid = GridSearchCV(cat, param_grid, cv=3, scoring="r2", n_jobs=1)
grid.fit(X_train, y_train)

best_model = grid.best_estimator_
cat_preds = best_model.predict(X_test)

print("\n--- Tuned CatBoost Regressor ---")
print("Best Params:", grid.best_params_)
print(f"MAE:  {mean_absolute_error(y_test, cat_preds):.2f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, cat_preds)):.2f}")
print(f"R2:   {r2_score(y_test, cat_preds):.4f}")

# 6. Save model, column names, countries, and default feature medians for the app
feature_defaults = df.drop(columns=[target, "originCountry"]).median().to_dict()
joblib.dump(best_model, "tourism_model.pkl")
joblib.dump(model_columns, "model_columns.pkl")
joblib.dump(countries, "countries.pkl")
joblib.dump(feature_defaults, "feature_defaults.pkl")

print("\nSaved model and helper files successfully!")