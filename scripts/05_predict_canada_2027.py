
# Repository-relative paths
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# 1. Load clean data
df = pd.read_csv((REPO_ROOT / "data/processed/clean_ai_adoption.csv"))

# 2. Prepare features (X) and target (y) using 100% of the dataset
X = pd.get_dummies(df[["year", "province", "industry"]], drop_first=True)
y = df["ai_adoption"]

# 3. Train the winning model (OLS) on all 2024-2026 data
ols_final = LinearRegression()
ols_final.fit(X, y)

# 4. Create the 2027 dataset for ALL 10 provinces and 16 industries (160 rows)
provinces = df["province"].unique()
industries = df["industry"].unique()

df_2027 = pd.MultiIndex.from_product(
    [provinces, industries], names=["province", "industry"]
).to_frame(index=False)
df_2027["year"] = 2027

# Reorder columns to match the training features before creating dummies
df_2027 = df_2027[["year", "province", "industry"]]

# 5. Align dummy columns with the training data
X_2027 = pd.get_dummies(df_2027, drop_first=True)
X_2027 = X_2027.reindex(columns=X.columns, fill_value=0)

# 6. Predict 2027 AI adoption (clipped between 0 and 1)
raw_predictions = ols_final.predict(X_2027)

print("Raw predictions outside [0, 1]:",
      ((raw_predictions < 0) |
       (raw_predictions > 1)).sum())
df_2027["predicted_2027_adoption"] = np.clip(ols_final.predict(X_2027), 0, 1)

# Add 2026 actual values for comparison
actual_2026 = df[df["year"] == 2026][["province", "industry", "ai_adoption"]]
actual_2026 = actual_2026.rename(columns={"ai_adoption": "actual_2026_adoption"})

df_2027 = df_2027.merge(actual_2026, on=["province", "industry"], how="left")

# 7. Show a summary: Average predicted 2027 adoption by province
print("--- Average Predicted 2027 AI Adoption by Province ---")
prov_summary = df_2027.groupby("province")["predicted_2027_adoption"].mean().sort_values(ascending=False)
print(prov_summary.to_string())

# 8. Save all 160 predictions to CSV
df_2027.to_csv((REPO_ROOT / "outputs/tables/canada_2027_predictions.csv"), index=False)
print("\nSaved all 160 predictions to 'canada_2027_predictions.csv'")