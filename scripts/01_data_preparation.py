
# Repository-relative paths
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]

import pandas as pd

df_2024 = pd.read_csv((REPO_ROOT / "data/raw/Raw_2024.csv"))
df_2025 = pd.read_csv((REPO_ROOT / "data/raw/Raw_2025.csv"))
df_2026 = pd.read_csv((REPO_ROOT / "data/raw/Raw_2026.csv"))
print(df_2024.head())
print(df_2024.shape)
print(df_2024.dtypes)
df_2024.info()
print(df_2024.columns.tolist())
print(df_2025.columns.tolist())
print(df_2026.columns.tolist())

# Combine the three datasets
df = pd.concat(
    [df_2024, df_2025, df_2026],
    ignore_index=True
)

# Inspect combined data
print(df.head())
print(df.shape)
df.info()

# Count observations per year
print(df["REF_DATE"].value_counts())

# Check business characteristics
print(df["Business characteristics"].unique())

# Check AI adoption categories
print(df.iloc[:, 4].unique())

# Check provinces
print(df["GEO"].unique())

# Check data quality
print(df["STATUS"].value_counts())

# Save combined raw data
df.to_csv((REPO_ROOT / "data/processed/Combined_2024_2026.csv"), index=False)

# Save combined raw data
df.to_csv((REPO_ROOT / "data/processed/Combined_2024_2026.csv"), index=False)