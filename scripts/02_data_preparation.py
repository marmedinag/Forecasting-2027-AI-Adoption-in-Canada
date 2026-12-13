
# Repository-relative paths
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]

import pandas as pd

# 1. Load the three Q2 datasets
df_2024 = pd.read_csv((REPO_ROOT / "data/raw/Raw_2024.csv"))
df_2025 = pd.read_csv((REPO_ROOT / "data/raw/Raw_2025.csv"))
df_2026 = pd.read_csv((REPO_ROOT / "data/raw/Raw_2026.csv"))

# Add a 'year' column
df_2024["year"] = 2024
df_2025["year"] = 2025
df_2026["year"] = 2026

# 2. Combine the three datasets
df_all = pd.concat([df_2024, df_2025, df_2026], ignore_index=True)

# 3. Filter for the 10 Canadian provinces
provinces = [
    "Newfoundland and Labrador", "Prince Edward Island", "Nova Scotia",
    "New Brunswick", "Quebec", "Ontario", "Manitoba",
    "Saskatchewan", "Alberta", "British Columbia"
]
df_clean = df_all[df_all["GEO"].isin(provinces)].copy()

# 4. Filter ONLY for affirmative responses ("Yes")
ai_col = "Use of artificial intelligence (AI) by businesses or organizations in producing goods or delivering services over the last 12 months"
print("Unique AI responses before filtering:", df_clean[ai_col].unique())

df_clean = df_clean[df_clean[ai_col].str.contains("Yes", case=False, na=False)]

# 5. Exclude non-profit organizations and general totals
df_clean = df_clean[
    ~df_clean["Business characteristics"].str.contains(
        "non-profit|All|Total", case=False, na=False
    )
]

# 6. Convert percentage VALUE to a proportion between 0 and 1, and drop missing values
df_clean["VALUE"] = pd.to_numeric(df_clean["VALUE"], errors="coerce")
df_clean = df_clean.dropna(subset=["VALUE"])
df_clean["ai_adoption"] = df_clean["VALUE"] / 100.0

# 7. Keep only the relevant columns for Machine Learning
df_clean = df_clean[["year", "GEO", "Business characteristics", "VALUE", "ai_adoption"]]
df_clean = df_clean.rename(columns={"Business characteristics": "industry", "GEO": "province"})

# 8. Inspect the final clean dataset
print("\nTotal rows after cleaning:", len(df_clean))
print("Unique industries count:", df_clean["industry"].nunique())
print("\nSample rows:")
print(df_clean.head(10))

# 9. Save the clean dataset
df_clean.to_csv((REPO_ROOT / "data/processed/clean_ai_adoption.csv"), index=False)
print("\nSaved clean dataset to 'clean_ai_adoption.csv'")