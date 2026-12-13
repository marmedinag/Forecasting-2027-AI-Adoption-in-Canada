
# Repository-relative paths
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]

import pandas as pd

# 1. Load Canada 2027 strategy table and Q3 2026 survey CSV
can_2027 = pd.read_csv((REPO_ROOT / "outputs/tables/canada_2027_strategy_with_us_dep.csv"))
q3 = pd.read_csv((REPO_ROOT / "data/raw/Raw_Q3_2026_Canada.csv"))

# 2. Identify the AI plans column
ai_col = "Use of artificial intelligence (AI) by businesses or organizations in producing goods or delivering services over the next 12 months"
ind_col = "Business characteristics"

# 3. Filter affirmative responses ("Yes, business plans to use...")
q3_yes = q3[
    q3[ai_col].astype(str).str.contains("Yes, business plans to use", case=False, na=False)
].copy()

# Clean numeric VALUE and convert percentage to proportion (0 to 1)
q3_yes["VALUE"] = pd.to_numeric(q3_yes["VALUE"], errors="coerce")
q3_yes = q3_yes.dropna(subset=["VALUE"])
q3_yes["q3_2026_planned"] = q3_yes["VALUE"] / 100.0
q3_yes[ind_col] = q3_yes[ind_col].astype(str).str.strip()

# 4. Use "Canada" row if present; otherwise average across all provinces in GEO
if (q3_yes["GEO"].str.strip() == "Canada").any():
    print("Using national 'Canada' row from Q3 2026.")
    q3_clean = q3_yes[q3_yes["GEO"].str.strip() == "Canada"][[ind_col, "q3_2026_planned"]]
else:
    print(f"'Canada' aggregate row not found. Averaging across {q3_yes['GEO'].nunique()} provinces/territories.")
    q3_clean = q3_yes.groupby(ind_col, as_index=False)["q3_2026_planned"].mean()

q3_clean = q3_clean.rename(columns={ind_col: "industry"})

# 5. Merge with national 2027 OLS predictions
val_df = can_2027[["industry", "predicted_2027_adoption", "ai_market_potential_m", "us_tech_dep_pct"]].merge(
    q3_clean, on="industry", how="inner"
)

# 6. Compute Pearson and Spearman correlations
pearson_r = val_df["predicted_2027_adoption"].corr(val_df["q3_2026_planned"], method="pearson")
spearman_rho = val_df["predicted_2027_adoption"].corr(val_df["q3_2026_planned"], method="spearman")

val_df["diff_pred_vs_plan"] = val_df["predicted_2027_adoption"] - val_df["q3_2026_planned"]
val_df = val_df.sort_values(by="predicted_2027_adoption", ascending=False)

print(f"\nMatched industries: {len(val_df)}")
print(f"Pearson Correlation (r):      {pearson_r:.4f}")
print(f"Spearman Rank Correlation:    {spearman_rho:.4f}\n")
print("--- Canada 2027 Validation: OLS Prediction vs. Q3 2026 Survey Plans ---")
print(val_df[["industry", "predicted_2027_adoption", "q3_2026_planned", "diff_pred_vs_plan"]].to_string(index=False))

# 7. Save validation table
val_df.to_csv((REPO_ROOT / "outputs/tables/canada_2027_q3_validation.csv"), index=False)
print("\nSaved to 'canada_2027_q3_validation.csv'")