
# Repository-relative paths
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]

import pandas as pd
import matplotlib.pyplot as plt

# 1. Load 2027 AI adoption predictions and the GDP dataset
preds = pd.read_csv((REPO_ROOT / "outputs/tables/canada_2027_predictions.csv"))
gdp = pd.read_csv((REPO_ROOT / "data/raw/gdp_canada_2025.csv"))

# Quick check of GDP columns in case Statistics Canada uses a slightly different name
print("GDP columns:", list(gdp.columns))

# 2. Clean and rename GDP columns to match 'preds'
# Note: Adjust 'North American Industry Classification System (NAICS)' if your CSV uses a different name
naics_col = "North American Industry Classification System (NAICS)"
gdp_clean = gdp[["GEO", naics_col, "VALUE"]].copy()
gdp_clean = gdp_clean.rename(columns={
    "GEO": "province",
    naics_col: "industry",
    "VALUE": "gdp_millions"
})

# Convert GDP to numeric and drop missing values
gdp_clean["gdp_millions"] = pd.to_numeric(gdp_clean["gdp_millions"], errors="coerce")
gdp_clean = gdp_clean.dropna(subset=["gdp_millions"])

# 3. Merge predictions with GDP on province and industry
df_market = preds.merge(gdp_clean, on=["province", "industry"], how="inner")
print(f"\nMatched rows after merge: {len(df_market)}")

# 4. Calculate AI Market Potential (GDP * Predicted 2027 Adoption Rate)
df_market["ai_market_potential_m"] = df_market["gdp_millions"] * df_market["predicted_2027_adoption"]

# 5. QUEBEC RANKING: Top industries for Business Development
qc_market = df_market[df_market["province"] == "Quebec"].sort_values(
    by="ai_market_potential_m", ascending=False
)

print("\n--- QUEBEC 2027: Top Industries by AI Market Potential (Millions CAD) ---")
cols_to_show = ["industry", "predicted_2027_adoption", "gdp_millions", "ai_market_potential_m"]
print(qc_market[cols_to_show].to_string(index=False))

# 6. CANADA BENCHMARK: Total AI Market Potential by Province
prov_benchmark = df_market.groupby("province")["ai_market_potential_m"].sum().sort_values(ascending=False)
print("\n--- CANADA BENCHMARK: Total AI Market Potential by Province (Millions CAD) ---")
print(prov_benchmark.to_string())

# 7. Save the full Market Sizing dataset
df_market.to_csv((REPO_ROOT / "outputs/tables/canada_2027_market_sizing.csv"), index=False)
print("\nSaved full results to 'canada_2027_market_sizing.csv'")

# 8. Plot 2x2 Strategic Matrix for Quebec (GDP vs. Predicted AI Adoption)
plt.figure(figsize=(9, 6))
plt.scatter(qc_market["gdp_millions"], qc_market["predicted_2027_adoption"], 
            s=100, color="navy", alpha=0.7)

# Add median lines to create the 4 quadrants
plt.axvline(qc_market["gdp_millions"].median(), color="red", linestyle="--", alpha=0.6)
plt.axhline(qc_market["predicted_2027_adoption"].median(), color="red", linestyle="--", alpha=0.6)

# Label each point with its NAICS code (e.g., [51], [31-33])
for _, row in qc_market.iterrows():
    short_label = row["industry"].split("[")[-1].replace("]", "")
    plt.annotate(f"[{short_label}]", (row["gdp_millions"], row["predicted_2027_adoption"]),
                 textcoords="offset points", xytext=(5, 5), fontsize=9)

plt.title("Quebec 2027: Strategic Matrix (Industry GDP vs. Predicted AI Adoption)")
plt.xlabel("Industry GDP (Millions CAD)")
plt.ylabel("Predicted 2027 AI Adoption (0 to 1)")
plt.grid(True, linestyle=":", alpha=0.5)
plt.savefig((REPO_ROOT / "outputs/figures/quebec_strategic_matrix.png"), dpi=110, bbox_inches="tight")
plt.close()

print("Saved strategic matrix chart to 'quebec_strategic_matrix.png'")