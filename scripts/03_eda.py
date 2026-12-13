
# Repository-relative paths
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]

import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# 1. Load the clean dataset
df = pd.read_csv((REPO_ROOT / "data/processed/clean_ai_adoption.csv"))

# 2. Structure and data types
print("--- Dataset Structure ---")
print("Shape (rows, cols):", df.shape)
print(df.dtypes)
print("\nMissing values per column:\n", df.isna().sum())

# 3. Center, Spread, and Shape for 'ai_adoption'
y = df["ai_adoption"]
q25, q50, q75 = y.quantile([0.25, 0.50, 0.75])

print("\n--- Center ---")
print(f"Mean:              {y.mean():.4f}")
print(f"Median:            {y.median():.4f}")
print(f"5% Trimmed Mean:   {stats.trim_mean(y, 0.05):.4f}")

print("\n--- Spread ---")
print(f"Std Dev (ddof=1):  {y.std(ddof=1):.4f}")
print(f"Variance (ddof=1): {y.var(ddof=1):.4f}")
print(f"Q1 (25%):          {q25:.4f}")
print(f"Q3 (75%):          {q75:.4f}")
print(f"IQR (Q3 - Q1):     {(q75 - q25):.4f}")

print("\n--- Shape ---")
print(f"Skewness:          {y.skew():.4f}")

# 4. Evolution over time (Mean adoption by year)
print("\n--- Average AI Adoption by Year ---")
print(df.groupby("year")["ai_adoption"].agg(["count", "mean", "median"]))

# 5. Plot 1: Distribution (Histogram)
plt.figure(figsize=(7, 4))
plt.hist(y, bins=20, color="steelblue", edgecolor="black", alpha=0.7)
plt.axvline(y.mean(), color="red", linestyle="--", label=f"Mean ({y.mean():.2f})")
plt.axvline(y.median(), color="green", linestyle="-", label=f"Median ({y.median():.2f})")
plt.title("Distribution of AI Adoption Rate (2024-2026)")
plt.xlabel("AI Adoption Proportion (0 to 1)")
plt.ylabel("Frequency")
plt.legend()
plt.savefig((REPO_ROOT / "outputs/figures/eda_histogram.png"), dpi=110, bbox_inches="tight")
plt.close()

# 6. Plot 2: Boxplot by Year
plt.figure(figsize=(7, 4))
df.boxplot(column="ai_adoption", by="year", grid=False)
plt.title("AI Adoption Rate by Year")
plt.suptitle("")  # Remove automatic pandas subtitle
plt.xlabel("Year")
plt.ylabel("AI Adoption Proportion (0 to 1)")
plt.savefig((REPO_ROOT / "outputs/figures/eda_boxplot_year.png"), dpi=110, bbox_inches="tight")
plt.close()

print("\nSaved plots: 'eda_histogram.png' and 'eda_boxplot_year.png'")