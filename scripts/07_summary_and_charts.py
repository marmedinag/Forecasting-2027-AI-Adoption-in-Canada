
# Repository-relative paths
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]

import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# 1. Load datasets
df = pd.read_csv((REPO_ROOT / "data/processed/clean_ai_adoption.csv"))
df_market = pd.read_csv((REPO_ROOT / "outputs/tables/canada_2027_market_sizing.csv"))

# ==========================================
# PART 1: PRINT CENTER, SPREAD & SHAPE
# ==========================================
y = df["ai_adoption"]
q25, q50, q75 = y.quantile([0.25, 0.50, 0.75])

print("=== DATA REVIEW: AI ADOPTION (2024-2026) ===")
print(f"Total Observations: {len(df)} | Missing Values: {y.isna().sum()}")
print("\n--- Center ---")
print(f"Mean:             {y.mean():.4f}")
print(f"Median:           {y.median():.4f}")
print(f"5% Trimmed Mean:  {stats.trim_mean(y, 0.05):.4f}")

print("\n--- Spread ---")
print(f"Std Dev (ddof=1): {y.std(ddof=1):.4f}")
print(f"Variance:         {y.var(ddof=1):.4f}")
print(f"Q1 (25%):         {q25:.4f}")
print(f"Q3 (75%):         {q75:.4f}")
print(f"IQR (Q3 - Q1):    {(q75 - q25):.4f}")

print("\n--- Shape ---")
print(f"Skewness:         {y.skew():.4f}")

# ==========================================
# PART 2: GENERATE RELEVANT CHARTS
# ==========================================

# Chart 1: Histogram (Distribution Shape & Center)
plt.figure(figsize=(8, 4.5))
plt.hist(y, bins=20, color="#1B365D", edgecolor="white", alpha=0.85)
plt.axvline(y.mean(), color="#D9534F", linestyle="--", linewidth=2, label=f"Mean ({y.mean():.2%})")
plt.axvline(y.median(), color="#5CB85C", linestyle="-", linewidth=2, label=f"Median ({y.median():.2%})")
plt.title("Distribution of AI Adoption Rate in Canada (2024–2026)")
plt.xlabel("AI Adoption Proportion (0 to 1)")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()
plt.savefig((REPO_ROOT / "outputs/figures/chart1_distribution_histogram.png"), dpi=150)
plt.close()

# Chart 2: Boxplot by Year (Growth & Spread over time)
plt.figure(figsize=(8, 4.5))
df.boxplot(column="ai_adoption", by="year", grid=False, patch_artist=True,
           boxprops=dict(facecolor="#D9E2EC", color="#1B365D"),
           medianprops=dict(color="#D9534F", linewidth=2))
plt.title("AI Adoption Growth & Spread by Year (2024–2026)")
plt.suptitle("")
plt.xlabel("Year")
plt.ylabel("AI Adoption Proportion (0 to 1)")
plt.tight_layout()
plt.savefig((REPO_ROOT / "outputs/figures/chart2_adoption_by_year.png"), dpi=150)
plt.close()

# Chart 3: Top 10 Industries in Quebec by 2027 AI Market Potential
qc_top10 = df_market[df_market["province"] == "Quebec"].sort_values(
    by="ai_market_potential_m", ascending=True
).tail(10)

plt.figure(figsize=(9, 5.5))
plt.barh(qc_top10["industry"], qc_top10["ai_market_potential_m"], color="#2B5B84")
plt.title("Quebec 2027: Top 10 Industries by AI Market Potential")
plt.xlabel("Estimated AI Market Potential (Millions CAD)")
plt.tight_layout()
plt.savefig((REPO_ROOT / "outputs/figures/chart3_quebec_top10_market.png"), dpi=150)
plt.close()

# Chart 4: Canada Benchmark (Total AI Market Potential by Province)
prov_bench = df_market.groupby("province")["ai_market_potential_m"].sum().sort_values(ascending=True)
colors = ["#D9534F" if p == "Quebec" else "#829AB1" for p in prov_bench.index]

plt.figure(figsize=(9, 5))
plt.barh(prov_bench.index, prov_bench.values, color=colors)
plt.title("Canada Benchmark 2027: Total AI Market Potential by Province")
plt.xlabel("Total Estimated AI Market Potential (Millions CAD)")
plt.tight_layout()
plt.savefig((REPO_ROOT / "outputs/figures/chart4_canada_benchmark.png"), dpi=150)
plt.close()

print("\nCharts saved successfully:")
print("- chart1_distribution_histogram.png")
print("- chart2_adoption_by_year.png")
print("- chart3_quebec_top10_market.png")
print("- chart4_canada_benchmark.png")