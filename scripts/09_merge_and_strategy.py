
# Repository-relative paths
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]

import pandas as pd
import matplotlib.pyplot as plt

# 1. Load US tech dependency and main 2027 market sizing (from current folder)
us_dep = pd.read_csv((REPO_ROOT / "data/processed/us_tech_dependency_by_naics.csv"))
market = pd.read_csv((REPO_ROOT / "outputs/tables/canada_2027_market_sizing.csv"))

# 2. Aggregate across all 10 Canadian provinces by industry
can_agg = market.groupby("industry", as_index=False).agg({
    "predicted_2027_adoption": "mean",     # National average predicted 2027 adoption
    "ai_market_potential_m": "sum"         # Total national AI market potential ($M CAD)
})

# Merge with US tech dependency
df = can_agg.merge(
    us_dep[["industry", "us_tech_dependency", "us_tech_dep_pct"]],
    on="industry",
    how="left"
)

# 3. Classify into 4 Strategic Quadrants using medians as thresholds
med_market = df["ai_market_potential_m"].median()
med_dep = df["us_tech_dep_pct"].median()

def assign_quadrant(row):
    high_mkt = row["ai_market_potential_m"] >= med_market
    high_dep = row["us_tech_dep_pct"] >= med_dep
    if high_mkt and high_dep:
        return "Q1: High Market & High US Dep (Competitive Capture / Substitution)"
    elif high_mkt and not high_dep:
        return "Q2: High Market & Low US Dep (Domestic Greenfield)"
    elif not high_mkt and high_dep:
        return "Q3: Niche Market & High US Dep (Specialized Tech Niche)"
    else:
        return "Q4: Low Market & Low US Dep (Low Priority)"

df["strategic_quadrant"] = df.apply(assign_quadrant, axis=1)
df = df.sort_values(by="ai_market_potential_m", ascending=False)

print("--- Canada 2027: AI Market Potential vs. US Tech Dependency ---")
print(df[["industry", "predicted_2027_adoption", "ai_market_potential_m", "us_tech_dep_pct", "strategic_quadrant"]].to_string(index=False))

# Save merged dataset
df.to_csv((REPO_ROOT / "outputs/tables/canada_2027_strategy_with_us_dep.csv"), index=False)

# 4. Plot Strategic Bubble Chart for Canada
plt.figure(figsize=(13, 8))
scatter = plt.scatter(
    df["predicted_2027_adoption"] * 100,
    df["us_tech_dep_pct"],
    s=df["ai_market_potential_m"] * 0.015,
    alpha=0.65,
    c=df["ai_market_potential_m"],
    cmap="viridis",
    edgecolors="black",
    linewidth=1
)

# Add median reference lines
plt.axhline(med_dep, color="gray", linestyle="--", linewidth=1, label=f"Median US Tech Dep ({med_dep:.2f}%)")
med_adopt = df["predicted_2027_adoption"].median() * 100
plt.axvline(med_adopt, color="red", linestyle="--", linewidth=1, label=f"Median 2027 Adoption ({med_adopt:.1f}%)")

# Clean short names for readability
short_names = {
    "Information and cultural industries [51]": "Info & Cultural",
    "Finance and insurance [52]": "Finance & Insurance",
    "Professional, scientific and technical services [54]": "Professional Services",
    "Health care and social assistance [62]": "Health Care",
    "Real estate and rental and leasing [53]": "Real Estate",
    "Manufacturing [31-33]": "Manufacturing",
    "Construction [23]": "Construction",
    "Wholesale trade [41]": "Wholesale",
    "Retail trade [44-45]": "Retail",
    "Mining, quarrying, and oil and gas extraction [21]": "Mining & Oil/Gas",
    "Transportation and warehousing [48-49]": "Transportation",
    "Administrative and support, waste management and remediation services [56]": "Admin & Support",
    "Accommodation and food services [72]": "Accommodation & Food",
    "Other services (except public administration) [81]": "Other Services",
    "Arts, entertainment and recreation [71]": "Arts & Entertainment",
    "Agriculture, forestry, fishing and hunting [11]": "Agriculture"
}

# Custom (dx, dy) offsets in points to avoid overlaps
offsets = {
    "Info & Cultural": (-85, -5),
    "Finance & Insurance": (-10, 22),
    "Professional Services": (-10, 20),
    "Health Care": (12, 12),
    "Real Estate": (15, -5),
    "Arts & Entertainment": (8, 8),
    "Other Services": (8, 8),
    "Admin & Support": (8, 8),
    "Accommodation & Food": (-15, 25),
    "Transportation": (-75, 12),
    "Mining & Oil/Gas": (-85, -10),
    "Construction": (-55, -22),
    "Manufacturing": (15, -20),
    "Wholesale": (18, 12),
    "Retail": (18, -12),
    "Agriculture": (8, 6)
}

for _, row in df.iterrows():
    label = short_names.get(row["industry"], row["industry"])
    dx, dy = offsets.get(label, (5, 5))
    plt.annotate(
        label,
        (row["predicted_2027_adoption"] * 100, row["us_tech_dep_pct"]),
        fontsize=8.5,
        fontweight="medium",
        xytext=(dx, dy),
        textcoords="offset points",
        arrowprops=dict(arrowstyle="-", color="gray", lw=0.6, alpha=0.7)
    )

plt.xlim(12, 49)
plt.ylim(-0.05, 1.48)
plt.colorbar(scatter, label="National AI Market Potential ($M CAD)")
plt.title("Canada 2027: Predicted AI Adoption vs. US Tech Services Dependency\n(Bubble Size = National AI Market Potential in $M CAD)", fontsize=13, fontweight="bold")
plt.xlabel("Predicted 2027 AI Adoption Rate (%)", fontsize=11)
plt.ylabel("US Tech Services Dependency (% of Total Output)", fontsize=11)
plt.legend(loc="upper left")
plt.grid(True, linestyle=":", alpha=0.5)
plt.tight_layout()

plt.savefig((REPO_ROOT / "outputs/figures/canada_ai_vs_us_dependency.png"), dpi=300)
print("\nSaved clean chart to 'canada_ai_vs_us_dependency.png'")

# H3: Exploratory association test
from scipy.stats import spearmanr

rho, p_value = spearmanr(
    df["ai_market_potential_m"],
    df["us_tech_dep_pct"]
)

print("\n--- H3: Spearman Rank Correlation ---")
print(f"Spearman rho: {rho:.4f}")
print(f"P-value: {p_value:.4f}")