
# Repository-relative paths
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]

import pandas as pd

# 1. Define the 50 Canadian industry columns (excluding final demand like HFCE, GFCF, etc.)
can_industries = [
    'CAN_A01', 'CAN_A02', 'CAN_A03',
    'CAN_B05', 'CAN_B06', 'CAN_B07', 'CAN_B08', 'CAN_B09',
    'CAN_C10T12', 'CAN_C13T15', 'CAN_C16', 'CAN_C17_18', 'CAN_C19', 'CAN_C20',
    'CAN_C21', 'CAN_C22', 'CAN_C23', 'CAN_C24A', 'CAN_C24B', 'CAN_C25',
    'CAN_C26', 'CAN_C27', 'CAN_C28', 'CAN_C29', 'CAN_C301', 'CAN_C302T309', 'CAN_C31T33',
    'CAN_F', 'CAN_G',
    'CAN_H49', 'CAN_H50', 'CAN_H51', 'CAN_H52', 'CAN_H53',
    'CAN_I', 'CAN_J58T60', 'CAN_J61', 'CAN_J62_63',
    'CAN_K', 'CAN_L', 'CAN_M', 'CAN_N', 'CAN_Q', 'CAN_R', 'CAN_S'
]

# 2. Load only the row index and Canadian industry columns from 2024_SML.csv
cols_to_load = [0]  # First column (row labels)
header = pd.read_csv((REPO_ROOT / "data/raw/2024_SML.csv"), nrows=0).columns.tolist()
use_cols = [header[0]] + [c for c in can_industries if c in header]

df_oecd = pd.read_csv((REPO_ROOT / "data/raw/2024_SML.csv"), usecols=use_cols, index_col=0)

# 3. Extract only the two rows we need: USA IT Services (USA_J62_63) and Total Output (OUT)
df_sub = df_oecd.loc[["USA_J62_63", "OUT"]].T.reset_index()
df_sub.columns = ["oecd_code", "usa_it_services", "total_output"]

# Convert to numeric
df_sub["usa_it_services"] = pd.to_numeric(df_sub["usa_it_services"], errors="coerce")
df_sub["total_output"] = pd.to_numeric(df_sub["total_output"], errors="coerce")

# 4. Map OECD ISIC Rev. 4 codes to your 16 NAICS industries
isic_to_naics = {
    'CAN_A01': 'Agriculture, forestry, fishing and hunting [11]',
    'CAN_A02': 'Agriculture, forestry, fishing and hunting [11]',
    'CAN_A03': 'Agriculture, forestry, fishing and hunting [11]',
    'CAN_B05': 'Mining, quarrying, and oil and gas extraction [21]',
    'CAN_B06': 'Mining, quarrying, and oil and gas extraction [21]',
    'CAN_B07': 'Mining, quarrying, and oil and gas extraction [21]',
    'CAN_B08': 'Mining, quarrying, and oil and gas extraction [21]',
    'CAN_B09': 'Mining, quarrying, and oil and gas extraction [21]',
    'CAN_F':   'Construction [23]',
    'CAN_H49': 'Transportation and warehousing [48-49]',
    'CAN_H50': 'Transportation and warehousing [48-49]',
    'CAN_H51': 'Transportation and warehousing [48-49]',
    'CAN_H52': 'Transportation and warehousing [48-49]',
    'CAN_H53': 'Transportation and warehousing [48-49]',
    'CAN_I':   'Accommodation and food services [72]',
    'CAN_J58T60': 'Information and cultural industries [51]',
    'CAN_J61':    'Information and cultural industries [51]',
    'CAN_J62_63': 'Information and cultural industries [51]',
    'CAN_K':   'Finance and insurance [52]',
    'CAN_L':   'Real estate and rental and leasing [53]',
    'CAN_M':   'Professional, scientific and technical services [54]',
    'CAN_N':   'Administrative and support, waste management and remediation services [56]',
    'CAN_Q':   'Health care and social assistance [62]',
    'CAN_R':   'Arts, entertainment and recreation [71]',
    'CAN_S':   'Other services (except public administration) [81]',
}

# Add all Manufacturing codes (CAN_C*)
for code in df_sub["oecd_code"]:
    if code.startswith("CAN_C"):
        isic_to_naics[code] = "Manufacturing [31-33]"

df_sub["industry"] = df_sub["oecd_code"].map(isic_to_naics)

# Note: ISIC 'CAN_G' covers both Wholesale [41] and Retail [44-45], so we duplicate it for both
g_row = df_sub[df_sub["oecd_code"] == "CAN_G"].copy()
g_wholesale = g_row.assign(industry="Wholesale trade [41]")
g_retail = g_row.assign(industry="Retail trade [44-45]")

df_mapped = pd.concat([df_sub.dropna(subset=["industry"]), g_wholesale, g_retail], ignore_index=True)

# 5. Aggregate by NAICS industry and compute US Tech Services Dependency
df_naics = df_mapped.groupby("industry", as_index=False)[["usa_it_services", "total_output"]].sum()
df_naics["us_tech_dependency"] = df_naics["usa_it_services"] / df_naics["total_output"]
df_naics["us_tech_dep_pct"] = df_naics["us_tech_dependency"] * 100

# Sort from highest to lowest dependency
df_naics = df_naics.sort_values(by="us_tech_dependency", ascending=False)

print("--- US Technology Services Dependency by Canadian Industry (OECD ICIO 2024) ---")
print(df_naics[["industry", "us_tech_dep_pct"]].to_string(index=False))

# 6. Save to CSV inside the OECD folder
df_naics.to_csv((REPO_ROOT / "data/processed/us_tech_dependency_by_naics.csv"), index=False)
print("\nSaved to 'us_tech_dependency_by_naics.csv'")