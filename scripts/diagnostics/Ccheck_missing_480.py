
# Repository-relative paths
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[2]

import pandas as pd
import itertools

df = pd.read_csv((REPO_ROOT / "data/processed/clean_ai_adoption.csv"))

# 1. Verificar duplicados
dups = df.duplicated(subset=["province", "industry", "year"]).sum()
print(f"Filas duplicadas (province, industry, year): {dups}")
print(f"Total de filas actuales: {len(df)}")

# 2. Comparar contra las 480 combinaciones teóricas (10 x 16 x 3)
provinces = df["province"].unique()
industries = df["industry"].unique()
years = df["year"].unique()

all_combos = set(itertools.product(provinces, industries, years))
actual_combos = set(zip(df["province"], df["industry"], df["year"]))
missing = sorted(list(all_combos - actual_combos))

print(f"\nCombinaciones faltantes ({len(missing)}):")
for m in missing:
    print(f" - {m}")
    