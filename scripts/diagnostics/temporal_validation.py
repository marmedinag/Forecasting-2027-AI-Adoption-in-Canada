
# Repository-relative paths
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[2]

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# Cargar desde la carpeta raíz
df = pd.read_csv((REPO_ROOT / "data/processed/clean_ai_adoption.csv"))
df["t"] = df["year"] - 2025
df["cell"] = df["province"] + "|" + df["industry"]

add = "ai_adoption ~ t + C(industry) + C(province)"
inter = "ai_adoption ~ C(industry)*t + C(province)"

# Validación temporal (2024-2025 -> 2026)
tr = df[df["year"] < 2026].copy()
te = df[df["year"] == 2026].copy()
w = tr.pivot(index="cell", columns="year", values="ai_adoption").dropna()
te = te[te["cell"].isin(w.index)].copy()

rmse = lambda p: np.sqrt(np.mean((te["ai_adoption"].values - np.clip(p, 0, 1)) ** 2))
last = w.loc[te["cell"], 2025].values
prev = w.loc[te["cell"], 2024].values

print("persistence:", round(rmse(last), 4))
print("drift:", round(rmse(last + (last - prev).mean()), 4))
for name, f in [("additive", add), ("interaction", inter)]:
    pred = smf.ols(f, tr).fit().predict(te).values
    print(f"{name}:", round(rmse(pred), 4))

# Modelo final con errores agrupados
m = smf.ols(inter, df).fit(cov_type="cluster", cov_kwds={"groups": df.groupby("cell").ngroup()})
print(m.summary())