
# Repository-relative paths
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[2]

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.linear_model import Ridge

df = pd.read_csv((REPO_ROOT / "data/processed/clean_ai_adoption.csv"))
df["t"] = df["year"] - 2025
df["cell"] = df["province"] + "|" + df["industry"]

inter = "ai_adoption ~ C(industry)*t + C(province)"

# 1. Prueba conjunta de significancia (Wald test) para las interacciones
m = smf.ols(inter, df).fit(cov_type="cluster", cov_kwds={"groups": df.groupby("cell").ngroup()})
print("=== 1. PRUEBA CONJUNTA DE INTERACCIONES (WALD TEST) ===")
print(m.wald_test_terms())

# 2. Comparar OLS Interacción vs Ridge Interacción en validación temporal (2024-25 -> 2026)
tr = df[df["year"] < 2026].copy()
te = df[df["year"] == 2026].copy()
w = tr.pivot(index="cell", columns="year", values="ai_adoption").dropna()
te = te[te["cell"].isin(w.index)].copy()

X_tr = pd.get_dummies(tr[["industry", "province"]], drop_first=True)
for col in [c for c in X_tr.columns if c.startswith("industry_")]:
    X_tr[f"{col}_t"] = X_tr[col] * tr["t"]
X_tr["t"] = tr["t"]

X_te = pd.get_dummies(te[["industry", "province"]], drop_first=True).reindex(columns=X_tr.columns, fill_value=0)
X_te["t"] = te["t"]
for col in [c for c in X_tr.columns if c.startswith("industry_") and not c.endswith("_t")]:
    X_te[f"{col}_t"] = X_te[col] * te["t"]

rmse = lambda p: np.sqrt(np.mean((te["ai_adoption"].values - np.clip(p, 0, 1)) ** 2))
print("\n=== 2. COMPARACIÓN OUT-OF-TIME (2026 RMSE) ===")
print("OLS Interacción:         ", round(rmse(smf.ols(inter, tr).fit().predict(te).values), 4))
for alpha in [1.0, 5.0, 10.0]:
    r_pred = Ridge(alpha=alpha).fit(X_tr, tr["ai_adoption"]).predict(X_te)
    print(f"Ridge Interacción (a={alpha}):", round(rmse(r_pred), 4))

# 3. Revisar predicciones nacionales 2027 (Sanity Check)
df_2027 = df[["province", "industry"]].drop_duplicates().copy()
df_2027["t"] = 2
df_2027["pred_2027"] = np.clip(m.predict(df_2027), 0, 1)
print("\n=== 3. SANITY CHECK: PREDICCIONES NACIONALES 2027 (%) ===")
print((df_2027.groupby("industry")["pred_2027"].mean().sort_values(ascending=False) * 100).round(2))