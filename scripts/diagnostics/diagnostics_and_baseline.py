
# Repository-relative paths
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[2]

import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from sklearn.metrics import root_mean_squared_error
from sklearn.linear_model import LinearRegression

df = pd.read_csv((REPO_ROOT / "data/processed/clean_ai_adoption.csv"))

# --- PUNTO 6: Baseline Ingenuo (Adopción 2026 = Predicción 2027) ---
# Evaluamos qué error tendría usar el año t-1 para predecir el año t (ej. 2025 -> 2026)
df_2025 = df[df["year"] == 2025][["province", "industry", "ai_adoption"]].rename(columns={"ai_adoption": "pred_naive"})
df_2026 = df[df["year"] == 2026][["province", "industry", "ai_adoption"]].rename(columns={"ai_adoption": "actual_2026"})
naive_df = df_2026.merge(df_2025, on=["province", "industry"], how="inner")
naive_rmse = root_mean_squared_error(naive_df["actual_2026"], naive_df["pred_naive"])
print(f"Baseline Ingenuo (t-1 -> t) RMSE: {naive_rmse:.4f}")
# Temporal validation: train 2024-2025, test 2026
train = df[df["year"] < 2026]

X_train = pd.get_dummies(
    train[["year", "province", "industry"]],
    drop_first=True
)

X_test = naive_df[["province", "industry"]].copy()
X_test["year"] = 2026

X_test = pd.get_dummies(
    X_test[["year", "province", "industry"]],
    drop_first=True
).reindex(columns=X_train.columns, fill_value=0)

model = LinearRegression()
model.fit(X_train, train["ai_adoption"])

preds = np.clip(model.predict(X_test), 0, 1)

ols_rmse = root_mean_squared_error(
    naive_df["actual_2026"], preds
)

improvement = (1 - ols_rmse / naive_rmse) * 100

print(f"Temporal OLS RMSE: {ols_rmse:.4f}")
print(f"RMSE reduction vs baseline: {improvement:.2f}%")

# --- PUNTO 15: Diagnósticos Estadísticos del OLS ---
X = pd.get_dummies(df[["year", "province", "industry"]], drop_first=True, dtype=float)
X = sm.add_constant(X)
y = df["ai_adoption"]

ols_model = sm.OLS(y, X).fit()

# 1. Residuos y rango de predicciones
preds = ols_model.fittedvalues
out_of_bounds = ((preds < 0) | (preds > 1)).sum()
print(f"Predicciones dentro de la muestra fuera de [0, 1]: {out_of_bounds}")

# Verificar también las predicciones de 2027
pred_2027 = pd.read_csv((REPO_ROOT / "outputs/tables/canada_2027_predictions.csv"))
oob_2027 = ((pred_2027["predicted_2027_adoption"] < 0) | (pred_2027["predicted_2027_adoption"] > 1)).sum()
print(f"Predicciones 2027 fuera de [0, 1]: {oob_2027}")

# 2. Prueba de Heterocedasticidad (Breusch-Pagan)
bp_test = het_breuschpagan(ols_model.resid, ols_model.model.exog)
print(f"Breusch-Pagan p-value: {bp_test[1]:.4e} (Si < 0.05 hay heterocedasticidad -> usar errores robustos HC3)")

# 3. Observaciones influyentes (Distancia de Cook > 4/N)
influence = ols_model.get_influence()
cooks_d = influence.cooks_distance[0]
threshold = 4 / len(df)
influential_count = (cooks_d > threshold).sum()
print(f"Observaciones influyentes (Cook's D > {threshold:.4f}): {influential_count} de {len(df)}")
# HC3 robust standard errors
ols_robust = ols_model.get_robustcov_results(
    cov_type="HC3"
)

print("\n--- OLS with HC3 Robust Standard Errors ---")
print(ols_robust.summary())
# 2027 industry-level confidence intervals
future = pd.read_csv((REPO_ROOT / "outputs/tables/canada_2027_predictions.csv"))

X_future = pd.get_dummies(
    future[["year", "province", "industry"]],
    drop_first=True,
    dtype=float
)

X_future = sm.add_constant(
    X_future, has_constant="add"
).reindex(columns=X.columns, fill_value=0)

X_sector = X_future.groupby(future["industry"]).mean()

sector_ci = ols_robust.get_prediction(
    X_sector
).summary_frame(alpha=0.05)

sector_ci = sector_ci[
    ["mean", "mean_ci_lower", "mean_ci_upper"]
] * 100

print("\n--- 2027 Industry Confidence Intervals (%) ---")
print(sector_ci.round(2))

sector_ci.to_csv((REPO_ROOT / "outputs/tables/industry_2027_confidence_intervals.csv"))