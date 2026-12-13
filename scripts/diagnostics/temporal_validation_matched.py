"""Evaluate four temporal specifications on the identical 159 held-out keys."""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/tables'
OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(ROOT / 'data/processed/clean_ai_adoption.csv')
keys = ['province', 'industry']
assert not df.duplicated(keys + ['year']).any(), 'Duplicate panel keys'
assert len(df) == 478 and set(df['year']) == {2024, 2025, 2026}
train = df.loc[df['year'].isin([2024,2025])].copy()
train['t'] = train['year'] - 2024
wide = df.pivot(index=keys, columns='year', values='ai_adoption')
# Fix the evaluation sample before generating any prediction.
test = wide.dropna(subset=[2025,2026]).reset_index()
assert len(test) == 159, f'Expected 159 evaluation keys, found {len(test)}'
test['t'] = 2
# Cell-specific last observed annual change; fallback for the one missing 2024 cell.
# Estimate the fallback solely from the training years, not 2026.
training_changes = (wide[2025] - wide[2024]).dropna()
pooled_drift = training_changes.mean()
test['drift_fallback'] = test[2024].isna()
test['actual'] = test[2026]
test['persistence'] = test[2025]
test['drift'] = test[2025] + (test[2025]-test[2024]).fillna(pooled_drift)
additive = smf.ols('ai_adoption ~ t + C(industry) + C(province)', data=train).fit()
interaction = smf.ols('ai_adoption ~ t * C(industry) + C(province)', data=train).fit()
test['additive_ols'] = additive.predict(test)
test['interaction_ols'] = interaction.predict(test)
models = ['persistence','drift','additive_ols','interaction_ols']
for model in models:
    test[model] = test[model].clip(0,1)
assert test[['actual']+models].notna().all().all()
rmse = pd.DataFrame({'model':models, 'n':len(test),
    'rmse':[np.sqrt(np.mean((test['actual']-test[m])**2)) for m in models]})
base = rmse.loc[rmse['model'].eq('persistence'),'rmse'].iloc[0]
rmse['rmse_reduction_vs_persistence_pct'] = (1-rmse['rmse']/base)*100
rmse.to_csv(OUT / 'temporal_validation_matched_metrics.csv', index=False)
test[keys+['actual','drift_fallback']+models].to_csv(OUT/'temporal_validation_matched_predictions.csv', index=False)
print('\n--- Temporal evaluation: same 159 keys for every model ---')
print(rmse.to_string(index=False, float_format=lambda x: f'{x:.6f}'))
print(f'Pooled training drift: {pooled_drift:.6f}')
print(f'Drift fallback used for {test.drift_fallback.sum()} cells:')
print(test.loc[test.drift_fallback,keys].to_string(index=False))
print('All predictions clipped to [0,1]; all regressions fitted on 2024–2025 only.')
