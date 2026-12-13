"""Generate the consolidated results table and the actual 2x2 strategy matrix."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / 'outputs/tables'
FIGURES = ROOT / 'outputs/figures'
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

hist = pd.read_csv(ROOT / 'data/processed/clean_ai_adoption.csv')
strategy = pd.read_csv(TABLES / 'canada_2027_strategy_with_us_dep.csv')
ci = pd.read_csv(TABLES / 'industry_2027_confidence_intervals.csv')
if 'industry' not in ci.columns:
    raise ValueError(f'CI CSV must contain industry. Found: {ci.columns.tolist()}')

observed = (hist.loc[hist['year'].eq(2026)]
            .groupby('industry', as_index=False)['ai_adoption'].mean()
            .rename(columns={'ai_adoption': 'observed_2026'}))
required = ['industry', 'predicted_2027_adoption', 'ai_market_potential_m',
            'us_tech_dep_pct', 'strategic_quadrant']
result = strategy[required].merge(observed, on='industry', validate='one_to_one', how='outer', indicator=True)
if not result['_merge'].eq('both').all():
    raise ValueError('Observed and strategy industry keys differ.')
result = result.drop(columns='_merge').merge(
    ci[['industry', 'mean', 'mean_ci_lower', 'mean_ci_upper']],
    on='industry', validate='one_to_one', how='outer', indicator=True)
if len(result) != 16 or not result['_merge'].eq('both').all() or result.isna().any().any():
    raise ValueError('Expected 16 complete, uniquely matched industries.')

# The confidence-interval CSV may be stored as proportions or percentages.
for multiplier in (1.0, 100.0):
    if np.allclose(result['mean'] * multiplier,
                   result['predicted_2027_adoption'] * 100, atol=0.011, rtol=0):
        break
else:
    raise ValueError('CI means do not match the main OLS projections.')
result['observed_pct'] = result['observed_2026'] * 100
result['projected_pct'] = result['predicted_2027_adoption'] * 100
result['ci_lower_pct'] = result['mean_ci_lower'] * multiplier
result['ci_upper_pct'] = result['mean_ci_upper'] * multiplier
if not ((result['ci_lower_pct'] <= result['projected_pct'] + 0.011) &
        (result['ci_upper_pct'] >= result['projected_pct'] - 0.011)).all():
    raise ValueError('Confidence bounds do not contain the projected means.')
result['scale_bn'] = result['ai_market_potential_m'] / 1000
result['quadrant'] = result['strategic_quadrant'].str.extract(r'\b(Q[1-4])\b', expand=False)
mx = result['scale_bn'].median()
my = result['us_tech_dep_pct'].median()
expected = np.where(result['scale_bn'] >= mx,
                    np.where(result['us_tech_dep_pct'] >= my, 'Q1', 'Q2'),
                    np.where(result['us_tech_dep_pct'] >= my, 'Q3', 'Q4'))
if not (result['quadrant'] == expected).all():
    raise ValueError('Stored quadrants do not match median thresholds.')
result = result.sort_values('scale_bn', ascending=False).reset_index(drop=True)
result['id'] = np.arange(1, len(result) + 1)
result['industry_short'] = result['industry'].str.replace(r'\s*\[[^]]+\]$', '', regex=True)

out = pd.DataFrame({
    'Industry': result['industry_short'],
    '2026 observed (%)': result['observed_pct'].map('{:.2f}'.format),
    '2027 projected (%)': result['projected_pct'].map('{:.2f}'.format),
    '95% CI (%)': [f'{a:.2f}–{b:.2f}' for a,b in zip(result['ci_lower_pct'],result['ci_upper_pct'])],
    'Economic scale (CAD bn, chained 2017)': result['scale_bn'].map('{:.2f}'.format),
    'Direct US IT exposure (%)': result['us_tech_dep_pct'].map('{:.4f}'.format),
    'Quadrant': result['quadrant'],
})
out.to_csv(TABLES / 'table3_industry_prioritization.csv', index=False, encoding='utf-8-sig')
out.to_csv(TABLES / 'table3_industry_prioritization.tsv', index=False, sep='\t', encoding='utf-8-sig')
markdown = '| ' + ' | '.join(out.columns) + ' |\n' + '| ' + ' | '.join(['---']*len(out.columns)) + ' |\n'
markdown += '\n'.join('| ' + ' | '.join(row) + ' |' for row in out.astype(str).itertuples(index=False, name=None))
(TABLES / 'table3_industry_prioritization.md').write_text(markdown+'\n', encoding='utf-8')
print(markdown)

colors = {'Q1':'#145E75','Q2':'#357E59','Q3':'#A36226','Q4':'#666B78'}
fig, (ax, key) = plt.subplots(1, 2, figsize=(13, 7), gridspec_kw={'width_ratios':[1.6,1]})
ax.set_yscale('log')
if (result['us_tech_dep_pct'] <= 0).any():
    raise ValueError('Log-scale plot requires positive exposure values.')
ax.axvline(mx, color='#69717C', linestyle='--', linewidth=1.2)
ax.axhline(my, color='#69717C', linestyle='--', linewidth=1.2)
ax.set_xlim(0, result['scale_bn'].max()*1.13)
ax.set_ylim(result['us_tech_dep_pct'].min()/1.55, result['us_tech_dep_pct'].max()*1.8)
# Put close neighbours in separate callouts without moving their coordinates.
close_ids = set()
for a in range(len(result)):
    for b in range(a+1, len(result)):
        r, s = result.iloc[a], result.iloc[b]
        if abs(r.scale_bn-s.scale_bn)<2.2 and abs(np.log(r.us_tech_dep_pct/s.us_tech_dep_pct))<0.09:
            close_ids.update((r.id, s.id))
            for point, offset in [(r, (15,-23)), (s, (-15,-23))]:
                ax.annotate(str(point.id), xy=(point.scale_bn,point.us_tech_dep_pct), xytext=offset,
                            textcoords='offset points', ha='center', fontsize=9, weight='bold',
                            color=colors[point.quadrant], arrowprops={'arrowstyle':'-','color':colors[point.quadrant]})
for row in result.itertuples():
    close = row.id in close_ids
    ax.scatter(row.scale_bn, row.us_tech_dep_pct, s=23 if close else 170,
               color=colors[row.quadrant], edgecolor='white', linewidth=0.6, zorder=3)
    if not close:
        ax.text(row.scale_bn, row.us_tech_dep_pct, str(row.id), ha='center', va='center',
                color='white', fontsize=8, weight='bold', zorder=4)
ax.set_yticks([.03,.05,.1,.2,.5,1,2])
ax.set_yticklabels(['0.03','0.05','0.10','0.20','0.50','1.00','2.00'])
for x,y,label,ha,va in [(0.02,.98,'Q3 · Specialized Tech Niche','left','top'),(.98,.98,'Q1 · Competitive Capture / Substitution','right','top'),(.02,.02,'Q4 · Low Priority','left','bottom'),(.98,.02,'Q2 · Domestic Greenfield','right','bottom')]:
    ax.text(x,y,label,transform=ax.transAxes,ha=ha,va=va,fontsize=8.5,color='#374151',bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=2))
ax.set_xlabel('Adoption-adjusted economic scale (CAD bn, chained 2017 dollars)')
ax.set_ylabel('Direct US IT services exposure (% of gross output; log scale)')
ax.grid(axis='y', alpha=.15)
key.axis('off')
key.text(0, 1, 'Industry key', fontsize=12, weight='bold', va='top')
for row in result.itertuples():
    label = row.industry_short
    if len(label)>61:
        label = 'Administrative and support services'
    key.text(0, .94-(row.id-1)*.051, f'{row.id:>2}  {label}', fontsize=8.6, color=colors[row.quadrant], va='top')
fig.suptitle('Strategic industry prioritization matrix, Canada 2027', fontsize=16, weight='bold')
fig.text(.06,.025, f'Median thresholds: CAD {mx:.2f} bn and {my:.4f}%. Source: author’s calculations using Statistics Canada and OECD data.', fontsize=9)
fig.tight_layout(rect=(0,.06,1,.93))
fig.savefig(FIGURES / 'figure_A5_strategic_matrix.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print(f'Created Table 3 and Figure A5. Median thresholds: {mx:.4f}, {my:.6f}.')
