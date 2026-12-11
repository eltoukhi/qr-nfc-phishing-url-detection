"""Redraw Figs 2 to 5 from the ten-run results."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 9,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#333333', 'figure.dpi': 300})
OUT = './results/pipeline/'

# ---- Fig 2: mean absolute SHAP value, averaged over the ten runs ----
sel = pd.read_csv('./shap_selection.csv')
avg = sel.groupby('feature').mean_abs_shap.mean().sort_values(ascending=False).head(20)
fig, ax = plt.subplots(figsize=(7.2, 5.2))
y = np.arange(len(avg))[::-1]
ax.barh(y, avg.values, color='#4C72B0', height=0.68)
ax.set_yticks(y)
ax.set_yticklabels([f.replace('_', ' ') for f in avg.index])
ax.set_xlabel('Mean absolute SHAP value')
ax.set_xlim(0, avg.values.max() * 1.12)
for yy, v in zip(y, avg.values):
    ax.text(v + avg.values.max() * 0.015, yy, '%.3f' % v, va='center', fontsize=7.5)
ax.set_title('Top 20 URL features by mean absolute SHAP value (ten runs)', fontsize=9.5)
fig.tight_layout()
fig.savefig(OUT + 'fig2_shap.png', bbox_inches='tight')
plt.close(fig)

# ---- Fig 3: feature-selection ablation ----
ab = pd.read_csv('./results/pipeline/ablation.csv')
order = ['All 24 features', 'SHAP top 20', 'LightGBM gain top 20', 'Random 20',
         'Reverse SHAP (bottom 20)']
g = ab.groupby('featureset').f1.agg(['mean', 'std']).reindex(order)
fig, ax = plt.subplots(figsize=(7.4, 3.35))
x = np.arange(len(g))
ax.bar(x, g['mean'], yerr=g['std'], capsize=4, color='#4C72B0', width=0.6,
       error_kw=dict(elinewidth=0.9, ecolor='#333333'))
ax.set_xticks(x)
ax.set_xticklabels(['All 24', 'SHAP top 20', 'Gain top 20', 'Random 20', 'Reverse SHAP'], fontsize=8.5)
ax.set_ylabel('Test F1-score (%)')
lo = (g['mean'] - g['std']).min()
ax.set_ylim(np.floor(lo * 10) / 10 - 0.1, 99.95)
ax.set_title('Feature-selection ablation, ten runs (mean \u00b1 SD)', fontsize=9.5)
for xx, (m, s) in zip(x, g.values):
    ax.text(xx, m + s + 0.03, '%.2f' % m, ha='center', fontsize=7.5)
fig.tight_layout()
fig.savefig(OUT + 'fig3_ablation.png', bbox_inches='tight')
plt.close(fig)

# ---- Fig 4: F1 against the number of selected features ----
ks = pd.read_csv('./results/pipeline/ksweep.csv')
g = ks.groupby('k').f1.agg(['mean', 'std'])
fig, ax = plt.subplots(figsize=(7.0, 3.4))
ax.errorbar(g.index, g['mean'], yerr=g['std'], marker='o', ms=4, lw=1.2, capsize=3,
            color='#4C72B0', ecolor='#333333')
ax.set_xlabel('Number of SHAP-selected features k')
ax.set_ylabel('Test F1-score (%)')
ax.set_xticks(list(g.index))
ax.set_ylim((g['mean'] - g['std']).min() - 0.05, (g['mean'] + g['std']).max() + 0.05)
ax.set_title('F1-score against the number of SHAP-selected features, ten runs', fontsize=9.5)
fig.tight_layout()
fig.savefig(OUT + 'fig4_k.png', bbox_inches='tight')
plt.close(fig)

# ---- Fig 5: misclassified URLs by length, first test partition ----
er = pd.read_csv('./results/pipeline/errors.csv')
e = er[er.seed == 42]
labels = ['1\u201330', '31\u201360', '61\u2013100', '>100']
fig, ax = plt.subplots(figsize=(7.2, 3.4))
x = np.arange(len(e))
ax.bar(x - 0.19, e.fp.values, width=0.36, label='False positives', color='#4C72B0')
ax.bar(x + 0.19, e.fn.values, width=0.36, label='False negatives', color='#DD8452')
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_xlabel('URL length (characters)')
ax.set_ylabel('Misclassified URLs')
ax.legend(frameon=False, fontsize=8)
for xx, (fp, fn, n) in zip(x, e[['fp', 'fn', 'n_test']].values):
    ax.text(xx, max(fp, fn) + 1.2, '%d / %d' % (fp, fn), ha='center', fontsize=7.5)
ax.text(0.99, 0.95, 'labels: FP / FN;  %s test URLs in total' % format(int(e.n_test.sum()), ','),
        transform=ax.transAxes, ha='right', fontsize=7.5)
ax.set_title('Misclassified URLs by URL length (first test partition)', fontsize=9.5)
fig.tight_layout()
fig.savefig(OUT + 'fig5_errors.png', bbox_inches='tight')
plt.close(fig)
print('figures written')
