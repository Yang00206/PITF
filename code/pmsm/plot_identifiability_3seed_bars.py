# -*- coding: utf-8 -*-
"""Same three-panel bar+errorbar style as Fig.2b, but built from the 3-seed
identification run: bar = mean of 3 seeds, error bar = +/- std across seeds,
annotation = CV across seeds (CVs) and CV across conditions (CVc)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FD = os.path.join(HERE, 'figure_data')
OUT = os.path.join(HERE, 'results_physics_pmsm')
d = pd.read_csv(os.path.join(FD, 'params_identifiability.csv'))
seeds = ['seed2026', 'seed2027', 'seed2028']
d['mean_seeds'] = d[seeds].mean(axis=1)
d['std_seeds'] = d[seeds].std(axis=1, ddof=1)

C_ORD = ['Cw', 'Cs', 'Cr']
G_ORD = ['Gsw', 'Gcs', 'Gsr_base', 'Gram']
K_ORD = ['k_skin', 'k_h', 'k_c', 'k_r_eddy', 'k_r_wind', 'k_gap']
LAB = {'Cw':r'$C_w$','Cs':r'$C_s$','Cr':r'$C_r$',
       'Gsw':r'$G_{sw}$','Gcs':r'$G_{cs}$','Gsr_base':r'$G_{sr,0}$','Gram':r'$G_{ra}$',
       'k_skin':r'$k_{skin}$','k_h':r'$k_h$','k_c':r'$k_c$',
       'k_r_eddy':r'$k_{r,e}$','k_r_wind':r'$k_{r,w}$','k_gap':r'$k_{gap}$'}
COL = {'C':'#F07E26','G':'#2F8F4E','k':'#2F5D8C'}

fig, axs = plt.subplots(1, 3, figsize=(13.6, 3.3),
                        gridspec_kw=dict(width_ratios=[3, 4, 6], wspace=0.30))

def panel(ax, order, unit, title, color):
    idx = d.set_index('parameter')
    vals = np.array([idx.loc[p,'mean_seeds'] for p in order])
    err  = np.array([idx.loc[p,'std_seeds']  for p in order])
    cvs  = np.array([idx.loc[p,'CV_across_seeds'] for p in order])
    cvc  = np.array([idx.loc[p,'CV_across_conditions'] for p in order])
    x = np.arange(len(order))
    ax.bar(x, vals, width=0.62, color=color, edgecolor='black', linewidth=0.9, zorder=2)
    ax.errorbar(x, vals, yerr=err, fmt='none', ecolor='black', elinewidth=1.1,
                capsize=4, capthick=1.1, zorder=3)
    ymax = float(np.max(vals + err))*1.42
    pad = ymax*0.035
    for xi, v, e, cs, cc in zip(x, vals, err, cvs, cvc):
        ax.text(xi, v+e+pad, f'CV$_s$={cs:.2f}', ha='center', va='bottom',
                fontsize=7.6, color='black', fontweight='bold')
        ax.text(xi, v+e+pad*2.6, f'CV$_c$={cc:.2f}', ha='center', va='bottom',
                fontsize=7.2, color='#666666')
    ax.set_xticks(x); ax.set_xticklabels([LAB[p] for p in order], fontsize=11)
    ax.set_ylabel(unit, fontsize=10.5)
    ax.set_title(title, fontsize=12.5, fontweight='bold')
    ax.set_ylim(0, ymax)
    ax.grid(True, axis='y', ls='--', alpha=0.55, zorder=0)
    for sp in ['top','right']: ax.spines[sp].set_visible(False)

panel(axs[0], C_ORD, 'J/K', 'Heat Capacities $C$', COL['C'])
panel(axs[1], G_ORD, 'W/K', 'Conductance $G$', COL['G'])
panel(axs[2], K_ORD, 'dimensionless', 'Loss Coefficients $k$', COL['k'])

fig.text(0.5, -0.02,
         'Bar: mean of three seeds; error bar: $\\pm$1 s.d. across seeds; '
         '$CV_s$: coefficient of variation across seeds; $CV_c$: across operating conditions.',
         ha='center', fontsize=8.8, color='#333333')
plt.savefig(os.path.join(OUT, 'param_identifiability_3seed_bars.png'), dpi=200, bbox_inches='tight')
plt.savefig(os.path.join(OUT, 'param_identifiability_3seed_bars.pdf'), bbox_inches='tight')
print('saved', os.path.join(OUT, 'param_identifiability_3seed_bars.png'))
