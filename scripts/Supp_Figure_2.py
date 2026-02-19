import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from scipy import stats

from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent
DATA_PATH = PROJECT_DIR / 'data' / 'Supp_Figure_2.tsv'
OUT_DIR = PROJECT_DIR / 'outputs'
OUT_DIR_SVG = OUT_DIR / 'svg'

import os
OUT_DIR_SVG.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH, sep='\t')
time = df['Time'].values

def parse_column(col):
    match = re.match(r'(\w+)_([\d.]+)-(\d+)', col)
    if match:
        return {
            'strain': match.group(1),
            'conc':   float(match.group(2)),
            'rep':    int(match.group(3))
        }
    return None

col_meta = {}
for col in df.columns:
    parsed = parse_column(col)
    if parsed:
        col_meta[col] = parsed

STRAINS = ['USA300', 'MW2', 'SAWL001']
CONCS   = sorted(
    {m['conc'] for m in col_meta.values()},
    reverse=True
)

def get_mean_sem(strain, conc):
    cols = [
        col for col, m in col_meta.items()
        if m['strain'] == strain and m['conc'] == conc
    ]
    if not cols:
        return None, None
    data = df[cols].values
    mean = data.mean(axis=1)
    sem  = stats.sem(data, axis=1, nan_policy='omit')
    return mean, sem

conc_for_norm = [c if c > 0 else 0.625 for c in CONCS]
log_concs     = np.log10(conc_for_norm)
norm          = mcolors.Normalize(vmin=log_concs.min(), vmax=log_concs.max())
cmap          = matplotlib.colormaps['viridis_r']

def conc_to_color(conc):
    val = conc if conc > 0 else 0.625
    return cmap(norm(np.log10(val)))

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 5),
    sharey=False,
    constrained_layout=False
)
fig.subplots_adjust(left=0.07, right=0.88, bottom=0.13, top=0.90, wspace=0.35)

PANEL_TITLES = {
    'USA300':  r'$\it{S. aureus}$ USA300',
    'MW2':     r'$\it{S. aureus}$ MW2',
    'SAWL001': r'$\it{S. aureus}$ SAWL001',
}

for ax, strain in zip(axes, STRAINS):
    for conc in CONCS:
        mean, sem = get_mean_sem(strain, conc)
        if mean is None:
            continue

        color = conc_to_color(conc)
        lw    = 1.6

        ax.plot(time, mean, color=color, linewidth=lw, zorder=3)

        ax.fill_between(
            time,
            mean - sem,
            mean + sem,
            color=color,
            alpha=0.20,
            linewidth=0,
            zorder=2
        )

    ax.set_title(PANEL_TITLES[strain], fontsize=11, pad=6)
    ax.set_xlabel('Time (min)', fontsize=10)
    ax.set_ylabel('OD$_{600}$', fontsize=10)
    ax.set_xlim(time.min(), time.max())
    ax.set_ylim(bottom=0)
    ax.tick_params(axis='both', labelsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

def fmt_conc(c):
    if c == 0:
        return '0'
    return str(int(c)) if c == int(c) else str(c)

legend_elements = [
    Line2D(
        [0], [0],
        color=conc_to_color(c),
        linewidth=2.2,
        label=f'{fmt_conc(c)} μg/mL'
    )
    for c in CONCS
]

fig.legend(
    handles=legend_elements,
    title='Oxacillin',
    title_fontsize=10,
    fontsize=9,
    loc='center right',
    bbox_to_anchor=(0.995, 0.50),
    frameon=True,
    framealpha=0.9,
    edgecolor='#cccccc',
    borderpad=0.8,
)

fig.suptitle(
    'Growth Curves under Oxacillin Treatment',
    fontsize=13,
    fontweight='bold',
    y=0.97
)

svg_path = OUT_DIR_SVG / 'data' / 'Supp_Figure_2.svg'

fig.savefig(svg_path, format='svg', dpi=300, bbox_inches='tight')

print(f'[완료] SVG 저장: {svg_path}')

plt.close(fig)
