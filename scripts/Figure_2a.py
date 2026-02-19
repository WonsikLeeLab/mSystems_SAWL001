#!/usr/bin/env python3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

def set_publication_style():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 9,
        'axes.titlesize': 10,
        'axes.labelsize': 9,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'axes.linewidth': 0.8,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'xtick.major.size': 3,
        'ytick.major.size': 3,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05,
    })

COLOR_SCHEME = {
    'USA300':  '#117733',
    'SAWL001': '#CC6677',
}

def test_normality(data: np.ndarray) -> bool:
    if len(data) < 3:
        return True
    _, p = stats.shapiro(data)
    return p > 0.05

def compare_two_groups(g1: np.ndarray, g2: np.ndarray) -> dict:
    n1_normal = test_normality(g1)
    n2_normal = test_normality(g2)
    if n1_normal and n2_normal:
        stat, pval = stats.ttest_ind(g1, g2)
        test_name = "Student's t-test"
    else:
        stat, pval = stats.mannwhitneyu(g1, g2, alternative='two-sided')
        test_name = 'Mann-Whitney U'
    return {'test': test_name, 'statistic': stat, 'pvalue': pval}

def get_significance_stars(pval: float) -> str:
    if pval < 0.001:
        return '***'
    elif pval < 0.01:
        return '**'
    elif pval < 0.05:
        return '*'
    else:
        return 'ns'

def add_significance_bracket(ax, x1: float, x2: float, y: float,
                              stars: str, h: float = None, lw: float = 0.8):
    if h is None:
        h = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.02
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=lw, c='black')
    ax.text((x1 + x2) / 2, y + h * 1.1, stars,
            ha='center', va='bottom', fontsize=9, color='black')

def main():
    script_dir = Path(__file__).parent
    data_path = script_dir.parent / 'data' / 'Figure_2a.tsv'
    output_dir = script_dir.parent / 'outputs'
    svg_dir = output_dir / 'svg'

    svg_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path, sep='\t')

    strains = ['USA300', 'SAWL001']
    colors = [COLOR_SCHEME[s] for s in strains]

    plot_data = []
    for strain in strains:
        for val in df[strain].dropna():
            plot_data.append({'Strain': strain, 'Value': val})
    plot_df = pd.DataFrame(plot_data)

    groups = [df[col].dropna().values for col in strains]

    result = compare_two_groups(groups[0], groups[1])
    stars = get_significance_stars(result['pvalue'])

    set_publication_style()
    fig, ax = plt.subplots(figsize=(3.5, 4.5))

    palette = {s: COLOR_SCHEME[s] for s in strains}

    parts = ax.violinplot([g for g in groups], positions=[0, 1], showmeans=False,
                          showmedians=True, showextrema=False)

    for idx, pc in enumerate(parts['bodies']):
        pc.set_facecolor(colors[idx])
        pc.set_edgecolor('black')
        pc.set_linewidth(0.8)
        pc.set_alpha(0.7)

    parts['cmedians'].set_color('black')
    parts['cmedians'].set_linewidth(1)
    parts['cmedians'].set_linestyle('--')

    rng = np.random.default_rng(42)
    for idx, group in enumerate(groups):
        jitter = rng.uniform(-0.08, 0.08, size=len(group))
        ax.scatter(idx + jitter, group,
                   color='black', s=18, alpha=0.75, zorder=4,
                   linewidths=0.3, edgecolors='black')

    y_max = max(g.max() for g in groups)
    bracket_y = y_max * 1.05
    add_significance_bracket(ax, 0, 1, bracket_y, stars)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(strains, fontsize=8)
    ax.set_ylabel('intracellular invasion (%)', fontsize=9)
    ax.set_xlabel('')

    ax.set_ylim(0, y_max * 1.25)

    plt.tight_layout()

    svg_path = svg_dir / 'Figure_2a.svg'
    fig.savefig(svg_path)
    plt.close()

    print(f"Saved: {svg_path}")

if __name__ == '__main__':
    main()
