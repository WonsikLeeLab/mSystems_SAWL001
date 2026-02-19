#!/usr/bin/env python3
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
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
    'SAWL001': '#CC6677',
    'dCas9-blaR1': '#DEB887',
}


def test_normality(data):
    if len(data) < 3:
        return True
    _, p = stats.shapiro(data)
    return p > 0.05


def compare_two_groups(g1, g2):
    n1_normal = test_normality(g1)
    n2_normal = test_normality(g2)

    if n1_normal and n2_normal:
        stat, pval = stats.ttest_ind(g1, g2)
        test_name = "Student's t-test"
    else:
        stat, pval = stats.mannwhitneyu(g1, g2, alternative='two-sided')
        test_name = 'Mann-Whitney U'

    return {'test': test_name, 'statistic': stat, 'pvalue': pval}


def get_significance_stars(pval):
    if pval < 0.0001:
        return '****'
    elif pval < 0.001:
        return '***'
    elif pval < 0.01:
        return '**'
    elif pval < 0.05:
        return '*'
    else:
        return 'ns'


def add_significance_bracket(ax, x1, x2, y, stars, h=None, lw=0.8):
    if h is None:
        h = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.03
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=lw, c='black')
    ax.text((x1 + x2) / 2, y + h * 1.1, stars,
            ha='center', va='bottom', fontsize=9, color='black')


def main():
    script_dir = Path(__file__).parent
    data_path = script_dir.parent / 'data' / 'Figure_5c.tsv'
    output_dir = script_dir.parent / 'outputs'
    svg_dir = output_dir / 'svg'

    svg_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path, sep='\t')

    strains = ['SAWL001', 'dCas9-blaR1']
    colors = [COLOR_SCHEME[s] for s in strains]

    groups = [df[col].dropna().values for col in strains]
    means = [np.mean(g) for g in groups]
    sems = [np.std(g, ddof=1) / np.sqrt(len(g)) for g in groups]

    result = compare_two_groups(groups[0], groups[1])
    stars = get_significance_stars(result['pvalue'])

    set_publication_style()
    fig, ax = plt.subplots(figsize=(2.8, 4.5))

    x = np.arange(len(strains))
    bar_width = 0.55

    ax.bar(x, means, width=bar_width, color=colors,
           edgecolor='black', linewidth=0.6, alpha=0.85, zorder=2)

    ax.errorbar(x, means, yerr=sems, fmt='none',
                ecolor='black', elinewidth=0.8, capsize=3, capthick=0.8, zorder=3)

    rng = np.random.default_rng(42)
    for xi, group in zip(x, groups):
        jitter = rng.uniform(-0.08, 0.08, size=len(group))
        ax.scatter(xi + jitter, group,
                   color='black', s=18, alpha=0.75, zorder=4,
                   linewidths=0.3, edgecolors='black')

    y_max_data = max(m + s for m, s in zip(means, sems))
    all_vals = np.concatenate(groups)
    y_top_data = max(y_max_data, np.max(all_vals))

    bracket_y = y_top_data * 1.08
    h = y_top_data * 0.05

    if stars != 'ns':
        add_significance_bracket(ax, x[0], x[1], bracket_y, stars, h=h)

    ax.set_xticks(x)
    ax.set_xticklabels(strains, fontsize=8)
    ax.set_ylabel('Relative blaR1 expression', fontsize=9)
    ax.set_xlabel('')

    y_top = (bracket_y + h * 3) if stars != 'ns' else (y_top_data * 1.2)
    ax.set_ylim(0, y_top)

    ax.text(0.97, 0.97,
            f"{result['test']}\np = {result['pvalue']:.4f} ({stars})",
            transform=ax.transAxes, ha='right', va='top',
            fontsize=7, color='#444444',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                      edgecolor='#cccccc', linewidth=0.5))

    plt.tight_layout()

    fig.savefig(svg_dir / 'Figure_5c.svg')
    plt.close()


if __name__ == '__main__':
    main()
