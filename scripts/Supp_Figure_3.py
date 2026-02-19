#!/usr/bin/env python3
import sys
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
    'untreated':     '#999999',
    'ciprofloxacin': '#1F78B4',
    'gentamicin':    '#33A02C',
}


def test_normality(data: np.ndarray) -> bool:
    if len(data) < 3:
        return True
    _, p = stats.shapiro(data)
    return p > 0.05


def compare_multiple_groups(groups: list) -> dict:
    all_normal = all(test_normality(g) for g in groups)
    if all_normal:
        stat, pval = stats.f_oneway(*groups)
        return {'test': 'One-way ANOVA', 'statistic': stat, 'pvalue': pval}
    else:
        stat, pval = stats.kruskal(*groups)
        return {'test': 'Kruskal-Wallis', 'statistic': stat, 'pvalue': pval}


def compare_two_groups_post_hoc(g1: np.ndarray, g2: np.ndarray) -> float:
    n1_normal = test_normality(g1)
    n2_normal = test_normality(g2)
    if n1_normal and n2_normal:
        _, pval = stats.ttest_ind(g1, g2)
    else:
        _, pval = stats.mannwhitneyu(g1, g2, alternative='two-sided')
    return pval


def format_pvalue(pval: float) -> str:
    if pval < 0.001:
        return 'p < 0.001'
    elif pval < 0.01:
        return f'p = {pval:.3f}'
    elif pval < 0.05:
        return f'p = {pval:.3f}'
    else:
        return f'p = {pval:.3f}'


def add_significance_bracket(ax, x1: float, x2: float, y: float,
                              label: str, h: float = None, lw: float = 0.8):
    if h is None:
        h = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.02
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=lw, c='black')
    ax.text((x1 + x2) / 2, y + h * 1.1, label,
            ha='center', va='bottom', fontsize=7, color='black')


def main():
    script_dir = Path(__file__).parent
    data_path = script_dir.parent / 'data' / 'data' / 'Supp_Figure_3.tsv'
    output_dir = script_dir.parent / 'outputs'
    svg_dir = output_dir / 'svg'

    svg_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path, sep='\t')

    conditions = ['untreated', 'ciprofloxacin', 'gentamicin']
    colors = [COLOR_SCHEME[c] for c in conditions]

    groups = [df[col].dropna().values for col in conditions]
    means = [np.mean(g) for g in groups]
    sems = [np.std(g, ddof=1) / np.sqrt(len(g)) for g in groups]

    overall_result = compare_multiple_groups(groups)

    pairs = [
        (0, 1, 'untreated vs ciprofloxacin'),
        (0, 2, 'untreated vs gentamicin'),
        (1, 2, 'ciprofloxacin vs gentamicin'),
    ]
    pairwise_pvals = []
    for i, j, label in pairs:
        pval = compare_two_groups_post_hoc(groups[i], groups[j])
        pval_str = format_pvalue(pval)
        pairwise_pvals.append((i, j, pval, pval_str))

    set_publication_style()
    fig, ax = plt.subplots(figsize=(3.5, 4.5))

    x = np.arange(len(conditions))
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
    max_val = max(np.max(g) for g in groups)
    bracket_start = max(y_max_data, max_val) * 1.05
    y_step = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.12 if ax.get_ylim()[1] > 0 else bracket_start * 0.12

    ax.set_ylim(0, bracket_start + y_step * (len(pairwise_pvals) + 2))

    y_step = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.10
    h = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.02

    bracket_y = bracket_start
    for (i, j, pval, pval_str) in pairwise_pvals:
        add_significance_bracket(ax, x[i], x[j], bracket_y, pval_str, h=h)
        bracket_y += y_step

    ax.set_xticks(x)
    ax.set_xticklabels(['Untreated', 'Ciprofloxacin', 'Gentamicin'],
                       fontsize=8, rotation=15, ha='right')
    ax.set_ylabel('Relative expression', fontsize=9)
    ax.set_xlabel('')

    ax.text(0.97, 0.03,
            f"{overall_result['test']}\np = {overall_result['pvalue']:.4f}",
            transform=ax.transAxes, ha='right', va='bottom',
            fontsize=7, color='#444444',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                      edgecolor='#cccccc', linewidth=0.5))

    plt.tight_layout()

    svg_path = svg_dir / 'Supp_Figure_3.svg'
    fig.savefig(svg_path)
    plt.close()

    print(f"SVG: {svg_path}")


if __name__ == '__main__':
    main()
