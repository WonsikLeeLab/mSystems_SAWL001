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
    'USA300':      '#117733',
    'SAWL001':     '#CC6677',
    'USA300-Oxa':  '#DDCC77',
    'SAWL001-Oxa': '#E8A0AA',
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
        test_name = "t-test"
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
                              stars: str, h: float = None, lw: float = 0.8,
                              color: str = 'black'):
    if h is None:
        h = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.03
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y],
            lw=lw, c=color)
    ax.text((x1 + x2) / 2, y + h * 1.1, stars,
            ha='center', va='bottom', fontsize=9, color=color)

def main():
    script_dir = Path(__file__).parent
    data_path = script_dir.parent / 'data' / 'Figure_2c.tsv'
    output_dir = script_dir.parent / 'outputs'
    svg_dir = output_dir / 'svg'

    svg_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path, sep='\t')
    print(f"데이터 로드 완료: {data_path}")
    print(df.describe())

    strains = ['USA300', 'SAWL001', 'USA300-Oxa', 'SAWL001-Oxa']
    colors = [COLOR_SCHEME[s] for s in strains]

    groups = {s: df[s].dropna().values for s in strains}
    means = {s: np.mean(v) for s, v in groups.items()}
    sems  = {s: np.std(v, ddof=1) / np.sqrt(len(v)) for s, v in groups.items()}

    comparison_pairs = [
        ('USA300', 'SAWL001',     'USA300 vs SAWL001',      'black'),
        ('USA300', 'USA300-Oxa',  'USA300 vs USA300-Oxa',   '#117733'),
        ('SAWL001', 'SAWL001-Oxa','SAWL001 vs SAWL001-Oxa', '#CC6677'),
    ]

    pairwise_results = []
    for s1, s2, label, bracket_color in comparison_pairs:
        result = compare_two_groups(groups[s1], groups[s2])
        stars = get_significance_stars(result['pvalue'])
        print(f"  {label}: {result['test']}, p = {result['pvalue']:.4f} ({stars})")
        pairwise_results.append((s1, s2, result, stars, bracket_color))

    set_publication_style()
    fig, ax = plt.subplots(figsize=(4.5, 4.5))

    x_pos = {s: i for i, s in enumerate(strains)}
    x = np.arange(len(strains))
    bar_width = 0.60

    for i, s in enumerate(strains):
        ax.bar(i, means[s], width=bar_width, color=colors[i],
               edgecolor='black', linewidth=0.6, alpha=0.85, zorder=2)
        ax.errorbar(i, means[s], yerr=sems[s], fmt='none',
                    ecolor='black', elinewidth=0.8,
                    capsize=3, capthick=0.8, zorder=3)

    rng = np.random.default_rng(42)
    for i, s in enumerate(strains):
        group = groups[s]
        jitter = rng.uniform(-0.09, 0.09, size=len(group))
        ax.scatter(i + jitter, group,
                   color='black', s=18, alpha=0.75, zorder=4,
                   linewidths=0.3, edgecolors='black')

    all_vals = np.concatenate(list(groups.values()))
    y_max_bar = max(means[s] + sems[s] for s in strains)
    y_max_pts = np.max(all_vals)
    y_top_data = max(y_max_bar, y_max_pts)

    h = y_top_data * 0.06
    gap = y_top_data * 0.12

    bracket_levels = {
        ('USA300', 'USA300-Oxa'):  0,
        ('SAWL001', 'SAWL001-Oxa'): 0,
        ('USA300', 'SAWL001'):      1,
    }

    for (s1, s2, result, stars, bracket_color) in pairwise_results:
        pair_key = (s1, s2)
        level = bracket_levels.get(pair_key, 0)
        y_bracket = y_top_data * 1.06 + level * gap
        add_significance_bracket(ax,
                                  x_pos[s1], x_pos[s2],
                                  y_bracket, stars,
                                  h=h, color=bracket_color)

    ax.set_xticks(x)
    ax.set_xticklabels(
        ['USA300', 'SAWL001', 'USA300\n+Oxa', 'SAWL001\n+Oxa'],
        fontsize=8
    )
    ax.set_ylabel('relative optical density', fontsize=9)
    ax.set_xlabel('')

    max_bracket_y = y_top_data * 1.06 + max(bracket_levels.values()) * gap
    y_top = max_bracket_y + h * 4
    ax.set_ylim(0, y_top)

    import matplotlib.patches as mpatches
    legend_patches = [
        mpatches.Patch(facecolor=COLOR_SCHEME['USA300'],      label='USA300'),
        mpatches.Patch(facecolor=COLOR_SCHEME['SAWL001'],     label='SAWL001'),
        mpatches.Patch(facecolor=COLOR_SCHEME['USA300-Oxa'],  label='USA300+Oxa'),
        mpatches.Patch(facecolor=COLOR_SCHEME['SAWL001-Oxa'], label='SAWL001+Oxa'),
    ]
    ax.legend(handles=legend_patches, fontsize=7, frameon=False,
              loc='upper left', ncol=2, columnspacing=0.8,
              handlelength=1.0, handleheight=0.8)

    ax.set_title('Biofilm Formation', fontsize=10, fontweight='bold', pad=6)

    plt.tight_layout()

    svg_path = svg_dir / 'Figure_2c.svg'
    fig.savefig(svg_path)
    plt.close()

    print(f"\n저장 완료:")
    print(f"  SVG: {svg_path}")

if __name__ == '__main__':
    main()
