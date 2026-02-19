#!/usr/bin/env python3
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from scipy import stats

COLOR_SCHEME = {
    'USA300': '#117733',
    'SAWL001': '#CC6677',
}


def set_publication_style():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 10,
        'axes.linewidth': 1,
        'axes.labelsize': 12,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
    })


def compare_two_groups(g1, g2, paired=False):
    g1, g2 = np.array(g1).flatten(), np.array(g2).flatten()
    g1, g2 = g1[~np.isnan(g1)], g2[~np.isnan(g2)]

    _, p1 = stats.shapiro(g1) if len(g1) >= 3 else (0, 1)
    _, p2 = stats.shapiro(g2) if len(g2) >= 3 else (0, 1)
    g1_normal = p1 > 0.05
    g2_normal = p2 > 0.05

    if g1_normal and g2_normal:
        if paired:
            stat, p = stats.ttest_rel(g1, g2)
            test_name = 'Paired t-test'
        else:
            stat, p = stats.ttest_ind(g1, g2)
            test_name = 'Independent t-test'
    else:
        if paired:
            stat, p = stats.wilcoxon(g1, g2)
            test_name = 'Wilcoxon signed-rank'
        else:
            stat, p = stats.mannwhitneyu(g1, g2, alternative='two-sided')
            test_name = 'Mann-Whitney U'

    return {'test': test_name, 'statistic': stat, 'pvalue': p}


def get_significance_stars(p):
    if p < 0.001:
        return '***'
    elif p < 0.01:
        return '**'
    elif p < 0.05:
        return '*'
    else:
        return 'ns'

CONDITIONS = [
    ('USA300',      'USA300',       False),
    ('SAWL001',     'SAWL001',      False),
    ('USA300-Oxa',  'USA300',       True),
    ('SAWL001-Oxa', 'SAWL001',      True),
]

X_LABELS = [
    'USA300',
    'SAWL001',
    'USA300\n+Oxa',
    'SAWL001\n+Oxa',
]

COMPARISONS = [
    (0, 1, 'strain'),
    (2, 3, 'strain_oxa'),
    (0, 2, 'oxa_usa300'),
    (1, 3, 'oxa_sawl001'),
]

def load_data(data_path: Path) -> dict[str, np.ndarray]:
    df = pd.read_csv(data_path, sep='\t')

    data = {}
    for col_name, _, _ in CONDITIONS:
        if col_name not in df.columns:
            raise ValueError(f"열 '{col_name}'을 TSV에서 찾을 수 없습니다. "
                             f"실제 열: {list(df.columns)}")
        values = df[col_name].dropna().values.astype(float)
        data[col_name] = values

    return data

def run_statistics(data: dict[str, np.ndarray]) -> list[dict]:
    col_names = [cond[0] for cond in CONDITIONS]
    results = []

    for i, j, label in COMPARISONS:
        g1 = data[col_names[i]]
        g2 = data[col_names[j]]
        res = compare_two_groups(g1, g2, paired=False)

        stars = get_significance_stars(res['pvalue'])
        results.append({
            'i': i,
            'j': j,
            'label': label,
            'pvalue': res['pvalue'],
            'test': res['test'],
            'stars': stars,
        })

        print(f"  {col_names[i]} vs {col_names[j]}: "
              f"p={res['pvalue']:.4f} ({stars}), 검정={res['test']}")

    return results

def draw_significance_bracket(
    ax: plt.Axes,
    x1: float,
    x2: float,
    y_top: float,
    stars: str,
    bracket_height: float = 0.3,
    fontsize: float = 11,
) -> float:
    y_line = y_top
    y_tip  = y_line - bracket_height

    ax.plot([x1, x2], [y_line, y_line], color='black', linewidth=0.8, clip_on=False)
    ax.plot([x1, x1], [y_tip, y_line], color='black', linewidth=0.8, clip_on=False)
    ax.plot([x2, x2], [y_tip, y_line], color='black', linewidth=0.8, clip_on=False)

    x_mid = (x1 + x2) / 2
    ax.text(
        x_mid, y_line + bracket_height * 0.15,
        stars,
        ha='center', va='bottom',
        fontsize=fontsize,
        color='black',
    )

    return y_line

def plot_violin_strip(
    data: dict[str, np.ndarray],
    stat_results: list[dict],
    ax: plt.Axes,
) -> None:
    col_names = [cond[0] for cond in CONDITIONS]
    n_groups  = len(CONDITIONS)
    positions = list(range(n_groups))

    group_data = [data[col] for col in col_names]

    parts = ax.violinplot(
        group_data,
        positions=positions,
        widths=0.6,
        showmeans=False,
        showmedians=True,
        showextrema=False,
    )

    for idx, (pc, (_, strain_key, is_oxa)) in enumerate(
        zip(parts['bodies'], CONDITIONS)
    ):
        color = COLOR_SCHEME[strain_key]
        alpha = 0.45 if is_oxa else 0.65
        pc.set_facecolor(color)
        pc.set_edgecolor(color)
        pc.set_alpha(alpha)

    parts['cmedians'].set_colors(['black'] * n_groups)
    parts['cmedians'].set_linewidth(1.5)
    parts['cmedians'].set_alpha(0.9)

    rng = np.random.default_rng(seed=42)

    for idx, (col_name, strain_key, is_oxa) in enumerate(CONDITIONS):
        vals = data[col_name]
        color = COLOR_SCHEME[strain_key]

        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        x_pos  = idx + jitter

        ax.scatter(
            x_pos, vals,
            color=color,
            s=20,
            alpha=0.85,
            linewidths=0.3,
            edgecolors='white',
            zorder=5,
        )

    all_vals = np.concatenate(list(data.values()))
    y_max    = float(np.nanmax(all_vals))
    y_range  = y_max - float(np.nanmin(all_vals))

    bracket_gap    = y_range * 0.07
    bracket_height = y_range * 0.04

    y_base = y_max + y_range * 0.08

    sorted_results = sorted(
        stat_results,
        key=lambda r: r['j'] - r['i'],
    )

    y_top_at = {i: y_base for i in range(n_groups)}

    for res in sorted_results:
        if res['stars'] == 'ns':
            continue

        i, j = res['i'], res['j']

        y_start = max(y_top_at[k] for k in range(i, j + 1)) + bracket_gap

        draw_significance_bracket(
            ax,
            x1=float(i),
            x2=float(j),
            y_top=y_start,
            stars=res['stars'],
            bracket_height=bracket_height,
        )

        new_top = y_start + bracket_height * 0.3
        for k in range(i, j + 1):
            y_top_at[k] = max(y_top_at[k], new_top)

    ax.set_xticks(positions)
    ax.set_xticklabels(X_LABELS, fontsize=10)
    ax.set_xlim(-0.6, n_groups - 0.4)

    final_y_top = max(y_top_at.values()) + bracket_height * 2
    ax.set_ylim(bottom=0, top=final_y_top)

    ax.set_ylabel('mecA relative expression\n(2$^{-\\Delta\\Delta Ct}$)', labelpad=6)
    ax.set_xlabel('')

    legend_patches = [
        mpatches.Patch(
            facecolor=COLOR_SCHEME['USA300'],
            edgecolor=COLOR_SCHEME['USA300'],
            alpha=0.7,
            label='USA300',
        ),
        mpatches.Patch(
            facecolor=COLOR_SCHEME['SAWL001'],
            edgecolor=COLOR_SCHEME['SAWL001'],
            alpha=0.7,
            label='SAWL001',
        ),
    ]
    legend_patches.append(
        mpatches.Patch(
            facecolor='grey',
            edgecolor='grey',
            alpha=0.35,
            label='+Oxacillin (lighter shade)',
        )
    )

    ax.legend(
        handles=legend_patches,
        loc='upper right',
        frameon=False,
        fontsize=8,
        handlelength=1.2,
        handleheight=0.9,
    )

def save_figure(fig: plt.Figure, output_dir: Path) -> None:
    svg_dir = output_dir / 'svg'
    svg_dir.mkdir(parents=True, exist_ok=True)

    svg_path = svg_dir / 'Figure_1d.svg'

    fig.savefig(svg_path, format='svg')

    print(f"Saved: {svg_path}")

def main():
    script_dir = Path(__file__).parent
    repo_root  = script_dir.parent
    data_path  = repo_root / 'data' / 'Figure_1d.tsv'
    output_dir = repo_root / 'outputs'

    print("데이터 로딩 중...")
    data = load_data(data_path)

    for col_name, _, _ in CONDITIONS:
        vals = data[col_name]
        print(f"  {col_name}: n={len(vals)}, "
              f"mean={np.mean(vals):.3f}, median={np.median(vals):.3f}")

    print("\n통계 검정 실행 중...")
    stat_results = run_statistics(data)

    set_publication_style()

    fig, ax = plt.subplots(figsize=(5, 5))

    plot_violin_strip(data, stat_results, ax)

    fig.tight_layout()

    save_figure(fig, output_dir)

    plt.close(fig)
    print("\nFigure 1d 완료.")

if __name__ == '__main__':
    main()
