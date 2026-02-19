#!/usr/bin/env python3
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D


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

COUNTRY_COLORS = {
    'Korea':     '#CC6677',
    'USA':       '#117733',
    'Japan':     '#88CCEE',
    'Sweden':    '#DDCC77',
    'Italy':     '#AA4499',
    'Australia': '#44AA99',
    'Other':     '#999999',
}

SAWL001_HIGHLIGHT_COLOR = '#E41A1C'

def load_data(data_path: Path) -> pd.DataFrame:
    df = pd.read_csv(data_path, sep='\t')

    df = df.sort_values('Rank', ascending=False).reset_index(drop=True)

    df['Country_Group'] = df['Country'].apply(
        lambda c: c if c in COUNTRY_COLORS else 'Other'
    )

    return df

def get_country_color(country: str) -> str:
    return COUNTRY_COLORS.get(country, COUNTRY_COLORS['Other'])

def plot_lollipop(df: pd.DataFrame, ax: plt.Axes) -> None:
    y_positions = np.arange(len(df))

    for i, row in df.iterrows():
        y = y_positions[i]
        x = row['Average_Distance']
        color = get_country_color(row['Country_Group'])
        is_sawl001 = (row['Strain'] == 'SAWL001')

        if is_sawl001:
            ax.hlines(y=y, xmin=0, xmax=x, colors=SAWL001_HIGHLIGHT_COLOR,
                      linewidth=2.0, zorder=2)
        else:
            ax.hlines(y=y, xmin=0, xmax=x, colors=color,
                      linewidth=0.8, alpha=0.7, zorder=2)

        if is_sawl001:
            ax.scatter(x, y, color=SAWL001_HIGHLIGHT_COLOR, s=80,
                       marker='*', zorder=4, edgecolors='black',
                       linewidths=0.5)
        else:
            ax.scatter(x, y, color=color, s=25,
                       marker='o', zorder=3, alpha=0.85,
                       edgecolors='white', linewidths=0.3)

def format_axes(df: pd.DataFrame, ax: plt.Axes) -> None:
    y_positions = np.arange(len(df))

    y_labels = [f"{row['Strain']} ({row['Rank']})" for _, row in df.iterrows()]
    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels, fontsize=7.5)

    for ticklabel, (_, row) in zip(ax.get_yticklabels(), df.iterrows()):
        if row['Strain'] == 'SAWL001':
            ticklabel.set_color(SAWL001_HIGHLIGHT_COLOR)
            ticklabel.set_fontweight('bold')

    ax.set_xlabel('Average Pairwise Distance', fontsize=10, labelpad=6)
    ax.set_xlim(left=0)

    ax.xaxis.set_major_formatter(
        plt.FuncFormatter(lambda v, _: f'{v:.3f}')
    )

    ax.xaxis.grid(True, linestyle='--', linewidth=0.4, color='#cccccc', alpha=0.8)
    ax.set_axisbelow(True)

    ax.set_title(
        'Ranking by Average Pairwise Distance to Reference Genomes',
        fontsize=10, fontweight='bold', pad=8
    )

def add_legend(ax: plt.Axes, df: pd.DataFrame) -> None:
    present_countries = df['Country_Group'].unique()
    country_handles = [
        mpatches.Patch(
            facecolor=COUNTRY_COLORS[c],
            edgecolor='none',
            label=c,
            alpha=0.85
        )
        for c in COUNTRY_COLORS if c in present_countries
    ]

    sawl_handle = Line2D(
        [0], [0],
        marker='*', color='w',
        markerfacecolor=SAWL001_HIGHLIGHT_COLOR,
        markersize=10,
        markeredgecolor='black',
        markeredgewidth=0.5,
        label='SAWL001 (Rank 1)'
    )

    handles = country_handles + [sawl_handle]
    ax.legend(
        handles=handles,
        title='Country / Highlight',
        title_fontsize=8,
        fontsize=7.5,
        loc='lower right',
        frameon=True,
        framealpha=0.9,
        edgecolor='#cccccc',
    )

def save_figure(fig: plt.Figure, output_dir: Path, stem: str = 'Supp_Figure_1') -> None:
    svg_dir = output_dir / 'svg'
    svg_dir.mkdir(parents=True, exist_ok=True)

    svg_path = svg_dir / f'{stem}.svg'

    fig.savefig(svg_path, format='svg')

    print(f"저장 완료:")
    print(f"  SVG: {svg_path}")

def main():
    script_dir = Path(__file__).parent
    repo_root  = script_dir.parent
    data_path  = repo_root / 'data' / 'Supp_Figure_1.tsv'
    output_dir = repo_root / 'outputs'

    df = load_data(data_path)
    n_strains = len(df)
    print(f"데이터 로드 완료: {data_path}")
    print(f"  균주 수: {n_strains}")
    print(f"  국가 목록: {df['Country'].unique().tolist()}")
    print(f"  거리 범위: {df['Average_Distance'].min():.6f} ~ {df['Average_Distance'].max():.6f}")

    set_publication_style()

    fig_height = max(8.0, n_strains * 0.25)
    fig, ax = plt.subplots(figsize=(7.0, fig_height))

    plot_lollipop(df, ax)

    format_axes(df, ax)

    add_legend(ax, df)

    fig.tight_layout()

    save_figure(fig, output_dir)

    plt.close(fig)
    print("Supp_Figure_1 완료.")

if __name__ == '__main__':
    main()
