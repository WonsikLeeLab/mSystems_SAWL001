#!/usr/bin/env python3
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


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

COG_DESCRIPTIONS = {
    'A': 'RNA processing and modification',
    'B': 'Chromatin structure and dynamics',
    'C': 'Energy production and conversion',
    'D': 'Cell cycle control, cell division',
    'E': 'Amino acid transport and metabolism',
    'F': 'Nucleotide transport and metabolism',
    'G': 'Carbohydrate transport and metabolism',
    'H': 'Coenzyme transport and metabolism',
    'I': 'Lipid transport and metabolism',
    'J': 'Translation, ribosomal structure',
    'K': 'Transcription',
    'L': 'Replication, recombination and repair',
    'M': 'Cell wall/membrane biogenesis',
    'N': 'Cell motility',
    'O': 'Posttranslational modification',
    'P': 'Inorganic ion transport and metabolism',
    'Q': 'Secondary metabolites',
    'S': 'Function unknown',
    'T': 'Signal transduction mechanisms',
    'U': 'Intracellular trafficking',
    'V': 'Defense mechanisms',
    'W': 'Extracellular structures',
    'Z': 'Cytoskeleton',
    '-': 'Not assigned',
}

STRAIN_COLORS = {
    'USA300':  '#117733',
    'SAWL001': '#CC6677',
}

def load_data(data_path: Path) -> pd.DataFrame:
    df = pd.read_csv(data_path, sep='\t')

    df['USA300']  = pd.to_numeric(df['USA300'],  errors='coerce').fillna(0).astype(int)
    df['SAWL001'] = pd.to_numeric(df['SAWL001'], errors='coerce').fillna(0).astype(int)

    df['Description'] = df['Category'].map(COG_DESCRIPTIONS).fillna('Unknown')

    # Sort alphabetically by letter code, with '-' at the end
    def sort_key(cat):
        if cat == '-':
            return 'ZZZ'
        return cat

    df = df.sort_values('Category', key=lambda x: x.map(sort_key)).reset_index(drop=True)

    return df

def plot_grouped_vertical_bars(df: pd.DataFrame, ax: plt.Axes) -> None:
    n = len(df)
    bar_width = 0.35
    gap = 0.05

    x_centers = np.arange(n)

    usa300_color  = STRAIN_COLORS['USA300']
    sawl001_color = STRAIN_COLORS['SAWL001']

    for i, row in df.iterrows():
        x_center = x_centers[i]

        x_usa = x_center - bar_width / 2 - gap / 2
        ax.bar(
            x=x_usa,
            height=row['USA300'],
            width=bar_width,
            color=usa300_color,
            edgecolor='white',
            linewidth=0.3,
            alpha=0.85,
            label='USA300' if i == 0 else '_nolegend_',
        )

        x_sawl = x_center + bar_width / 2 + gap / 2
        ax.bar(
            x=x_sawl,
            height=row['SAWL001'],
            width=bar_width,
            color=sawl001_color,
            edgecolor='white',
            linewidth=0.3,
            alpha=0.85,
            label='SAWL001' if i == 0 else '_nolegend_',
        )

def format_axes(df: pd.DataFrame, ax: plt.Axes) -> None:
    n = len(df)
    x_centers = np.arange(n)

    ax.set_xticks(x_centers)
    ax.set_xticklabels(df['Category'].tolist(), fontsize=10)

    bar_width = 0.35
    gap = 0.05
    margin = bar_width + gap
    ax.set_xlim(-margin - 0.2, n - 1 + margin + 0.2)

    ax.set_ylabel('Counts', fontsize=12, labelpad=6)

    max_count = max(df['USA300'].max(), df['SAWL001'].max())
    ax.set_ylim(0, max_count * 1.15)

    ax.yaxis.grid(True, linestyle='--', linewidth=0.4, color='#cccccc', alpha=0.8)
    ax.set_axisbelow(True)

def add_strain_legend(ax: plt.Axes) -> None:
    usa300_patch = mpatches.Patch(
        facecolor=STRAIN_COLORS['USA300'],
        edgecolor='none',
        alpha=0.85,
        label='USA300'
    )
    sawl001_patch = mpatches.Patch(
        facecolor=STRAIN_COLORS['SAWL001'],
        edgecolor='none',
        alpha=0.85,
        label='SAWL001'
    )

    ax.legend(
        handles=[usa300_patch, sawl001_patch],
        fontsize=9,
        loc='upper left',
        frameon=True,
        framealpha=0.9,
        edgecolor='#cccccc',
    )

def add_cog_legend(df: pd.DataFrame, fig: plt.Figure, ax: plt.Axes) -> None:
    legend_lines = []
    for _, row in df.iterrows():
        cat = row['Category']
        desc = row['Description']
        patch = mpatches.Patch(color='none', label=f"{cat}: {desc}")
        legend_lines.append(patch)

    fig.legend(
        handles=legend_lines,
        title='COG Categories',
        title_fontsize=8,
        fontsize=7.5,
        loc='center right',
        bbox_to_anchor=(1.0, 0.5),
        frameon=True,
        framealpha=0.9,
        edgecolor='#cccccc',
        handlelength=0,
        handleheight=0,
        handletextpad=0,
    )

def print_summary(df: pd.DataFrame) -> None:
    print("\n── COG 카테고리 비교 요약 ──")
    print(f"{'Category':<12} {'Description':<40} {'USA300':>8} {'SAWL001':>8} {'Diff':>8}")
    print("-" * 80)
    for _, row in df.sort_values('Category').iterrows():
        diff = int(row['SAWL001']) - int(row['USA300'])
        diff_str = f"+{diff}" if diff > 0 else str(diff)
        print(f"{row['Category']:<12} {row['Description']:<40} "
              f"{int(row['USA300']):>8} {int(row['SAWL001']):>8} {diff_str:>8}")
    print("-" * 80)
    print(f"{'Total':<12} {'':<40} "
          f"{df['USA300'].sum():>8} {df['SAWL001'].sum():>8}")

def save_figure(fig: plt.Figure, output_dir: Path, stem: str = 'Supp_Figure_9') -> None:
    svg_dir = output_dir / 'svg'
    svg_dir.mkdir(parents=True, exist_ok=True)

    svg_path = svg_dir / f'{stem}.svg'

    fig.savefig(svg_path, format='svg', bbox_inches='tight')

    print(f"\n저장 완료:")
    print(f"  SVG: {svg_path}")

def main():
    script_dir = Path(__file__).parent
    repo_root  = script_dir.parent
    data_path  = repo_root / 'data' / 'Supp_Figure_9.tsv'
    output_dir = repo_root / 'outputs'

    df = load_data(data_path)
    n_categories = len(df)
    print(f"데이터 로드 완료: {data_path}")
    print(f"  COG 카테고리 수: {n_categories}")
    print(f"  USA300 전체 유전자 수: {df['USA300'].sum()}")
    print(f"  SAWL001 전체 유전자 수: {df['SAWL001'].sum()}")

    print_summary(df)

    set_publication_style()

    # Landscape orientation: wider than tall
    fig, ax = plt.subplots(figsize=(14, 5))

    plot_grouped_vertical_bars(df, ax)

    format_axes(df, ax)

    add_strain_legend(ax)

    # Adjust layout to leave room for COG legend on the right
    fig.subplots_adjust(right=0.72)

    add_cog_legend(df, fig, ax)

    save_figure(fig, output_dir)

    plt.close(fig)
    print("Supp_Figure_9 완료.")

if __name__ == '__main__':
    main()
