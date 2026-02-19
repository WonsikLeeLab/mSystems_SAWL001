#!/usr/bin/env python3
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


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
    'Z': 'Cytoskeleton',
    '-': 'Not assigned',
}

COG_COLORS = {
    'J': '#4393C3',
    'A': '#74ADD1',
    'K': '#ABD9E9',
    'L': '#2166AC',
    'B': '#D1E5F0',

    'D': '#1A9850',
    'Y': '#66BD63',
    'V': '#A6D96A',
    'T': '#D9EF8B',
    'M': '#006837',
    'N': '#31A354',
    'Z': '#74C476',
    'W': '#A1D99B',
    'U': '#C7E9C0',
    'O': '#41AB5D',

    'C': '#E6550D',
    'G': '#FD8D3C',
    'E': '#FDAE6B',
    'F': '#FDD0A2',
    'H': '#E31A1C',
    'I': '#FC4E2A',
    'P': '#FD8D3C',
    'Q': '#FECC5C',

    'S': '#969696',
    '-': '#BDBDBD',
    'R': '#D9D9D9',
}

DEFAULT_COG_COLOR = '#CCCCCC'

def load_data(data_path: Path) -> pd.DataFrame:
    df = pd.read_csv(data_path, sep='\t')

    df['Description'] = df['COG'].map(COG_DESCRIPTIONS).fillna('Unknown')

    df = df.sort_values('Count', ascending=True).reset_index(drop=True)

    return df

def plot_horizontal_bars(df: pd.DataFrame, ax: plt.Axes) -> None:
    y_positions = np.arange(len(df))
    colors = [COG_COLORS.get(cog, DEFAULT_COG_COLOR) for cog in df['COG']]

    bars = ax.barh(
        y=y_positions,
        width=df['Count'],
        color=colors,
        edgecolor='white',
        linewidth=0.3,
        alpha=0.9,
        height=0.75,
    )

    max_count = df['Count'].max()
    for bar, count in zip(bars, df['Count']):
        x = bar.get_width()
        y = bar.get_y() + bar.get_height() / 2
        ax.text(
            x + max_count * 0.01,
            y,
            str(int(count)),
            va='center', ha='left',
            fontsize=7.5,
            color='#333333',
        )

def format_axes(df: pd.DataFrame, ax: plt.Axes) -> None:
    y_positions = np.arange(len(df))

    y_labels = [f"{row['COG']}: {row['Description']}" for _, row in df.iterrows()]
    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels, fontsize=8)

    ax.set_xlabel('Number of Genes', fontsize=10, labelpad=6)
    max_count = df['Count'].max()
    ax.set_xlim(0, max_count * 1.12)

    ax.xaxis.grid(True, linestyle='--', linewidth=0.4, color='#cccccc', alpha=0.8)
    ax.set_axisbelow(True)

    ax.set_title(
        'COG Functional Category Distribution in SAWL001',
        fontsize=10, fontweight='bold', pad=8
    )

def add_category_annotation(ax: plt.Axes) -> None:
    annotation_text = (
        "COG Functional Groups:\n"
        "  Information storage and processing\n"
        "  Cellular processes and signaling\n"
        "  Metabolism"
    )
    ax.text(
        0.98, 0.02,
        annotation_text,
        transform=ax.transAxes,
        ha='right', va='bottom',
        fontsize=6.5,
        color='#555555',
        bbox=dict(
            boxstyle='round,pad=0.4',
            facecolor='white',
            edgecolor='#cccccc',
            linewidth=0.5,
            alpha=0.9,
        )
    )

def save_figure(fig: plt.Figure, output_dir: Path, stem: str = 'Supp_Figure_7') -> None:
    svg_dir = output_dir / 'svg'
    svg_dir.mkdir(parents=True, exist_ok=True)

    svg_path = svg_dir / f'{stem}.svg'

    fig.savefig(svg_path, format='svg')

    print(f"저장 완료:")
    print(f"  SVG: {svg_path}")

def main():
    script_dir = Path(__file__).parent
    repo_root  = script_dir.parent
    data_path  = repo_root / 'data' / 'Supp_Figure_7.tsv'
    output_dir = repo_root / 'outputs'

    df = load_data(data_path)
    n_categories = len(df)
    total_genes = df['Count'].sum()
    print(f"데이터 로드 완료: {data_path}")
    print(f"  COG 카테고리 수: {n_categories}")
    print(f"  전체 유전자 수: {total_genes}")
    print(f"  최다 카테고리: {df.iloc[-1]['COG']} ({df.iloc[-1]['Count']} 유전자)")

    set_publication_style()

    fig_height = max(6.0, n_categories * 0.38)
    fig, ax = plt.subplots(figsize=(8.0, fig_height))

    plot_horizontal_bars(df, ax)

    format_axes(df, ax)

    add_category_annotation(ax)

    fig.tight_layout()

    save_figure(fig, output_dir)

    plt.close(fig)
    print("Supp_Figure_7 완료.")

if __name__ == '__main__':
    main()
