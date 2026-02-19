#!/usr/bin/env python3
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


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

COLORS = {
    'USA300': '#117733',
    'SAWL001': '#CC6677',
}


def load_data(data_path: Path) -> pd.DataFrame:
    df = pd.read_csv(data_path, sep='\t')
    df.columns = [c.strip() for c in df.columns]
    dose_col = df.columns[0]
    df[dose_col] = pd.to_numeric(df[dose_col], errors='coerce')
    return df


def plot_survival(df: pd.DataFrame, ax: plt.Axes) -> None:
    dose_col = df.columns[0]
    strains = ['USA300', 'SAWL001']

    for strain in strains:
        ax.plot(
            df[dose_col],
            df[strain],
            color=COLORS[strain],
            marker='o',
            linestyle='-',
            linewidth=1.5,
            markersize=6,
            label=strain,
        )

    ax.set_xscale('log')
    ax.set_xlabel('Infection dose (CFU/mouse)', fontsize=12)
    ax.set_ylabel('Survival rate (%)', fontsize=12)
    ax.set_ylim(-5, 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(frameon=False, fontsize=10)


def save_figure(fig: plt.Figure, output_dir: Path, stem: str = 'Supp_Figure_5') -> None:
    svg_dir = output_dir / 'svg'
    svg_dir.mkdir(parents=True, exist_ok=True)

    svg_path = svg_dir / f'{stem}.svg'

    fig.savefig(svg_path, format='svg')

    print(f"저장 완료:")
    print(f"  SVG: {svg_path}")


def main():
    script_dir = Path(__file__).parent
    repo_root = script_dir.parent
    data_path = repo_root / 'data' / 'Supp_Figure_5.tsv'
    output_dir = repo_root / 'outputs'

    df = load_data(data_path)

    set_publication_style()

    fig, ax = plt.subplots(figsize=(5.0, 4.0))

    plot_survival(df, ax)

    fig.tight_layout()

    save_figure(fig, output_dir)

    plt.close(fig)
    print("Supp_Figure_5 완료.")


if __name__ == '__main__':
    main()
