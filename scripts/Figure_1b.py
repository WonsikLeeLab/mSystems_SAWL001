#!/usr/bin/env python3
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


COLOR_SCHEME = {
    'USA300': '#117733',
    'SAWL': '#CC6677',
    'SAWL001': '#CC6677',
    'Newman': '#332288',
    'MW2': '#88CCEE',
    'RN4220': '#DDCC77',
    'HG003': '#AA4499',
}

DISPLAY_NAMES = {
    'USA300': 'USA300',
    'SAWL': 'SAWL001',
    'Newman': 'Newman',
    'MW2': 'MW2',
    'RN4220': 'RN4220',
    'HG003': 'HG003',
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
        'xtick.major.width': 1,
        'ytick.major.width': 1,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'legend.frameon': False,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
    })


def load_data(data_path: Path) -> tuple[np.ndarray, dict]:
    df = pd.read_csv(data_path, sep='\t')
    time = df.iloc[:, 0].values
    strains = {
        'USA300': df.iloc[:, 1:11],
        'SAWL':   df.iloc[:, 11:21],
        'HG003':  df.iloc[:, 51:61],
        'Newman': df.iloc[:, 21:31],
        'RN4220': df.iloc[:, 41:51],
        'MW2':    df.iloc[:, 31:41],
    }
    return time / 60, strains


def compute_stats(data: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return data.mean(axis=1).values, data.sem(axis=1).values


def plot_growth_curves(time: np.ndarray, strains: dict, ax: plt.Axes) -> None:
    for strain_key, data in strains.items():
        mean, sem = compute_stats(data)
        display_name = DISPLAY_NAMES.get(strain_key, strain_key)
        color = COLOR_SCHEME[strain_key]

        ax.plot(time, mean, label=display_name, color=color, linewidth=1.5, zorder=3)
        ax.fill_between(time, mean - sem, mean + sem, color=color, alpha=0.2, linewidth=0, zorder=2)


def format_axes(ax: plt.Axes) -> None:
    ax.set_xlabel('Time (h)', labelpad=6)
    ax.set_ylabel('optical density at 600 nm', labelpad=6)
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 2.0)
    ax.legend(loc='upper left', frameon=False, handlelength=1.5, handletextpad=0.5, labelspacing=0.3)
    ax.set_xticks([0, 3, 6, 9, 12, 15, 18])


def main():
    script_dir = Path(__file__).parent
    repo_root = script_dir.parent
    data_path = repo_root / 'data' / 'Figure_1b.tsv'
    output_dir = repo_root / 'outputs' / 'svg'
    output_dir.mkdir(parents=True, exist_ok=True)

    time, strains = load_data(data_path)

    set_publication_style()
    fig, ax = plt.subplots(figsize=(7, 4.5))

    plot_growth_curves(time, strains, ax)
    format_axes(ax)

    fig.tight_layout()
    fig.savefig(output_dir / 'Figure_1b.svg')
    plt.close(fig)
    print(f"Saved: {output_dir / 'Figure_1b.svg'}")


if __name__ == '__main__':
    main()
