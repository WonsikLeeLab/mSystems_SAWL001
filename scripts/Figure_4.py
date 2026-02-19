#!/usr/bin/env python3
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

warnings.filterwarnings('ignore', message='findfont.*Arial.*')

SCRIPT_DIR = Path(__file__).parent
REPO_ROOT = SCRIPT_DIR.parent
DATA_PATH = REPO_ROOT / 'data' / 'Figure_4.tsv'
OUTPUT_DIR = REPO_ROOT / 'outputs'
SVG_DIR = OUTPUT_DIR / 'svg'

CC_COLORS = {
    'CC1': '#E69F00', 'CC5': '#56B4E9', 'CC8': '#009E73',
    'CC30': '#F0E442', 'CC45': '#0072B2', 'CC97': '#D55E00',
    '-': '#999999',
}

CAT_COLORS = {
    'beta-lactam': '#E31A1C', 'aminoglycoside': '#1F78B4', 'MLS': '#33A02C',
    'tetracycline': '#FF7F00', 'vancomycin': '#6A3D9A', 'phenicol': '#A6CEE3',
    'trimethoprim': '#FDBF6F', 'fosfomycin': '#CAB2D6', 'fusidic_acid': '#FFFF99',
    'other': '#B15928',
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

TSV_GENE_CATEGORIES = {
    "ant(4')-Ia":    'aminoglycoside',
    'ant(6)-Ia':     'aminoglycoside',
    'ant(9)-Ia':     'aminoglycoside',
    "aph(2'')-Ih":   'aminoglycoside',
    "aph(3')-IIIa":  'aminoglycoside',
    'apmA':          'aminoglycoside',

    'blaI_of_Z':     'beta-lactam',
    'blaPC1':        'beta-lactam',
    'blaR1':         'beta-lactam',
    'blaR1-2':       'beta-lactam',
    'blaZ':          'beta-lactam',
    'blaZ-mecC':     'beta-lactam',
    'mecA':          'beta-lactam',
    'mecC':          'beta-lactam',
    'mecC2':         'beta-lactam',
    'mecI_of_mecA':  'beta-lactam',
    'mecI_of_mecC':  'beta-lactam',
    'mecR1':         'beta-lactam',

    'bleO':          'other',
    'poxtA':         'other',
    'sat4':          'other',
    'spw':           'other',
    'cfr':           'other',
    'mupA':          'other',
    'lsa(E)':        'other',

    'cat-TC':        'phenicol',
    'catA7':         'phenicol',
    'catA8':         'phenicol',
    'fexA':          'phenicol',

    'dfrC':          'trimethoprim',
    'dfrG':          'trimethoprim',
    'dfrK':          'trimethoprim',

    'erm(A)':        'MLS',
    'erm(B)':        'MLS',
    'erm(C)':        'MLS',
    'erm(T)':        'MLS',
    'lnu(A)':        'MLS',
    'lnu(B)':        'MLS',
    'lnu(G)':        'MLS',
    'mph(C)':        'MLS',
    'msr(A)':        'MLS',
    'vga(A)':        'MLS',
    'vga(E)':        'MLS',

    'fosB-Saur':     'fosfomycin',
    'fosD':          'fosfomycin',

    'fusB':          'fusidic_acid',
    'fusC':          'fusidic_acid',

    'tet(38)':       'tetracycline',
    'tet(K)':        'tetracycline',
    'tet(L)':        'tetracycline',
    'tet(M)':        'tetracycline',
    'tet(S)':        'tetracycline',

    'vanA':          'vancomycin',
    'vanH-A':        'vancomycin',
    'vanR-A':        'vancomycin',
    'vanS-A':        'vancomycin',
    'vanX-A':        'vancomycin',
    'vanY-A':        'vancomycin',
    'vanZ-A':        'vancomycin',
}

CATEGORY_ORDER = [
    'beta-lactam',
    'aminoglycoside',
    'MLS',
    'tetracycline',
    'vancomycin',
    'phenicol',
    'trimethoprim',
    'fosfomycin',
    'fusidic_acid',
    'other',
]

def load_data(data_path: Path) -> pd.DataFrame:
    df = pd.read_csv(data_path, sep='\t', dtype={'ST': str, 'CC': str})
    print(f"데이터 로드 완료: {data_path}")
    print(f"  행 수 (ST): {len(df)}, 열 수: {len(df.columns)}")
    print(f"  CC 종류: {sorted(df['CC'].unique())}")
    return df

def sort_gene_columns_by_category(gene_cols: list) -> list:
    category_order_idx = {cat: i for i, cat in enumerate(CATEGORY_ORDER)}

    def sort_key(gene):
        cat = TSV_GENE_CATEGORIES.get(gene, 'other')
        return (category_order_idx.get(cat, 99), gene)

    return sorted(gene_cols, key=sort_key)

def make_col_colors(gene_cols: list) -> pd.Series:
    colors = []
    for gene in gene_cols:
        cat = TSV_GENE_CATEGORIES.get(gene, 'other')
        colors.append(CAT_COLORS.get(cat, '#CCCCCC'))
    return pd.Series(colors, index=gene_cols, name='Gene Category')

def make_row_colors(df: pd.DataFrame) -> pd.DataFrame:
    cc_series = df['CC'].apply(lambda x: CC_COLORS.get(x, CC_COLORS.get('-', '#999999')))
    cc_series.name = 'CC'
    return cc_series.to_frame()

def add_cc_legend(fig, cc_values: pd.Series, ax_pos: str = 'right') -> None:
    unique_ccs = sorted(cc_values.unique())
    handles = []
    for cc in unique_ccs:
        color = CC_COLORS.get(cc, '#999999')
        handles.append(mpatches.Patch(facecolor=color, edgecolor='black',
                                      linewidth=0.5, label=cc))
    fig.legend(handles=handles, title='Clonal Complex (CC)',
               title_fontsize=9, fontsize=8,
               loc='upper right',
               bbox_to_anchor=(0.98, 0.98),
               frameon=True, framealpha=0.9,
               edgecolor='#cccccc')

def add_category_legend(fig, gene_cols: list) -> None:
    present_cats = []
    for cat in CATEGORY_ORDER:
        if any(TSV_GENE_CATEGORIES.get(g, 'other') == cat for g in gene_cols):
            present_cats.append(cat)

    handles = []
    for cat in present_cats:
        color = CAT_COLORS.get(cat, '#CCCCCC')
        handles.append(mpatches.Patch(facecolor=color, edgecolor='black',
                                      linewidth=0.5, label=cat.replace('_', ' ')))

    fig.legend(handles=handles, title='Gene Category',
               title_fontsize=9, fontsize=8,
               loc='lower right',
               bbox_to_anchor=(0.98, 0.02),
               frameon=True, framealpha=0.9,
               edgecolor='#cccccc',
               ncol=1)

def main():
    SVG_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data(DATA_PATH)

    meta_cols = ['ST', 'count', 'CC']
    gene_cols = [c for c in df.columns if c not in meta_cols]
    print(f"  유전자 열 수: {len(gene_cols)}")

    gene_cols_sorted = sort_gene_columns_by_category(gene_cols)

    heatmap_df = df[gene_cols_sorted].copy()
    heatmap_df.index = df['ST'].astype(str)

    col_colors = make_col_colors(gene_cols_sorted)

    row_colors = make_row_colors(df)
    row_colors.index = df['ST'].astype(str)

    set_publication_style()

    cmap = plt.cm.viridis

    n_rows = len(heatmap_df)
    n_cols = len(gene_cols_sorted)

    fig_width = max(18, n_cols * 0.35)
    fig_height = max(12, n_rows * 0.32)

    print(f"\nClustermap 생성 중...")
    print(f"  그림 크기: {fig_width:.1f} × {fig_height:.1f} inches")
    print(f"  행(ST): {n_rows}, 열(유전자): {n_cols}")

    g = sns.clustermap(
        heatmap_df,
        row_cluster=True,
        col_cluster=True,
        col_colors=col_colors,
        row_colors=row_colors,
        cmap=cmap,
        vmin=0,
        vmax=100,
        metric='euclidean',
        method='ward',
        figsize=(fig_width, fig_height),
        xticklabels=True,
        yticklabels=True,
        cbar_pos=(0.02, 0.8, 0.02, 0.15),
        cbar_kws={
            'label': 'Prevalence (%)',
            'ticks': [0, 25, 50, 75, 100],
            'shrink': 0.5,
        },
        dendrogram_ratio=(0.12, 0.08),
        colors_ratio=0.025,
        linewidths=0,
        linecolor='none',
    )

    g.ax_heatmap.set_xticklabels(
        g.ax_heatmap.get_xticklabels(),
        rotation=45,
        ha='right',
        fontsize=7,
        fontweight='normal',
    )
    g.ax_heatmap.set_yticklabels(
        g.ax_heatmap.get_yticklabels(),
        rotation=0,
        fontsize=7.5,
    )

    g.ax_heatmap.set_xlabel('AMR Gene', fontsize=10, labelpad=8)
    g.ax_heatmap.set_ylabel('ST (Sequence Type)', fontsize=10, labelpad=8)

    if g.cax is not None:
        g.cax.set_ylabel('Prevalence (%)', fontsize=8, rotation=270, labelpad=12)
        g.cax.yaxis.set_tick_params(labelsize=7)

    reordered_col_indices = g.dendrogram_col.reordered_ind
    reordered_genes = [gene_cols_sorted[i] for i in reordered_col_indices]

    prev_cat = None
    for col_pos, gene in enumerate(reordered_genes):
        cat = TSV_GENE_CATEGORIES.get(gene, 'other')
        if prev_cat is not None and cat != prev_cat:
            g.ax_heatmap.axvline(x=col_pos, color='white', linewidth=1.5, zorder=5)
        prev_cat = cat

    g.fig.suptitle(
        'AMR Gene Prevalence by Sequence Type (Major Clonal Complexes)',
        fontsize=12,
        fontweight='bold',
        y=1.01,
    )

    cc_unique = df['CC'].unique()
    cc_handles = []
    for cc in sorted(cc_unique):
        color = CC_COLORS.get(cc, '#999999')
        cc_handles.append(mpatches.Patch(facecolor=color, edgecolor='black',
                                         linewidth=0.5, label=cc))

    present_cats = []
    for cat in CATEGORY_ORDER:
        if any(TSV_GENE_CATEGORIES.get(g, 'other') == cat for g in gene_cols_sorted):
            present_cats.append(cat)

    cat_handles = []
    for cat in present_cats:
        color = CAT_COLORS.get(cat, '#CCCCCC')
        cat_handles.append(mpatches.Patch(facecolor=color, edgecolor='black',
                                          linewidth=0.5, label=cat.replace('_', ' ')))

    legend_cc = g.ax_heatmap.legend(
        handles=cc_handles,
        title='Clonal\nComplex',
        title_fontsize=8,
        fontsize=7.5,
        loc='upper left',
        bbox_to_anchor=(-0.28, 1.0),
        bbox_transform=g.ax_heatmap.transAxes,
        frameon=True,
        framealpha=0.9,
        edgecolor='#aaaaaa',
    )
    g.ax_heatmap.add_artist(legend_cc)

    g.ax_heatmap.legend(
        handles=cat_handles,
        title='Gene Category',
        title_fontsize=8,
        fontsize=7.5,
        loc='upper left',
        bbox_to_anchor=(1.08, 1.0),
        bbox_transform=g.ax_heatmap.transAxes,
        frameon=True,
        framealpha=0.9,
        edgecolor='#aaaaaa',
    )

    svg_path = SVG_DIR / 'data' / 'Figure_4.svg'

    g.fig.savefig(svg_path, format='svg', bbox_inches='tight', dpi=300)
    plt.close('all')

    print(f"\n저장 완료:")
    print(f"  SVG: {svg_path}")

if __name__ == '__main__':
    main()
