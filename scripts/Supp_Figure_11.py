#!/usr/bin/env python3
"""
Supp_Figure_11.py - RBH Score Heatmap Figure

Panel a: Full proteome heatmap (all SAWL001 vs USA300 protein pairs)
Panel b: Filtered heatmap, RBH score >= 40
Panel c: Filtered heatmap, RBH score >= 20
Panel d: Filtered heatmap, RBH score >= 10

RBH Score = (alnlen * fident)^2 / (qlen * tlen) * 100
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path

script_dir = Path(__file__).parent
project_dir = script_dir.parent
data_path = project_dir / 'data' / 'Supp_Figure_10_11.tsv'
output_dir = project_dir / 'outputs' / 'svg'
output_dir.mkdir(parents=True, exist_ok=True)

print("Loading data...")
df = pd.read_csv(data_path, sep='\t')
print(f"  {len(df):,} RBH pairs loaded")

# Compute RBH score
df['rbh_score'] = (df['alnlen'] * df['fident'])**2 / (df['qlen'] * df['tlen']) * 100
print(f"  RBH score range: {df['rbh_score'].min():.2f} - {df['rbh_score'].max():.2f}")

# query = SAKRST72 (SAWL001), target = SAUSA300 (USA300)
# Sort locus IDs by the numeric suffix for consistent ordering
def sort_key(locus_id):
    parts = locus_id.split('_RS')
    if len(parts) == 2:
        try:
            return int(parts[1])
        except ValueError:
            return 0
    return 0

all_sawl_sorted = sorted(df['query'].unique(), key=sort_key)
all_usa300_sorted = sorted(df['target'].unique(), key=sort_key)

n_sawl = len(all_sawl_sorted)
n_usa300 = len(all_usa300_sorted)
print(f"  SAWL001 proteins: {n_sawl:,}")
print(f"  USA300 proteins: {n_usa300:,}")


def build_matrix(data, sawl_list, usa300_list):
    """Build a 2D score matrix: rows=SAWL001, cols=USA300."""
    sawl_idx = {v: i for i, v in enumerate(sawl_list)}
    usa300_idx = {v: i for i, v in enumerate(usa300_list)}
    mat = np.zeros((len(sawl_list), len(usa300_list)), dtype=np.float32)
    for _, row in data.iterrows():
        r = sawl_idx.get(row['query'])
        c = usa300_idx.get(row['target'])
        if r is not None and c is not None:
            mat[r, c] = row['rbh_score']
    return mat


def make_heatmap(ax, mat, title, sawl_labels=None, usa300_labels=None,
                 show_tick_labels=False, fontsize_tick=4):
    """Draw a heatmap on ax. Returns the image object for colorbar."""
    cmap = plt.cm.gray_r   # black=0, white=100
    im = ax.imshow(
        mat,
        aspect='auto',
        cmap=cmap,
        vmin=0,
        vmax=100,
        interpolation='nearest',
        origin='upper'
    )
    ax.set_title(title, fontsize=9, fontweight='bold', pad=6)
    ax.set_xlabel('USA300 protein locus ID', fontsize=8, labelpad=4)
    ax.set_ylabel('SAWL001 protein locus ID', fontsize=8, labelpad=4)

    if show_tick_labels and sawl_labels is not None and usa300_labels is not None:
        n_rows = len(sawl_labels)
        n_cols = len(usa300_labels)
        ax.set_xticks(range(n_cols))
        ax.set_xticklabels(usa300_labels, rotation=90, fontsize=fontsize_tick, ha='center')
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels(sawl_labels, fontsize=fontsize_tick, va='center')
        ax.tick_params(axis='both', which='both', length=0, pad=1)
    else:
        # For large heatmap: suppress tick labels, show count instead
        ax.set_xticks([])
        ax.set_yticks([])

    return im


# -----------------------------------------------------------------------
# Build matrices
# -----------------------------------------------------------------------
print("Building full proteome matrix...")
mat_full = build_matrix(df, all_sawl_sorted, all_usa300_sorted)

print("Building filtered matrices...")
matrices = {}
protein_lists = {}
for thresh in [40, 20, 10]:
    sub = df[df['rbh_score'] >= thresh].copy()
    sawl_sub = sorted(sub['query'].unique(), key=sort_key)
    usa300_sub = sorted(sub['target'].unique(), key=sort_key)
    matrices[thresh] = build_matrix(sub, sawl_sub, usa300_sub)
    protein_lists[thresh] = (sawl_sub, usa300_sub)
    print(f"  Score >= {thresh}: {len(sawl_sub)} SAWL001 x {len(usa300_sub)} USA300 proteins, "
          f"{(sub['rbh_score'] > 0).sum()} pairs")


# -----------------------------------------------------------------------
# Create figure: 4 panels arranged 1x4 (a, b, c, d)
# -----------------------------------------------------------------------
# Panel a is wide (full proteome), b/c/d are smaller filtered views
fig = plt.figure(figsize=(24, 10))
fig.patch.set_facecolor('white')

# Layout: [panel_a | panel_b | panel_c | panel_d]
# Use gridspec for proportional sizing
from matplotlib.gridspec import GridSpec
gs = GridSpec(1, 4, figure=fig, wspace=0.45, left=0.06, right=0.97,
              top=0.88, bottom=0.18)

ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[0, 2])
ax_d = fig.add_subplot(gs[0, 3])

panel_axes = [ax_a, ax_b, ax_c, ax_d]

# ------------------------------------------------------------------
# Panel a: Full proteome heatmap
# ------------------------------------------------------------------
title_a = f"SAWL001: {n_sawl}, USA300: {n_usa300}"
im_a = make_heatmap(ax_a, mat_full, title_a, show_tick_labels=False)

# Add protein count annotations on axes
ax_a.text(0.5, -0.08, f'n = {n_usa300} proteins', transform=ax_a.transAxes,
          fontsize=7, ha='center', va='top', color='#444444')
ax_a.text(-0.08, 0.5, f'n = {n_sawl} proteins', transform=ax_a.transAxes,
          fontsize=7, ha='right', va='center', color='#444444', rotation=90)

cbar_a = fig.colorbar(im_a, ax=ax_a, orientation='vertical',
                      fraction=0.046, pad=0.04, aspect=20)
cbar_a.set_label('RBH Score', fontsize=7, labelpad=4)
cbar_a.ax.tick_params(labelsize=6)
cbar_a.set_ticks([0, 25, 50, 75, 100])

# ------------------------------------------------------------------
# Panels b, c, d: Filtered heatmaps
# ------------------------------------------------------------------
thresh_axes = [(40, ax_b, 'b'), (20, ax_c, 'c'), (10, ax_d, 'd')]

for thresh, ax, panel_letter in thresh_axes:
    sawl_sub, usa300_sub = protein_lists[thresh]
    mat_sub = matrices[thresh]
    n_sawl_sub = len(sawl_sub)
    n_usa300_sub = len(usa300_sub)

    title = f"Score \u2265 {thresh}\nSAWL001: {n_sawl_sub}, USA300: {n_usa300_sub}"

    # Determine tick label font size based on protein count
    # For ~2400 proteins tick labels won't be legible; show minimal
    if n_sawl_sub <= 50 and n_usa300_sub <= 50:
        show_labels = True
        fs = 5
    elif n_sawl_sub <= 100 and n_usa300_sub <= 100:
        show_labels = True
        fs = 3.5
    elif n_sawl_sub <= 300 and n_usa300_sub <= 300:
        show_labels = True
        fs = 2.5
    else:
        # Too many proteins for readable labels - show every Nth label
        show_labels = True
        fs = 2.0

    im = make_heatmap(ax, mat_sub, title,
                      sawl_labels=sawl_sub, usa300_labels=usa300_sub,
                      show_tick_labels=show_labels, fontsize_tick=fs)

    cbar = fig.colorbar(im, ax=ax, orientation='vertical',
                        fraction=0.046, pad=0.04, aspect=20)
    cbar.set_label('RBH Score', fontsize=7, labelpad=4)
    cbar.ax.tick_params(labelsize=6)
    cbar.set_ticks([0, 25, 50, 75, 100])

# ------------------------------------------------------------------
# Panel labels (a, b, c, d)
# ------------------------------------------------------------------
for ax, label in zip(panel_axes, ['a', 'b', 'c', 'd']):
    ax.text(-0.12, 1.06, label, transform=ax.transAxes,
            fontsize=14, fontweight='bold', va='top', ha='left')

# ------------------------------------------------------------------
# Figure title
# ------------------------------------------------------------------
fig.suptitle(
    'RBH Score Heatmap: SAWL001 vs. USA300 Proteome Comparison',
    fontsize=12, fontweight='bold', y=0.97
)

# ------------------------------------------------------------------
# Save
# ------------------------------------------------------------------
output_path = output_dir / 'data' / 'Supp_Figure_11.svg'
fig.savefig(output_path, format='svg', bbox_inches='tight',
            facecolor='white', edgecolor='none')
print(f"\nSaved: {output_path}")
plt.close(fig)
print("Done.")

# Summary
print("\n=== Summary ===")
print(f"Total RBH pairs: {len(df):,}")
print(f"SAWL001 proteins: {n_sawl:,}")
print(f"USA300 proteins: {n_usa300:,}")
for thresh in [40, 20, 10]:
    sawl_sub, usa300_sub = protein_lists[thresh]
    print(f"Score >= {thresh}: {len(sawl_sub)} SAWL001 proteins, {len(usa300_sub)} USA300 proteins")
