#!/usr/bin/env python3
"""
Supp_Figure_10.py
RBH (Reciprocal Best Hit) analysis figure.

Panel a: Heatmap of fractional identity (fident) across all RBH gene pairs
Panel b: Ranked fident line chart with summary threshold table
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib import gridspec
from matplotlib.ticker import MultipleLocator, AutoMinorLocator
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path

# ── paths ──────────────────────────────────────────────────────────────────
script_dir = Path(__file__).parent
project_dir = script_dir.parent
data_path   = project_dir / 'data' / 'Supp_Figure_10_11.tsv'
output_dir  = project_dir / 'outputs' / 'svg'
output_dir.mkdir(parents=True, exist_ok=True)

# ── load data ───────────────────────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv(data_path, sep='\t')
print(f"  {len(df):,} RBH pairs loaded")

# fident is already 0-1; multiply by 100 for %
df['fident_pct'] = df['fident'] * 100

n_total = len(df)
n_query = df['query'].nunique()
n_target = df['target'].nunique()
print(f"  Unique SAWL001 (query) genes : {n_query:,}")
print(f"  Unique USA300  (target) genes: {n_target:,}")

# ── colour map: green(100%) → yellow → orange → red(low) ────────────────────
# We want high fident = green, low fident = red  (reverse the gradient)
cmap_heat = mcolors.LinearSegmentedColormap.from_list(
    'rbh_heat',
    [(0.0, '#d73027'),   # red  (0% identity)
     (0.3, '#fc8d59'),   # orange
     (0.6, '#fee090'),   # yellow
     (0.8, '#91cf60'),   # light green
     (1.0, '#1a9850')],  # green (100% identity)
)

# ── layout ──────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 11))
fig.patch.set_facecolor('white')

# Two-column layout: panel a (left, wider) | panel b (right, narrower + table)
gs_main = gridspec.GridSpec(1, 2, figure=fig,
                             width_ratios=[1.15, 1],
                             wspace=0.38,
                             left=0.06, right=0.97,
                             top=0.90, bottom=0.10)

ax_a = fig.add_subplot(gs_main[0])

# Panel b: line chart (top) + table (bottom)
gs_b = gridspec.GridSpecFromSubplotSpec(2, 1,
                                        subplot_spec=gs_main[1],
                                        height_ratios=[2.2, 1],
                                        hspace=0.08)
ax_b_line  = fig.add_subplot(gs_b[0])
ax_b_table = fig.add_subplot(gs_b[1])

# ══════════════════════════════════════════════════════════════════════════════
# Panel a – Heatmap
# ══════════════════════════════════════════════════════════════════════════════
# Sort genes: SAWL001 (rows / y-axis) and USA300 (cols / x-axis) both ordered
# by descending fident so the high-identity pairs cluster at top-left.
df_sorted = df.sort_values('fident', ascending=False).reset_index(drop=True)

# Assign integer indices to each unique gene (ordered by first appearance in
# the fident-sorted table, which corresponds to descending identity rank).
sawl_order  = pd.Categorical(df_sorted['query'],
                              categories=df_sorted['query'].unique(),
                              ordered=True)
usa_order   = pd.Categorical(df_sorted['target'],
                              categories=df_sorted['target'].unique(),
                              ordered=True)

row_idx = sawl_order.codes   # SAWL001 gene ranks (0 = highest fident)
col_idx = usa_order.codes    # USA300  gene ranks

# Build a sparse-but-rendered image: create 2D array of NaN, fill RBH cells
n_rows = n_query
n_cols = n_target
mat = np.full((n_rows, n_cols), np.nan)
for r, c, v in zip(row_idx, col_idx, df_sorted['fident_pct'].values):
    mat[r, c] = v

# Down-sample for rendering efficiency: bin into a fixed pixel grid
# (keeps file size reasonable while showing the pattern)
GRID = 400
bin_mat = np.full((GRID, GRID), np.nan)
r_bins = np.floor(row_idx / n_rows * GRID).astype(int).clip(0, GRID - 1)
c_bins = np.floor(col_idx / n_cols * GRID).astype(int).clip(0, GRID - 1)
count_mat = np.zeros((GRID, GRID))
sum_mat   = np.zeros((GRID, GRID))

for r, c, v in zip(r_bins, c_bins, df_sorted['fident_pct'].values):
    sum_mat[r, c]   += v
    count_mat[r, c] += 1

with np.errstate(invalid='ignore'):
    bin_mat = np.where(count_mat > 0, sum_mat / count_mat, np.nan)

# Mask array so NaN cells are transparent / grey
masked = np.ma.masked_invalid(bin_mat)

# Background grey for empty cells
ax_a.set_facecolor('#f0f0f0')

im = ax_a.imshow(
    masked,
    aspect='auto',
    origin='upper',
    cmap=cmap_heat,
    vmin=0,
    vmax=100,
    interpolation='nearest',
)

# Axes labels and ticks – show gene rank numbers as proxies
ax_a.set_xlabel('USA300 genes (ranked by fident)', fontsize=11,
                fontweight='bold', labelpad=6)
ax_a.set_ylabel('SAWL001 genes (ranked by fident)', fontsize=11,
                fontweight='bold', labelpad=6)
ax_a.set_title(
    f'Reciprocal search: {n_total:,}',
    fontsize=12, fontweight='bold', pad=10
)

# Convert pixel-grid ticks back to approximate gene counts
tick_positions = np.linspace(0, GRID - 1, 6).astype(int)
tick_labels_col = [f"{int(t / (GRID - 1) * n_cols):,}" for t in tick_positions]
tick_labels_row = [f"{int(t / (GRID - 1) * n_rows):,}" for t in tick_positions]
ax_a.set_xticks(tick_positions)
ax_a.set_xticklabels(tick_labels_col, fontsize=8, rotation=30, ha='right')
ax_a.set_yticks(tick_positions)
ax_a.set_yticklabels(tick_labels_row, fontsize=8)

# Colorbar
cbar = fig.colorbar(im, ax=ax_a, orientation='vertical',
                    fraction=0.03, pad=0.02, aspect=28)
cbar.set_label('fident (%)', fontsize=10, fontweight='bold', labelpad=8)
cbar.set_ticks([0, 25, 50, 75, 100])
cbar.ax.tick_params(labelsize=9)

# Brief annotation
ax_a.text(0.98, 0.03,
          f"n = {n_total:,} RBH pairs\n"
          f"SAWL001: {n_query:,} genes\n"
          f"USA300:  {n_target:,} genes",
          transform=ax_a.transAxes, fontsize=8,
          va='bottom', ha='right',
          bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                    edgecolor='gray', alpha=0.85))

# Panel label
ax_a.text(-0.10, 1.04, 'a', transform=ax_a.transAxes,
          fontsize=16, fontweight='bold', va='top', ha='left')

# ══════════════════════════════════════════════════════════════════════════════
# Panel b – Ranked fident line chart
# ══════════════════════════════════════════════════════════════════════════════
fident_sorted = np.sort(df['fident_pct'].values)[::-1]  # high → low
x_vals = np.arange(len(fident_sorted))

ax_b_line.set_facecolor('#f8f9fa')

# Colour line by fident value using a scatter-based fill approach
ax_b_line.plot(x_vals, fident_sorted,
               color='#2c7bb6', linewidth=1.4, zorder=3)

# Fill under the curve with a gradient
# Approximate with filled polygons in bands
thresholds_fill = [95, 90, 80, 70, 60, 50, 0]
colors_fill     = ['#1a9850', '#91cf60', '#fee090',
                   '#fc8d59', '#d73027', '#8B0000']
prev_y = 100
for thr, col in zip(thresholds_fill[:-1], colors_fill):
    mask = fident_sorted >= thr
    ax_b_line.fill_between(x_vals, fident_sorted,
                            where=fident_sorted >= thr,
                            step=None,
                            alpha=0.18, color=col, zorder=1)

# Threshold reference lines (dotted)
for thr, lbl in [(95, '95%'), (90, '90%'), (80, '80%'),
                 (70, '70%'), (60, '60%'), (50, '50%')]:
    ax_b_line.axhline(thr, color='gray', linestyle=':', linewidth=0.8,
                      alpha=0.6, zorder=2)
    ax_b_line.text(len(x_vals) * 0.01, thr + 0.5, lbl,
                   fontsize=7, color='gray', va='bottom')

ax_b_line.set_xlim(0, len(x_vals) - 1)
ax_b_line.set_ylim(0, 103)
ax_b_line.set_xlabel('RBH', fontsize=11, fontweight='bold', labelpad=6)
ax_b_line.set_ylabel('fident (%)', fontsize=11, fontweight='bold', labelpad=6)
ax_b_line.set_title('Ranked RBH fractional identity', fontsize=11,
                     fontweight='bold', pad=8)

ax_b_line.yaxis.set_major_locator(MultipleLocator(20))
ax_b_line.yaxis.set_minor_locator(MultipleLocator(10))
ax_b_line.xaxis.set_major_locator(MultipleLocator(500))
ax_b_line.tick_params(axis='both', which='major', labelsize=9)
ax_b_line.tick_params(axis='x', which='major', rotation=30)

ax_b_line.grid(True, which='major', alpha=0.25, color='gray', linewidth=0.6)
ax_b_line.set_axisbelow(True)

# Panel label
ax_b_line.text(-0.12, 1.06, 'b', transform=ax_b_line.transAxes,
               fontsize=16, fontweight='bold', va='top', ha='left')

# ══════════════════════════════════════════════════════════════════════════════
# Panel b (lower) – Summary threshold table
# ══════════════════════════════════════════════════════════════════════════════
ax_b_table.axis('off')

thresholds = [0.95, 0.90, 0.80, 0.70, 0.60, 0.50]
thr_labels = ['≥ 0.95', '≥ 0.90', '≥ 0.80', '≥ 0.70', '≥ 0.60', '≥ 0.50']
counts      = [(df['fident'] >= t).sum() for t in thresholds]
proportions = [c / n_total for c in counts]

col_labels = ['Threshold', 'Count', 'Proportion']
table_data = [
    [lbl, f"{cnt:,}", f"{prop:.3f}"]
    for lbl, cnt, prop in zip(thr_labels, counts, proportions)
]

tbl = ax_b_table.table(
    cellText=table_data,
    colLabels=col_labels,
    cellLoc='center',
    loc='center',
    bbox=[0.0, 0.0, 1.0, 1.0],
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(9)

# Style header row
for j in range(3):
    tbl[0, j].set_facecolor('#2c7bb6')
    tbl[0, j].set_text_props(color='white', fontweight='bold')
    tbl[0, j].set_edgecolor('white')

# Alternate row shading
for i in range(1, len(table_data) + 1):
    bg = '#eaf3fb' if i % 2 == 0 else 'white'
    for j in range(3):
        tbl[i, j].set_facecolor(bg)
        tbl[i, j].set_edgecolor('#cccccc')

# ══════════════════════════════════════════════════════════════════════════════
# Figure title and save
# ══════════════════════════════════════════════════════════════════════════════
fig.suptitle(
    'RBH Analysis: SAWL001 vs. USA300 — Fractional Identity',
    fontsize=14, fontweight='bold', y=0.97
)

svg_path = output_dir / 'data' / 'Supp_Figure_10.svg'
fig.savefig(svg_path, format='svg', dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
print(f"\nSVG saved: {svg_path}")

plt.close(fig)
print("Done.")

# ── summary ──────────────────────────────────────────────────────────────────
print("\n=== RBH Summary ===")
print(f"Total RBH pairs   : {n_total:,}")
print(f"SAWL001 genes     : {n_query:,}")
print(f"USA300  genes     : {n_target:,}")
print(f"Median fident     : {df['fident'].median()*100:.2f}%")
print(f"Mean   fident     : {df['fident'].mean()*100:.2f}%")
print()
print(f"{'Threshold':<12}  {'Count':>8}  {'Proportion':>12}")
print("-" * 36)
for lbl, cnt, prop in zip(thr_labels, counts, proportions):
    print(f"{lbl:<12}  {cnt:>8,}  {prop:>12.4f}")
