#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_FILE   = os.path.join(PROJECT_DIR, "data", "Figure_6.tsv")
OUT_DIR     = os.path.join(PROJECT_DIR, "outputs", "svg")
os.makedirs(OUT_DIR, exist_ok=True)

COLOR_UP   = "#CC6677"
COLOR_DOWN = "#117733"
COLOR_NS   = "#AAAAAA"

PVAL_CUTOFF = 0.05
FC_CUTOFF   = 1.0

print("데이터 로딩 중:", DATA_FILE)
df = pd.read_csv(DATA_FILE, sep="\t")
print(f"  전체 유전자 수: {len(df):,}")

df_clean = df.dropna(subset=["logCPM", "logFC", "PValue"]).copy()
print(f"  분석 가능 유전자 수 (결측치 제거): {len(df_clean):,}")

def classify(row):
    if row["PValue"] < PVAL_CUTOFF and row["logFC"] >= FC_CUTOFF:
        return "up"
    elif row["PValue"] < PVAL_CUTOFF and row["logFC"] <= -FC_CUTOFF:
        return "down"
    else:
        return "ns"

df_clean["category"] = df_clean.apply(classify, axis=1)

n_up   = (df_clean["category"] == "up").sum()
n_down = (df_clean["category"] == "down").sum()
n_ns   = (df_clean["category"] == "ns").sum()

print(f"\n유의한 차등발현 유전자 (p < {PVAL_CUTOFF}, |logFC| >= {FC_CUTOFF}):")
print(f"  Up-regulated   (SAWL001 높음): {n_up:,}개")
print(f"  Down-regulated (USA300 높음):  {n_down:,}개")
print(f"  Not significant:               {n_ns:,}개")

color_map = {"up": COLOR_UP, "down": COLOR_DOWN, "ns": COLOR_NS}
alpha_map = {"up": 0.8, "down": 0.8, "ns": 0.3}
size_map  = {"up": 12, "down": 12, "ns": 6}
zorder_map = {"up": 3, "down": 3, "ns": 1}

df_clean["color"] = df_clean["category"].map(color_map)
df_clean["alpha"] = df_clean["category"].map(alpha_map)
df_clean["msize"] = df_clean["category"].map(size_map)
df_clean["zorder"] = df_clean["category"].map(zorder_map)

df_clean["neg_log10_p"] = -np.log10(df_clean["PValue"].clip(lower=1e-300))

N_LABEL = 10

top_up   = df_clean[df_clean["category"] == "up"  ].nlargest(N_LABEL, "neg_log10_p")
top_down = df_clean[df_clean["category"] == "down" ].nlargest(N_LABEL, "neg_log10_p")
label_genes = pd.concat([top_up, top_down])

def get_label(row):
    sym = str(row.get("symbol", "")).strip()
    pref = str(row.get("Preferred_name", "")).strip()
    tag  = str(row.get("locus_tag", "")).strip()
    if sym and sym not in ("nan", ""):
        return sym
    elif pref and pref not in ("nan", ""):
        return pref
    else:
        return tag

label_genes = label_genes.copy()
label_genes["label"] = label_genes.apply(get_label, axis=1)

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 6),
    facecolor="white"
)
fig.subplots_adjust(wspace=0.35, left=0.07, right=0.97, top=0.88, bottom=0.12)

def scatter_by_category(ax, x_col, y_col, df_plot, label_df=None, title=""):
    for cat in ["ns", "down", "up"]:
        sub = df_plot[df_plot["category"] == cat]
        ax.scatter(
            sub[x_col],
            sub[y_col],
            c=color_map[cat],
            s=size_map[cat],
            alpha=alpha_map[cat],
            linewidths=0,
            zorder=zorder_map[cat],
            rasterized=True
        )

    if label_df is not None and len(label_df) > 0:
        for _, row in label_df.iterrows():
            ax.annotate(
                row["label"],
                xy=(row[x_col], row[y_col]),
                fontsize=5.5,
                color="#222222",
                ha="center",
                va="bottom",
                xytext=(0, 3),
                textcoords="offset points",
                zorder=5,
                clip_on=True
            )

    ax.set_title(title, fontsize=13, fontweight="bold", pad=8)

ax_v = axes[0]

scatter_by_category(
    ax_v,
    x_col="logFC",
    y_col="neg_log10_p",
    df_plot=df_clean,
    label_df=label_genes,
    title="Volcano Plot"
)

ax_v.axvline(x= FC_CUTOFF,   color="#555555", linestyle="--", linewidth=0.8, alpha=0.7, zorder=2)
ax_v.axvline(x=-FC_CUTOFF,   color="#555555", linestyle="--", linewidth=0.8, alpha=0.7, zorder=2)
ax_v.axhline(y=-np.log10(PVAL_CUTOFF),
                              color="#555555", linestyle="--", linewidth=0.8, alpha=0.7, zorder=2)

ax_v.set_xlabel("log₂ Fold Change (SAWL001 / USA300)", fontsize=11)
ax_v.set_ylabel("-log₁₀(P-value)", fontsize=11)

ax_v.text(
    0.97, 0.97,
    f"Up: {n_up}  |  Down: {n_down}",
    transform=ax_v.transAxes,
    ha="right", va="top",
    fontsize=9, color="#333333",
    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CCCCCC", alpha=0.8)
)

max_fc = max(abs(df_clean["logFC"].quantile(0.005)), abs(df_clean["logFC"].quantile(0.995))) * 1.1
ax_v.set_xlim(-max_fc, max_fc)
ax_v.set_ylim(bottom=-0.3)

ax_v.spines["top"].set_visible(False)
ax_v.spines["right"].set_visible(False)

ax_m = axes[1]

top_up_ma   = df_clean[df_clean["category"] == "up"  ].nlargest(N_LABEL, "logCPM")
top_down_ma = df_clean[df_clean["category"] == "down" ].nlargest(N_LABEL, "logCPM")
label_genes_ma = pd.concat([top_up_ma, top_down_ma]).copy()
label_genes_ma["label"] = label_genes_ma.apply(get_label, axis=1)

scatter_by_category(
    ax_m,
    x_col="logCPM",
    y_col="logFC",
    df_plot=df_clean,
    label_df=label_genes_ma,
    title="MA Plot"
)

ax_m.axhline(y= FC_CUTOFF,  color="#555555", linestyle="--", linewidth=0.8, alpha=0.7, zorder=2)
ax_m.axhline(y=-FC_CUTOFF,  color="#555555", linestyle="--", linewidth=0.8, alpha=0.7, zorder=2)
ax_m.axhline(y=0,            color="#333333", linestyle="-",  linewidth=0.6, alpha=0.5, zorder=2)

ax_m.set_xlabel("log₂ CPM (Average Expression)", fontsize=11)
ax_m.set_ylabel("log₂ Fold Change (SAWL001 / USA300)", fontsize=11)

ax_m.text(
    0.97, 0.97,
    f"Up: {n_up}  |  Down: {n_down}",
    transform=ax_m.transAxes,
    ha="right", va="top",
    fontsize=9, color="#333333",
    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CCCCCC", alpha=0.8)
)

ax_m.spines["top"].set_visible(False)
ax_m.spines["right"].set_visible(False)

legend_elements = [
    mpatches.Patch(facecolor=COLOR_UP,   label=f"Up-regulated in SAWL001  (n={n_up})"),
    mpatches.Patch(facecolor=COLOR_DOWN, label=f"Up-regulated in USA300   (n={n_down})"),
    mpatches.Patch(facecolor=COLOR_NS,   label=f"Not significant            (n={n_ns})"),
    Line2D([0],[0], color="#555555", linestyle="--", linewidth=1.0,
           label=f"|logFC| = {FC_CUTOFF},  p = {PVAL_CUTOFF}"),
]

fig.legend(
    handles=legend_elements,
    loc="upper center",
    ncol=4,
    fontsize=8.5,
    frameon=True,
    framealpha=0.9,
    edgecolor="#CCCCCC",
    bbox_to_anchor=(0.5, 0.99)
)

fig.suptitle(
    "Differential Expression Analysis: SAWL001 vs USA300\n"
    "(edgeR, p < 0.05, |logFC| ≥ 1)",
    y=1.04,
    fontsize=13,
    fontweight="bold"
)

out_path = os.path.join(OUT_DIR, "Figure_6.svg")
fig.savefig(
    out_path,
    format="svg",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)
print(f"저장 완료: {out_path}")

plt.close(fig)
print("\n완료.")
