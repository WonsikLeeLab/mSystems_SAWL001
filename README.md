# mSystems Figure Reproduction Scripts

This repository contains Python scripts and raw data to reproduce figures from the mSystems publication, *Distinct genetic programs drive antibiotic resistance and intracellular invasion in emerging MRSA strains*.

## Repository Structure

```
mSystems/
├── data/                    # Source data files (TSV format)
│   ├── Figure_1b.tsv        # Growth curve data
│   ├── Figure_1d.tsv        # Hemolysis data
│   ├── Figure_2a.tsv        # H2O2 production
│   ├── Figure_2b.tsv        # Peroxidase activity
│   ├── Figure_2c.tsv        # Biofilm formation
│   ├── Figure_4.tsv         # MLST phylogenetic data
│   ├── Figure_5c.tsv        # blaR1 expression
│   ├── Figure_5d.tsv        # blaI expression
│   ├── Figure_5e.tsv        # mecA expression
│   ├── Figure_6.tsv         # RNA-seq differential expression
│   ├── Supp_Figure_1.tsv    # Antimicrobial resistance profiles
│   ├── Supp_Figure_2.tsv    # Virulence gene presence
│   ├── Supp_Figure_3.tsv    # Growth curve summary
│   ├── Supp_Figure_5.tsv    # MIC data
│   ├── Supp_Figure_7.tsv    # Additional expression data
│   ├── Supp_Figure_8.tsv    # RNA-seq statistics
│   ├── Supp_Figure_9.tsv    # COG category distribution
│   └── Supp_Figure_10_11.tsv # RBH analysis results
├── scripts/                 # Figure generation scripts (19 scripts)
│   ├── Figure_*.py          # Main figure scripts (10)
│   └── Supp_Figure_*.py     # Supplementary figure scripts (9)
├── requirements.txt         # Python dependencies
└── README.md
```

## Requirements

- Python 3.8+
- Dependencies listed in `requirements.txt`

```bash
pip install -r requirements.txt
```

## Usage

### Generate Individual Figures

```bash
# Generate a specific figure
python scripts/Figure_1b.py
python scripts/Supp_Figure_9.py

# Output will be saved to outputs/svg/
```

### Generate All Figures

```bash
for script in scripts/Figure_*.py scripts/Supp_Figure_*.py; do
    python "$script"
done
```

## Figure Descriptions

### Main Figures

| Figure | Description | Data |
|--------|-------------|------|
| 1b | Growth curves (USA300 vs SAWL001) | Time-series OD600 |
| 1d | Hemolysis assay | Bar chart with significance |
| 2a | H2O2 production | Violin plot |
| 2b | Peroxidase activity | Violin plot |
| 2c | Biofilm formation (+/- Oxacillin) | Grouped bar chart |
| 4 | MLST phylogenetic analysis | ST/CC distribution |
| 5c-e | Gene expression (blaR1, blaI, mecA) | Bar charts |
| 6 | RNA-seq volcano plot | Differential expression |

### Supplementary Figures

| Figure | Description |
|--------|-------------|
| Supp 1 | Antimicrobial resistance heatmap |
| Supp 2 | Virulence gene presence heatmap |
| Supp 3 | Growth curve summary |
| Supp 5 | MIC comparison |
| Supp 6 | Circular genome comparison (auto-downloads from NCBI) |
| Supp 7 | Expression bar chart |
| Supp 8 | RNA-seq summary statistics |
| Supp 9 | COG category distribution |
| Supp 10 | RBH fident heatmap and ranked plot |
| Supp 11 | RBH score heatmaps at different thresholds |

## Output Format

All figures are generated as SVG files for publication-quality output.

## Citation

Kim SJ, Shin YJ, Jang J, Kim JH, Lee S, Kim J, Lee W. Distinct genetic programs drive antibiotic resistance and intracellular invasion in emerging MRSA strains. mSystems. In press 2026.