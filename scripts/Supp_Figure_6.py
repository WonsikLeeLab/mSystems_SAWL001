#!/usr/bin/env python3
"""
Supp_Figure_6: Circular genome comparison map

Compares SAWL001 genome against USA300_FPR3757 reference using a circular plot.
Automatically downloads Genbank files from NCBI if not cached.

Output:
    - outputs/svg/Supp_Figure_6.svg
"""

import gzip
import shutil
import tempfile
import urllib.request
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from pathlib import Path

from pycirclize import Circos
from pycirclize.parser import Genbank


# NCBI Genbank file info
GENOMES = {
    'USA300_FPR3757': {
        'accession': 'GCF_000013465.1',
        'ftp_path': 'https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/013/465/GCF_000013465.1_ASM1346v1',
        'gbk_file': 'GCF_000013465.1_ASM1346v1_genomic.gbff.gz',
    },
    'SAWL001': {
        'accession': 'GCF_040047685.1',
        'ftp_path': 'https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/040/047/685/GCF_040047685.1_SAWL001',
        'gbk_file': 'GCF_040047685.1_SAWL001_genomic.gbff.gz',
    },
}


def get_cache_dir():
    """Get or create cache directory for downloaded files."""
    cache_dir = Path.home() / '.cache' / 'mSystems_genbank'
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def download_genbank(name: str, info: dict, cache_dir: Path) -> Path:
    """Download and extract Genbank file from NCBI."""
    output_path = cache_dir / f"{name}.gbk"

    if output_path.exists():
        return output_path

    url = f"{info['ftp_path']}/{info['gbk_file']}"
    gz_path = output_path.with_suffix('.gbk.gz')

    print(f"  Downloading {name} from NCBI...")
    urllib.request.urlretrieve(url, gz_path)

    print(f"  Extracting...")
    with gzip.open(gz_path, 'rb') as f_in:
        with open(output_path, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)

    gz_path.unlink()
    return output_path


def set_publication_style():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 8,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1,
    })


def calculate_gc_content(seq, window_size=5000, step=1000):
    """Calculate GC content across the genome using sliding window."""
    gc_values = []
    positions = []
    seq = str(seq).upper()

    for i in range(0, len(seq) - window_size + 1, step):
        window = seq[i:i + window_size]
        gc = (window.count('G') + window.count('C')) / len(window) * 100
        gc_values.append(gc)
        positions.append(i + window_size // 2)

    return positions, gc_values


def calculate_gc_skew(seq, window_size=5000, step=1000):
    """Calculate GC skew across the genome using sliding window."""
    skew_values = []
    positions = []
    seq = str(seq).upper()

    for i in range(0, len(seq) - window_size + 1, step):
        window = seq[i:i + window_size]
        g = window.count('G')
        c = window.count('C')
        if g + c > 0:
            skew = (g - c) / (g + c)
        else:
            skew = 0
        skew_values.append(skew)
        positions.append(i + window_size // 2)

    return positions, skew_values


def get_cds_features(gbk, strand=None):
    """Extract CDS features from Genbank record."""
    features = []
    for feature in gbk.extract_features("CDS"):
        feat_strand = feature.location.strand
        if strand is None or feat_strand == strand:
            features.append((int(feature.location.start), int(feature.location.end), feat_strand))
    return features


def main():
    script_dir = Path(__file__).parent
    project_dir = script_dir.parent
    output_dir = project_dir / 'outputs' / 'svg'
    output_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = get_cache_dir()

    print("Loading Genbank files...")
    usa300_gbk_path = download_genbank('USA300_FPR3757', GENOMES['USA300_FPR3757'], cache_dir)
    sawl001_gbk_path = download_genbank('SAWL001', GENOMES['SAWL001'], cache_dir)

    gbk_usa300 = Genbank(usa300_gbk_path)
    gbk_sawl001 = Genbank(sawl001_gbk_path)

    print(f"  USA300: {gbk_usa300.name}, {gbk_usa300.range_size:,} bp")
    print(f"  SAWL001: {gbk_sawl001.name}, {gbk_sawl001.range_size:,} bp")

    set_publication_style()

    # Create circular plot with USA300 as reference
    circos = Circos(sectors={gbk_usa300.name: gbk_usa300.range_size})
    sector = circos.get_sector(gbk_usa300.name)

    # Track 1: Outer scale (tick marks)
    outer_track = sector.add_track((97, 100))
    outer_track.axis(fc="lightgrey", ec="black", lw=0.5)
    outer_track.xticks_by_interval(
        200000,
        label_formatter=lambda v: f"{v/1e6:.1f} Mb",
        label_size=6,
        label_orientation="vertical"
    )
    outer_track.xticks_by_interval(50000, tick_length=1, show_label=False)

    # Track 2: Forward CDS (USA300)
    cds_fwd_track = sector.add_track((90, 96))
    cds_fwd_track.axis(fc="white", ec="none")
    fwd_features = get_cds_features(gbk_usa300, strand=1)
    for start, end, strand in fwd_features:
        cds_fwd_track.rect(start, end, fc="#117733", ec="none", lw=0)

    # Track 3: Reverse CDS (USA300)
    cds_rev_track = sector.add_track((84, 90))
    cds_rev_track.axis(fc="white", ec="none")
    rev_features = get_cds_features(gbk_usa300, strand=-1)
    for start, end, strand in rev_features:
        cds_rev_track.rect(start, end, fc="#88CCEE", ec="none", lw=0)

    # Track 4: GC content
    gc_track = sector.add_track((70, 83))
    gc_track.axis(fc="#f0f0f0", ec="none")

    # Get sequence and calculate GC content (use first/main chromosome)
    seq_dict = gbk_usa300.get_seqid2seq()
    main_seqid = list(seq_dict.keys())[0]
    seq = seq_dict[main_seqid]
    positions, gc_values = calculate_gc_content(seq, window_size=5000, step=2000)

    # GC content line plot
    gc_min, gc_max = min(gc_values), max(gc_values)
    gc_track.line(positions, gc_values, color="#CC6677", lw=0.5,
                  vmin=gc_min - 1, vmax=gc_max + 1)

    # Track 5: GC skew (line plot)
    skew_track = sector.add_track((57, 69))
    skew_track.axis(fc="#f8f8f8", ec="none")

    positions, skew_values = calculate_gc_skew(seq, window_size=5000, step=2000)
    skew_min, skew_max = min(skew_values), max(skew_values)
    skew_abs_max = max(abs(skew_min), abs(skew_max)) * 1.1
    skew_track.line(positions, skew_values, color="#882255", lw=0.5,
                    vmin=-skew_abs_max, vmax=skew_abs_max)

    # Track 6: SAWL001 CDS comparison (forward)
    sawl_fwd_track = sector.add_track((48, 55))
    sawl_fwd_track.axis(fc="white", ec="none")
    sawl_fwd_features = get_cds_features(gbk_sawl001, strand=1)
    # Scale SAWL001 positions to USA300 genome size
    scale_factor = gbk_usa300.range_size / gbk_sawl001.range_size
    for start, end, strand in sawl_fwd_features:
        scaled_start = int(start * scale_factor)
        scaled_end = int(end * scale_factor)
        if scaled_end <= gbk_usa300.range_size:
            sawl_fwd_track.rect(scaled_start, scaled_end, fc="#CC6677", ec="none", lw=0)

    # Track 7: SAWL001 CDS comparison (reverse)
    sawl_rev_track = sector.add_track((41, 48))
    sawl_rev_track.axis(fc="white", ec="none")
    sawl_rev_features = get_cds_features(gbk_sawl001, strand=-1)
    for start, end, strand in sawl_rev_features:
        scaled_start = int(start * scale_factor)
        scaled_end = int(end * scale_factor)
        if scaled_end <= gbk_usa300.range_size:
            sawl_rev_track.rect(scaled_start, scaled_end, fc="#DEB887", ec="none", lw=0)

    # Plot
    fig = circos.plotfig(figsize=(10, 10))

    # Add legend
    legend_elements = [
        Patch(facecolor='#117733', label='USA300 CDS (+)'),
        Patch(facecolor='#88CCEE', label='USA300 CDS (-)'),
        Line2D([0], [0], color='#CC6677', lw=1, label='GC content'),
        Line2D([0], [0], color='#882255', lw=1, label='GC skew'),
        Patch(facecolor='#CC6677', label='SAWL001 CDS (+)'),
        Patch(facecolor='#DEB887', label='SAWL001 CDS (-)'),
    ]

    fig.legend(
        handles=legend_elements,
        loc='lower right',
        fontsize=7,
        frameon=True,
        fancybox=True,
        framealpha=0.9
    )

    # Add title
    fig.suptitle(
        'Circular genome comparison: USA300 (reference) vs SAWL001',
        fontsize=10,
        fontweight='bold',
        y=0.98
    )

    # Save
    output_path = output_dir / 'Supp_Figure_6.svg'
    fig.savefig(output_path, format='svg', bbox_inches='tight')
    plt.close()

    print(f"\nSaved: {output_path}")


if __name__ == '__main__':
    main()
