#!/usr/bin/env python
"""Stage 6: download Sci-Plex (GSE139944, sci-Plex3 188-compound screen) from GEO.

Independent validation set: 3 cell lines (A549 / K562 / MCF7), 188 drugs, 4 doses
(10 nM / 100 nM / 1 uM / 10 uM) + vehicle, ~800k cells. Different platform
(sci-RNA-seq3) and normalization from Tahoe -> a real replication test. No HF, no
rate limit (NCBI FTP). Files land in data/raw/sciplex/.

We use the sparse UMI count matrix (`gene_idx cell_idx count`, 1-based) + the
per-cell pData (drug/dose/cell_type/vehicle) + gene/cell annotations.
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from domo.utils import get_logger, load_config  # noqa: E402

BASE = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4150nnn/GSM4150378/suppl"
FILES = [
    "GSM4150378_sciPlex3_pData.txt.gz",
    "GSM4150378_sciPlex3_A549_MCF7_K562_screen_gene.annotations.txt.gz",
    "GSM4150378_sciPlex3_A549_MCF7_K562_screen_cell.annotations.txt.gz",
    "GSM4150378_sciPlex3_A549_MCF7_K562_screen_UMI.count.matrix.gz",  # 3.1 GB
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--out-dir", default="data/raw/sciplex")
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = get_logger("02_download_sciplex", cfg["paths"]["logs"], cfg["logging"]["level"])
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        dest = out / f
        if dest.exists() and dest.stat().st_size > 0:
            log.info("have %s (%.0f MB)", f, dest.stat().st_size / 1e6); continue
        log.info("downloading %s ...", f)
        t0 = time.time()
        urllib.request.urlretrieve(f"{BASE}/{f}", dest)
        log.info("  %s (%.0f MB) in %.0fs", f, dest.stat().st_size / 1e6, time.time() - t0)


if __name__ == "__main__":
    main()
