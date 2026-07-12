"""Pseudobulk construction and plate-matched deltas for Tahoe-100M.

Two response-magnitude paths (see results/DATA_NOTES.md):

* Cell-level  — decode the sparse token/count cells, CPM+log1p normalize,
  average to a pseudobulk, subtract the plate-matched DMSO pseudobulk. Feeds the
  L2 magnitude, and the raw cells feed E-distance / bootstrap / positive-control
  ceiling.
* DE-level    — the dataset's own plate-matched DESeq2 `log2FoldChange` is
  already a delta; ``de_magnitude`` reduces it to a scalar per condition.

Verified data facts this module depends on (DATA_NOTES.md):
- dose is parsed from `drugname_drugconc` = "[('Drug', 0.05, 'uM')]"
- vehicle control label is `DMSO_TF`
- gene token ids 0,1,2 are SPECIAL (dropped); real genes have token_id >= 3
- `expressions` are raw UMI counts (after dropping special tokens)
"""
from __future__ import annotations

import ast
from typing import Iterable, Sequence

import numpy as np

DMSO_LABEL = "DMSO_TF"
SPECIAL_TOKEN_MAX = 2  # token ids <= this are special tokens, not genes


# --------------------------------------------------------------------------- #
# Metadata parsing
# --------------------------------------------------------------------------- #
def parse_drugname_drugconc(s: str):
    """Parse `drugname_drugconc` -> (drug, dose, unit).

    Format is a stringified list of tuples, e.g. "[('Bestatin', 0.05, 'uM')]"
    or "[('DMSO_TF', 0.0, 'uM')]". Returns (None, None, None) if unparseable or
    if it encodes a combination (more than one drug).
    """
    try:
        parsed = ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return None, None, None
    if not isinstance(parsed, (list, tuple)) or len(parsed) != 1:
        return None, None, None
    drug, dose, unit = parsed[0]
    return drug, float(dose), unit


# --------------------------------------------------------------------------- #
# Gene token <-> dense column mapping
# --------------------------------------------------------------------------- #
def build_token_index(token_ids: Sequence[int]):
    """Map a chosen set of gene token ids to dense column indices 0..G-1.

    Pass the token ids of your target gene set (e.g. HVGs, or all genes with
    token_id >= 3). Returns (sorted_token_ids, lookup) where ``lookup`` is a
    dense int array indexed by token id (value = column, or -1 if not selected).
    """
    sorted_tokens = np.sort(np.asarray([t for t in token_ids if t > SPECIAL_TOKEN_MAX],
                                       dtype=np.int64))
    max_tok = int(sorted_tokens.max())
    lookup = np.full(max_tok + 1, -1, dtype=np.int64)
    lookup[sorted_tokens] = np.arange(sorted_tokens.size)
    return sorted_tokens, lookup


def cells_to_counts(genes_list: Iterable[np.ndarray],
                    expr_list: Iterable[np.ndarray],
                    lookup: np.ndarray,
                    n_genes: int) -> np.ndarray:
    """Decode sparse (token_ids, values) cells into a dense count matrix.

    Special tokens (id <= 2) and any token not in ``lookup`` are dropped.
    Returns (n_cells, n_genes) float32 raw counts.
    """
    genes_list = list(genes_list)
    X = np.zeros((len(genes_list), n_genes), dtype=np.float32)
    max_tok = lookup.size
    for i, (g, e) in enumerate(zip(genes_list, expr_list)):
        g = np.asarray(g, dtype=np.int64)
        e = np.asarray(e, dtype=np.float32)
        keep = (g > SPECIAL_TOKEN_MAX) & (g < max_tok)
        if not keep.any():
            continue
        cols = lookup[g[keep]]
        valid = cols >= 0
        X[i, cols[valid]] = e[keep][valid]
    return X


def normalize_cpm_log1p(counts: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    """Per-cell normalize to ``target_sum`` total, then log1p.

    Equivalent to scanpy's ``normalize_total(target_sum) + log1p``. Cells with
    zero total are left as zeros.
    """
    counts = np.asarray(counts, dtype=np.float64)
    totals = counts.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1.0
    return np.log1p(counts / totals * target_sum)


def pseudobulk_mean(norm_matrix: np.ndarray) -> np.ndarray:
    """Mean expression across cells -> pseudobulk vector."""
    return np.asarray(norm_matrix, dtype=np.float64).mean(axis=0)


def delta(pert_pseudobulk: np.ndarray, ctrl_pseudobulk: np.ndarray) -> np.ndarray:
    """Plate-matched delta: pseudobulk(drug,dose) - pseudobulk(DMSO, same plate)."""
    return np.asarray(pert_pseudobulk, float) - np.asarray(ctrl_pseudobulk, float)


def select_hvg(norm_matrix: np.ndarray, n_hvg: int = 2000) -> np.ndarray:
    """Return indices of the top-``n_hvg`` most variable genes (variance of the
    log1p-normalized matrix). A simple, dependency-free HVG proxy for the pilot;
    the common HVG set should be computed once on control cells and reused.
    """
    var = np.asarray(norm_matrix, float).var(axis=0)
    k = min(n_hvg, var.size)
    return np.sort(np.argpartition(var, -k)[-k:])


# --------------------------------------------------------------------------- #
# DE-level magnitude (cell-free path)
# --------------------------------------------------------------------------- #
def de_magnitude(values: np.ndarray) -> float:
    """L2 norm of a DESeq2 effect vector (log2FoldChange or `stat`), treating
    NaN/inf (genes DESeq2 could not test, baseMean=0) as 0 effect. This equals
    the L2 over the union of tested genes with 0-fill, so magnitudes are
    comparable across doses that tested slightly different gene sets.
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(np.linalg.norm(v))
