#!/usr/bin/env python3
"""Build a temporal GRN from a single-cell AnnData file.

This generic example infers (or reads) pseudotime, bins cells, runs the
GRNBoost2 network-inference stage of SCENIC independently in each bin, and
exports time-indexed edges and mean gene-expression node features.

This is not a full pySCENIC analysis: motif-based pruning and AUCell are
not performed. It is not necessarily the dataset-specific pipeline used
in the TGCell publication.

Outputs use an explicit, documented intermediate CSV schema. Adapt their
column names/layout to the TGCell data loader if required.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

LOG = logging.getLogger("grn-inference")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="Input AnnData .h5ad file")
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    parser.add_argument("--tf-list", type=Path, required=True, help="One transcription-factor gene ID per line; IDs must match adata.var_names")
    parser.add_argument("--n-snapshots", type=int, default=10, help="Number of equal-width pseudotime bins")
    parser.add_argument("--pseudotime-key", type=str, default=None, help="Existing adata.obs column; skip DPT inference if supplied")
    parser.add_argument("--root-cell", type=str, default=None, help="Cell ID (adata.obs_names) representing an early state, for DPT")
    parser.add_argument("--root-obs-key", type=str, default=None, help="Column in adata.obs identifying early cells")
    parser.add_argument("--root-obs-value", type=str, default=None, help="Value in --root-obs-key identifying early cells")
    parser.add_argument("--layer", type=str, default=None, help="Expression layer, otherwise adata.X")
    parser.add_argument("--normalize-counts", action="store_true", help="Normalize counts per cell and log1p transform before downstream steps")
    parser.add_argument("--min-cells", type=int, default=300, help="Warn if a snapshot has fewer cells")
    parser.add_argument("--max-genes", type=int, default=None, help="Optional limit on genes selected by variance (all expressed genes by default)")
    parser.add_argument("--top-edges", type=int, default=50000, help="Retain up to N strongest inferred edges per snapshot; set 0 to keep all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.n_snapshots < 2:
        parser.error("--n-snapshots must be >= 2")
    if args.min_cells < 1:
        parser.error("--min-cells must be >= 1")
    if args.max_genes is not None and args.max_genes < 2:
        parser.error("--max-genes must be >= 2")
    if args.top_edges < 0:
        parser.error("--top-edges must be >= 0")
    if (args.root_obs_key is None) != (args.root_obs_value is None):
        parser.error("--root-obs-key and --root-obs-value must be provided together")
    if args.pseudotime_key is None and not (args.root_cell or args.root_obs_key):
        parser.error("Provide an existing --pseudotime-key or a biologically justified DPT root (--root-cell or --root-obs-key/--root-obs-value)")
    return args


def get_root_index(adata: sc.AnnData, args: argparse.Namespace) -> int:
    if args.root_cell is not None:
        matches = np.flatnonzero(np.asarray(adata.obs_names == args.root_cell))
        if matches.size != 1:
            raise ValueError(f"Root cell {args.root_cell!r} must appear exactly once in adata.obs_names")
        return int(matches[0])
    if args.root_obs_key not in adata.obs:
        raise ValueError(f"Root annotation {args.root_obs_key!r} not in adata.obs")
    matches = np.flatnonzero(adata.obs[args.root_obs_key].astype(str).to_numpy() == args.root_obs_value)
    if matches.size == 0:
        raise ValueError(f"No root cells with {args.root_obs_key}={args.root_obs_value}")
    # Deterministic representative root among cells annotated as early.
    LOG.info("Using first of %d early-annotated cells as DPT root", matches.size)
    return int(matches[0])


def get_pseudotime(adata: sc.AnnData, args: argparse.Namespace) -> np.ndarray:
    if args.pseudotime_key is not None:
        if args.pseudotime_key not in adata.obs:
            raise ValueError(f"Pseudotime column {args.pseudotime_key!r} missing in adata.obs")
        values = pd.to_numeric(adata.obs[args.pseudotime_key], errors="coerce").to_numpy(dtype=float)
        LOG.info("Using existing pseudotime column %s", args.pseudotime_key)
    else:
        LOG.info("Inferring diffusion pseudotime (DPT) from gene expression")
        # Work on an independent copy to avoid changing exported expression values.
        representation = adata.copy()
        sc.pp.filter_genes(representation, min_cells=3)
        if representation.n_vars < 3:
            raise ValueError("Too few expressed genes to infer pseudotime")
        if representation.n_vars > 2000:
            sc.pp.highly_variable_genes(representation, n_top_genes=2000, flavor="seurat")
            representation = representation[:, representation.var["highly_variable"].to_numpy()].copy()
        if representation.n_obs < 20:
            raise ValueError("DPT inference requires at least 20 cells in this example; alternatively supply --pseudotime-key")
        sc.pp.pca(representation, n_comps=min(50, representation.n_obs - 1, representation.n_vars - 1))
        sc.pp.neighbors(representation, n_neighbors=min(15, representation.n_obs - 1))
        sc.tl.diffmap(representation, n_comps=15)
        representation.uns["iroot"] = get_root_index(adata, args)
        sc.tl.dpt(representation, n_dcs=10)
        values = representation.obs["dpt_pseudotime"].to_numpy(dtype=float)
    if np.any(~np.isfinite(values)):
        raise ValueError("Pseudotime contains NaN/Inf (possibly disconnected cells). Resolve these before binning")
    if values.max() <= values.min():
        raise ValueError("Pseudotime must cover more than one distinct value")
    return values


def select_genes(X, genes: np.ndarray, max_genes: int | None, tf_set: set[str]):
    # Remove entirely unexpressed genes, preserving the original order of IDs.
    if sparse.issparse(X):
        means = np.asarray(X.mean(axis=0)).ravel()
        second = np.asarray(X.power(2).mean(axis=0)).ravel()
    else:
        means = np.mean(X, axis=0)
        second = np.mean(np.square(X), axis=0)
    variances = np.maximum(0.0, second - np.square(means))
    expressed = np.flatnonzero((means > 0) | (variances > 0))
    if max_genes is not None and len(expressed) > max_genes:
        # Include expressed TFs even if they are not in the most variable genes.
        selected = set(expressed[np.argsort(variances[expressed])[-max_genes:]].tolist())
        selected.update(i for i in expressed if genes[i] in tf_set)
        expressed = np.array(sorted(selected), dtype=int)
        LOG.warning("--max-genes selects up to %d variable genes PLUS any expressed TFs (%d genes total)", max_genes, len(expressed))
    return expressed


def expression_mean(data) -> np.ndarray:
    return np.asarray(data.mean(axis=0)).reshape(-1)


def write_graphs(X, genes: np.ndarray, cell_ids: np.ndarray, pseudotime: np.ndarray, tf_names: list[str], args: argparse.Namespace) -> None:
    try:
        from arboreto.algo import grnboost2
    except ImportError as exc:
        raise RuntimeError("GRNBoost2 requires arboreto: pip install arboreto") from exc

    args.output.mkdir(parents=True, exist_ok=True)
    # Bins are equal width in inferred pseudotime, not in chronological time.
    bounds = np.linspace(pseudotime.min(), pseudotime.max(), args.n_snapshots + 1)
    bins = np.clip(np.searchsorted(bounds[1:-1], pseudotime, side="right"), 0, args.n_snapshots - 1)
    counts = np.bincount(bins, minlength=args.n_snapshots)
    if np.any(counts == 0):
        raise ValueError(f"Empty pseudotime bins (cell counts: {counts.tolist()}); decrease --n-snapshots or reconsider trajectory")
    if np.any(counts < args.min_cells):
        LOG.warning("Bins below --min-cells=%d: %s. GRN inference may be unstable", args.min_cells, counts.tolist())

    pd.DataFrame({"cell_id": cell_ids, "pseudotime": pseudotime, "snapshot": bins}).to_csv(args.output / "cell_snapshots.csv", index=False)
    node_path = args.output / "temporal_node_features.csv"
    edge_path = args.output / "temporal_edges.csv"
    n_edges = []
    for t in range(args.n_snapshots):
        indices = np.flatnonzero(bins == t)
        X_t = X[indices, :]
        node_df = pd.DataFrame({"snapshot": t, "gene": genes, "expression": expression_mean(X_t)})
        node_df.to_csv(node_path, mode="w" if t == 0 else "a", index=False, header=t == 0)
        LOG.info("Snapshot %d/%d: %d cells, %d genes", t + 1, args.n_snapshots, len(indices), len(genes))
        # Arboreto expects cells x genes; dense materialization is snapshot-local.
        values = X_t.toarray() if sparse.issparse(X_t) else np.asarray(X_t)
        adj = grnboost2(expression_data=values, gene_names=genes.tolist(), tf_names=tf_names, seed=args.seed)
        if not {"TF", "target", "importance"}.issubset(adj.columns):
            raise RuntimeError(f"Unexpected GRNBoost2 output columns: {adj.columns.tolist()}")
        adj = adj.loc[(adj["TF"] != adj["target"]) & np.isfinite(adj["importance"]) & (adj["importance"] > 0)]
        adj = adj.sort_values("importance", ascending=False, kind="stable")
        if args.top_edges:
            adj = adj.head(args.top_edges)
        edges = pd.DataFrame({"snapshot": t, "source": adj["TF"].to_numpy(), "target": adj["target"].to_numpy(), "weight": adj["importance"].to_numpy()})
        edges.to_csv(edge_path, mode="w" if t == 0 else "a", index=False, header=t == 0)
        n_edges.append(len(edges))
        LOG.info("Snapshot %d: exported %d edges", t, len(edges))

    metadata = {
        "input": str(args.input),
        "snapshots": args.n_snapshots,
        "cells_per_snapshot": counts.tolist(),
        "edges_per_snapshot": n_edges,
        "genes": int(len(genes)),
        "tfs": int(len(tf_names)),
        "pseudotime_source": args.pseudotime_key or "scanpy_dpt",
        "pseudotime_bins": bounds.tolist(),
        "grn_algorithm": "GRNBoost2 (SCENIC network inference only; no motif pruning/AUCell)",
        "top_edges": args.top_edges,
        "node_feature": "mean expression per gene per pseudotime bin",
        "schema": {"temporal_edges.csv": ["snapshot", "source", "target", "weight"], "temporal_node_features.csv": ["snapshot", "gene", "expression"]},
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    LOG.info("Finished. Output directory: %s", args.output)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s: %(message)s")
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    if not args.tf_list.is_file():
        raise FileNotFoundError(args.tf_list)
    sc.settings.verbosity = 1
    adata = sc.read_h5ad(args.input)
    if not adata.obs_names.is_unique or not adata.var_names.is_unique:
        raise ValueError("Cell IDs and gene IDs must be unique; resolve duplicates before running")
    if adata.n_obs < 4:
        raise ValueError("At least 4 cells are required")
    if args.layer is not None:
        if args.layer not in adata.layers:
            raise ValueError(f"Layer {args.layer!r} not found in AnnData")
        adata.X = adata.layers[args.layer].copy()
    if args.normalize_counts:
        LOG.info("Normalizing counts per cell and applying log1p")
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
    else:
        LOG.warning("Using expression values as provided. For raw counts, pass --normalize-counts")

    tf_set = {s.strip() for s in args.tf_list.read_text().splitlines() if s.strip() and not s.startswith("#")}
    genes = np.asarray(adata.var_names.astype(str), dtype=str)
    positions = select_genes(adata.X, genes, args.max_genes, tf_set)
    genes = genes[positions]
    tf_names = [gene for gene in genes if gene in tf_set]
    if not tf_names:
        raise ValueError("No transcription factors in --tf-list match expressed gene IDs (check gene identifiers)")
    LOG.info("Using %d genes and %d TFs", len(genes), len(tf_names))

    # Pseudotime inference should use the whole input, not an arbitrary GRN gene subset.
    pseudotime = get_pseudotime(adata, args)
    X = adata.X[:, positions]
    write_graphs(X, genes, np.asarray(adata.obs_names.astype(str)), pseudotime, tf_names, args)


if __name__ == "__main__":
    main()