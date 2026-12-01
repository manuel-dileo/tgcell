#!/usr/bin/env python3

from dataset import load_dataset
from models_gene import load_model_node, dataset_dim

import argparse
import copy
import random
import numpy as np
import torch
from torch_geometric.transforms import RandomNodeSplit

import os
import json
import pandas as pd

from torch_geometric.transforms import AddRandomWalkPE


# =========================================================
# SPLITS / HYPERPARAMS
# =========================================================

dataset_split_point = {
    'grn-gastrulation':{
        'train_split': 31,
        'val_split': 31+1,
        'test_split': 31+1+1
    },
    'grn-pancreas':{
        'train_split': 11,
        'val_split': 11+1,
        'test_split': 11+1+1
    },
    'grn-gastrulation-human':{
        'train_split': 29,
        'val_split': 29+1,
        'test_split': 29+1+1
    },
    'grn-pancreas-human':{
        'train_split': 14,
        'val_split': 14+1,
        'test_split': 14+1+1
    },
    'grn-gut':{
        'train_split':11,
        'val_split': 11+1,
        'test_split': 11+1+1
    },
    'grn-lung':{
        'train_split':8,
        'val_split': 8+1,
        'test_split': 8+1+1
    },
    'grn-dentategyrus':{
        'train_split': 5,
        'val_split': 5+1,
        'test_split': 5+1+2,
    },
    'grn-bonemarrow':{
        'train_split': 13,
        'val_split': 13+2,
        'test_split': 13+2+4
    },
    'grn-snRNA_c034normal': {
        'train_split': 9,
        'val_split': 9 + 1,
        'test_split': 9 + 1 + 1
    },
    'grn-snRNA_c034tumor': {
        'train_split': 9,
        'val_split': 9 + 1,
        'test_split': 9 + 1 + 2
    },
    'grn-snRNA_c017tumor': {
        'train_split': 9,
        'val_split': 9 + 1,
        'test_split': 9 + 1 + 2
    },
    'grn-snRNA_c107tumor': {
        'train_split': 9,
        'val_split': 9 + 1,
        'test_split': 9 + 1 + 2
    },
    'grn-spatial_c034normal': {
        'train_split': 9,
        'val_split': 9 + 1,
        'test_split': 9 + 1 + 1
    },
    'grn-spatial_c034tumor': {
        'train_split': 9,
        'val_split': 9 + 1,
        'test_split': 9 + 1 + 2
    },
    'grn-spatial_c017tumor': {
        'train_split': 9,
        'val_split': 9 + 1,
        'test_split': 9 + 1 + 2
    },
    'grn-spatial_c107tumor': {
        'train_split': 9,
        'val_split': 9 + 1,
        'test_split': 9 + 1 + 2
    },
}

epochs = {
    'grn': 100
}

lrs = {
    'bitcoinotc': 0.01,
    'reddit-title': 0.085,
    'email-eu': 1e-3,
    'ppi': 0.01,
    'grn': 0.01,
    'montevideobus': 0.01
}

TRAINED_MODELS_DIR = "trained_models"
LOGS_DIR = "logs-centrality"


# =========================================================
# PATH / CHECKPOINT / LOG HELPERS
# =========================================================

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def sanitize_name(s: str) -> str:
    return str(s).replace("/", "-").replace(" ", "_")


def build_checkpoint_path(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    snap: int,
    target_name: str,
    root_dir: str = TRAINED_MODELS_DIR,
) -> str:
    ensure_dir(root_dir)
    filename = (
        f"centrality_"
        f"{sanitize_name(target_name)}_"
        f"{sanitize_name(model_str)}_"
        f"{sanitize_name(dataset_str)}_"
        f"{sanitize_name(dataset_name)}_"
        f"{snap}.pt"
    )
    return os.path.join(root_dir, filename)


def build_log_json_path(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    target_name: str,
    root_dir: str = LOGS_DIR,
) -> str:
    ensure_dir(root_dir)
    filename = (
        f"{sanitize_name(target_name)}_"
        f"{sanitize_name(model_str)}_"
        f"{sanitize_name(dataset_str)}_"
        f"{sanitize_name(dataset_name)}.json"
    )
    return os.path.join(root_dir, filename)


def build_log_csv_path(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    target_name: str,
    root_dir: str = LOGS_DIR,
) -> str:
    ensure_dir(root_dir)
    filename = (
        f"{sanitize_name(target_name)}_"
        f"{sanitize_name(model_str)}_"
        f"{sanitize_name(dataset_str)}_"
        f"{sanitize_name(dataset_name)}.csv"
    )
    return os.path.join(root_dir, filename)


def save_snapshot_checkpoint(
    model,
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    snap: int,
    target_name: str,
    optimizer=None,
    extra_state: dict = None,
    root_dir: str = TRAINED_MODELS_DIR,
):
    ckpt_path = build_checkpoint_path(
        model_str=model_str,
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        snap=snap,
        target_name=target_name,
        root_dir=root_dir,
    )

    state = {
        "snapshot": snap,
        "model_str": model_str,
        "dataset_str": dataset_str,
        "dataset_name": dataset_name,
        "target_name": target_name,
        "model_state_dict": model.state_dict(),
    }

    if optimizer is not None:
        state["optimizer_state_dict"] = optimizer.state_dict()

    if extra_state is not None:
        state.update(extra_state)

    torch.save(state, ckpt_path)
    print(f"Saved checkpoint: {ckpt_path}")


def save_eval_logs_json(
    eval_singles,
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    target_name: str,
    root_dir: str = LOGS_DIR,
):
    path = build_log_json_path(
        model_str=model_str,
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        target_name=target_name,
        root_dir=root_dir,
    )
    with open(path, "w", encoding="utf-8") as f:
        json.dump(eval_singles, f, indent=4)
    print(f"Saved JSON log: {path}")
    return path


def save_eval_logs_csv(
    eval_singles,
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    target_name: str,
    root_dir: str = LOGS_DIR,
):
    path = build_log_csv_path(
        model_str=model_str,
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        target_name=target_name,
        root_dir=root_dir,
    )
    df = pd.DataFrame(eval_singles)
    df.to_csv(path, index=False)
    print(f"Saved CSV log: {path}")
    return path


def train_val_test_split(dataset, dataset_str, dataset_name):
    train_split = dataset_split_point[dataset_str + '-' + dataset_name]['train_split']
    val_split = dataset_split_point[dataset_str + '-' + dataset_name]['val_split']
    test_split = dataset_split_point[dataset_str + '-' + dataset_name]['test_split']

    train_data = dataset[:train_split]
    val_data = dataset[train_split:val_split]
    test_data = dataset[val_split:test_split]

    return train_data, val_data, test_data


# =========================================================
# UTILITIES
# =========================================================

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _normalize_node_features_per_snapshot(
    x: torch.Tensor,
    eps: float = 1e-8,
    normalize: bool = True,
) -> torch.Tensor:
    if (x is None) or (not normalize):
        return x

    if x.ndim != 2:
        return x

    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, keepdim=True, unbiased=False)
    std = torch.clamp(std, min=eps)

    return (x - mean) / std


def _ensure_2d_column(y: torch.Tensor) -> torch.Tensor:
    if y.ndim == 1:
        return y.view(-1, 1)
    return y


def _reshape_prediction_like_target(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if pred.ndim == 1:
        pred = pred.view(-1, 1)
    elif pred.ndim == 2 and pred.size(1) > 1 and target.size(1) == 1:
        pred = pred[:, :1]

    return pred.view_as(target)


# =========================================================
# METRICS
# =========================================================

def _rankdata_average(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)

    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1

    return ranks


def _spearman_corr_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    if y_true.size == 0:
        return float("nan")

    if np.all(y_true == y_true[0]) or np.all(y_pred == y_pred[0]):
        return float("nan")

    r_true = _rankdata_average(y_true)
    r_pred = _rankdata_average(y_pred)

    r_true = r_true - r_true.mean()
    r_pred = r_pred - r_pred.mean()

    denom = np.sqrt((r_true ** 2).sum() * (r_pred ** 2).sum())
    if denom == 0:
        return float("nan")

    return float((r_true * r_pred).sum() / denom)


def _precision_at_k_top(y_true: np.ndarray, y_pred: np.ndarray, k: int = 10) -> dict:
    """
    Precision@k on the top-k future-central nodes.
    """
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    n = y_true.shape[0]
    if n == 0:
        return {f"p_at_{k}": float("nan")}

    k_eff = min(k, n)

    true_top = set(np.argsort(-y_true)[:k_eff].tolist())
    pred_top = set(np.argsort(-y_pred)[:k_eff].tolist())
    p_top = len(true_top & pred_top) / float(k_eff)

    return {f"p_at_{k}": p_top}


def _centrality_metrics(y_true: torch.Tensor, y_pred: torch.Tensor, ks=(10, 50, 200)) -> dict:
    y_true_np = y_true.view(-1).detach().cpu().numpy()
    y_pred_np = y_pred.view(-1).detach().cpu().numpy()

    metrics = {
        "mse": float(np.mean((y_true_np - y_pred_np) ** 2)),
        "mae": float(np.mean(np.abs(y_true_np - y_pred_np))),
        "spearman": _spearman_corr_np(y_true_np, y_pred_np),
    }

    for k in ks:
        metrics.update(_precision_at_k_top(y_true_np, y_pred_np, k=k))

    return metrics


# =========================================================
# TARGET BUILDING
# =========================================================

CENTRALITY_TARGET_MAP = {
    "outdeg": "y_outdeg",
    "pagerank": "y_pagerank",
}


def build_snapshot_split_future_node_centrality(
    snapshots,
    i,
    target_name: str = "outdeg",
    train_ratio: float = 0.75,
    val_ratio: float = 0.0,
    keep_target_2d: bool = True,
    normalize_x: bool = True,
):
    """
    Input at time t=i:
        snapshot.x, snapshot.edge_index

    Target:
        snapshot.y_outdeg or snapshot.y_pagerank

    IMPORTANT:
    By construction, snapshot.y_* already refers to the future snapshot.
    """
    snapshot = copy.deepcopy(snapshots[i])

    if snapshot.x is None:
        raise ValueError("snapshot.x is None: cannot build node forecasting task without node features.")

    snapshot.x = _normalize_node_features_per_snapshot(snapshot.x, normalize=normalize_x)

    target_attr = CENTRALITY_TARGET_MAP[target_name]
    if not hasattr(snapshot, target_attr):
        raise AttributeError(f"Snapshot does not contain target attribute '{target_attr}'.")

    y_target = getattr(snapshot, target_attr)
    if y_target is None:
        raise ValueError(f"Snapshot target '{target_attr}' is None.")

    if keep_target_2d:
        y_target = _ensure_2d_column(y_target.float())
    else:
        y_target = y_target.float()

    snapshot.y_centrality = y_target

    num_test = max(0.0, 1.0 - train_ratio - val_ratio)

    splitter = RandomNodeSplit(
        split="train_rest",
        num_splits=1,
        num_train_per_class=20,
        num_val=val_ratio,
        num_test=num_test,
        key="y_centrality"
    )

    snapshot = splitter(snapshot)

    train_data = copy.deepcopy(snapshot)
    val_data = copy.deepcopy(snapshot)
    test_data = copy.deepcopy(snapshot)

    return snapshot, train_data, val_data, test_data


# =========================================================
# LIVE TRAINING FOR STANDARD NODE MODELS
# =========================================================

def train_live_model_future_centrality(
    model,
    model_str,
    model_name,
    dataset_str,
    dataset_name,
    target_name: str = "outdeg",
    use_gene_features: bool = False,
    device: str = "cpu",
    train_ratio: float = 0.75,
    val_ratio: float = 0.0,
    patience: int = 10,
    loss_name: str = "mse",
    ranking_ks=(10, 50, 200),
    normalize_x: bool = True,
    graphgps_pe_dim: int = 16,
    graphgps_force_recompute_pe: bool = False,
):
    dataset = load_dataset(
        dataset_str,
        dataset_name,
        use_gene_features,
        model_str
    )

    snapshots, _, _ = train_val_test_split(
        dataset,
        dataset_str,
        dataset_name,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lrs[dataset_str],
    )

    model.reset_parameters()
    model = model.to(device)

    num_epochs = epochs[dataset_str]
    actual_snapshots = len(snapshots)

    if loss_name.lower() == "smoothl1":
        loss_fn = torch.nn.SmoothL1Loss()
    elif loss_name.lower() == "mse":
        loss_fn = torch.nn.MSELoss()
    else:
        raise ValueError("loss_name must be 'mse' or 'smoothl1'.")

    eval_singles = []
    spearman_singles = []
    mae_singles = []
    mse_singles = []
    p_at_k_hist = {k: [] for k in ranking_ks}

    for i in range(actual_snapshots):
        snapshot, train_data, val_data, test_data = (
            build_snapshot_split_future_node_centrality(
                snapshots=snapshots,
                i=i,
                target_name=target_name,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                keep_target_2d=True,
                normalize_x=normalize_x,
            )
        )

        # GraphGPS requires one positional encoding per snapshot.
        # Compute it before moving the snapshot to CUDA/MPS.
        if _is_graphgps_model(model_str):
            snapshot = add_random_walk_pe_to_snapshot(
                snapshot=snapshot,
                walk_length=graphgps_pe_dim,
                attr_name="random_walk_pe",
                force_recompute=graphgps_force_recompute_pe,
            )

        snapshot = snapshot.to(device)

        if model_str in {
            "scgpt",
            "scfoundation",
            "scgpt_scfoundation",
            "geneformer",
        }:
            _check_required_fm_tensors(
                snapshot,
                model_str,
            )

        if _is_graphgps_model(model_str):
            pe = getattr(snapshot, "random_walk_pe", None)

            if pe is None:
                raise RuntimeError(
                    "GraphGPS snapshot does not contain `random_walk_pe`."
                )

            if pe.dim() != 2:
                raise RuntimeError(
                    "GraphGPS positional encoding must have shape "
                    f"[num_nodes, pe_dim], received {tuple(pe.shape)}."
                )

            if pe.size(0) != snapshot.x.size(0):
                raise RuntimeError(
                    f"RWPE contains {pe.size(0)} nodes, while snapshot.x "
                    f"contains {snapshot.x.size(0)} nodes."
                )

            if pe.size(1) != graphgps_pe_dim:
                raise RuntimeError(
                    f"RWPE has dimension {pe.size(1)}, while "
                    f"graphgps_pe_dim={graphgps_pe_dim}."
                )

            model_pe_dim = getattr(model, "pe_dim", None)

            if (
                model_pe_dim is not None
                and model_pe_dim != graphgps_pe_dim
            ):
                raise ValueError(
                    f"GraphGPS model was initialized with pe_dim="
                    f"{model_pe_dim}, but training uses "
                    f"graphgps_pe_dim={graphgps_pe_dim}."
                )

        best_state_dict = None
        best_val_score = -float("inf")
        patience_left = patience

        edge_attr = getattr(snapshot, "edge_attr", None)

        # For GraphGPS, this includes:
        #   pe=snapshot.random_walk_pe
        #   batch=zeros(num_nodes)
        #
        # For foundation models, it includes their embeddings.
        fm_kwargs = _build_fm_forward_kwargs(
            snapshot,
            model_str=model_str,
        )

        for ep in range(num_epochs):
            model.train()
            optimizer.zero_grad()

            pred = model(
                snapshot.x,
                snapshot.edge_index,
                edge_attr,
                **fm_kwargs,
            )

            y_train = snapshot.y_centrality[
                snapshot.train_mask
            ]

            pred_train = _reshape_prediction_like_target(
                pred[snapshot.train_mask],
                y_train,
            )

            loss = loss_fn(
                pred_train,
                y_train,
            )

            loss.backward()
            optimizer.step()

            has_validation = (
                val_ratio > 0.0
                and snapshot.val_mask is not None
                and bool(snapshot.val_mask.any().item())
            )

            if has_validation:
                model.eval()

                with torch.no_grad():
                    pred_val = model(
                        snapshot.x,
                        snapshot.edge_index,
                        edge_attr,
                        **fm_kwargs,
                    )

                    y_val = snapshot.y_centrality[
                        snapshot.val_mask
                    ]

                    pred_val = _reshape_prediction_like_target(
                        pred_val[snapshot.val_mask],
                        y_val,
                    )

                    val_metrics = _centrality_metrics(
                        y_val,
                        pred_val,
                        ks=ranking_ks,
                    )

                    val_score = val_metrics["spearman"]

                if np.isnan(val_score):
                    val_score = -float("inf")

                if val_score > best_val_score:
                    best_val_score = val_score

                    best_state_dict = {
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                    }

                    patience_left = patience

                else:
                    patience_left -= 1

                    if patience_left <= 0:
                        break

        if (
            val_ratio > 0.0
            and best_state_dict is not None
        ):
            model.load_state_dict(
                {
                    k: v.to(device)
                    for k, v in best_state_dict.items()
                }
            )

        model.eval()

        with torch.no_grad():
            pred = model(
                snapshot.x,
                snapshot.edge_index,
                edge_attr,
                **fm_kwargs,
            )

            y_test = snapshot.y_centrality[
                snapshot.test_mask
            ]

            pred_test = _reshape_prediction_like_target(
                pred[snapshot.test_mask],
                y_test,
            )

            metrics = _centrality_metrics(
                y_test,
                pred_test,
                ks=ranking_ks,
            )

            metrics["snapshot_idx"] = i

        save_snapshot_checkpoint(
            model=model,
            model_str=model_str,
            dataset_str=dataset_str,
            dataset_name=dataset_name,
            snap=i,
            target_name=target_name,
            optimizer=optimizer,
            extra_state={
                "model_name": model_name,
                "use_gene_features": use_gene_features,
                "ranking_ks": tuple(ranking_ks),
                "normalize_x": normalize_x,
                "target_name": target_name,
                "graphgps_pe_dim": (
                    graphgps_pe_dim
                    if _is_graphgps_model(model_str)
                    else None
                ),
                "eval_test": metrics,
            },
        )

        print(f"Snapshot: {i}")
        print(f"\t{model_name} Test MSE: {metrics['mse']:.6f}")
        print(f"\t{model_name} Test MAE: {metrics['mae']:.6f}")
        print(
            f"\t{model_name} Test Spearman: "
            f"{metrics['spearman']:.6f}"
        )

        for k in ranking_ks:
            print(
                f"\t{model_name} P@{k}: "
                f"{metrics[f'p_at_{k}']:.6f}"
            )

        mse_singles.append(metrics["mse"])
        mae_singles.append(metrics["mae"])
        spearman_singles.append(metrics["spearman"])

        for k in ranking_ks:
            p_at_k_hist[k].append(
                metrics[f"p_at_{k}"]
            )

        eval_singles.append(metrics)

        model.reset_parameters()

    avg_mse = (
        float(np.nanmean(mse_singles))
        if mse_singles
        else float("nan")
    )

    avg_mae = (
        float(np.nanmean(mae_singles))
        if mae_singles
        else float("nan")
    )

    avg_spearman = (
        float(np.nanmean(spearman_singles))
        if spearman_singles
        else float("nan")
    )

    print(
        f"{model_name} over time - Avg Test MSE: "
        f"{avg_mse:.6f}"
    )

    print(
        f"{model_name} over time - Avg Test MAE: "
        f"{avg_mae:.6f}"
    )

    print(
        f"{model_name} over time - Avg Test Spearman: "
        f"{avg_spearman:.6f}"
    )

    for k in ranking_ks:
        avg_p_at_k = (
            float(np.nanmean(p_at_k_hist[k]))
            if p_at_k_hist[k]
            else float("nan")
        )

        print(
            f"{model_name} over time - Avg P@{k}: "
            f"{avg_p_at_k:.6f}"
        )

    save_eval_logs_json(
        eval_singles=eval_singles,
        model_str=model_str,
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        target_name=target_name,
    )

    save_eval_logs_csv(
        eval_singles=eval_singles,
        model_str=model_str,
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        target_name=target_name,
    )

    return model, eval_singles


# =========================================================
# WRAPPERS FOR STANDARD MODELS
# =========================================================

def train_evolvegcn_future_centrality(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    target_name: str = "outdeg",
    use_gene_features: bool = False,
    device: str = "cpu",
    ranking_ks=(10, 50, 200),
    normalize_x: bool = True,
):
    model = load_model_node(model_str, dataset_str)
    return train_live_model_future_centrality(
        model=model,
        model_str=model_str,
        model_name="evolvegcn",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        target_name=target_name,
        use_gene_features=use_gene_features,
        device=device,
        ranking_ks=ranking_ks,
        normalize_x=normalize_x,
    )


def train_tgcellcheb_future_centrality(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    target_name: str = "outdeg",
    use_gene_features: bool = False,
    device: str = "cpu",
    ranking_ks=(10, 50, 200),
    normalize_x: bool = True,
):
    model = load_model_node(model_str, dataset_str)
    return train_live_model_future_centrality(
        model=model,
        model_str=model_str,
        model_name="tgcellcheb",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        target_name=target_name,
        use_gene_features=use_gene_features,
        device=device,
        ranking_ks=ranking_ks,
        normalize_x=normalize_x,
    )


def train_gnca_future_centrality(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    target_name: str = "outdeg",
    use_gene_features: bool = False,
    device: str = "cpu",
    ranking_ks=(10, 50, 200),
    normalize_x: bool = True,
):
    model = load_model_node(model_str, dataset_str)
    return train_live_model_future_centrality(
        model=model,
        model_str=model_str,
        model_name="gnca",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        target_name=target_name,
        use_gene_features=use_gene_features,
        device=device,
        ranking_ks=ranking_ks,
        normalize_x=normalize_x,
    )

def train_dygformer_future_centrality(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    target_name: str = "outdeg",
    use_gene_features: bool = False,
    device: str = "cpu",
    ranking_ks=(10, 50, 200),
    normalize_x: bool = True,
):
    model = load_model_node(model_str, dataset_str)
    return train_live_model_future_centrality(
        model=model,
        model_str=model_str,
        model_name="dygformer",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        target_name=target_name,
        use_gene_features=use_gene_features,
        device=device,
        ranking_ks=ranking_ks,
        normalize_x=normalize_x,
    )

def train_linear_future_centrality(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    target_name: str = "outdeg",
    use_gene_features: bool = False,
    device: str = "cpu",
    ranking_ks=(10, 50, 200),
    normalize_x: bool = True,
):
    model = load_model_node(model_str, dataset_str)
    return train_live_model_future_centrality(
        model=model,
        model_str=model_str,
        model_name="linear",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        target_name=target_name,
        use_gene_features=use_gene_features,
        device=device,
        ranking_ks=ranking_ks,
        normalize_x=normalize_x,
    )

def train_fm_future_centrality(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    target_name: str = "outdeg",
    use_gene_features: bool = False,
    device: str = "cpu",
    ranking_ks=(10, 50, 200),
    normalize_x: bool = True,
):
    """
    Train foundation-model baselines for future node centrality.

    Supported model_str:
      - scgpt
      - scfoundation
    """
    model = load_model_node(model_str, dataset_str)

    return train_live_model_future_centrality(
        model=model,
        model_str=model_str,
        model_name=model_str,
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        target_name=target_name,
        use_gene_features=use_gene_features,
        device=device,
        ranking_ks=ranking_ks,
        normalize_x=normalize_x,
    )

def train_graphgps_future_centrality(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    target_name: str = "outdeg",
    use_gene_features: bool = False,
    device: str = "cpu",
    ranking_ks=(10, 50, 200),
    normalize_x: bool = True,
    pe_dim: int = 16,
):
    """
    Train NodeGraphGPS for future node-centrality forecasting.

    Random Walk Positional Encodings are computed independently for every
    temporal GRN snapshot.

    `pe_dim` must match the value used when NodeGraphGPS is initialized
    inside `load_model_node`.
    """
    if not _is_graphgps_model(model_str):
        raise ValueError(
            "train_graphgps_future_centrality expects a GraphGPS "
            f"model string, received {model_str!r}."
        )

    model = load_model_node(
        model_str,
        dataset_str,
    )

    model_pe_dim = getattr(
        model,
        "pe_dim",
        None,
    )

    if model_pe_dim is None:
        raise AttributeError(
            "NodeGraphGPS must expose a `pe_dim` attribute."
        )

    if model_pe_dim != pe_dim:
        raise ValueError(
            f"NodeGraphGPS was initialized with pe_dim={model_pe_dim}, "
            f"but train_graphgps_future_centrality received "
            f"pe_dim={pe_dim}."
        )

    return train_live_model_future_centrality(
        model=model,
        model_str=model_str,
        model_name="graphgps",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        target_name=target_name,
        use_gene_features=use_gene_features,
        device=device,
        ranking_ks=ranking_ks,
        normalize_x=normalize_x,
        graphgps_pe_dim=pe_dim,
    )

# =========================================================
# ROLAND / TGNN-MEM HELPERS
# =========================================================

@torch.no_grad()
def roland_test_live_centrality(
    model,
    train_data,
    eval_data,
    full_data,
    isnap,
    last_embeddings,
    device="cpu",
    ranking_ks=(10, 50, 200),
):
    model.eval()

    train_data = train_data.to(device)
    eval_data = eval_data.to(device)
    full_data = full_data.to(device)

    pred, current_embeddings, state_id = model(
        train_data.x,
        train_data.edge_index,
        isnap=isnap,
        previous_embeddings=last_embeddings,
        edge_attr=getattr(train_data, "edge_attr", None),
    )

    if hasattr(eval_data, "test_mask") and eval_data.test_mask is not None and eval_data.test_mask.any():
        mask = eval_data.test_mask
    elif hasattr(eval_data, "val_mask") and eval_data.val_mask is not None and eval_data.val_mask.any():
        mask = eval_data.val_mask
    else:
        mask = eval_data.train_mask

    if not hasattr(eval_data, "y_centrality"):
        raise AttributeError("eval_data.y_centrality not found.")

    y_true = eval_data.y_centrality[mask]
    y_pred = _reshape_prediction_like_target(pred[mask], y_true)

    metrics = _centrality_metrics(y_true, y_pred, ks=ranking_ks)
    metrics["state_id"] = state_id
    return metrics


def roland_train_single_snapshot_centrality(
    model,
    data,
    dataset_str,
    train_data,
    val_data,
    test_data,
    isnap,
    last_embeddings,
    optimizer,
    device="cpu",
    verbose=False,
    patience: int = 10,
    ranking_ks=(10, 50, 200),
):
    model = model.to(device)
    train_data = train_data.to(device)
    val_data = val_data.to(device)
    test_data = test_data.to(device)
    data = data.to(device)

    last_embeddings = [emb.to(device) for emb in last_embeddings]

    if not hasattr(train_data, "y_centrality"):
        raise AttributeError("train_data.y_centrality not found.")

    num_epochs = epochs[dataset_str]
    loss_fn = torch.nn.SmoothL1Loss()

    best_val_score = -float("inf")
    best_epoch = -1
    best_model = model
    best_current_embeddings = None
    patience_left = patience

    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad()

        pred, current_embeddings, state_id = model(
            train_data.x,
            train_data.edge_index,
            isnap=isnap,
            previous_embeddings=last_embeddings,
            edge_attr=getattr(train_data, "edge_attr", None),
        )

        train_mask = train_data.train_mask
        y_true = train_data.y_centrality[train_mask]
        y_pred = _reshape_prediction_like_target(pred[train_mask], y_true)

        loss = loss_fn(y_pred, y_true)
        loss.backward()
        optimizer.step()

        if hasattr(model, "update_memory"):
            try:
                model.update_memory(
                    train_data.train_mask.nonzero(as_tuple=False).view(-1),
                    None,
                    state_id
                )
            except TypeError:
                pass

        if val_data is not None and hasattr(val_data, "val_mask") and val_data.val_mask is not None and val_data.val_mask.any():
            eval_val = roland_test_live_centrality(
                model=model,
                train_data=train_data,
                eval_data=val_data,
                full_data=data,
                isnap=isnap,
                last_embeddings=last_embeddings,
                device=device,
                ranking_ks=ranking_ks,
            )
            val_score = eval_val["spearman"]
            if np.isnan(val_score):
                val_score = -float("inf")
        else:
            val_score = -float(loss.detach().cpu().item())

        improved = val_score > best_val_score

        if improved:
            best_val_score = val_score
            best_epoch = epoch
            best_model = model
            best_current_embeddings = current_embeddings
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

        if verbose:
            print(
                f"Epoch {epoch:03d} | Train loss: {loss.item():.6f} | "
                f"Val Spearman: {val_score:.6f} | Best Val Spearman: {best_val_score:.6f}"
            )

    eval_test = roland_test_live_centrality(
        model=best_model,
        train_data=train_data,
        eval_data=test_data,
        full_data=data,
        isnap=isnap,
        last_embeddings=last_embeddings,
        device=device,
        ranking_ks=ranking_ks,
    )

    if verbose:
        print(f"Best Epoch: {best_epoch} | Best Val Spearman: {best_val_score:.6f}")

    return best_model, optimizer, eval_test, best_current_embeddings

def train_a3tgcn_future_centrality(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    target_name: str = "outdeg",
    use_gene_features: bool = False,
    device: str = "cpu",
    ranking_ks=(10, 50, 200),
    normalize_x: bool = True,
):
    """
    Train and evaluate NodeA3TGCN for future node centrality prediction.
    """

    model = load_model_node(model_str, dataset_str)

    return train_live_model_future_centrality(
        model=model,
        model_str=model_str,
        model_name="a3tgcn",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        target_name=target_name,
        use_gene_features=use_gene_features,
        device=device,
        ranking_ks=ranking_ks,
        normalize_x=normalize_x,
    )


# =========================================================
# ROLAND TRAINING
# =========================================================

def train_roland_future_centrality(
    model_str,
    dataset_str,
    dataset_name,
    target_name: str = "outdeg",
    use_gene_features: bool = False,
    device: str = "cpu",
    ranking_ks=(10, 50, 200),
    normalize_x: bool = True,
):
    roland = load_model_node(model_str, dataset_str)
    dataset = load_dataset(dataset_str, dataset_name, use_gene_features)
    snapshots, _, _ = train_val_test_split(dataset, dataset_str, dataset_name)

    roland = roland.to(device)
    rolopt = torch.optim.Adam(params=roland.parameters(), lr=lrs[dataset_str])
    roland.reset_parameters()

    eval_singles = []
    spearman_singles = []
    mae_singles = []
    mse_singles = []
    p_at_k_hist = {k: [] for k in ranking_ks}

    num_snap = len(snapshots)
    actual_snapshots = num_snap - 1
    num_nodes = snapshots[0].num_nodes
    hidden_dim = dataset_dim[dataset_str]["hidden_dim"]

    last_embeddings = [
        torch.zeros((num_nodes, hidden_dim)),
        torch.zeros((num_nodes, hidden_dim)),
    ]

    for i in range(actual_snapshots):
        snapshot, train_data, val_data, test_data = build_snapshot_split_future_node_centrality(
            snapshots=snapshots,
            i=i,
            target_name=target_name,
            train_ratio=0.75,
            val_ratio=0.0,
            keep_target_2d=True,
            normalize_x=normalize_x,
        )

        roland, rolopt, eval_test, last_embeddings = roland_train_single_snapshot_centrality(
            model=roland,
            data=snapshot,
            dataset_str=dataset_str,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            isnap=i,
            last_embeddings=last_embeddings,
            optimizer=rolopt,
            device=device,
            verbose=False,
            ranking_ks=ranking_ks,
        )

        save_snapshot_checkpoint(
            model=roland,
            model_str=model_str,
            dataset_str=dataset_str,
            dataset_name=dataset_name,
            snap=i,
            target_name=target_name,
            optimizer=rolopt,
            extra_state={
                "model_name": "roland",
                "use_gene_features": use_gene_features,
                "ranking_ks": tuple(ranking_ks),
                "normalize_x": normalize_x,
                "target_name": target_name,
                "eval_test": eval_test,
                "last_embeddings": [emb.detach().cpu() for emb in last_embeddings] if last_embeddings is not None else None,
            },
        )

        print(f"Snapshot: {i}")
        print(f"\tROLAND Test MSE: {eval_test['mse']:.6f}")
        print(f"\tROLAND Test MAE: {eval_test['mae']:.6f}")
        print(f"\tROLAND Test Spearman: {eval_test['spearman']:.6f}")
        for k in ranking_ks:
            print(f"\tROLAND P@{k}: {eval_test[f'p_at_{k}']:.6f}")

        mse_singles.append(eval_test["mse"])
        mae_singles.append(eval_test["mae"])
        spearman_singles.append(eval_test["spearman"])
        for k in ranking_ks:
            p_at_k_hist[k].append(eval_test[f"p_at_{k}"])
        eval_singles.append(eval_test)

    print(f"ROLAND over time - Avg Test MSE: {float(np.nanmean(mse_singles)):.6f}")
    print(f"ROLAND over time - Avg Test MAE: {float(np.nanmean(mae_singles)):.6f}")
    print(f"ROLAND over time - Avg Test Spearman: {float(np.nanmean(spearman_singles)):.6f}")
    for k in ranking_ks:
        print(f"ROLAND over time - Avg P@{k}: {float(np.nanmean(p_at_k_hist[k])):.6f}")

    save_eval_logs_json(
        eval_singles=eval_singles,
        model_str=model_str,
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        target_name=target_name,
    )
    save_eval_logs_csv(
        eval_singles=eval_singles,
        model_str=model_str,
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        target_name=target_name,
    )

    return roland, eval_singles


# =========================================================
# TGNN-MEM TRAINING
# =========================================================

def train_tgnn_mem_future_centrality(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    target_name: str = "outdeg",
    use_gene_features: bool = False,
    device: str = "cpu",
    ranking_ks=(10, 50, 200),
    normalize_x: bool = True,
):
    roland = load_model_node(model_str, dataset_str)
    dataset = load_dataset(dataset_str, dataset_name, use_gene_features)
    snapshots, _, _ = train_val_test_split(dataset, dataset_str, dataset_name)

    roland = roland.to(device)
    rolopt = torch.optim.Adam(params=roland.parameters(), lr=lrs[dataset_str])
    roland.reset_parameters()

    eval_singles = []
    spearman_singles = []
    mae_singles = []
    mse_singles = []
    p_at_k_hist = {k: [] for k in ranking_ks}

    num_snap = len(snapshots)
    actual_snapshots = num_snap - 1
    num_nodes = snapshots[0].num_nodes
    hidden_dim = dataset_dim[dataset_str]["hidden_dim"]

    last_embeddings = [
        torch.zeros((num_nodes, hidden_dim)),
        torch.zeros((num_nodes, hidden_dim)),
    ]

    for i in range(actual_snapshots):
        snapshot, train_data, val_data, test_data = build_snapshot_split_future_node_centrality(
            snapshots=snapshots,
            i=i,
            target_name=target_name,
            train_ratio=0.75,
            val_ratio=0.0,
            keep_target_2d=True,
            normalize_x=normalize_x,
        )

        roland, rolopt, eval_test, last_embeddings = roland_train_single_snapshot_centrality(
            model=roland,
            data=snapshot,
            dataset_str=dataset_str,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            isnap=i,
            last_embeddings=last_embeddings,
            optimizer=rolopt,
            device=device,
            verbose=False,
            ranking_ks=ranking_ks,
        )

        save_snapshot_checkpoint(
            model=roland,
            model_str=model_str,
            dataset_str=dataset_str,
            dataset_name=dataset_name,
            snap=i,
            target_name=target_name,
            optimizer=rolopt,
            extra_state={
                "model_name": "tgnn_mem",
                "use_gene_features": use_gene_features,
                "ranking_ks": tuple(ranking_ks),
                "normalize_x": normalize_x,
                "target_name": target_name,
                "eval_test": eval_test,
                "last_embeddings": [emb.detach().cpu() for emb in last_embeddings] if last_embeddings is not None else None,
            },
        )

        print(f"Snapshot: {i}")
        print(f"\tTGNN-mem Test MSE: {eval_test['mse']:.6f}")
        print(f"\tTGNN-mem Test MAE: {eval_test['mae']:.6f}")
        print(f"\tTGNN-mem Test Spearman: {eval_test['spearman']:.6f}")
        for k in ranking_ks:
            print(f"\tTGNN-mem P@{k}: {eval_test[f'p_at_{k}']:.6f}")

        mse_singles.append(eval_test["mse"])
        mae_singles.append(eval_test["mae"])
        spearman_singles.append(eval_test["spearman"])
        for k in ranking_ks:
            p_at_k_hist[k].append(eval_test[f"p_at_{k}"])
        eval_singles.append(eval_test)

    print(f"TGNN-mem over time - Avg Test MSE: {float(np.nanmean(mse_singles)):.6f}")
    print(f"TGNN-mem over time - Avg Test MAE: {float(np.nanmean(mae_singles)):.6f}")
    print(f"TGNN-mem over time - Avg Test Spearman: {float(np.nanmean(spearman_singles)):.6f}")
    for k in ranking_ks:
        print(f"TGNN-mem over time - Avg P@{k}: {float(np.nanmean(p_at_k_hist[k])):.6f}")

    save_eval_logs_json(
        eval_singles=eval_singles,
        model_str=model_str,
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        target_name=target_name,
    )
    save_eval_logs_csv(
        eval_singles=eval_singles,
        model_str=model_str,
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        target_name=target_name,
    )

    return roland, eval_singles

def build_temporal_x_window_node(snapshots, i, window_size=4, normalize_x=True):
    """
    Build temporal node feature window ending at snapshot i.

    Returns:
        x_temporal: [T, N, F]
    """
    xs = []
    start = max(0, i - window_size + 1)

    for j in range(start, i + 1):
        snap_j = snapshots[j]

        if snap_j.x is None:
            raise ValueError("snap_j.x is None: NodeSTConv requires node features.")

        x_j = snap_j.x.float()
        x_j = _normalize_node_features_per_snapshot(
            x_j,
            normalize=normalize_x,
        )

        xs.append(x_j)

    while len(xs) < window_size:
        xs.insert(0, xs[0].clone())

    return torch.stack(xs, dim=0)

def train_stconv_future_centrality(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    target_name: str = "outdeg",
    use_gene_features: bool = False,
    device: str = "cpu",
    ranking_ks=(10, 50, 200),
    normalize_x: bool = True,
    window_size: int = 4,
    train_ratio: float = 0.75,
    val_ratio: float = 0.0,
    patience: int = 10,
    loss_name: str = "mse",
):
    dataset = load_dataset(dataset_str, dataset_name, use_gene_features)
    snapshots, _, _ = train_val_test_split(dataset, dataset_str, dataset_name)

    num_nodes = snapshots[0].num_nodes

    model = load_model_node(
        model_str,
        dataset_str,
        num_nodes=num_nodes,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lrs[dataset_str])
    model.reset_parameters()
    model = model.to(device)

    num_epochs = epochs[dataset_str]

    if loss_name.lower() == "smoothl1":
        loss_fn = torch.nn.SmoothL1Loss()
    elif loss_name.lower() == "mse":
        loss_fn = torch.nn.MSELoss()
    else:
        raise ValueError("loss_name must be 'mse' or 'smoothl1'.")

    eval_singles = []
    spearman_singles = []
    mae_singles = []
    mse_singles = []
    p_at_k_hist = {k: [] for k in ranking_ks}

    for i in range(len(snapshots)):
        snapshot, train_data, val_data, test_data = build_snapshot_split_future_node_centrality(
            snapshots=snapshots,
            i=i,
            target_name=target_name,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            keep_target_2d=True,
            normalize_x=normalize_x,
        )

        snapshot = snapshot.to(device)

        x_window = build_temporal_x_window_node(
            snapshots=snapshots,
            i=i,
            window_size=window_size,
            normalize_x=normalize_x,
        ).to(device)

        best_state_dict = None
        best_val_score = -float("inf")
        patience_left = patience

        edge_attr = getattr(snapshot, "edge_attr", None)

        for ep in range(num_epochs):
            model.train()
            optimizer.zero_grad()

            pred = model(
                x_window,
                snapshot.edge_index,
                edge_attr,
            )

            y_train = snapshot.y_centrality[snapshot.train_mask]
            pred_train = _reshape_prediction_like_target(
                pred[snapshot.train_mask],
                y_train,
            )

            loss = loss_fn(pred_train, y_train)
            loss.backward()
            optimizer.step()

            if val_ratio > 0.0 and snapshot.val_mask is not None and snapshot.val_mask.any():
                model.eval()
                with torch.no_grad():
                    pred_val = model(
                        x_window,
                        snapshot.edge_index,
                        edge_attr,
                    )

                    y_val = snapshot.y_centrality[snapshot.val_mask]
                    pred_val = _reshape_prediction_like_target(
                        pred_val[snapshot.val_mask],
                        y_val,
                    )

                    val_metrics = _centrality_metrics(y_val, pred_val, ks=ranking_ks)
                    val_score = val_metrics["spearman"]

                if np.isnan(val_score):
                    val_score = -float("inf")

                if val_score > best_val_score:
                    best_val_score = val_score
                    best_state_dict = {
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                    }
                    patience_left = patience
                else:
                    patience_left -= 1
                    if patience_left <= 0:
                        break

        if val_ratio > 0.0 and best_state_dict is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})

        model.eval()
        with torch.no_grad():
            pred = model(
                x_window,
                snapshot.edge_index,
                edge_attr,
            )

            y_test = snapshot.y_centrality[snapshot.test_mask]
            pred_test = _reshape_prediction_like_target(
                pred[snapshot.test_mask],
                y_test,
            )

            metrics = _centrality_metrics(y_test, pred_test, ks=ranking_ks)
            metrics["snapshot_idx"] = i

        save_snapshot_checkpoint(
            model=model,
            model_str=model_str,
            dataset_str=dataset_str,
            dataset_name=dataset_name,
            snap=i,
            target_name=target_name,
            optimizer=optimizer,
            extra_state={
                "model_name": "stconv",
                "use_gene_features": use_gene_features,
                "ranking_ks": tuple(ranking_ks),
                "window_size": window_size,
                "normalize_x": normalize_x,
                "target_name": target_name,
                "eval_test": metrics,
            },
        )

        print(f"Snapshot: {i}")
        print(f"\tSTConv Test MSE: {metrics['mse']:.6f}")
        print(f"\tSTConv Test MAE: {metrics['mae']:.6f}")
        print(f"\tSTConv Test Spearman: {metrics['spearman']:.6f}")

        for k in ranking_ks:
            print(f"\tSTConv P@{k}: {metrics[f'p_at_{k}']:.6f}")

        mse_singles.append(metrics["mse"])
        mae_singles.append(metrics["mae"])
        spearman_singles.append(metrics["spearman"])

        for k in ranking_ks:
            p_at_k_hist[k].append(metrics[f"p_at_{k}"])

        eval_singles.append(metrics)

    print(f"STConv over time - Avg Test MSE: {float(np.nanmean(mse_singles)):.6f}")
    print(f"STConv over time - Avg Test MAE: {float(np.nanmean(mae_singles)):.6f}")
    print(f"STConv over time - Avg Test Spearman: {float(np.nanmean(spearman_singles)):.6f}")

    for k in ranking_ks:
        print(f"STConv over time - Avg P@{k}: {float(np.nanmean(p_at_k_hist[k])):.6f}")

    save_eval_logs_json(
        eval_singles=eval_singles,
        model_str=model_str,
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        target_name=target_name,
    )

    save_eval_logs_csv(
        eval_singles=eval_singles,
        model_str=model_str,
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        target_name=target_name,
    )

    return model, eval_singles

def train_tgcell_future_centrality(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    target_name: str = "outdeg",
    use_gene_features: bool = False,
    device: str = "cpu",
    ranking_ks=(10, 50, 200),
    normalize_x: bool = True,
):
    model = load_model_node(model_str, dataset_str)

    return train_live_model_future_centrality(
        model=model,
        model_str=model_str,
        model_name="tgcell",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        target_name=target_name,
        use_gene_features=use_gene_features,
        device=device,
        ranking_ks=ranking_ks,
        normalize_x=normalize_x,
    )

# =========================================================
# FM
# =========================================================


def _is_graphgps_model(model_str: str) -> bool:
    return str(model_str).lower() in {
        "graphgps",
        "node_graphgps",
        "graphgps_gine",
        "graphgps_cheb",
        "gps",
    }


def _build_fm_forward_kwargs(snapshot, model_str=None):
    """
    Collect optional tensors stored in the snapshot Data object.

    Supported:
      - snapshot.scgpt_bin_emb
          -> scgpt_bin_emb

      - snapshot.scfoundation_gene_emb
          -> scfoundation_gene_emb

      - snapshot.geneformer_gene_emb
          -> geneformer_gene_emb

      - snapshot.random_walk_pe
          -> pe, for GraphGPS

    For GraphGPS, one forward call corresponds to one complete GRN snapshot,
    therefore a single-graph batch vector is automatically created.
    """
    forward_kwargs = {}

    if (
        hasattr(snapshot, "scgpt_bin_emb")
        and snapshot.scgpt_bin_emb is not None
    ):
        forward_kwargs["scgpt_bin_emb"] = snapshot.scgpt_bin_emb

    if (
        hasattr(snapshot, "scfoundation_gene_emb")
        and snapshot.scfoundation_gene_emb is not None
    ):
        forward_kwargs[
            "scfoundation_gene_emb"
        ] = snapshot.scfoundation_gene_emb

    if (
        hasattr(snapshot, "geneformer_gene_emb")
        and snapshot.geneformer_gene_emb is not None
    ):
        forward_kwargs[
            "geneformer_gene_emb"
        ] = snapshot.geneformer_gene_emb

    if model_str is not None and _is_graphgps_model(model_str):
        pe = getattr(snapshot, "random_walk_pe", None)

        if pe is None:
            raise ValueError(
                "GraphGPS requires snapshot.random_walk_pe, "
                "but no positional encoding was found."
            )

        if pe.dim() != 2:
            raise ValueError(
                f"Expected PE shape [num_nodes, pe_dim], "
                f"received {tuple(pe.shape)}."
            )

        if pe.size(0) != snapshot.x.size(0):
            raise ValueError(
                f"PE contains {pe.size(0)} nodes, while snapshot.x contains "
                f"{snapshot.x.size(0)} nodes."
            )

        forward_kwargs["pe"] = pe

        forward_kwargs["batch"] = torch.zeros(
            snapshot.x.size(0),
            dtype=torch.long,
            device=snapshot.x.device,
        )

    return forward_kwargs

def add_random_walk_pe_to_snapshot(
    snapshot,
    walk_length=16,
    attr_name="random_walk_pe",
    force_recompute=False,
):
    """
    Add Random Walk Positional Encodings to one graph snapshot.

    This function should be called before snapshot.to(device).
    """
    if snapshot is None:
        raise ValueError("snapshot cannot be None.")

    if not hasattr(snapshot, "edge_index") or snapshot.edge_index is None:
        raise ValueError(
            "Cannot compute Random Walk PE: snapshot.edge_index is missing."
        )

    if snapshot.num_nodes is None:
        if hasattr(snapshot, "x") and snapshot.x is not None:
            snapshot.num_nodes = snapshot.x.size(0)
        else:
            raise ValueError(
                "Cannot infer the number of nodes from snapshot.x."
            )

    existing_pe = getattr(snapshot, attr_name, None)

    if existing_pe is not None and not force_recompute:
        expected_shape = (
            snapshot.num_nodes,
            walk_length,
        )

        if tuple(existing_pe.shape) != expected_shape:
            raise ValueError(
                f"Existing `{attr_name}` has shape "
                f"{tuple(existing_pe.shape)}, expected {expected_shape}."
            )

        return snapshot

    snapshot = snapshot.cpu()

    transform = AddRandomWalkPE(
        walk_length=walk_length,
        attr_name=attr_name,
    )

    snapshot = transform(snapshot)

    pe = getattr(snapshot, attr_name, None)

    if pe is None:
        raise RuntimeError(
            f"RWPE preprocessing did not create `{attr_name}`."
        )

    if pe.size(0) != snapshot.num_nodes:
        raise RuntimeError(
            "RWPE and snapshot contain different numbers of nodes."
        )

    if pe.size(1) != walk_length:
        raise RuntimeError(
            f"Expected RWPE dimension {walk_length}, "
            f"received {pe.size(1)}."
        )

    return snapshot


def _check_required_fm_tensors(snapshot, model_str):
    """
    Check that the snapshot contains the tensors required by the selected FM model.
    """
    if model_str == "scgpt":
        if not hasattr(snapshot, "scgpt_bin_emb") or snapshot.scgpt_bin_emb is None:
            raise AttributeError("Model 'scgpt' requires snapshot.scgpt_bin_emb")

    elif model_str == "scfoundation":
        if not hasattr(snapshot, "scfoundation_gene_emb") or snapshot.scfoundation_gene_emb is None:
            raise AttributeError("Model 'scfoundation' requires snapshot.scfoundation_gene_emb")

    elif model_str == "geneformer":
        if not hasattr(snapshot, "geneformer_gene_emb") or snapshot.geneformer_gene_emb is None:
            raise AttributeError("Model 'scfoundation' requires snapshot.geneformer_gene_emb")

    elif model_str == "scgpt_scfoundation":
        if not hasattr(snapshot, "scgpt_bin_emb") or snapshot.scgpt_bin_emb is None:
            raise AttributeError("Model 'scgpt_scfoundation' requires snapshot.scgpt_bin_emb")
        if not hasattr(snapshot, "scfoundation_gene_emb") or snapshot.scfoundation_gene_emb is None:
            raise AttributeError("Model 'scgpt_scfoundation' requires snapshot.scfoundation_gene_emb")


# =========================================================
# CLI
# =========================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Future node centrality prediction on temporal GRN networks")
    parser.add_argument("--model", type=str, required=True,
                        help="Model string passed to load_model_node, e.g. evolvegcn, tgcell, gnca, linear, roland")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset family, e.g. grn")
    parser.add_argument("--name", type=str, required=True, help="Dataset name, e.g. normal-organoid_ST")
    parser.add_argument("--target", type=str, required=True, choices=["outdeg", "pagerank"],
                        help="Future centrality target to predict")
    parser.add_argument("--gene-features", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--normalize-x", action="store_true")
    parser.add_argument("--ranking-ks", type=int, nargs="+", default=[10, 50, 200])
    return parser.parse_args()


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":
    args = parse_args()
    set_seed(args.seed)

    model_name = args.model.lower()

    if model_name == "roland":
        train_roland_future_centrality(
            model_str=args.model,
            dataset_str=args.dataset,
            dataset_name=args.name,
            target_name=args.target,
            use_gene_features=args.gene_features,
            device='cuda' if torch.cuda.is_available() else 'cpu',
            ranking_ks=tuple(args.ranking_ks),
            normalize_x=args.normalize_x,
        )
    elif model_name == "tgnn_mem":
        train_tgnn_mem_future_centrality(
            model_str=args.model,
            dataset_str=args.dataset,
            dataset_name=args.name,
            target_name=args.target,
            use_gene_features=args.gene_features,
            device='cuda' if torch.cuda.is_available() else 'cpu',
            ranking_ks=tuple(args.ranking_ks),
            normalize_x=args.normalize_x,
        )
    elif model_name in {"evolvegcn", "tgcellcheb", "gcn", "gat", "highpass","diffusion","chebnet", "linear", "mlp", "scgpt", "scfoundation", "atgcn",'stconv', 'tgcell', 'graphgps','dygformer', 'geneformer'}:
        model_dispatch = {
            "evolvegcn": train_evolvegcn_future_centrality,
            "gcn": train_gnca_future_centrality,
            "gat": train_gnca_future_centrality,
            "chebnet": train_gnca_future_centrality,
            'highpass': train_gnca_future_centrality,
            'diffusion': train_gnca_future_centrality,
            "linear": train_linear_future_centrality,
            "mlp": train_linear_future_centrality,
            'scgpt': train_fm_future_centrality,
            'scfoundation': train_fm_future_centrality,
            'geneformer': train_fm_future_centrality,
            'atgcn': train_a3tgcn_future_centrality,
            'stconv': train_stconv_future_centrality,
            'tgcell': train_tgcell_future_centrality,
            "tgcellcheb": train_tgcellcheb_future_centrality,
            'graphgps': train_graphgps_future_centrality,
            'dygformer': train_dygformer_future_centrality,
        }
        model_dispatch[model_name](
            model_str=args.model,
            dataset_str=args.dataset,
            dataset_name=args.name,
            target_name=args.target,
            use_gene_features=args.gene_features,
            device=torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"),
            ranking_ks=tuple(args.ranking_ks),
            normalize_x=args.normalize_x,
        )
    else:
        raise ValueError(f"Unsupported model: {args.model}")