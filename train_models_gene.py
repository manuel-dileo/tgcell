from dataset import load_dataset
from models_gene import load_model_node, dataset_dim

import copy
import random
import numpy as np
import torch
from torch_geometric.transforms import RandomNodeSplit

import os

from torch_geometric.transforms import AddRandomWalkPE


# =========================================================
# SPLITS / HYPERPARAMS
# =========================================================

dataset_split_point = {
    'grn-gastrulation': {
        'train_split': 31,
        'val_split': 31 + 1,
        'test_split': 31 + 1 + 1
    },
    'grn-pancreas': {
        'train_split': 11,
        'val_split': 11 + 1,
        'test_split': 11 + 1 + 1
    },
    'grn-gastrulation-human': {
        'train_split': 29,
        'val_split': 29 + 1,
        'test_split': 29 + 1 + 1
    },
    'grn-gastrulation-human_shuffled': {
        'train_split': 29,
        'val_split': 29 + 1,
        'test_split': 29 + 1 + 1
    },
    'grn-pancreas-human': {
        'train_split': 14,
        'val_split': 14 + 1,
        'test_split': 14 + 1 + 1
    },
    'grn-gut':{
        'train_split':11,
        'val_split': 11+1,
        'test_split': 11+1+1
    },
    'grn-gut_shuffled':{
        'train_split':11,
        'val_split': 11+1,
        'test_split': 11+1+1
    },
    'grn-lung':{
        'train_split':8,
        'val_split': 8+1,
        'test_split': 8+1+1
    },
    'grn-lung_shuffled':{
        'train_split':8,
        'val_split': 8+1,
        'test_split': 8+1+1
    },
    'grn-pancreas-human_shuffled': {
        'train_split': 14,
        'val_split': 14 + 1,
        'test_split': 14 + 1 + 1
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


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def sanitize_name(s: str) -> str:
    return str(s).replace("/", "-").replace(" ", "_")


def build_checkpoint_path(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    snap: int,
    root_dir: str = TRAINED_MODELS_DIR,
) -> str:
    ensure_dir(root_dir)
    filename = (
        f"gene_"
        f"{sanitize_name(model_str)}_"
        f"{sanitize_name(dataset_str)}_"
        f"{sanitize_name(dataset_name)}_"
        f"{snap}.pt"
    )
    return os.path.join(root_dir, filename)


def save_snapshot_checkpoint(
    model,
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    snap: int,
    optimizer=None,
    extra_state: dict = None,
    root_dir: str = TRAINED_MODELS_DIR,
):
    ckpt_path = build_checkpoint_path(
        model_str=model_str,
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        snap=snap,
        root_dir=root_dir,
    )

    state = {
        "snapshot": snap,
        "model_str": model_str,
        "dataset_str": dataset_str,
        "dataset_name": dataset_name,
        "model_state_dict": model.state_dict(),
    }

    if optimizer is not None:
        state["optimizer_state_dict"] = optimizer.state_dict()

    if extra_state is not None:
        state.update(extra_state)

    torch.save(state, ckpt_path)
    print(f"Saved checkpoint: {ckpt_path}")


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


def _safe_log_delta(x_now: torch.Tensor, x_next: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    x_now = torch.clamp(x_now, min=0.0)
    x_next = torch.clamp(x_next, min=0.0)
    return torch.log(x_next + eps) - torch.log(x_now + eps)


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
# METRICS: MAE, PEARSON, P@K UP/DOWN
# =========================================================

def _mae_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    if y_true.size == 0:
        return float("nan")

    return float(np.mean(np.abs(y_true - y_pred)))


def _pearson_corr_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    if y_true.size == 0:
        return float("nan")

    if np.all(y_true == y_true[0]) or np.all(y_pred == y_pred[0]):
        return float("nan")

    y_true = y_true - y_true.mean()
    y_pred = y_pred - y_pred.mean()

    denom = np.sqrt((y_true ** 2).sum() * (y_pred ** 2).sum())
    if denom == 0:
        return float("nan")

    return float((y_true * y_pred).sum() / denom)


def _precision_at_k_top_up_down(y_true: np.ndarray, y_pred: np.ndarray, k: int = 200) -> dict:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    n = y_true.shape[0]
    if n == 0:
        return {
            f"p_at_{k}_up": float("nan"),
            f"p_at_{k}_down": float("nan"),
        }

    k_eff = min(k, n)

    true_top_up = set(np.argsort(-y_true)[:k_eff].tolist())
    pred_top_up = set(np.argsort(-y_pred)[:k_eff].tolist())
    p_up = len(true_top_up & pred_top_up) / float(k_eff)

    true_top_down = set(np.argsort(y_true)[:k_eff].tolist())
    pred_top_down = set(np.argsort(y_pred)[:k_eff].tolist())
    p_down = len(true_top_down & pred_top_down) / float(k_eff)

    return {
        f"p_at_{k}_up": p_up,
        f"p_at_{k}_down": p_down,
    }


def _delta_metrics(y_true: torch.Tensor, y_pred: torch.Tensor, ks=(200,)) -> dict:
    y_true = y_true.view(-1).detach().cpu().numpy()
    y_pred = y_pred.view(-1).detach().cpu().numpy()

    metrics = {
        "mae": _mae_np(y_true, y_pred),
        "pearson": _pearson_corr_np(y_true, y_pred),
    }

    for k in ks:
        metrics.update(_precision_at_k_top_up_down(y_true, y_pred, k=k))

    return metrics


# Backward-compatible alias, se qualche altra parte del codice la chiama ancora.
def _delta_ranking_metrics(y_true: torch.Tensor, y_pred: torch.Tensor, ks=(200,)) -> dict:
    return _delta_metrics(y_true, y_pred, ks=ks)


# =========================================================
# TARGET BUILDING
# =========================================================

def build_snapshot_split_future_node_delta_ranking(
    snapshots,
    dataset,
    dataset_str,
    dataset_name,
    i,
    mean_feat_idx: int = 0,
    train_ratio: float = 0.75,
    val_ratio: float = 0.0,
    keep_target_2d: bool = True,
    log_eps: float = 1e-8,
    normalize_x: bool = True,
    target_clip_value: float = None,
):
    snapshot = copy.deepcopy(snapshots[i])

    if snapshot.x is None:
        raise ValueError("snapshot.x is None: cannot build log-delta target without current features.")

    if i != (len(snapshots) - 1):
        future = copy.deepcopy(snapshots[i + 1])
    else:
        future = dataset[
            dataset_split_point[dataset_str + '-' + dataset_name]["train_split"]
        ]

    if future.x is None:
        raise ValueError("future.x is None: cannot build future target.")

    if future.num_nodes != snapshot.num_nodes:
        raise ValueError(
            f"num_nodes mismatch: snapshot at i has {snapshot.num_nodes}, "
            f"snapshot at i+1 has {future.num_nodes}. "
            "You need stable node indexing across snapshots."
        )

    if not (0 <= mean_feat_idx < future.x.size(-1)):
        raise ValueError(
            f"mean_feat_idx={mean_feat_idx} out of range: x has {future.x.size(-1)} features."
        )

    snapshot.x = _normalize_node_features_per_snapshot(snapshot.x, normalize=normalize_x)

    x_now = snapshots[i].x[:, mean_feat_idx]
    x_next = future.x[:, mean_feat_idx]

    x_future_delta = _safe_log_delta(x_now, x_next, eps=log_eps)

    if target_clip_value is not None:
        x_future_delta = torch.clamp(x_future_delta, min=-target_clip_value, max=target_clip_value)

    if keep_target_2d:
        x_future_delta = x_future_delta.view(-1, 1)

    snapshot.x_future_delta = x_future_delta

    num_test = max(0.0, 1.0 - train_ratio - val_ratio)

    splitter = RandomNodeSplit(
        split="train_rest",
        num_splits=1,
        num_train_per_class=20,
        num_val=val_ratio,
        num_test=num_test,
        key="x_future_delta"
    )

    snapshot = splitter(snapshot)

    train_data = copy.deepcopy(snapshot)
    val_data = copy.deepcopy(snapshot)
    test_data = copy.deepcopy(snapshot)

    return snapshot, train_data, val_data, test_data


import torch
import networkx as nx

from torch_geometric.utils import erdos_renyi_graph
from torch_geometric.utils.convert import to_networkx, from_networkx


def perturb_snapshot_topology(
    snapshot,
    topology: str,
    seed: int = 42,
):
    """
    Topology ablation.

    topology:
        "true"
            Keep the current edge_index.

        "random"
            Replace edge_index with a directed random graph having:
                - same number of nodes
                - exactly the same number of edges
                - no self-loops
                - no duplicate edges

        "degree_preserving"
            Keep edge_index unchanged.

            IMPORTANT:
            This option assumes that the loaded dataset is already the
            degree-preserving shuffled version, e.g.:
                lung_shuffled
                gastrulation_shuffled
                pancreas_shuffled
            Therefore no additional rewiring is performed here.

    For topology-only experiments, edge_attr is replaced with unit weights
    so that the comparison depends only on graph structure.
    """

    topology = topology.lower()

    if topology not in {
        "true",
        "random",
        "degree_preserving",
    }:
        raise ValueError(
            "topology must be one of: "
            "'true', 'random', 'degree_preserving'"
        )

    num_nodes = int(snapshot.num_nodes)

    # ==================================================
    # RANDOM
    # ==================================================
    if topology == "random":

        old_edge_index = (
            snapshot.edge_index
            .detach()
            .cpu()
            .long()
        )

        num_edges = int(
            old_edge_index.size(1)
        )

        max_possible_edges = (
            num_nodes
            * (num_nodes - 1)
        )

        if num_edges > max_possible_edges:
            raise ValueError(
                f"Requested {num_edges} directed edges, "
                f"but only {max_possible_edges} non-self-loop "
                f"edges are possible."
            )

        generator = torch.Generator(
            device="cpu"
        )
        generator.manual_seed(seed)

        # Sample exactly num_edges unique directed edges
        # without self-loops.
        sampled = torch.randperm(
            max_possible_edges,
            generator=generator,
        )[:num_edges]

        src = sampled // (
            num_nodes - 1
        )

        dst = sampled % (
            num_nodes - 1
        )

        # Skip diagonal entries.
        dst = dst + (
            dst >= src
        ).long()

        new_edge_index = torch.stack(
            [src, dst],
            dim=0,
        )

        snapshot.edge_index = new_edge_index.to(
            device=snapshot.edge_index.device,
            dtype=snapshot.edge_index.dtype,
        )

    # ==================================================
    # TRUE / DEGREE-PRESERVING
    # ==================================================
    #
    # No edge_index modification.
    #
    # For degree_preserving, the graph is assumed to have
    # already been shuffled in the loaded dataset.
    #

    # ==================================================
    # UNIT EDGE WEIGHTS
    # ==================================================
    #
    # Make the ablation topology-only.
    #
    if getattr(
        snapshot,
        "edge_attr",
        None,
    ) is not None:

        old_edge_attr = snapshot.edge_attr

        if old_edge_attr.dim() == 1:
            snapshot.edge_attr = torch.ones(
                snapshot.edge_index.size(1),
                dtype=old_edge_attr.dtype,
                device=snapshot.edge_index.device,
            )

        else:
            snapshot.edge_attr = torch.ones(
                (
                    snapshot.edge_index.size(1),
                    old_edge_attr.size(-1),
                ),
                dtype=old_edge_attr.dtype,
                device=snapshot.edge_index.device,
            )

    # Any positional encoding based on the original topology
    # is invalid after randomization.
    if (
        topology == "random"
        and hasattr(snapshot, "random_walk_pe")
    ):
        snapshot.random_walk_pe = None

    return snapshot


def _resize_edge_attr(edge_attr, num_edges):
    """
    Resize edge attributes to match the number of perturbed edges.

    Existing weights are reused by random sampling/permutation.
    """
    if edge_attr is None:
        return None

    original_shape = edge_attr.shape
    edge_attr = edge_attr.detach().cpu()

    if edge_attr.dim() == 1:
        edge_attr = edge_attr.unsqueeze(-1)

    old_num_edges = edge_attr.size(0)

    if old_num_edges == num_edges:
        return edge_attr

    if old_num_edges > num_edges:
        idx = torch.randperm(old_num_edges)[:num_edges]
        resized = edge_attr[idx]
    else:
        idx = torch.randint(
            low=0,
            high=old_num_edges,
            size=(num_edges,),
        )
        resized = edge_attr[idx]

    if len(original_shape) == 1:
        resized = resized.squeeze(-1)

    return resized

def perturb_dataset_topology(
    dataset,
    topology: str,
    swap_fraction: float = 1    ,
):
    if topology == "true":
        return dataset

    # PyG Temporal datasets often store one edge_index per timestamp.
    if hasattr(dataset, "edge_indices"):
        new_edge_indices = []

        for i, edge_index in enumerate(dataset.edge_indices):
            num_nodes = dataset.features[i].shape[0]

            class Snapshot:
                pass

            snapshot = Snapshot()
            snapshot.edge_index = torch.as_tensor(
                edge_index,
                dtype=torch.long,
            )
            snapshot.num_nodes = num_nodes

            snapshot = perturb_snapshot_topology(
                snapshot=snapshot,
                topology=topology,
            )

            new_edge_indices.append(
                snapshot.edge_index.cpu().numpy()
            )

        dataset.edge_indices = new_edge_indices
        return dataset

    # Standard list of PyG Data snapshots.
    if isinstance(dataset, list):
        return [
            perturb_snapshot_topology(
                snapshot,
                topology=topology,  
            )
            for snapshot in dataset
        ]

    raise TypeError(
        "Expected a temporal dataset with `edge_indices` "
        "or a list of PyG Data snapshots."
    )


# =========================================================
# LIVE TRAINING FOR STANDARD NODE MODELS
# =========================================================

def dcrnn_window_forward(
    model,
    snapshots,
    current_idx,
    L,
    device,
    normalize_x=True,
):
    """
    Reconstruct the DCRNN hidden state using only the temporal
    window ending at current_idx.

    L:
        None -> full history [0, ..., current_idx]
        1    -> current snapshot only
        3    -> [current_idx-2, ..., current_idx]
        etc.
    """

    if L is not None and L < 1:
        raise ValueError(
            "L must be >= 1 or None."
        )

    if L is None:
        start_idx = 0
    else:
        start_idx = max(
            0,
            current_idx - L + 1,
        )

    hidden = None

    for j in range(
        start_idx,
        current_idx + 1,
    ):
        hist_snapshot = snapshots[j]

        x = (
            hist_snapshot.x
            .detach()
            .clone()
        )

        x = _normalize_node_features_per_snapshot(
            x,
            normalize=normalize_x,
        )

        x = x.to(device)

        edge_index = (
            hist_snapshot.edge_index
            .to(device)
        )

        edge_attr = getattr(
            hist_snapshot,
            "edge_attr",
            None,
        )

        if edge_attr is not None:
            edge_attr = edge_attr.to(device)

        hidden = model.recurrent_step(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            hidden=hidden,
        )

    pred = model.decode_hidden(
        hidden
    )

    return pred

def train_live_model_future_delta_ranking(
    model,
    model_str,
    model_name,
    dataset_str,
    dataset_name,
    use_gene_features: bool = False,
    mean_feat_idx: int = 0,
    device: str = "cpu",
    train_ratio: float = 0.75,
    val_ratio: float = 0.0,
    patience: int = 10,
    loss_name: str = "mse",
    ranking_ks=(200,),
    log_eps: float = 1e-8,
    normalize_x: bool = True,
    target_clip_value: float = 5.0,
    graphgps_pe_dim: int = 16,
    graphgps_force_recompute_pe: bool = False,
    topology: str = 'true',
    static: bool = False
):
    """
    Train a node-level model for future delta-expression forecasting.

    When model_str identifies GraphGPS, Random Walk Positional Encodings are
    computed independently for every temporal GRN snapshot and passed to the
    model through `_build_fm_forward_kwargs`.
    """
    dataset = load_dataset(
        dataset_str,
        dataset_name,
        use_gene_features,
        model_str
    )

    if topology != "true":
        dataset = perturb_dataset_topology(
            dataset,
            topology=topology,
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

    if loss_name.lower() == "smoothl1":
        loss_fn = torch.nn.SmoothL1Loss()
    elif loss_name.lower() == "mse":
        loss_fn = torch.nn.MSELoss()
    else:
        raise ValueError(
            "loss_name must be either 'mse' or 'smoothl1'."
        )

    eval_singles = []
    mae_singles = []
    pearson_singles = []

    p_at_k_up_hist = {
        k: []
        for k in ranking_ks
    }

    p_at_k_down_hist = {
        k: []
        for k in ranking_ks
    }

    for i in range(len(snapshots)):
        (
            snapshot,
            train_data,
            val_data,
            test_data,
        ) = build_snapshot_split_future_node_delta_ranking(
            snapshots=snapshots,
            dataset=dataset,
            dataset_str=dataset_str,
            dataset_name=dataset_name,
            i=i,
            mean_feat_idx=mean_feat_idx,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            keep_target_2d=True,
            log_eps=log_eps,
            normalize_x=normalize_x,
            target_clip_value=target_clip_value,
        )

        # Compute RWPE on the exact graph snapshot used by GraphGPS.
        # This must happen before moving the snapshot to MPS/CUDA.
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
            "geneformer_dcrnn"
        }:
            _check_required_fm_tensors(
                snapshot,
                model_str,
            )

        if _is_graphgps_model(model_str):
            model_pe_dim = getattr(model, "pe_dim", None)

            if model_pe_dim is not None and model_pe_dim != graphgps_pe_dim:
                raise ValueError(
                    f"GraphGPS model uses pe_dim={model_pe_dim}, but training "
                    f"was configured with graphgps_pe_dim={graphgps_pe_dim}."
                )

            pe = getattr(
                snapshot,
                "random_walk_pe",
                None,
            )

            if pe is None:
                raise RuntimeError(
                    "GraphGPS snapshot has no random_walk_pe after preprocessing."
                )

            if pe.size(0) != snapshot.x.size(0):
                raise RuntimeError(
                    "GraphGPS PE and node feature matrices contain different "
                    "numbers of nodes."
                )

        best_state_dict = None
        best_val_score = -float("inf")
        patience_left = patience

        edge_attr = getattr(
            snapshot,
            "edge_attr",
            None,
        )

        # Includes PE and batch for GraphGPS.
        forward_kwargs = _build_fm_forward_kwargs(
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
                **forward_kwargs,
            )

            y_train = snapshot.x_future_delta[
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
                and bool(snapshot.val_mask.any())
            )

            if has_validation:
                model.eval()

                with torch.no_grad():
                    pred_val = model(
                        snapshot.x,
                        snapshot.edge_index,
                        edge_attr,
                        **forward_kwargs,
                    )

                    y_val = snapshot.x_future_delta[
                        snapshot.val_mask
                    ]

                    pred_val = _reshape_prediction_like_target(
                        pred_val[snapshot.val_mask],
                        y_val,
                    )

                    val_metrics = _delta_metrics(
                        y_val,
                        pred_val,
                        ks=ranking_ks,
                    )

                    val_score = val_metrics["pearson"]

                if np.isnan(val_score):
                    val_score = -float("inf")

                if val_score > best_val_score:
                    best_val_score = val_score

                    best_state_dict = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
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
                    key: value.to(device)
                    for key, value in best_state_dict.items()
                }
            )

        model.eval()

        with torch.no_grad():
            pred = model(
                snapshot.x,
                snapshot.edge_index,
                edge_attr,
                **forward_kwargs,
            )

            y_test = snapshot.x_future_delta[
                snapshot.test_mask
            ]

            pred_test = _reshape_prediction_like_target(
                pred[snapshot.test_mask],
                y_test,
            )

            metrics = _delta_metrics(
                y_test,
                pred_test,
                ks=ranking_ks,
            )

            metrics["snapshot_idx"] = i

        if topology == 'true':
            save_snapshot_checkpoint(
                model=model,
                model_str=model_str,
                dataset_str=dataset_str,
                dataset_name=dataset_name,
                snap=i,
                optimizer=optimizer,
                extra_state={
                    "model_name": model_name,
                    "use_gene_features": use_gene_features,
                    "mean_feat_idx": mean_feat_idx,
                    "ranking_ks": tuple(ranking_ks),
                    "log_eps": log_eps,
                    "normalize_x": normalize_x,
                    "target_clip_value": target_clip_value,
                    "graphgps_pe_dim": (
                        graphgps_pe_dim
                        if _is_graphgps_model(model_str)
                        else None
                    ),
                    "eval_test": metrics,
                },
            )

        print(f"Snapshot: {i}")
        print(
            f"\t{model_name} Test MAE:     "
            f"{metrics['mae']:.6f}"
        )
        print(
            f"\t{model_name} Test Pearson: "
            f"{metrics['pearson']:.6f}"
        )

        for k in ranking_ks:
            print(
                f"\t{model_name} P@{k} up:     "
                f"{metrics[f'p_at_{k}_up']:.6f}"
            )
            print(
                f"\t{model_name} P@{k} down:   "
                f"{metrics[f'p_at_{k}_down']:.6f}"
            )

        mae_singles.append(
            metrics["mae"]
        )

        pearson_singles.append(
            metrics["pearson"]
        )

        for k in ranking_ks:
            p_at_k_up_hist[k].append(
                metrics[f"p_at_{k}_up"]
            )

            p_at_k_down_hist[k].append(
                metrics[f"p_at_{k}_down"]
            )

        eval_singles.append(
            metrics
        )

        if static:
            model.reset_parameters()

    mae_all = (
        float(np.nanmean(mae_singles))
        if mae_singles
        else float("nan")
    )

    pearson_all = (
        float(np.nanmean(pearson_singles))
        if pearson_singles
        else float("nan")
    )

    print(
        f"{model_name} over time - Avg Test MAE:     "
        f"{mae_all:.6f}"
    )

    print(
        f"{model_name} over time - Avg Test Pearson: "
        f"{pearson_all:.6f}"
    )

    for k in ranking_ks:
        avg_up = (
            float(np.nanmean(p_at_k_up_hist[k]))
            if p_at_k_up_hist[k]
            else float("nan")
        )

        avg_down = (
            float(np.nanmean(p_at_k_down_hist[k]))
            if p_at_k_down_hist[k]
            else float("nan")
        )

        print(
            f"{model_name} over time - Avg P@{k} up:     "
            f"{avg_up:.6f}"
        )

        print(
            f"{model_name} over time - Avg P@{k} down:   "
            f"{avg_down:.6f}"
        )

    return model, eval_singles

def train_live_dcrnn_window_future_delta_ranking(
    model,
    model_str,
    model_name,
    dataset_str,
    dataset_name,
    use_gene_features: bool = False,
    mean_feat_idx: int = 0,
    device: str = "cpu",
    train_ratio: float = 0.75,
    val_ratio: float = 0.0,
    patience: int = 10,
    loss_name: str = "mse",
    ranking_ks=(200,),
    log_eps: float = 1e-8,
    normalize_x: bool = True,
    target_clip_value: float = 5.0,
    graphgps_pe_dim: int = 16,
    graphgps_force_recompute_pe: bool = False,
    topology: str = 'true',
    static: bool = False,
    L = None
):
    """
    Train a node-level model for future delta-expression forecasting.

    When model_str identifies GraphGPS, Random Walk Positional Encodings are
    computed independently for every temporal GRN snapshot and passed to the
    model through `_build_fm_forward_kwargs`.
    """
    dataset = load_dataset(
        dataset_str,
        dataset_name,
        use_gene_features,
        model_str
    )

    if topology != "true":
        dataset = perturb_dataset_topology(
            dataset,
            topology=topology,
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

    if loss_name.lower() == "smoothl1":
        loss_fn = torch.nn.SmoothL1Loss()
    elif loss_name.lower() == "mse":
        loss_fn = torch.nn.MSELoss()
    else:
        raise ValueError(
            "loss_name must be either 'mse' or 'smoothl1'."
        )

    eval_singles = []
    mae_singles = []
    pearson_singles = []

    p_at_k_up_hist = {
        k: []
        for k in ranking_ks
    }

    p_at_k_down_hist = {
        k: []
        for k in ranking_ks
    }

    for i in range(len(snapshots)):
        (
            snapshot,
            train_data,
            val_data,
            test_data,
        ) = build_snapshot_split_future_node_delta_ranking(
            snapshots=snapshots,
            dataset=dataset,
            dataset_str=dataset_str,
            dataset_name=dataset_name,
            i=i,
            mean_feat_idx=mean_feat_idx,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            keep_target_2d=True,
            log_eps=log_eps,
            normalize_x=normalize_x,
            target_clip_value=target_clip_value,
        )

        # Compute RWPE on the exact graph snapshot used by GraphGPS.
        # This must happen before moving the snapshot to MPS/CUDA.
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
            "geneformer_dcrnn"
        }:
            _check_required_fm_tensors(
                snapshot,
                model_str,
            )

        if _is_graphgps_model(model_str):
            model_pe_dim = getattr(model, "pe_dim", None)

            if model_pe_dim is not None and model_pe_dim != graphgps_pe_dim:
                raise ValueError(
                    f"GraphGPS model uses pe_dim={model_pe_dim}, but training "
                    f"was configured with graphgps_pe_dim={graphgps_pe_dim}."
                )

            pe = getattr(
                snapshot,
                "random_walk_pe",
                None,
            )

            if pe is None:
                raise RuntimeError(
                    "GraphGPS snapshot has no random_walk_pe after preprocessing."
                )

            if pe.size(0) != snapshot.x.size(0):
                raise RuntimeError(
                    "GraphGPS PE and node feature matrices contain different "
                    "numbers of nodes."
                )

        best_state_dict = None
        best_val_score = -float("inf")
        patience_left = patience

        edge_attr = getattr(
            snapshot,
            "edge_attr",
            None,
        )

        # Includes PE and batch for GraphGPS.
        forward_kwargs = _build_fm_forward_kwargs(
            snapshot,
            model_str=model_str,
        )

        for ep in range(num_epochs):
            model.train()
            optimizer.zero_grad()

            pred = dcrnn_window_forward(
                model=model,
                snapshots=snapshots,
                current_idx=i,
                L=L,
                device=device,
                normalize_x=normalize_x,
            )

            y_train = snapshot.x_future_delta[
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
                and bool(snapshot.val_mask.any())
            )

            if has_validation:
                model.eval()

                with torch.no_grad():
                    """
                    pred_val = model(
                        snapshot.x,
                        snapshot.edge_index,
                        edge_attr,
                        **forward_kwargs,
                    )"""

                    pred = dcrnn_window_forward(
                        model=model,
                        snapshots=snapshots,
                        current_idx=i,
                        L=L,
                        device=device,
                        normalize_x=normalize_x,
                        **forward_kwargs
                    )

                    y_val = snapshot.x_future_delta[
                        snapshot.val_mask
                    ]

                    pred_val = _reshape_prediction_like_target(
                        pred_val[snapshot.val_mask],
                        y_val,
                    )

                    val_metrics = _delta_metrics(
                        y_val,
                        pred_val,
                        ks=ranking_ks,
                    )

                    val_score = val_metrics["pearson"]

                if np.isnan(val_score):
                    val_score = -float("inf")

                if val_score > best_val_score:
                    best_val_score = val_score

                    best_state_dict = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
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
                    key: value.to(device)
                    for key, value in best_state_dict.items()
                }
            )

        model.eval()

        with torch.no_grad():
            """
            pred = model(
                snapshot.x,
                snapshot.edge_index,
                edge_attr,
                **forward_kwargs,
            )"""
            pred = dcrnn_window_forward(
                model=model,
                snapshots=snapshots,
                current_idx=i,
                L=L,
                device=device,
                normalize_x=normalize_x,
            )

            y_test = snapshot.x_future_delta[
                snapshot.test_mask
            ]

            pred_test = _reshape_prediction_like_target(
                pred[snapshot.test_mask],
                y_test,
            )

            metrics = _delta_metrics(
                y_test,
                pred_test,
                ks=ranking_ks,
            )

            metrics["snapshot_idx"] = i

        if topology == 'true':
            save_snapshot_checkpoint(
                model=model,
                model_str=model_str,
                dataset_str=dataset_str,
                dataset_name=dataset_name,
                snap=i,
                optimizer=optimizer,
                extra_state={
                    "model_name": model_name,
                    "use_gene_features": use_gene_features,
                    "mean_feat_idx": mean_feat_idx,
                    "ranking_ks": tuple(ranking_ks),
                    "log_eps": log_eps,
                    "normalize_x": normalize_x,
                    "target_clip_value": target_clip_value,
                    "graphgps_pe_dim": (
                        graphgps_pe_dim
                        if _is_graphgps_model(model_str)
                        else None
                    ),
                    "eval_test": metrics,
                },
            )

        print(f"Snapshot: {i}")
        print(
            f"\t{model_name} Test MAE:     "
            f"{metrics['mae']:.6f}"
        )
        print(
            f"\t{model_name} Test Pearson: "
            f"{metrics['pearson']:.6f}"
        )

        for k in ranking_ks:
            print(
                f"\t{model_name} P@{k} up:     "
                f"{metrics[f'p_at_{k}_up']:.6f}"
            )
            print(
                f"\t{model_name} P@{k} down:   "
                f"{metrics[f'p_at_{k}_down']:.6f}"
            )

        mae_singles.append(
            metrics["mae"]
        )

        pearson_singles.append(
            metrics["pearson"]
        )

        for k in ranking_ks:
            p_at_k_up_hist[k].append(
                metrics[f"p_at_{k}_up"]
            )

            p_at_k_down_hist[k].append(
                metrics[f"p_at_{k}_down"]
            )

        eval_singles.append(
            metrics
        )

        if static:
            model.reset_parameters()

    mae_all = (
        float(np.nanmean(mae_singles))
        if mae_singles
        else float("nan")
    )

    pearson_all = (
        float(np.nanmean(pearson_singles))
        if pearson_singles
        else float("nan")
    )

    print(
        f"{model_name} over time - Avg Test MAE:     "
        f"{mae_all:.6f}"
    )

    print(
        f"{model_name} over time - Avg Test Pearson: "
        f"{pearson_all:.6f}"
    )

    for k in ranking_ks:
        avg_up = (
            float(np.nanmean(p_at_k_up_hist[k]))
            if p_at_k_up_hist[k]
            else float("nan")
        )

        avg_down = (
            float(np.nanmean(p_at_k_down_hist[k]))
            if p_at_k_down_hist[k]
            else float("nan")
        )

        print(
            f"{model_name} over time - Avg P@{k} up:     "
            f"{avg_up:.6f}"
        )

        print(
            f"{model_name} over time - Avg P@{k} down:   "
            f"{avg_down:.6f}"
        )

    return model, eval_singles


# =========================================================
# WRAPPERS FOR STANDARD MODELS
# =========================================================

def train_evolvegcn_future_delta_ranking(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    use_gene_features: bool = False,
    mean_feat_idx: int = 0,
    device: str = "cpu",
    ranking_ks=(200,),
    topology: str = 'true',
):
    model = load_model_node(model_str, dataset_str)

    return train_live_model_future_delta_ranking(
        model=model,
        model_str=model_str,
        model_name="evolvegcn",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        use_gene_features=use_gene_features,
        mean_feat_idx=mean_feat_idx,
        device=device,
        ranking_ks=ranking_ks,
        topology = topology,
    )


def train_tgcellcheb_future_delta_ranking(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    use_gene_features: bool = False,
    mean_feat_idx: int = 0,
    device: str = "cpu",
    ranking_ks=(200,),
    topology: str = 'true',
):
    model = load_model_node(model_str, dataset_str)

    return train_live_model_future_delta_ranking(
        model=model,
        model_str=model_str,
        model_name="tgcell-cheb",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        use_gene_features=use_gene_features,
        mean_feat_idx=mean_feat_idx,
        device=device,
        ranking_ks=ranking_ks,
        topology = topology
    )

def train_dygformer_future_delta_ranking(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    use_gene_features: bool = False,
    mean_feat_idx: int = 0,
    device: str = "cpu",
    ranking_ks=(200,),
    topology: str = 'true',
):
    model = load_model_node(model_str, dataset_str)

    return train_live_model_future_delta_ranking(
        model=model,
        model_str=model_str,
        model_name="dygformer",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        use_gene_features=use_gene_features,
        mean_feat_idx=mean_feat_idx,
        device=device,
        ranking_ks=ranking_ks,
        topology = topology,
    )


def train_gnca_future_delta_ranking(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    use_gene_features: bool = False,
    mean_feat_idx: int = 0,
    device: str = "cpu",
    ranking_ks=(200,),
    topology: str = 'true',
):
    model = load_model_node(model_str, dataset_str)

    return train_live_model_future_delta_ranking(
        model=model,
        model_str=model_str,
        model_name="gnca",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        use_gene_features=use_gene_features,
        mean_feat_idx=mean_feat_idx,
        device=device,
        ranking_ks=ranking_ks,
        topology = topology,
    )


def train_linear_future_delta_ranking(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    use_gene_features: bool = False,
    mean_feat_idx: int = 0,
    device: str = "cpu",
    ranking_ks=(200,),
    topology: str = 'true',
):
    model = load_model_node(model_str, dataset_str)

    return train_live_model_future_delta_ranking(
        model=model,
        model_str=model_str,
        model_name="linear",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        use_gene_features=use_gene_features,
        mean_feat_idx=mean_feat_idx,
        device=device,
        ranking_ks=ranking_ks,
        topology = topology,
    )


# =========================================================
# ROLAND / TGNN-MEM HELPERS
# =========================================================

@torch.no_grad()
def roland_test_live_delta_ranking(
    model,
    train_data,
    eval_data,
    full_data,
    isnap,
    last_embeddings,
    device="cpu",
    ranking_ks=(200,),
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

    if not hasattr(eval_data, "x_future_delta"):
        raise AttributeError("eval_data.x_future_delta not found.")

    y_true = eval_data.x_future_delta[mask]
    y_pred = _reshape_prediction_like_target(pred[mask], y_true)

    metrics = _delta_metrics(y_true, y_pred, ks=ranking_ks)
    metrics["state_id"] = state_id

    return metrics


def roland_train_single_snapshot_delta_ranking(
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
    ranking_ks=(200,),
):
    model = model.to(device)
    train_data = train_data.to(device)
    val_data = val_data.to(device)
    test_data = test_data.to(device)
    data = data.to(device)

    last_embeddings = [emb.to(device) for emb in last_embeddings]

    if not hasattr(train_data, "x_future_delta"):
        raise AttributeError("train_data.x_future_delta not found.")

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
        y_true = train_data.x_future_delta[train_mask]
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
            eval_val = roland_test_live_delta_ranking(
                model=model,
                train_data=train_data,
                eval_data=val_data,
                full_data=data,
                isnap=isnap,
                last_embeddings=last_embeddings,
                device=device,
                ranking_ks=ranking_ks,
            )
            val_score = eval_val["pearson"]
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
                f"Val Pearson: {val_score:.6f} | Best Val Pearson: {best_val_score:.6f}"
            )

    eval_test = roland_test_live_delta_ranking(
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
        print(f"Best Epoch: {best_epoch} | Best Val Pearson: {best_val_score:.6f}")

    return best_model, optimizer, eval_test, best_current_embeddings

def _is_graphgps_model(model_str: str) -> bool:
    return model_str.lower() in {
        "graphgps",
        "node_graphgps",
        "gps",
        "gps_cheb",
        "graphgps_cheb",
    }

def add_random_walk_pe_to_snapshot(
    snapshot,
    walk_length: int = 16,
    attr_name: str = "random_walk_pe",
    force_recompute: bool = False,
):
    """
    Add Random Walk Positional Encodings to one temporal graph snapshot.

    The PE is computed from snapshot.edge_index and stored in:

        snapshot.random_walk_pe

    It should be called before snapshot.to(device), since PE computation is
    preprocessing and is generally more reliable on CPU.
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
                "Cannot infer snapshot.num_nodes because snapshot.x is missing."
            )

    existing_pe = getattr(snapshot, attr_name, None)

    if existing_pe is not None and not force_recompute:
        expected_shape = (snapshot.num_nodes, walk_length)

        if tuple(existing_pe.shape) != expected_shape:
            raise ValueError(
                f"Existing {attr_name} has shape {tuple(existing_pe.shape)}, "
                f"expected {expected_shape}."
            )

        return snapshot

    # RWPE preprocessing is performed on CPU.
    snapshot = snapshot.cpu()

    transform = AddRandomWalkPE(
        walk_length=walk_length,
        attr_name=attr_name,
    )

    snapshot = transform(snapshot)

    pe = getattr(snapshot, attr_name, None)

    if pe is None:
        raise RuntimeError(
            f"AddRandomWalkPE did not create snapshot.{attr_name}."
        )

    if pe.dim() != 2:
        raise RuntimeError(
            f"Expected RWPE to be two-dimensional, got shape {tuple(pe.shape)}."
        )

    if pe.size(0) != snapshot.num_nodes:
        raise RuntimeError(
            f"RWPE contains {pe.size(0)} nodes, while snapshot contains "
            f"{snapshot.num_nodes} nodes."
        )

    if pe.size(1) != walk_length:
        raise RuntimeError(
            f"RWPE dimension is {pe.size(1)}, expected {walk_length}."
        )

    return snapshot


# =========================================================
# ROLAND TRAINING
# =========================================================

def train_roland_future_delta_ranking(
    model_str,
    dataset_str,
    dataset_name,
    use_gene_features: bool = False,
    mean_feat_idx: int = 0,
    device: str = "cpu",
    ranking_ks=(200,),
    log_eps: float = 1e-8,
    normalize_x: bool = True,
    target_clip_value: float = 5.0,
):
    roland = load_model_node(model_str, dataset_str)
    dataset = load_dataset(dataset_str, dataset_name, use_gene_features, model_str)
    snapshots, _, _ = train_val_test_split(dataset, dataset_str, dataset_name)

    roland = roland.to(device)
    rolopt = torch.optim.Adam(params=roland.parameters(), lr=lrs[dataset_str])
    roland.reset_parameters()

    eval_singles = []
    mae_singles = []
    pearson_singles = []
    p_at_k_up_hist = {k: [] for k in ranking_ks}
    p_at_k_down_hist = {k: [] for k in ranking_ks}

    num_snap = len(snapshots)
    num_nodes = snapshots[0].num_nodes
    hidden_dim = dataset_dim[dataset_str]["hidden_dim"]

    last_embeddings = [
        torch.zeros((num_nodes, hidden_dim)),
        torch.zeros((num_nodes, hidden_dim)),
    ]

    for i in range(num_snap - 1):
        snapshot, train_data, val_data, test_data = build_snapshot_split_future_node_delta_ranking(
            snapshots=snapshots,
            dataset=dataset,
            dataset_str=dataset_str,
            dataset_name=dataset_name,
            i=i,
            mean_feat_idx=mean_feat_idx,
            train_ratio=0.75,
            val_ratio=0.0,
            keep_target_2d=True,
            log_eps=log_eps,
            normalize_x=normalize_x,
            target_clip_value=target_clip_value,
        )

        roland, rolopt, eval_test, last_embeddings = roland_train_single_snapshot_delta_ranking(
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
            optimizer=rolopt,
            extra_state={
                "model_name": "roland",
                "use_gene_features": use_gene_features,
                "mean_feat_idx": mean_feat_idx,
                "ranking_ks": tuple(ranking_ks),
                "log_eps": log_eps,
                "normalize_x": normalize_x,
                "target_clip_value": target_clip_value,
                "eval_test": eval_test,
                "last_embeddings": [emb.detach().cpu() for emb in last_embeddings] if last_embeddings is not None else None,
            },
        )

        print(f"Snapshot: {i}")
        print(f"\tROLAND Test MAE:     {eval_test['mae']:.6f}")
        print(f"\tROLAND Test Pearson: {eval_test['pearson']:.6f}")

        for k in ranking_ks:
            print(f"\tROLAND P@{k} up:     {eval_test[f'p_at_{k}_up']:.6f}")
            print(f"\tROLAND P@{k} down:   {eval_test[f'p_at_{k}_down']:.6f}")

        mae_singles.append(eval_test["mae"])
        pearson_singles.append(eval_test["pearson"])

        for k in ranking_ks:
            p_at_k_up_hist[k].append(eval_test[f"p_at_{k}_up"])
            p_at_k_down_hist[k].append(eval_test[f"p_at_{k}_down"])

        eval_singles.append(eval_test)

    print(f"ROLAND over time - Avg Test MAE:     {float(np.nanmean(mae_singles)):.6f}")
    print(f"ROLAND over time - Avg Test Pearson: {float(np.nanmean(pearson_singles)):.6f}")

    for k in ranking_ks:
        print(f"ROLAND over time - Avg P@{k} up:     {float(np.nanmean(p_at_k_up_hist[k])):.6f}")
        print(f"ROLAND over time - Avg P@{k} down:   {float(np.nanmean(p_at_k_down_hist[k])):.6f}")

    return roland, eval_singles


# =========================================================
# TGNN-MEM TRAINING
# =========================================================

def train_tgnn_mem_future_delta_ranking(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    use_gene_features: bool = False,
    mean_feat_idx: int = 0,
    device: str = "cpu",
    ranking_ks=(200,),
    log_eps: float = 1e-8,
    normalize_x: bool = True,
    target_clip_value: float = 5.0,
):
    roland = load_model_node(model_str, dataset_str)
    dataset = load_dataset(dataset_str, dataset_name, use_gene_features, model_str)
    snapshots, _, _ = train_val_test_split(dataset, dataset_str, dataset_name)

    roland = roland.to(device)
    rolopt = torch.optim.Adam(params=roland.parameters(), lr=lrs[dataset_str])
    roland.reset_parameters()

    eval_singles = []
    mae_singles = []
    pearson_singles = []
    p_at_k_up_hist = {k: [] for k in ranking_ks}
    p_at_k_down_hist = {k: [] for k in ranking_ks}

    num_snap = len(snapshots)
    num_nodes = snapshots[0].num_nodes
    hidden_dim = dataset_dim[dataset_str]["hidden_dim"]

    last_embeddings = [
        torch.zeros((num_nodes, hidden_dim)),
        torch.zeros((num_nodes, hidden_dim)),
    ]

    for i in range(num_snap - 1):
        snapshot, train_data, val_data, test_data = build_snapshot_split_future_node_delta_ranking(
            snapshots=snapshots,
            dataset=dataset,
            dataset_str=dataset_str,
            dataset_name=dataset_name,
            i=i,
            mean_feat_idx=mean_feat_idx,
            train_ratio=0.75,
            val_ratio=0.0,
            keep_target_2d=True,
            log_eps=log_eps,
            normalize_x=normalize_x,
            target_clip_value=target_clip_value,
        )

        roland, rolopt, eval_test, last_embeddings = roland_train_single_snapshot_delta_ranking(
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
            optimizer=rolopt,
            extra_state={
                "model_name": "tgnn_mem",
                "use_gene_features": use_gene_features,
                "mean_feat_idx": mean_feat_idx,
                "ranking_ks": tuple(ranking_ks),
                "log_eps": log_eps,
                "normalize_x": normalize_x,
                "target_clip_value": target_clip_value,
                "eval_test": eval_test,
                "last_embeddings": [emb.detach().cpu() for emb in last_embeddings] if last_embeddings is not None else None,
            },
        )

        print(f"Snapshot: {i}")
        print(f"\tTGNN-mem Test MAE:     {eval_test['mae']:.6f}")
        print(f"\tTGNN-mem Test Pearson: {eval_test['pearson']:.6f}")

        for k in ranking_ks:
            print(f"\tTGNN-mem P@{k} up:     {eval_test[f'p_at_{k}_up']:.6f}")
            print(f"\tTGNN-mem P@{k} down:   {eval_test[f'p_at_{k}_down']:.6f}")

        mae_singles.append(eval_test["mae"])
        pearson_singles.append(eval_test["pearson"])

        for k in ranking_ks:
            p_at_k_up_hist[k].append(eval_test[f"p_at_{k}_up"])
            p_at_k_down_hist[k].append(eval_test[f"p_at_{k}_down"])

        eval_singles.append(eval_test)

    print(f"TGNN-mem over time - Avg Test MAE:     {float(np.nanmean(mae_singles)):.6f}")
    print(f"TGNN-mem over time - Avg Test Pearson: {float(np.nanmean(pearson_singles)):.6f}")

    for k in ranking_ks:
        print(f"TGNN-mem over time - Avg P@{k} up:     {float(np.nanmean(p_at_k_up_hist[k])):.6f}")
        print(f"TGNN-mem over time - Avg P@{k} down:   {float(np.nanmean(p_at_k_down_hist[k])):.6f}")

    return roland, eval_singles


# =========================================================
# STREAMING TEST
# =========================================================

def roland_test_streaming_delta_ranking(
    model,
    dataset,
    dataset_str,
    dataset_name,
    device='cpu',
    mean_feat_idx: int = 0,
    ranking_ks=(200,),
    log_eps: float = 1e-8,
    normalize_x: bool = True,
    target_clip_value: float = 5.0,
):
    model.eval()
    model.to(device)

    _, val_data, test_data = train_val_test_split(dataset, dataset_str, dataset_name)

    emb = None

    for i in range(len(val_data)):
        snap = copy.deepcopy(val_data[i])

        if not hasattr(snap, 'x') or snap.x is None:
            raise ValueError("snap.x is None in validation warmup.")

        snap.x = _normalize_node_features_per_snapshot(snap.x, normalize=normalize_x)
        snap = snap.to(device)

        try:
            h, emb, _ = model(snap.x, snap.edge_index, snap.edge_attr, isnap=i)
        except TypeError:
            try:
                h, emb, _ = model(
                    snap.x,
                    snap.edge_index,
                    snap.edge_attr,
                    previous_embeddings=None,
                    isnap=i
                )
            except TypeError:
                h, emb, _ = model(snap.x, snap.edge_index, snap.edge_attr, isnap=i)

    eval_list = []

    for i in range(len(test_data) - 1):
        cur_snap, _, _, _ = build_snapshot_split_future_node_delta_ranking(
            snapshots=test_data,
            dataset=dataset,
            dataset_str=dataset_str,
            dataset_name=dataset_name,
            i=i,
            mean_feat_idx=mean_feat_idx,
            train_ratio=0.75,
            val_ratio=0.0,
            keep_target_2d=True,
            log_eps=log_eps,
            normalize_x=normalize_x,
            target_clip_value=target_clip_value,
        )

        if not hasattr(cur_snap, 'x') or cur_snap.x is None:
            raise ValueError("cur_snap.x is None in test.")

        target_tensor = cur_snap.x_future_delta

        cur_snap = cur_snap.to(device)
        target_tensor = target_tensor.to(device)

        try:
            h, emb, _ = model(
                cur_snap.x,
                cur_snap.edge_index,
                cur_snap.edge_attr,
                previous_embeddings=emb,
                isnap=i
            )
        except TypeError:
            try:
                h, emb, _ = model(
                    cur_snap.x,
                    cur_snap.edge_index,
                    cur_snap.edge_attr,
                    previous_embeddings=emb,
                    isnap=i
                )
            except TypeError:
                h, emb, _ = model(cur_snap.x, cur_snap.edge_index, cur_snap.edge_attr, isnap=i)

        pred = _ensure_2d_column(h)
        targ = _ensure_2d_column(target_tensor)

        min_n = min(pred.shape[0], targ.shape[0])
        pred = pred[:min_n]
        targ = targ[:min_n]

        pred = pred[:, :1]
        targ = targ[:, :1]

        metrics = _delta_metrics(targ, pred, ks=ranking_ks)

        print(f"test snap {i} MAE:     {metrics['mae']:.6f}")
        print(f"test snap {i} Pearson: {metrics['pearson']:.6f}")

        for k in ranking_ks:
            print(f"test snap {i} P@{k} up:     {metrics[f'p_at_{k}_up']:.6f}")
            print(f"test snap {i} P@{k} down:   {metrics[f'p_at_{k}_down']:.6f}")

        eval_list.append(metrics)

    if len(eval_list) > 0:
        avg_mae = float(np.nanmean([m["mae"] for m in eval_list]))
        avg_pearson = float(np.nanmean([m["pearson"] for m in eval_list]))

        print(f'Average MAE over test:     {avg_mae:.6f}')
        print(f'Average Pearson over test: {avg_pearson:.6f}')

        for k in ranking_ks:
            avg_up = float(np.nanmean([m[f"p_at_{k}_up"] for m in eval_list]))
            avg_down = float(np.nanmean([m[f"p_at_{k}_down"] for m in eval_list]))
            print(f'Average P@{k} up over test:     {avg_up:.6f}')
            print(f'Average P@{k} down over test:   {avg_down:.6f}')
    else:
        print('No test snapshots evaluated.')

    return eval_list


# =========================================================
# FOUNDATION MODEL HELPERS
# =========================================================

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


def _check_required_fm_tensors(snapshot, model_str):
    if model_str == "scgpt":
        if not hasattr(snapshot, "scgpt_bin_emb"):
            raise AttributeError(
                "Model 'scgpt' requires snapshot.scgpt_bin_emb"
            )

    elif model_str == "scfoundation":
        if not hasattr(snapshot, "scfoundation_gene_emb"):
            raise AttributeError(
                "Model 'scfoundation' requires snapshot.scfoundation_gene_emb"
            )

    elif model_str == "geneformer" or model_str == 'geneformer_dcrnn':
        if not hasattr(snapshot, "geneformer_gene_emb"):
            raise AttributeError(
                "Model 'geneformer' requires snapshot.geneformer_gene_emb"
            )


def train_fm_future_delta_ranking(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    use_gene_features: bool = False,
    mean_feat_idx: int = 0,
    device: str = "cuda",
    ranking_ks=(200,),
    topology: str = 'true',
):
    model = load_model_node(model_str, dataset_str)

    return train_live_model_future_delta_ranking(
        model=model,
        model_str=model_str,
        model_name=model_str,
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        use_gene_features=use_gene_features,
        mean_feat_idx=mean_feat_idx,
        device=device,
        ranking_ks=ranking_ks,
        topology = topology
    )

def train_a3tgcn_future_delta_ranking(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    use_gene_features: bool = False,
    mean_feat_idx: int = 0,
    device: str = "cpu",
    ranking_ks=(200,),
    topology: str = 'true',
):
    """
    Train and evaluate NodeA3TGCN for future node log-delta regression/ranking.
    """

    model = load_model_node(model_str, dataset_str)

    return train_live_model_future_delta_ranking(
        model=model,
        model_str=model_str,
        model_name="atgcn",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        use_gene_features=use_gene_features,
        mean_feat_idx=mean_feat_idx,
        device=device,
        ranking_ks=ranking_ks,
        topology = topology
    )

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

def train_stconv_future_delta_ranking(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    use_gene_features: bool = False,
    mean_feat_idx: int = 0,
    device: str = "cpu",
    ranking_ks=(200,),
    window_size: int = 4,
    train_ratio: float = 0.75,
    val_ratio: float = 0.0,
    patience: int = 10,
    loss_name: str = "mse",
    log_eps: float = 1e-8,
    normalize_x: bool = True,
    target_clip_value: float = 5.0,
):
    dataset = load_dataset(dataset_str, dataset_name, use_gene_features, model_str)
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
    mae_singles = []
    pearson_singles = []
    p_at_k_up_hist = {k: [] for k in ranking_ks}
    p_at_k_down_hist = {k: [] for k in ranking_ks}

    for i in range(len(snapshots)):
        snapshot, train_data, val_data, test_data = build_snapshot_split_future_node_delta_ranking(
            snapshots=snapshots,
            dataset=dataset,
            dataset_str=dataset_str,
            dataset_name=dataset_name,
            i=i,
            mean_feat_idx=mean_feat_idx,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            keep_target_2d=True,
            log_eps=log_eps,
            normalize_x=normalize_x,
            target_clip_value=target_clip_value,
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

            y_train = snapshot.x_future_delta[snapshot.train_mask]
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

                    y_val = snapshot.x_future_delta[snapshot.val_mask]
                    pred_val = _reshape_prediction_like_target(
                        pred_val[snapshot.val_mask],
                        y_val,
                    )

                    val_metrics = _delta_metrics(y_val, pred_val, ks=ranking_ks)
                    val_score = val_metrics["pearson"]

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

            y_test = snapshot.x_future_delta[snapshot.test_mask]
            pred_test = _reshape_prediction_like_target(
                pred[snapshot.test_mask],
                y_test,
            )

            metrics = _delta_metrics(y_test, pred_test, ks=ranking_ks)
            metrics["snapshot_idx"] = i

        save_snapshot_checkpoint(
            model=model,
            model_str=model_str,
            dataset_str=dataset_str,
            dataset_name=dataset_name,
            snap=i,
            optimizer=optimizer,
            extra_state={
                "model_name": "stconv",
                "use_gene_features": use_gene_features,
                "mean_feat_idx": mean_feat_idx,
                "ranking_ks": tuple(ranking_ks),
                "window_size": window_size,
                "log_eps": log_eps,
                "normalize_x": normalize_x,
                "target_clip_value": target_clip_value,
                "eval_test": metrics,
            },
        )

        print(f"Snapshot: {i}")
        print(f"\tSTConv Test MAE:     {metrics['mae']:.6f}")
        print(f"\tSTConv Test Pearson: {metrics['pearson']:.6f}")

        for k in ranking_ks:
            print(f"\tSTConv P@{k} up:     {metrics[f'p_at_{k}_up']:.6f}")
            print(f"\tSTConv P@{k} down:   {metrics[f'p_at_{k}_down']:.6f}")

        mae_singles.append(metrics["mae"])
        pearson_singles.append(metrics["pearson"])

        for k in ranking_ks:
            p_at_k_up_hist[k].append(metrics[f"p_at_{k}_up"])
            p_at_k_down_hist[k].append(metrics[f"p_at_{k}_down"])

        eval_singles.append(metrics)

    print(f"STConv over time - Avg Test MAE:     {float(np.nanmean(mae_singles)):.6f}")
    print(f"STConv over time - Avg Test Pearson: {float(np.nanmean(pearson_singles)):.6f}")

    for k in ranking_ks:
        print(f"STConv over time - Avg P@{k} up:     {float(np.nanmean(p_at_k_up_hist[k])):.6f}")
        print(f"STConv over time - Avg P@{k} down:   {float(np.nanmean(p_at_k_down_hist[k])):.6f}")

    return model, eval_singles

def train_tgcell_future_delta_ranking(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    use_gene_features: bool = False,
    mean_feat_idx: int = 0,
    device: str = "cpu",
    ranking_ks=(200,),
    topology: str = "true",
    L=None,
):
    model = load_model_node(
        model_str,
        dataset_str,
    )

    if False: #L is None for old method
        return train_live_model_future_delta_ranking(
            model=model,
            model_str=model_str,
            model_name="tgcell",
            dataset_str=dataset_str,
            dataset_name=dataset_name,
            use_gene_features=use_gene_features,
            mean_feat_idx=mean_feat_idx,
            device=device,
            ranking_ks=ranking_ks,
            topology = topology
        )

    else:
        return train_live_dcrnn_window_future_delta_ranking(
            model=model,
            model_str=model_str,
            model_name="tgcell",
            dataset_str=dataset_str,
            dataset_name=dataset_name,
            use_gene_features=use_gene_features,
            mean_feat_idx=mean_feat_idx,
            device=device,
            ranking_ks=ranking_ks,
            topology=topology,
            L=L,
        )

def train_graphgps_future_delta_ranking(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    use_gene_features: bool = False,
    mean_feat_idx: int = 0,
    device: str = "cpu",
    ranking_ks=(200,),
    pe_dim: int = 16,
    topology: str = 'true',
):
    """
    Train NodeGraphGPS for future gene-expression delta forecasting.

    Random Walk PE is independently computed for each temporal GRN snapshot.

    The value of `pe_dim` must match the `pe_dim` used by NodeGraphGPS inside
    `load_model_node`.
    """
    if not _is_graphgps_model(model_str):
        raise ValueError(
            "train_gps_future_delta_ranking expects a GraphGPS model string, "
            f"received {model_str!r}."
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
            f"but train_gps_future_delta_ranking received pe_dim={pe_dim}."
        )

    return train_live_model_future_delta_ranking(
        model=model,
        model_str=model_str,
        model_name="GraphGPS",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        use_gene_features=use_gene_features,
        mean_feat_idx=mean_feat_idx,
        device=device,
        ranking_ks=ranking_ks,
        graphgps_pe_dim=pe_dim,
        topology = topology
    )

def train_graphevodiff_future_delta_ranking(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    use_gene_features: bool = False,
    mean_feat_idx: int = 0,
    device: str = "cpu",
    ranking_ks=(200,),
    topology: str = "true",
):
    model = load_model_node(
        model_str,
        dataset_str,
    )

    return train_live_graphevodiff_future_delta_ranking(
        model=model,
        model_str=model_str,
        model_name=model_str,
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        use_gene_features=use_gene_features,
        mean_feat_idx=mean_feat_idx,
        device=device,
        ranking_ks=ranking_ks,
        topology=topology,
    )

from typing import Optional

import numpy as np
import torch

def train_live_graphevodiff_future_delta_ranking(
    model,
    model_str,
    model_name,
    dataset_str,
    dataset_name,
    use_gene_features: bool = False,
    mean_feat_idx: int = 0,
    device: str = "cpu",
    train_ratio: float = 0.75,
    val_ratio: float = 0.0,
    patience: int = 10,
    loss_name: str = "mse",
    ranking_ks=(200,),
    log_eps: float = 1e-8,
    normalize_x: bool = True,
    target_clip_value: float = 5.0,
    topology: str = "true",
):
    """
    Train GraphEvoDiff snapshot by snapshot for future delta-expression
    forecasting.

    Temporal information is carried through model parameters rather than
    recurrent node states.

    At every snapshot:
        1. model.prepare_for_snapshot() optionally extrapolates parameters;
        2. the model is optimized on the current snapshot;
        3. the best validation checkpoint is restored, when validation is used;
        4. model.finalize_snapshot() records the observed parameter change;
        5. the resulting parameter-evolution state is saved in the checkpoint.

    The trainer is agnostic to the specific parameter-evolution strategy.
    The model may internally implement:
        - full live updates;
        - selective parameter updates;
        - low-rank adapter updates;
        - parameter carry-over;
        - delta-momentum extrapolation.
    """
    dataset = load_dataset(
        dataset_str,
        dataset_name,
        use_gene_features,
        model_str
    )

    if topology != "true":
        dataset = perturb_dataset_topology(
            dataset,
            topology=topology,
        )

    snapshots, _, _ = train_val_test_split(
        dataset,
        dataset_str,
        dataset_name,
    )

    model.reset_parameters()
    model = model.to(device)

    if hasattr(model, "configure_trainable_parameters"):
        model.configure_trainable_parameters()

    if hasattr(model, "trainable_parameters"):
        optimizer_parameters = list(
            model.trainable_parameters()
        )
    else:
        optimizer_parameters = [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ]

    if not optimizer_parameters:
        raise RuntimeError(
            "GraphEvoDiff has no trainable parameters under the selected "
            "adaptation strategy."
        )

    optimizer = torch.optim.Adam(
        optimizer_parameters,
        lr=lrs[dataset_str],
    )

    num_epochs = epochs[dataset_str]

    if loss_name.lower() == "smoothl1":
        loss_fn = torch.nn.SmoothL1Loss()

    elif loss_name.lower() == "mse":
        loss_fn = torch.nn.MSELoss()

    else:
        raise ValueError(
            "loss_name must be either 'mse' or 'smoothl1'."
        )

    eval_singles = []
    mae_singles = []
    pearson_singles = []

    p_at_k_up_hist = {
        k: []
        for k in ranking_ks
    }

    p_at_k_down_hist = {
        k: []
        for k in ranking_ks
    }

    for i in range(len(snapshots)):
        (
            snapshot,
            train_data,
            val_data,
            test_data,
        ) = build_snapshot_split_future_node_delta_ranking(
            snapshots=snapshots,
            dataset=dataset,
            dataset_str=dataset_str,
            dataset_name=dataset_name,
            i=i,
            mean_feat_idx=mean_feat_idx,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            keep_target_2d=True,
            log_eps=log_eps,
            normalize_x=normalize_x,
            target_clip_value=target_clip_value,
        )

        snapshot = snapshot.to(device)

        edge_attr = getattr(
            snapshot,
            "edge_attr",
            None,
        )

        if edge_attr is not None:
            edge_attr = edge_attr.float()

            if edge_attr.dim() > 1:
                edge_attr = edge_attr.squeeze(-1)

        # Apply the selected transition rule before fitting snapshot i.
        #
        # carry:
        #     keeps the parameters obtained from snapshot i - 1.
        #
        # delta_momentum:
        #     extrapolates the previous parameter-evolution direction.
        if hasattr(model, "prepare_for_snapshot"):
            model.prepare_for_snapshot()

        best_state_dict = None
        best_val_score = -float("inf")
        patience_left = patience

        has_validation = (
            val_ratio > 0.0
            and snapshot.val_mask is not None
            and bool(snapshot.val_mask.any())
        )

        for ep in range(num_epochs):
            model.train()
            optimizer.zero_grad()

            pred = model(
                snapshot.x,
                snapshot.edge_index,
                edge_attr,
            )

            y_train = snapshot.x_future_delta[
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

            if has_validation:
                model.eval()

                with torch.no_grad():
                    pred_val = model(
                        snapshot.x,
                        snapshot.edge_index,
                        edge_attr,
                    )

                    y_val = snapshot.x_future_delta[
                        snapshot.val_mask
                    ]

                    pred_val = _reshape_prediction_like_target(
                        pred_val[snapshot.val_mask],
                        y_val,
                    )

                    val_metrics = _delta_metrics(
                        y_val,
                        pred_val,
                        ks=ranking_ks,
                    )

                    val_score = val_metrics["pearson"]

                if np.isnan(val_score):
                    val_score = -float("inf")

                if val_score > best_val_score:
                    best_val_score = val_score

                    best_state_dict = {
                        key: value.detach().cpu().clone()
                        for key, value
                        in model.state_dict().items()
                    }

                    patience_left = patience

                else:
                    patience_left -= 1

                    if patience_left <= 0:
                        break

        # Restore the best parameters before measuring their evolution.
        #
        # Otherwise finalize_snapshot() would describe the transition toward
        # the final optimization epoch rather than the selected model.
        if (
            has_validation
            and best_state_dict is not None
        ):
            model.load_state_dict(
                {
                    key: value.to(device)
                    for key, value
                    in best_state_dict.items()
                }
            )

        # Record the parameter displacement produced while fitting the
        # current snapshot. This updates the velocity used by the next call
        # to prepare_for_snapshot().
        if hasattr(model, "finalize_snapshot"):
            model.finalize_snapshot()

        model.eval()

        with torch.no_grad():
            pred = model(
                snapshot.x,
                snapshot.edge_index,
                edge_attr,
            )

            y_test = snapshot.x_future_delta[
                snapshot.test_mask
            ]

            pred_test = _reshape_prediction_like_target(
                pred[snapshot.test_mask],
                y_test,
            )

            metrics = _delta_metrics(
                y_test,
                pred_test,
                ks=ranking_ks,
            )

            metrics["snapshot_idx"] = i

        if topology == "true":
            extra_state = {
                "model_name": model_name,
                "use_gene_features": use_gene_features,
                "mean_feat_idx": mean_feat_idx,
                "ranking_ks": tuple(ranking_ks),
                "log_eps": log_eps,
                "normalize_x": normalize_x,
                "target_clip_value": target_clip_value,
                "adaptation_strategy": getattr(
                    model,
                    "adaptation_strategy",
                    None,
                ),
                "evolution_rule": getattr(
                    model,
                    "evolution_rule",
                    None,
                ),
                "graph_operator": getattr(
                    model,
                    "graph_operator",
                    None,
                ),
                "num_layers": getattr(
                    model,
                    "num_layers",
                    None,
                ),
                "K": getattr(
                    model,
                    "K",
                    None,
                ),
                "trainable_parameter_names": (
                    model.trainable_parameter_names()
                    if hasattr(
                        model,
                        "trainable_parameter_names",
                    )
                    else None
                ),
                "num_trainable_parameters": (
                    model.count_trainable_parameters()
                    if hasattr(
                        model,
                        "count_trainable_parameters",
                    )
                    else sum(
                        parameter.numel()
                        for parameter in model.parameters()
                        if parameter.requires_grad
                    )
                ),
                "eval_test": metrics,
            }

            if hasattr(model, "get_evolution_state"):
                extra_state["parameter_evolution"] = (
                    model.get_evolution_state(
                        cpu=True,
                    )
                )

            save_snapshot_checkpoint(
                model=model,
                model_str=model_str,
                dataset_str=dataset_str,
                dataset_name=dataset_name,
                snap=i,
                optimizer=optimizer,
                extra_state=extra_state,
            )

        print(f"Snapshot: {i}")

        print(
            f"\t{model_name} Test MAE:     "
            f"{metrics['mae']:.6f}"
        )

        print(
            f"\t{model_name} Test Pearson: "
            f"{metrics['pearson']:.6f}"
        )

        if hasattr(
            model,
            "count_trainable_parameters",
        ):
            print(
                f"\t{model_name} Trainable parameters: "
                f"{model.count_trainable_parameters()}"
            )

        for k in ranking_ks:
            print(
                f"\t{model_name} P@{k} up:     "
                f"{metrics[f'p_at_{k}_up']:.6f}"
            )

            print(
                f"\t{model_name} P@{k} down:   "
                f"{metrics[f'p_at_{k}_down']:.6f}"
            )

        mae_singles.append(
            metrics["mae"]
        )

        pearson_singles.append(
            metrics["pearson"]
        )

        for k in ranking_ks:
            p_at_k_up_hist[k].append(
                metrics[f"p_at_{k}_up"]
            )

            p_at_k_down_hist[k].append(
                metrics[f"p_at_{k}_down"]
            )

        eval_singles.append(
            metrics
        )

    mae_all = (
        float(np.nanmean(mae_singles))
        if mae_singles
        else float("nan")
    )

    pearson_all = (
        float(np.nanmean(pearson_singles))
        if pearson_singles
        else float("nan")
    )

    print(
        f"{model_name} over time - Avg Test MAE:     "
        f"{mae_all:.6f}"
    )

    print(
        f"{model_name} over time - Avg Test Pearson: "
        f"{pearson_all:.6f}"
    )

    for k in ranking_ks:
        avg_up = (
            float(np.nanmean(p_at_k_up_hist[k]))
            if p_at_k_up_hist[k]
            else float("nan")
        )

        avg_down = (
            float(np.nanmean(p_at_k_down_hist[k]))
            if p_at_k_down_hist[k]
            else float("nan")
        )

        print(
            f"{model_name} over time - Avg P@{k} up:     "
            f"{avg_up:.6f}"
        )

        print(
            f"{model_name} over time - Avg P@{k} down:   "
            f"{avg_down:.6f}"
        )

    return model, eval_singles