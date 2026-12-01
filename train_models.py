from torch_geometric.utils import negative_sampling
from torch_geometric.transforms import RandomLinkSplit, RandomNodeSplit
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, precision_score, recall_score
import torch_geometric
from torch_geometric.transforms import AddRandomWalkPE

from dataset import load_dataset
from models import load_model, dataset_dim

import torch
import copy

import numpy as np
import random

import os

#ADD NEW DATASETS HERE, "grn" is the "--dataset" option, the rest (e.g., "gastrulation") is the "--name" option
dataset_split_point = {
    'grn-gastrulation':{
        'train_split': 31,
        'val_split': 31+1,
        'test_split': 31+1+1
    },
    'grn-pancreas':{
        'train_split':11,
        'val_split': 11+1,
        'test_split': 11+1+1
    },
    'grn-gastrulation-human':{
        'train_split': 29,
        'val_split': 29+1,
        'test_split': 29+1+1
    },
    'grn-pancreas-human':{
        'train_split':14,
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

def train_val_test_split(dataset, dataset_str, dataset_name):
    train_split = dataset_split_point[dataset_str+'-'+dataset_name]['train_split']
    val_split = dataset_split_point[dataset_str+'-'+dataset_name]['val_split']
    test_split = dataset_split_point[dataset_str+'-'+dataset_name]['test_split']

    train_data = dataset[:train_split]
    val_data = dataset[train_split:val_split]
    test_data = dataset[val_split:test_split]

    return train_data, val_data, test_data


lrs = {
    'bitcoinotc': 0.01,
    'reddit-title': 0.085,
    'email-eu': 1e-3,
    'ppi': 0.01,
    'grn': 0.01,
    'montevideobus': 0.01
}

import torch
from torch_geometric.utils import negative_sampling
import random

def active_negative_sampling(edge_index, num_neg_samples, undirected=True):
    """
    Sample negative edges among active nodes only (original node IDs).
    """
    device = edge_index.device

    # nodi attivi
    active_nodes = torch.unique(edge_index).tolist()

    # edge positivi (per controllo appartenenza)
    pos_edges = set(map(tuple, edge_index.t().tolist()))
    if undirected:
        pos_edges |= set((v, u) for (u, v) in pos_edges)

    neg_edges = set()

    while len(neg_edges) < num_neg_samples:
        u, v = random.sample(active_nodes, 2)
        if (u, v) not in pos_edges:
            neg_edges.add((u, v))

    neg_edge_index = torch.tensor(list(neg_edges), dtype=torch.long, device=device).t()
    return neg_edge_index

TRAINED_MODELS_DIR = "trained_models"


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def sanitize_name(s: str) -> str:
    """
    Keep naming consistent and filesystem-friendly.
    """
    return str(s).replace("/", "-").replace(" ", "_")


def build_checkpoint_path(model_str, dataset_str, dataset_name, ns, snap, root_dir=TRAINED_MODELS_DIR):
    """
    Example:
    chebnet_grn_normal-organoid_ST_active_0.pt
    """
    ensure_dir(root_dir)

    filename = (
        f"lp_"
        f"{sanitize_name(model_str)}_"
        f"{sanitize_name(dataset_str)}_"
        f"{sanitize_name(dataset_name)}_"
        f"{sanitize_name(ns)}_"
        f"{snap}.pt"
    )
    return os.path.join(root_dir, filename)


def save_snapshot_checkpoint(
    model,
    model_str,
    dataset_str,
    dataset_name,
    ns,
    snap,
    optimizer=None,
    extra_state=None,
    root_dir=TRAINED_MODELS_DIR,
):
    """
    Save model checkpoint after training snapshot `snap`.
    """
    ckpt_path = build_checkpoint_path(
        model_str=model_str,
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        ns=ns,
        snap=snap,
        root_dir=root_dir,
    )

    state = {
        "snapshot": snap,
        "model_str": model_str,
        "dataset_str": dataset_str,
        "dataset_name": dataset_name,
        "ns": ns,
        "model_state_dict": model.state_dict(),
    }

    if optimizer is not None:
        state["optimizer_state_dict"] = optimizer.state_dict()

    if extra_state is not None:
        state.update(extra_state)

    torch.save(state, ckpt_path)
    print(f"Saved checkpoint: {ckpt_path}")

def add_random_walk_pe(
    snapshot,
    walk_length=16,
    attr_name="random_walk_pe",
    force_recompute=False,
):
    """
    Add Random Walk Positional Encodings to a PyG snapshot.

    The PE is computed from the current snapshot topology and stored as:

        snapshot.random_walk_pe

    Parameters
    ----------
    snapshot:
        PyG Data-like object containing at least `edge_index` and `num_nodes`.

    walk_length:
        Number of random-walk return-probability features per node.

    attr_name:
        Attribute used to store the positional encoding.

    force_recompute:
        Recompute the PE even when the snapshot already contains it.

    Returns
    -------
    snapshot:
        The same snapshot object, augmented with the positional encoding.
    """
    if not hasattr(snapshot, "edge_index"):
        raise ValueError(
            "Cannot compute Random Walk PE: snapshot has no `edge_index`."
        )

    if snapshot.edge_index is None:
        raise ValueError(
            "Cannot compute Random Walk PE: snapshot.edge_index is None."
        )

    if snapshot.num_nodes is None:
        if hasattr(snapshot, "x") and snapshot.x is not None:
            snapshot.num_nodes = snapshot.x.size(0)
        else:
            raise ValueError(
                "Cannot infer the number of nodes from the snapshot."
            )

    has_cached_pe = (
        hasattr(snapshot, attr_name)
        and getattr(snapshot, attr_name) is not None
    )

    if has_cached_pe and not force_recompute:
        pe = getattr(snapshot, attr_name)

        expected_shape = (snapshot.num_nodes, walk_length)
        if tuple(pe.shape) != expected_shape:
            raise ValueError(
                f"Existing `{attr_name}` has shape {tuple(pe.shape)}, "
                f"but expected {expected_shape}."
            )

        return snapshot

    # AddRandomWalkPE should run on CPU in order to avoid unnecessarily
    # consuming accelerator memory during preprocessing.
    original_device = snapshot.edge_index.device

    if original_device.type != "cpu":
        snapshot = snapshot.cpu()

    transform = AddRandomWalkPE(
        walk_length=walk_length,
        attr_name=attr_name,
    )

    snapshot = transform(snapshot)

    pe = getattr(snapshot, attr_name)

    if pe.shape[0] != snapshot.num_nodes:
        raise RuntimeError(
            "Random Walk PE node dimension does not match snapshot.num_nodes."
        )

    if pe.shape[1] != walk_length:
        raise RuntimeError(
            f"Random Walk PE has dimension {pe.shape[1]}, "
            f"but walk_length={walk_length}."
        )

    return snapshot

def build_snapshot_split(
    snapshots,
    dataset,
    dataset_str,
    dataset_name,
    i,
    ns,
    historical_edges_set,
    new_edges_only=False
):
    snapshot = copy.deepcopy(snapshots[i])

    if snapshot.x is None:
        snapshot.x = torch.ones(snapshot.num_nodes, 1)

    # Train/Val split
    transform = RandomLinkSplit(num_val=0.0, num_test=0.25)
    train_data, _, val_data = transform(snapshot)

    # Test snapshot
    if i != (len(snapshots) - 1):
        test_data = copy.deepcopy(snapshots[i + 1])
    else:
        test_data = dataset[
            dataset_split_point[dataset_str+"-"+dataset_name]['train_split']
        ]

    # -------------------------
    # NEW EDGES FILTERING
    # -------------------------
    if new_edges_only:
        current_edges = set(map(tuple, test_data.edge_index.t().tolist()))
        new_edges = current_edges - historical_edges_set

        if len(new_edges) == 0:
            # No new edges → return empty test set
            test_data.edge_index = torch.empty((2, 0), dtype=torch.long)
            num_pos_edge = 0
        else:
            new_edge_tensor = torch.tensor(
                list(new_edges),
                dtype=torch.long
            ).t()

            test_data.edge_index = new_edge_tensor
            num_pos_edge = new_edge_tensor.size(1)
    else:
        num_pos_edge = test_data.edge_index.size(1)

    # -------------------------
    # Negative sampling
    # -------------------------
    if num_pos_edge > 0:

        if ns == 'random':
            future_neg_edge_index = negative_sampling(
                edge_index=test_data.edge_index,
                num_nodes=test_data.num_nodes,
                num_neg_samples=num_pos_edge
            )

        elif ns == 'historical':
            current_edges = set(map(tuple, test_data.edge_index.t().tolist()))
            historical_neg = [
                e for e in historical_edges_set if e not in current_edges
            ]

            if len(historical_neg) > num_pos_edge:
                historical_neg = random.sample(historical_neg, num_pos_edge)

            if len(historical_neg) == 0:
                future_neg_edge_index = negative_sampling(
                    edge_index=test_data.edge_index,
                    num_nodes=test_data.num_nodes,
                    num_neg_samples=num_pos_edge
                )
            else:
                future_neg_edge_index = torch.tensor(
                    historical_neg,
                    dtype=torch.long
                ).t()

        elif ns == 'active':
            future_neg_edge_index = active_negative_sampling(
                edge_index=test_data.edge_index,
                num_neg_samples=num_pos_edge
            )

        else:
            raise ValueError(f"Unknown negative sampling strategy: {ns}")

        test_data.edge_label = torch.cat([
            torch.ones(num_pos_edge),
            torch.zeros(future_neg_edge_index.size(1))
        ])

        test_data.edge_label_index = torch.cat(
            [test_data.edge_index, future_neg_edge_index],
            dim=-1
        )

    else:
        test_data.edge_label = torch.empty(0)
        test_data.edge_label_index = torch.empty((2, 0), dtype=torch.long)

    return snapshot, train_data, val_data, test_data


def train_live_model(
    model,
    model_str,
    model_name,
    dataset_str,
    dataset_name,
    ns='random',
    new_edges_only=False,
    gene_features=False,
    device='cpu',
    graphgps_pe_dim=16,
    graphgps_force_recompute_pe=False,
):
    """
    Train and evaluate a model in the live-update setting.

    For GraphGPS, Random Walk Positional Encodings are computed independently
    for every temporal GRN snapshot and stored in:

        snapshot.random_walk_pe

    Parameters
    ----------
    graphgps_pe_dim:
        Number of random-walk positional encoding features. This must match
        `pe_dim` used to initialize GraphGPSModel.

    graphgps_force_recompute_pe:
        Recompute Random Walk PE even when already present in the snapshot.
    """
    dataset = load_dataset(
        dataset_str,
        dataset_name,
        gene_features,
        model_str
    )

    snapshots, _, _ = train_val_test_split(
        dataset,
        dataset_str,
        dataset_name,
    )

    optimizer = torch.optim.Adam(
        params=model.parameters(),
        lr=lrs[dataset_str],
    )

    model.reset_parameters()
    model = model.to(device)

    eval_singles = []
    avgpr_singles = []
    historical_edges_set = set()

    for i in range(len(snapshots)):
        historical_edges_set = set()

        snapshot, train_data, val_data, test_data = build_snapshot_split(
            snapshots,
            dataset,
            dataset_str,
            dataset_name,
            i,
            ns,
            historical_edges_set,
            new_edges_only=new_edges_only,
        )

        # Compute PE on the exact graph used by the model.
        #
        # This is intentionally done after build_snapshot_split, since that
        # function may create or copy a new PyG Data object and could otherwise
        # discard attributes precomputed on the original snapshots.
        if model_str == "graphgps":
            snapshot = add_random_walk_pe(
                snapshot=snapshot,
                walk_length=graphgps_pe_dim,
                attr_name="random_walk_pe",
                force_recompute=graphgps_force_recompute_pe,
            )

        snapshot = snapshot.to(device)

        if model_str in {"scgpt", "scfoundation", "geneformer"}:
            _check_required_fm_tensors(snapshot, model_str)

        if model_str == "graphgps":
            if not hasattr(snapshot, "random_walk_pe"):
                raise RuntimeError(
                    "GraphGPS snapshot has no `random_walk_pe` attribute."
                )

            if snapshot.random_walk_pe.size(0) != snapshot.x.size(0):
                raise RuntimeError(
                    "GraphGPS PE and node feature matrices contain "
                    "different numbers of nodes."
                )

            if snapshot.random_walk_pe.size(1) != graphgps_pe_dim:
                raise RuntimeError(
                    f"Expected GraphGPS PE dimension {graphgps_pe_dim}, "
                    f"received {snapshot.random_walk_pe.size(1)}."
                )

        snapshot_edges = set(
            map(tuple, snapshot.edge_index.t().detach().cpu().tolist())
        )
        historical_edges_set |= snapshot_edges

        model, eval_test, optimizer = ev_train_single_snapshot(
            model=model,
            model_str=model_str,
            data=snapshot,
            dataset_str=dataset_str,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            optimizer=optimizer,
            device=device,
        )

        save_snapshot_checkpoint(
            model=model,
            model_str=model_str,
            dataset_str=dataset_str,
            dataset_name=dataset_name,
            ns=ns,
            snap=i,
            optimizer=optimizer,
            extra_state={
                "model_name": model_name,
                "new_edges_only": new_edges_only,
                "gene_features": gene_features,
                "eval_test": eval_test,
                "graphgps_pe_dim": (
                    graphgps_pe_dim
                    if model_str == "graphgps"
                    else None
                ),
            },
        )

        avgpr = eval_test["auprc"]

        print(f"Snapshot: {i}")
        print(f"\t{model_name} AUPRC Test: {avgpr}")

        avgpr_singles.append(avgpr)
        eval_singles.append(eval_test)


    if len(avgpr_singles) == 0:
        raise RuntimeError(
            f"No snapshots were evaluated for {model_name}."
        )

    avgpr_all = sum(avgpr_singles) / len(avgpr_singles)

    print(
        f"{model_name} AUPRC over time (training): "
        f"Test: {avgpr_all}"
    )

    return model, eval_singles


def train_evolvegcn(model_str, dataset_str, dataset_name, ns='random', new_edges_only=False, gene_features=False, device='cpu'):
    model = load_model(model_str, dataset_str)

    return train_live_model(
        model,
        model_str=model_str,
        model_name="EvolveGCN",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        ns=ns,
        new_edges_only=new_edges_only,
        gene_features=gene_features,
        device=device
    )

def train_gnca(model_str, dataset_str, dataset_name, ns='random', new_edges_only=False, gene_features=False, device='cpu'):
    model = load_model(model_str, dataset_str)

    return train_live_model(
        model,
        model_str=model_str,
        model_name="GNCA",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        ns=ns,
        new_edges_only=new_edges_only,
        gene_features=gene_features,
        device=device
    )


def train_tgcell(
    model_str,
    dataset_str,
    dataset_name,
    ns='random',
    new_edges_only=False,
    gene_features=False,
    device='cpu',
):
    """
    Train and evaluate TGCell for future link prediction.
    """

    model = load_model(model_str, dataset_str)

    return train_live_model(
        model=model,
        model_str=model_str,
        model_name="TGCell",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        ns=ns,
        new_edges_only=new_edges_only,
        gene_features=gene_features,
        device=device,
    )

def train_tgcellcheb(model_str, dataset_str, dataset_name, ns='random', new_edges_only=False, gene_features=False, device='cpu'):
    model = load_model(model_str, dataset_str)

    return train_live_model(
        model,
        model_str=model_str,
        model_name="TGCell-Cheb",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        ns=ns,
        new_edges_only=new_edges_only,
        gene_features=gene_features,
        device=device
    )

def train_dygformer(model_str, dataset_str, dataset_name,
                    ns='random', new_edges_only=False, gene_features = False, device='cpu'):
    """
    Train and evaluate DyGFormer in the live update setting.
    Uses the shared live-training loop because Dygformer follows the
    standard forward API:
        model(x, edge_index, edge_label_index, edge_attr)
    """

    model = load_model(model_str, dataset_str)

    return train_live_model(
        model,
        model_str = model_str,
        model_name="dygformer",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        ns=ns,
        new_edges_only=new_edges_only,
        gene_features = gene_features,
        device=device
    )

def train_roland(model_str, dataset_str, dataset_name, ns='random', new_edges_only=False, gene_features=False, device='cpu'):
    """
        Train and evaluate ROLAND in the live update setting
    """

    roland = load_model(model_str, dataset_str)
    dataset = load_dataset(dataset_str, dataset_name, gene_features)
    snapshots, _, _ = train_val_test_split(dataset, dataset_str, dataset_name)

    eval_singles = []
    avgpr_test_singles = []

    rolopt = torch.optim.Adam(params=roland.parameters(), lr=lrs[dataset_str])
    roland.reset_parameters()
    roland = roland.to(device)

    num_snap = len(snapshots)
    num_nodes = snapshots[0].num_nodes
    hidden_dim = dataset_dim[dataset_str]['hidden_dim']

    last_embeddings = [
        torch.zeros((num_nodes, hidden_dim)),
        torch.zeros((num_nodes, hidden_dim))
    ]

    historical_edges_set = set()

    for i in range(num_snap):

        snapshot, train_data, val_data, test_data = build_snapshot_split(
            snapshots,
            dataset,
            dataset_str,
            dataset_name,
            i,
            ns,
            historical_edges_set,
            new_edges_only=new_edges_only
        )

        snapshot_edges = set(map(tuple, snapshot.edge_index.t().tolist()))
        historical_edges_set |= snapshot_edges

        roland, rolopt, eval_test, last_embeddings = roland_train_single_snapshot(
            roland,
            snapshot,
            dataset_str,
            train_data,
            val_data,
            test_data,
            i,
            last_embeddings,
            rolopt,
            device
        )

        # SAVE CHECKPOINT AFTER TRAINING SNAPSHOT i
        save_snapshot_checkpoint(
            model=roland,
            model_str=model_str,
            dataset_str=dataset_str,
            dataset_name=dataset_name,
            ns=ns,
            snap=i,
            optimizer=rolopt,
            extra_state={
                "model_name": model_str,
                "new_edges_only": new_edges_only,
                "gene_features": gene_features,
                "eval_test": eval_test,
                "last_embeddings": [emb.detach().cpu() for emb in last_embeddings] if last_embeddings is not None else None,
            },
        )

        avgpr_test = eval_test['auprc']
        print(f'Snapshot: {i}\n\t{model_str} AVGPR Test: {avgpr_test}')

        avgpr_test_singles.append(avgpr_test)
        eval_singles.append(eval_test)

    avgpr_test_all = sum(avgpr_test_singles) / len(avgpr_test_singles)

    print(f'{model_str} AVGPR over time Test: {avgpr_test_all}')

    return roland, eval_singles


def train_roland_mem(model_str, dataset_str, dataset_name, ns='random', new_edges_only=False, gene_features=False, device='cpu'):
    """
        Train and evaluate ROLAND mem in the live update setting
    """

    roland = load_model(model_str, dataset_str)
    dataset = load_dataset(dataset_str, dataset_name, gene_features)
    snapshots, _, _ = train_val_test_split(dataset, dataset_str, dataset_name)

    eval_singles = []
    avgpr_test_singles = []

    rolopt = torch.optim.Adam(params=roland.parameters(), lr=lrs[dataset_str])
    roland.reset_parameters()
    roland = roland.to(device)

    num_snap = len(snapshots)
    num_nodes = snapshots[0].num_nodes
    hidden_dim = dataset_dim[dataset_str]['hidden_dim']

    last_embeddings = [
        torch.zeros((num_nodes, hidden_dim)),
        torch.zeros((num_nodes, hidden_dim))
    ]

    historical_edges_set = set()

    for i in range(num_snap):

        snapshot, train_data, val_data, test_data = build_snapshot_split(
            snapshots,
            dataset,
            dataset_str,
            dataset_name,
            i,
            ns,
            historical_edges_set,
            new_edges_only=new_edges_only
        )

        snapshot_edges = set(map(tuple, snapshot.edge_index.t().tolist()))
        historical_edges_set |= snapshot_edges

        roland, rolopt, eval_test, last_embeddings = roland_train_single_snapshot(
            roland,
            snapshot,
            dataset_str,
            train_data,
            val_data,
            test_data,
            i,
            last_embeddings,
            rolopt,
            device
        )

        # SAVE CHECKPOINT AFTER TRAINING SNAPSHOT i
        save_snapshot_checkpoint(
            model=roland,
            model_str=model_str,
            dataset_str=dataset_str,
            dataset_name=dataset_name,
            ns=ns,
            snap=i,
            optimizer=rolopt,
            extra_state={
                "model_name": model_str,
                "new_edges_only": new_edges_only,
                "gene_features": gene_features,
                "eval_test": eval_test,
                "last_embeddings": [emb.detach().cpu() for emb in last_embeddings] if last_embeddings is not None else None,
            },
        )

        avgpr_test = eval_test['auprc']
        print(f'Snapshot: {i}\n\t{model_str} AVGPR Test: {avgpr_test}')

        avgpr_test_singles.append(avgpr_test)
        eval_singles.append(eval_test)

    avgpr_test_all = sum(avgpr_test_singles) / len(avgpr_test_singles)

    print(f'{model_str} AVGPR over time Test: {avgpr_test_all}')

    return roland, eval_singles

epochs = {
    'bitcoinotc': 500,
    'reddit-title': 500,
    'email-eu': 1000,
    'ppi': 1000,
    'montevideobus': 1000,
    'grn': 100
}

def ev_train_single_snapshot(
    model,
    model_str,
    data,
    dataset_str,
    train_data,
    val_data,
    test_data,
    optimizer,
    device='cpu',
    verbose=False,
):
    avgpr_val_max = 0
    best_model = model
    best_epoch = -1

    tol = 5e-2
    num_epochs = epochs[dataset_str]

    model = model.to(device)
    data = data.to(device)
    train_data = train_data.to(device)
    val_data = val_data.to(device)
    test_data = test_data.to(device)

    forward_kwargs = _build_fm_forward_kwargs(
        data,
        model_str=model_str,
    )

    if model_str == "graphgps":
        if forward_kwargs["pe"].size(0) != train_data.x.size(0):
            raise ValueError(
                "GraphGPS PE and train_data contain different numbers of nodes."
            )

    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad()

        pred = model(
            train_data.x,
            train_data.edge_index,
            train_data.edge_label_index,
            train_data.edge_attr,
            **forward_kwargs,
        )

        loss = model.loss(
            pred,
            train_data.edge_label.type_as(pred),
        )

        loss.backward()
        optimizer.step()

        eval_val = ev_test_live(
            model,
            model_str,
            train_data,
            val_data,
            data,
            device,
        )

        avgpr_score_val = eval_val["auprc"]

        if avgpr_val_max - tol <= avgpr_score_val:
            avgpr_val_max = avgpr_score_val
            best_epoch = epoch
            best_model = model
        else:
            break

    eval_test = ev_test_live(
        best_model,
        model_str,
        train_data,
        test_data,
        data,
        device,
    )

    if verbose:
        print(f"Best Epoch: {best_epoch}")

    return best_model, eval_test, optimizer

def roland_train_single_snapshot(model, data, dataset_str, train_data, val_data, test_data, isnap,\
                          last_embeddings, optimizer, device='cpu', verbose=False):
    
    avgpr_val_max = 0
    best_model = model
    train_data = train_data.to(device)
    best_epoch = -1
    
    tol = 5e-2

    num_epochs = epochs[dataset_str]

    model.to(device)
    train_data.to(device)
    for tnsr in last_embeddings:
        tnsr.to(device)
    
    for epoch in range(num_epochs):
        model.train()
        ## Note
        ## 1. Zero grad the optimizer
        ## 2. Compute loss and backpropagate
        ## 3. Update the model parameters
        optimizer.zero_grad()

        pred,\
        current_embeddings, state_id =\
            model(train_data.x, train_data.edge_index, link_label= train_data.edge_label, edge_label_index = train_data.edge_label_index,\
                  isnap=isnap, previous_embeddings = last_embeddings, edge_attr=train_data.edge_attr)
        
        loss = model.loss(pred, train_data.edge_label.type_as(pred)) #loss to fine tune on current snapshot
        #print(f'Loss: {loss}')

        loss.backward(retain_graph=True)  # Derive gradients.
        optimizer.step()  # Update parameters based on gradients.

        model.update_memory(train_data.edge_label_index, train_data.edge_label, state_id)

        ##########################################

        log = 'Epoch: {:03d}\n AVGPR Train: {:.4f}, Val: {:.4f}, Test: {:.4f}\n MRR Train: {:.4f}, Val: {:.4f}, Test: {:.4f}\n F1-Score Train: {:.4f}, Val: {:.4f}, Test: {:.4f}\n Loss: {}'
        
        eval_val  = roland_test_live(model, train_data, val_data, data, isnap, device)
        avgpr_score_val = eval_val['auprc']
        
        if avgpr_val_max-tol <= avgpr_score_val:
            avgpr_val_max = avgpr_score_val
            best_epoch = epoch
            best_current_embeddings = current_embeddings
            best_model = model
        else:
            break  

    #avgpr_score_train = roland_test(model, train_data, data, isnap, device)
    eval_test = roland_test_live(model, train_data, test_data, data, isnap, device)
            
    if verbose:
        print(f'Best Epoch: {best_epoch}')
    #print(f'Best Epoch: {best_epoch}')
    
    return best_model, optimizer, eval_test, best_current_embeddings

def ev_test_live(model, model_str, previous_snap, test_data, data, device='cpu'):
    model.eval()
    test_data = test_data.to(device)
    previous_snap = previous_snap.to(device)
    data = data.to(device)

    fm_kwargs = _build_fm_forward_kwargs(data, model_str)

    h = model(
        previous_snap.x,
        previous_snap.edge_index,
        test_data.edge_label_index,
        previous_snap.edge_attr,
        **fm_kwargs
    )

    pred_cont = torch.sigmoid(h).cpu().detach().numpy()
    label = test_data.edge_label.cpu().detach().numpy()
    avgpr_score = average_precision_score(label, pred_cont)
    auc_score = roc_auc_score(label, pred_cont)

    return {'auprc': avgpr_score, 'auc': auc_score}

def roland_test_live(model, previous_snap, test_data, data, isnap, device='cpu'):
    model.eval()
    test_data = test_data.to(device)
    h, *_ = model(previous_snap.x, previous_snap.edge_index, edge_label_index = test_data.edge_label_index, isnap=isnap, edge_attr = previous_snap.edge_attr, training=False)
    pred_cont_link = torch.sigmoid(h).cpu().detach().numpy()
    label_link = test_data.edge_label.cpu().detach().numpy()
    avgpr_score_link = average_precision_score(label_link, pred_cont_link)
    auc_score = roc_auc_score(label_link, pred_cont_link)
    #precision = precision_score(label_link, pred_cont_link)
    #recall = recall_score(label_link, pred_cont_link)

    return {'auprc': avgpr_score_link, 'auc': auc_score}

def roland_nodeclf_test_live(model, train_data, isnap, device='cpu'):
    model.eval()
    h, _ = model(train_data.x, train_data.edge_index, isnap=isnap)
    pred = h[train_data.test_mask].argmax(dim=1).cpu().detach().numpy()
    test_labels = train_data.y[train_data.test_mask].cpu().detach().numpy()
    f1_score_clf = f1_score(test_labels, pred, average='micro')
    return f1_score_clf

def ev_test_streaming(model, dataset, dataset_str, device='cpu'):
    model.eval()
    model.to(device)
    _, val_data, test_data = train_val_test_split(dataset, dataset_str, dataset_name)
    for i in range(len(val_data)):
        snap = copy.deepcopy(val_data[i])
        if snap.x is None:
            snap.x = torch.ones(snap.num_nodes,1)
        snap.edge_label_index = torch.tensor([[0],[0]]).int()
        snap.to(device)
        h = model(snap.x, snap.edge_index, snap.edge_label_index)

    avgpr_test = []
    for i in range(len(test_data)):
        test_snap = copy.deepcopy(test_data[i])
        if test_snap.x is None:
            test_snap.x = torch.ones(test_snap.num_nodes, 1)
        future_neg_edge_index = negative_sampling(
            edge_index=test_snap.edge_index, #positive edges
            num_nodes=test_snap.num_nodes, # number of nodes
            num_neg_samples=test_snap.edge_index.size(1)) # number of neg_sample equal to number of pos_edges
        #edge index ok, edge_label concat, edge_label_index concat
        num_pos_edge = test_snap.edge_index.size(1)
        test_snap.edge_label = torch.Tensor(np.array([1 for i in range(num_pos_edge)] + [0 for i in range(len(future_neg_edge_index[0]))]))
        test_snap.edge_label_index = torch.cat([test_snap.edge_index, future_neg_edge_index], dim=-1)
        test_snap.to(device)
        h = model(snap.x, snap.edge_index, test_snap.edge_label_index)

        pred_cont = torch.sigmoid(h).cpu().detach().numpy()
        label = test_snap.edge_label.cpu().detach().numpy()
        avgpr_score = average_precision_score(label, pred_cont)

        snap = copy.deepcopy(test_snap)

        print(f'test snap {i} AUPRC: {avgpr_score}')
        avgpr_test.append(avgpr_score)

    print(f'AUPRC over test set: {sum(avgpr_test)/len(test_data)}')
    return avgpr_test

def roland_nodeclf_test_streaming(model, dataset, dataset_str, device='cpu'):
    model.eval()
    model.to(device)
    _, val_data, test_data = train_val_test_split(dataset, dataset_str, dataset_name)
    for i in range(len(val_data)):
        snap = copy.deepcopy(val_data[i])
        if snap.x is None:
            snap.x = torch.ones(snap.num_nodes,1)
        snap.edge_label_index = torch.tensor([[0],[0]]).int()
        snap.to(device)
        if i == 0:
            h, emb = model(snap.x, snap.edge_index, edge_weight = snap.edge_attr, isnap=i)
        else:
            h, emb = model(snap.x, snap.edge_index, edge_weight= snap.edge_attr, previous_embeddings=emb)

    f1_test = []
    for i in range(len(test_data)):
        test_snap = copy.deepcopy(test_data[i])
        if test_snap.x is None:
            test_snap.x = torch.ones(test_snap.num_nodes, 1)
        split = RandomNodeSplit(num_val=0.0, num_test=0.25)
        test_snap = split(test_snap)
        test_snap.to(device)
        h, emb = model(snap.x, snap.edge_index, edge_weight=test_snap.edge_attr, previous_embeddings=emb)

        pred = h[test_snap.test_mask].argmax(dim=1).cpu().detach().numpy()
        label = test_snap.y[test_snap.test_mask].cpu().detach().numpy()
        f1_score_clf = f1_score(label, pred, average='micro')

        snap = copy.deepcopy(test_snap)

        print(f'test snap {i} F1: {f1_score_clf}')
        f1_test.append(f1_score_clf)

    print(f'F1 over test set: {sum(f1_test)/len(test_data)}')
    return f1_test

def roland_test_streaming(model, dataset, dataset_str, device='cpu'):
    model.eval()
    model.to(device)
    _, val_data, test_data = train_val_test_split(dataset, dataset_str, dataset_name)
    for i in range(len(val_data)):
        snap = copy.deepcopy(val_data[i])
        if snap.x is None:
            snap.x = torch.ones(snap.num_nodes,1)
        snap.edge_label_index = torch.tensor([[0],[0]]).int()
        snap.to(device)
        if i == 0:
            h, emb, _ = model(snap.x, snap.edge_index, snap.edge_attr, snap.edge_label_index, isnap=i, training=False)
        else:
            h, emb, _ = model(snap.x, snap.edge_index, snap.edge_attr, snap.edge_label_index, previous_embeddings=emb, training=False)

    avgpr_test = []
    for i in range(len(test_data)):
        test_snap = copy.deepcopy(test_data[i])
        if test_snap.x is None:
            test_snap.x = torch.ones(test_snap.num_nodes, 1)
        future_neg_edge_index = negative_sampling(
            edge_index=test_snap.edge_index, #positive edges
            num_nodes=test_snap.num_nodes, # number of nodes
            num_neg_samples=test_snap.edge_index.size(1)) # number of neg_sample equal to number of pos_edges
        #edge index ok, edge_label concat, edge_label_index concat
        num_pos_edge = test_snap.edge_index.size(1)
        test_snap.edge_label = torch.Tensor(np.array([1 for i in range(num_pos_edge)] + [0 for i in range(len(future_neg_edge_index[0]))]))
        test_snap.edge_label_index = torch.cat([test_snap.edge_index, future_neg_edge_index], dim=-1)
        test_snap.to(device)
        h, emb , _ = model(snap.x, snap.edge_index, snap.edge_attr, test_snap.edge_label_index, previous_embeddings=emb)

        pred_cont = torch.sigmoid(h).cpu().detach().numpy()
        label = test_snap.edge_label.cpu().detach().numpy()
        avgpr_score = average_precision_score(label, pred_cont)

        snap = copy.deepcopy(test_snap)

        print(f'test snap {i} AUPRC: {avgpr_score}')
        avgpr_test.append(avgpr_score)

    print(f'AUPRC over test set: {sum(avgpr_test)/len(test_data)}')
    return avgpr_test

def eval_edgebank(test_data, historical_edges_set):
    """
    Predict 1 if edge exists in historical_edges_set, else 0.
    """
    edge_label_index = test_data.edge_label_index.t().tolist()
    y_true = test_data.edge_label.cpu().numpy()

    y_pred = []
    for u, v in edge_label_index:
        if (u, v) in historical_edges_set:
            y_pred.append(1)
        else:
            y_pred.append(0)

    y_pred = np.array(y_pred)

    auprc = average_precision_score(y_true, y_pred)
    return {"auprc": auprc}

def test_edgebank(dataset_str, dataset_name, ns='random', new_edges_only=False, gene_features=False):
    """
    EdgeBank baseline for future link prediction.
    """

    dataset = load_dataset(dataset_str, dataset_name, gene_features)
    print(dataset)
    snapshots, _, _ = train_val_test_split(dataset, dataset_str, dataset_name)
    num_snap = len(snapshots)

    eval_singles = []
    edgebank_avgpr_test_singles = []

    historical_edges_set = set()

    for i in range(num_snap):
        print(f"Snapshot: {i}")

        # ✅ Usa funzione condivisa per costruire snapshot + test
        snapshot, _, _, test_data = build_snapshot_split(
            snapshots,
            dataset,
            dataset_str,
            dataset_name,
            i,
            ns,
            historical_edges_set,
            new_edges_only=new_edges_only
        )

        snapshot_edges = set(map(tuple, snapshot.edge_index.t().tolist()))
        historical_edges_set |= snapshot_edges

        # Evaluate EdgeBank
        eval_test = eval_edgebank(test_data, historical_edges_set)
        auprc = eval_test["auprc"]

        print(f"\tEdgeBank AUPRC Test: {auprc}")

        edgebank_avgpr_test_singles.append(auprc)
        eval_singles.append(eval_test)

        # 🔹 Update memory AFTER evaluation
        snapshot_edges = set(map(tuple, snapshot.edge_index.t().tolist()))
        historical_edges_set |= snapshot_edges

    edgebank_avgpr_test_all = (
        sum(edgebank_avgpr_test_singles) / len(edgebank_avgpr_test_singles)
    )

    print(f"EdgeBank AUPRC over time (training): Test: {edgebank_avgpr_test_all}")

    return eval_singles

def _is_graphgps_model(model_str: str) -> bool:
    return model_str.lower() in {
        "graphgps",
        "node_graphgps",
        "gps",
        "gps_cheb",
        "graphgps_cheb",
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
            raise AttributeError("Model 'geneformer' requires snapshot.geneformer_gene_emb")

    elif model_str == "scgpt_scfoundation":
        if not hasattr(snapshot, "scgpt_bin_emb") or snapshot.scgpt_bin_emb is None:
            raise AttributeError("Model 'scgpt_scfoundation' requires snapshot.scgpt_bin_emb")
        if not hasattr(snapshot, "scfoundation_gene_emb") or snapshot.scfoundation_gene_emb is None:
            raise AttributeError("Model 'scgpt_scfoundation' requires snapshot.scfoundation_gene_emb")

def train_fm(model_str, dataset_str, dataset_name, ns='random', new_edges_only=False, gene_features=False, device='cpu'):
    """
    Train FM baselines for future link prediction.

    Supported model_str:
      - scgpt
      - scfoundation
      - scgpt_scfoundation
    """
    model = load_model(model_str, dataset_str)

    return train_live_model(
        model=model,
        model_str=model_str,
        model_name=model_str,
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        ns=ns,
        new_edges_only=new_edges_only,
        gene_features=gene_features,
        device=device
    )

def train_atgcn(model_str, dataset_str, dataset_name,
                ns='random', new_edges_only=False,
                gene_features=False, device='cpu'):
    """
    Train and evaluate A3TGCN2 / temporal attention baseline
    in the live update setting.
    """

    model = load_model(model_str, dataset_str)

    return train_live_model(
        model=model,
        model_str=model_str,
        model_name="atgcn",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        ns=ns,
        new_edges_only=new_edges_only,
        gene_features=gene_features,
        device=device
    )

def build_temporal_x_window(snapshots, i, window_size=4):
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
            x_j = torch.ones(snap_j.num_nodes, 1)
        else:
            x_j = snap_j.x

        xs.append(x_j.float())

    while len(xs) < window_size:
        xs.insert(0, xs[0].clone())

    return torch.stack(xs, dim=0)

def stconv_test_live(
    model,
    snapshots,
    previous_snap,
    test_data,
    i,
    device='cpu',
    window_size=4,
):
    model.eval()

    previous_snap = previous_snap.to(device)
    test_data = test_data.to(device)

    x_window = build_temporal_x_window(
        snapshots=snapshots,
        i=i,
        window_size=window_size,
    ).to(device)

    with torch.no_grad():
        h = model(
            x_window,
            previous_snap.edge_index,
            test_data.edge_label_index,
            previous_snap.edge_attr,
        )

    pred_cont = torch.sigmoid(h).cpu().detach().numpy()
    label = test_data.edge_label.cpu().detach().numpy()

    avgpr_score = average_precision_score(label, pred_cont)
    auc_score = roc_auc_score(label, pred_cont)

    return {
        "auprc": avgpr_score,
        "auc": auc_score,
    }

def stconv_train_single_snapshot(
    model,
    snapshots,
    model_str,
    dataset_str,
    train_data,
    val_data,
    test_data,
    i,
    optimizer,
    device='cpu',
    window_size=4,
    verbose=False,
):
    avgpr_val_max = 0
    best_model = model
    best_epoch = -1

    tol = 5e-2
    num_epochs = epochs[dataset_str]

    model.to(device)
    train_data = train_data.to(device)
    val_data = val_data.to(device)
    test_data = test_data.to(device)

    x_window = build_temporal_x_window(
        snapshots=snapshots,
        i=i,
        window_size=window_size,
    ).to(device)

    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad()

        pred = model(
            x_window,
            train_data.edge_index,
            train_data.edge_label_index,
            train_data.edge_attr,
        )

        loss = model.loss(pred, train_data.edge_label.type_as(pred))
        loss.backward()
        optimizer.step()

        eval_val = stconv_test_live(
            model=model,
            snapshots=snapshots,
            previous_snap=train_data,
            test_data=val_data,
            i=i,
            device=device,
            window_size=window_size,
        )

        avgpr_score_val = eval_val["auprc"]

        if avgpr_val_max - tol <= avgpr_score_val:
            avgpr_val_max = avgpr_score_val
            best_epoch = epoch
            best_model = model
        else:
            break

    eval_test = stconv_test_live(
        model=best_model,
        snapshots=snapshots,
        previous_snap=train_data,
        test_data=test_data,
        i=i,
        device=device,
        window_size=window_size,
    )

    if verbose:
        print(f"Best Epoch: {best_epoch}")

    return best_model, eval_test, optimizer

def train_stconv(
    model_str,
    dataset_str,
    dataset_name,
    ns='random',
    new_edges_only=False,
    gene_features=False,
    device='cpu',
    window_size=4,
):
    """
    Train and evaluate STConv in the live update setting.

    Unlike A3TGCN, STConv requires an explicit temporal window:
        x_window: [T, N, F]
    """

    dataset = load_dataset(dataset_str, dataset_name, gene_features)
    snapshots, _, _ = train_val_test_split(dataset, dataset_str, dataset_name)

    num_nodes = snapshots[0].num_nodes

    model = load_model(
        model_str,
        dataset_str,
        num_nodes=num_nodes,
    )

    optimizer = torch.optim.Adam(
        params=model.parameters(),
        lr=lrs[dataset_str],
    )

    model.reset_parameters()
    model = model.to(device)

    eval_singles = []
    avgpr_singles = []
    historical_edges_set = set()

    for i in range(len(snapshots)):

        snapshot, train_data, val_data, test_data = build_snapshot_split(
            snapshots,
            dataset,
            dataset_str,
            dataset_name,
            i,
            ns,
            historical_edges_set,
            new_edges_only=new_edges_only,
        )

        snapshot_edges = set(map(tuple, snapshot.edge_index.t().tolist()))
        historical_edges_set |= snapshot_edges

        model, eval_test, optimizer = stconv_train_single_snapshot(
            model=model,
            snapshots=snapshots,
            model_str=model_str,
            dataset_str=dataset_str,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            i=i,
            optimizer=optimizer,
            device=device,
            window_size=window_size,
        )

        save_snapshot_checkpoint(
            model=model,
            model_str=model_str,
            dataset_str=dataset_str,
            dataset_name=dataset_name,
            ns=ns,
            snap=i,
            optimizer=optimizer,
            extra_state={
                "model_name": "STConv",
                "new_edges_only": new_edges_only,
                "gene_features": gene_features,
                "window_size": window_size,
                "eval_test": eval_test,
            },
        )

        avgpr = eval_test["auprc"]

        print(f"Snapshot: {i}")
        print(f"\tSTConv AUPRC Test: {avgpr}")

        avgpr_singles.append(avgpr)
        eval_singles.append(eval_test)

    avgpr_all = sum(avgpr_singles) / len(avgpr_singles)
    print(f"STConv AUPRC over time: Test: {avgpr_all}")

    return model, eval_singles

def train_graphgps(
    model_str,
    dataset_str,
    dataset_name,
    ns='random',
    new_edges_only=False,
    gene_features=False,
    device='cpu',
    pe_dim=16,
):
    """
    Train and evaluate GraphGPS for future link prediction.

    Random Walk Positional Encodings are computed separately for every
    temporal GRN snapshot. `pe_dim` must match the GraphGPSModel
    configuration used inside load_model().
    """
    if model_str != "graphgps":
        raise ValueError(
            f"train_graphgps expected model_str='graphgps', "
            f"received {model_str!r}."
        )

    model = load_model(
        model_str=model_str,
        dataset=dataset_str,
    )

    model_pe_dim = getattr(model, "pe_dim", None)

    if model_pe_dim is None:
        raise AttributeError(
            "GraphGPSModel does not expose a `pe_dim` attribute."
        )

    if model_pe_dim != pe_dim:
        raise ValueError(
            f"GraphGPSModel was initialized with pe_dim={model_pe_dim}, "
            f"but train_graphgps received pe_dim={pe_dim}."
        )

    return train_live_model(
        model=model,
        model_str=model_str,
        model_name="GraphGPS",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        ns=ns,
        new_edges_only=new_edges_only,
        gene_features=gene_features,
        device=device,
        graphgps_pe_dim=pe_dim,
    )
