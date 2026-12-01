from torch_geometric.datasets import BitcoinOTC
from torch_geometric.transforms import Constant

import pandas as pd
import torch
from torch_geometric.data import Data
from datetime import datetime, timedelta
from torch_geometric_temporal import MontevideoBusDatasetLoader


def load_dataset(dataset:str, name:str, gene_features:bool = False, model_str:str = None):
    """
    Load the dataset as discrete-time temporal networks in PyG.
    """
    if dataset=='ppi':
        out = load_ppi(name)
    elif dataset=='grn':
        out = load_grn(name, gene_features, model_str)

    return out['graphs']

from collections import defaultdict


def load_ppi(name):
    base_path = f"DPPIN/DPPIN-{name}"

    # ======================================================
    # 1. LOAD NODE FEATURES (AUTHOR MAPPING = SOURCE OF TRUTH)
    # ======================================================
    feat_path = f"{base_path}/Node_Features.txt"
    df_feat = pd.read_csv(feat_path, header=None)

    # columns:
    # 0 -> node_id
    # 1 -> protein name
    # 2.. -> features (T timestamp)

    node_ids = df_feat[0].astype(int).values
    protein_names = df_feat[1].astype(str).values

    protein_to_id = dict(zip(protein_names, node_ids))
    id_to_protein = dict(zip(node_ids, protein_names))

    num_nodes = len(node_ids)

    # dynamic features: [num_nodes, T]
    feat_values = torch.tensor(
        df_feat.iloc[:, 2:].values,
        dtype=torch.float
    )
    num_timesteps = feat_values.shape[1]

    # ======================================================
    # 2. LOAD EDGE LIST
    # ======================================================
    edge_path = f"{base_path}/Dynamic_PPIN.txt"
    df_edges = pd.read_csv(
        edge_path,
        header=None,
        names=["SRC", "DST", "T", "W"]
    )

    # forza i tipi (importantissimo)
    df_edges["SRC"] = df_edges["SRC"].astype(int)
    df_edges["DST"] = df_edges["DST"].astype(int)
    df_edges["T"]   = df_edges["T"].astype(int)
    df_edges["W"]   = df_edges["W"].astype(float)

    # ======================================================
    # 3. LOAD NODE LABELS (BINARY: coding vs non_coding)
    # ======================================================
    label_path = "DPPIN/Node_Labels.xlsx"
    df_labels = pd.read_excel(
        label_path,
        header=None,
        names=["PROTEIN", "LABEL"]
    )

    # -1 (missing)
    y = torch.full((num_nodes,), -1, dtype=torch.long)

    # coding
    coding_classes = {
        "ORF-V", "ORF-U", "ORF-DU",
        "ORF-DE", "ORF-M", "ORF"
    }

    # binary mapping
    label_to_id = {
        "non_coding": 0,
        "coding": 1
    }

    id_to_label = {0: "non_coding", 1: "coding"}

    # label assignment
    for _, row in df_labels.iterrows():
        protein = row["PROTEIN"]
        label = row["LABEL"]

        if pd.notna(label) and protein in protein_to_id:
            if str(label) in coding_classes:
                y[protein_to_id[protein]] = 1  # coding
            else:
                y[protein_to_id[protein]] = 0  # non_coding

    # ======================================================
    # 4. BUILD TEMPORAL SNAPSHOTS
    # ======================================================
    temporal_graphs = []

    for t in sorted(df_edges["T"].unique()):
        df_t = df_edges[df_edges["T"] == t]

        # edge_index: [2, E]
        edge_index = torch.tensor(
            df_t[["SRC", "DST"]].values.T,
            dtype=torch.long
        )

        # edge_attr: [E, 1]
        edge_attr = torch.tensor(
            df_t[["W"]].values,
            dtype=torch.float
        )

        # sanity check
        assert edge_index.size(1) == edge_attr.size(0), \
            f"Edge mismatch at t={t}"

        # features at time t → [num_nodes, 1]
        x_t = feat_values[:, t].unsqueeze(1)

        data = Data(
            edge_index=edge_index,
            edge_attr=edge_attr,
            x=x_t,
            y=y
        )
        data.timestamp = t

        temporal_graphs.append(data)

    # ======================================================
    # 5. RETURN
    # ======================================================
    return {
        "graphs": temporal_graphs,
        "num_nodes": num_nodes,
        "num_timesteps": num_timesteps,
        "protein_to_id": protein_to_id,
        "id_to_protein": id_to_protein,
        "label_to_id": label_to_id,
        "id_to_label": id_to_label,
    }

import pandas as pd
import torch
from torch_geometric.data import Data


import os
import re
import pandas as pd
import torch
from torch_geometric.data import Data


import os
import re
import pandas as pd
import torch
from torch_geometric.data import Data


def load_grn(
    name,
    gene_features=False,
    model_str=None
):
    """
    Load temporal GRN snapshots.

    Files:
      GRN/{name}.csv
      GRN/{name}_node.csv
      GRN/{name}_y_outdeg.csv
      GRN/{name}_y_pagerank.csv

    Optional:
      GRN/{name}_scgpt.pt
        shape: [num_snapshots, scgpt_dim]

      GRN/{name}_scfoundation.pt
        shape: [num_snapshots, num_matched_genes, scfoundation_dim]
        or already aligned:
        shape: [num_snapshots, num_nodes, scfoundation_dim]

      GRN/{name}_scfoundation_genes.csv
        column: gene_name or gene
        order must match axis 1 of GRN/{name}_scfoundation.pt
    """

    edge_path = f"GRN/{name}.csv"
    node_path = f"GRN/{name}_node.csv"
    y_outdeg_path = f"GRN/{name}_y_outdeg.csv"
    y_pagerank_path = f"GRN/{name}_y_pagerank.csv"
    scgpt_path = f"GRN/{name}_scgpt.pt"
    scfoundation_path = f"GRN/{name}_scfoundation.pt"
    scfoundation_genes_path = f"GRN/{name}_scfoundation_genes.csv"
    geneformer_path = f"GRN/{name}_geneformer.pt"
    geneformer_genes_path = f"GRN/{name}_geneformer_genes.csv"

    # ======================================================
    # 1. LOAD EDGE CSV
    # ======================================================
    df_edges = pd.read_csv(edge_path)

    required_cols = {"u", "i", "ts", "label", "feat"}
    missing = required_cols - set(df_edges.columns)
    if missing:
        raise ValueError(f"Missing required columns in {edge_path}: {missing}")

    df_edges = df_edges.rename(columns={
        "u": "SRC",
        "i": "DST",
        "ts": "T",
    })

    df_edges["SRC"] = df_edges["SRC"].astype(int)
    df_edges["DST"] = df_edges["DST"].astype(int)
    df_edges["T"] = df_edges["T"].astype(int)

    # ======================================================
    # 2. CHOOSE EDGE WEIGHT COLUMN
    # ======================================================
    feat_numeric = pd.to_numeric(df_edges["feat"], errors="coerce")
    label_numeric = pd.to_numeric(df_edges["label"], errors="coerce")

    if feat_numeric.notna().all():
        df_edges["W"] = feat_numeric.astype(float)
        weight_source = "feat"
    elif label_numeric.notna().all():
        df_edges["W"] = label_numeric.astype(float)
        weight_source = "label"
    else:
        raise ValueError(
            "Neither 'feat' nor 'label' can be fully interpreted as numeric edge weights."
        )

    print(f"[INFO] Using edge weights from column: {weight_source}")

    # ======================================================
    # 3. COMPUTE NUM NODES / TIMESTAMPS
    # ======================================================
    num_nodes = int(max(df_edges["SRC"].max(), df_edges["DST"].max()) + 1)
    timestamps = sorted(df_edges["T"].unique().tolist())

    # ======================================================
    # 4. LOAD NODE FEATURES
    # ======================================================
    node_feature_source = "random"
    x_by_t = {}
    node_feature_dim = 1

    if os.path.exists(node_path) and gene_features:
        df_node = pd.read_csv(node_path)
        df_node["node_id"] = df_node["node_id"].astype(int)

        if df_node["node_id"].duplicated().any():
            raise ValueError(f"Duplicate node_id values found in {node_path}")

        full_nodes = pd.DataFrame({"node_id": list(range(num_nodes))})
        df_node = full_nodes.merge(df_node, on="node_id", how="left")

        feature_pattern = re.compile(r"^t(\d+)_s(\d+)_.+$")
        parsed = []

        for col in df_node.columns:
            m = feature_pattern.match(col)
            if m:
                parsed.append((col, int(m.group(1)), int(m.group(2))))

        if len(parsed) > 0:
            parsed = sorted(parsed, key=lambda x: (x[1], x[2]))
            feature_stats = sorted(set(s for _, _, s in parsed))
            node_feature_dim = len(feature_stats)

            for t in timestamps:
                cols_t = [col for col, tt, _ in parsed if tt == t]

                if len(cols_t) == 0:
                    x_t = torch.zeros((num_nodes, node_feature_dim), dtype=torch.float)
                else:
                    cols_t = sorted(
                        cols_t,
                        key=lambda c: int(feature_pattern.match(c).group(2))
                    )
                    vals = (
                        df_node[cols_t]
                        .apply(pd.to_numeric, errors="coerce")
                        .fillna(0.0)
                        .values
                    )
                    x_t = torch.tensor(vals, dtype=torch.float)

                x_by_t[int(t)] = x_t

            node_feature_source = "time_varying_node_csv"
            print(f"[INFO] Using time-varying node features from: {node_path}")
            print(f"[INFO] Node feature dim per snapshot: {node_feature_dim}")

        else:
            static_feature_cols = [
                c for c in df_node.columns
                if c not in {"node_id", "gene"}
            ]

            if len(static_feature_cols) > 0:
                vals = (
                    df_node[static_feature_cols]
                    .apply(pd.to_numeric, errors="coerce")
                    .fillna(0.0)
                    .values
                )
                x_static = torch.tensor(vals, dtype=torch.float)
                node_feature_dim = x_static.shape[1]

                for t in timestamps:
                    x_by_t[int(t)] = x_static

                node_feature_source = "static_node_csv"
                print(f"[INFO] Using static node features from: {node_path}")

    if len(x_by_t) == 0:
        x_random = torch.randn((num_nodes, 5), dtype=torch.float)
        for t in timestamps:
            x_by_t[int(t)] = x_random
        node_feature_source = "random"
        node_feature_dim = 5
        print("[WARN] No node feature file found; using random node features.")

    # ======================================================
    # 5. LOAD FUTURE TARGETS
    # ======================================================
    def load_target_csv(path, target_name):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing target file for {target_name}: {path}")

        df_y = pd.read_csv(path)

        if "node_id" not in df_y.columns:
            raise ValueError(f"Missing 'node_id' column in {path}")

        df_y["node_id"] = df_y["node_id"].astype(int)

        full_nodes = pd.DataFrame({"node_id": list(range(num_nodes))})
        df_y = full_nodes.merge(df_y, on="node_id", how="left")

        y_dict = {}

        for t in timestamps:
            col = f"t{int(t):03d}"
            if col not in df_y.columns:
                raise ValueError(f"Missing target column '{col}' in {path}")

            vals = pd.to_numeric(df_y[col], errors="coerce").fillna(0.0).values
            y_dict[int(t)] = torch.tensor(vals, dtype=torch.float)

        return y_dict

    y_outdeg_by_t = load_target_csv(y_outdeg_path, "y_outdeg")
    y_pagerank_by_t = load_target_csv(y_pagerank_path, "y_pagerank")

    print(f"[INFO] Loaded future out-degree targets from: {y_outdeg_path}")
    print(f"[INFO] Loaded future pagerank targets from: {y_pagerank_path}")

    # ======================================================
    # 6. LOAD scGPT BIN EMBEDDINGS
    # ======================================================
    scgpt_by_t = {}
    scgpt_dim = None

    if model_str == 'scgpt' :
        if not os.path.exists(scgpt_path):
            raise FileNotFoundError(f"Missing scGPT tensor: {scgpt_path}")

        scgpt_tensor = torch.load(scgpt_path, map_location="cpu")

        if not isinstance(scgpt_tensor, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor in {scgpt_path}")

        if scgpt_tensor.ndim != 2:
            raise ValueError(
                f"Expected scGPT tensor shape [T, D], got {tuple(scgpt_tensor.shape)}"
            )

        if scgpt_tensor.shape[0] != len(timestamps):
            raise ValueError(
                f"scGPT T mismatch: got {scgpt_tensor.shape[0]}, expected {len(timestamps)}"
            )

        scgpt_dim = int(scgpt_tensor.shape[1])

        for idx, t in enumerate(timestamps):
            scgpt_by_t[int(t)] = scgpt_tensor[idx].float()

        print(f"[INFO] Loaded scGPT embeddings from: {scgpt_path}")
        print(f"[INFO] scGPT dim: {scgpt_dim}")

    # ======================================================
    # 6b. LOAD scFOUNDATION GENE EMBEDDINGS
    # ======================================================
    scfoundation_by_t = {}
    scfoundation_dim = None

    if model_str == 'scfoundation':
        if not os.path.exists(scfoundation_path):
            raise FileNotFoundError(f"Missing scFoundation tensor: {scfoundation_path}")

        scfoundation_tensor = torch.load(scfoundation_path, map_location="cpu")

        if not isinstance(scfoundation_tensor, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor in {scfoundation_path}")

        if scfoundation_tensor.ndim != 3:
            raise ValueError(
                f"Expected scFoundation tensor shape [T, G, D], got {tuple(scfoundation_tensor.shape)}"
            )

        if scfoundation_tensor.shape[0] != len(timestamps):
            raise ValueError(
                f"scFoundation T mismatch: got {scfoundation_tensor.shape[0]}, expected {len(timestamps)}"
            )

        scfoundation_dim = int(scfoundation_tensor.shape[2])

        if scfoundation_tensor.shape[1] == num_nodes:
            for idx, t in enumerate(timestamps):
                scfoundation_by_t[int(t)] = scfoundation_tensor[idx].float()

            print(f"[INFO] Loaded aligned scFoundation embeddings from: {scfoundation_path}")
            print(f"[INFO] scFoundation dim: {scfoundation_dim}")

        else:
            if not os.path.exists(scfoundation_genes_path):
                raise FileNotFoundError(
                    f"Partial scFoundation tensor requires gene list: {scfoundation_genes_path}"
                )

            if not os.path.exists(node_path):
                raise FileNotFoundError(
                    f"Partial scFoundation tensor requires node mapping: {node_path}"
                )

            df_scf_genes = pd.read_csv(scfoundation_genes_path)

            if "gene_name" in df_scf_genes.columns:
                scf_gene_col = "gene_name"
            elif "gene" in df_scf_genes.columns:
                scf_gene_col = "gene"
            else:
                raise ValueError(
                    f"{scfoundation_genes_path} must contain 'gene_name' or 'gene'"
                )

            scf_genes = df_scf_genes[scf_gene_col].astype(str).tolist()

            if len(scf_genes) != scfoundation_tensor.shape[1]:
                raise ValueError(
                    f"Gene list length mismatch: CSV has {len(scf_genes)}, "
                    f"tensor has {scfoundation_tensor.shape[1]}"
                )

            df_node_map = pd.read_csv(node_path, usecols=["node_id", "gene"])
            df_node_map["node_id"] = df_node_map["node_id"].astype(int)
            df_node_map["gene"] = df_node_map["gene"].astype(str)

            if df_node_map["node_id"].duplicated().any():
                raise ValueError(f"Duplicate node_id values found in {node_path}")

            gene_to_node = dict(zip(df_node_map["gene"], df_node_map["node_id"]))

            node_genes = set(df_node_map["gene"])
            scf_gene_set = set(scf_genes)

            missing_node_genes = sorted(node_genes - scf_gene_set)
            extra_scf_genes = sorted(scf_gene_set - node_genes)

            print(f"[INFO] Genes in GRN node file: {len(node_genes)}")
            print(f"[INFO] Genes in scFoundation gene list: {len(scf_gene_set)}")
            print(f"[INFO] GRN genes without scFoundation embedding: {len(missing_node_genes)}")
            print(f"[INFO] scFoundation genes not present in GRN nodes: {len(extra_scf_genes)}")
            print(f"[INFO] First missing GRN genes: {missing_node_genes[:20]}")

            matched_pairs = []

            for scf_idx, gene in enumerate(scf_genes):
                if gene in gene_to_node:
                    node_id = gene_to_node[gene]
                    if 0 <= node_id < num_nodes:
                        matched_pairs.append((scf_idx, node_id))

            if len(matched_pairs) == 0:
                raise ValueError("No scFoundation genes aligned to GRN node IDs.")

            matched_scf_idx = torch.tensor([p[0] for p in matched_pairs], dtype=torch.long)
            matched_node_idx = torch.tensor([p[1] for p in matched_pairs], dtype=torch.long)

            for idx, t in enumerate(timestamps):
                full_emb = torch.zeros((num_nodes, scfoundation_dim), dtype=torch.float)
                full_emb[matched_node_idx] = scfoundation_tensor[idx, matched_scf_idx].float()
                scfoundation_by_t[int(t)] = full_emb

            print(f"[INFO] Loaded partial scFoundation embeddings from: {scfoundation_path}")
            print(f"[INFO] Loaded scFoundation gene list from: {scfoundation_genes_path}")
            print(f"[INFO] Matched scFoundation genes to nodes: {len(matched_pairs)} / {num_nodes}")
            print(f"[INFO] Missing node embeddings filled with zeros: {num_nodes - len(matched_pairs)}")
            print(f"[INFO] scFoundation dim: {scfoundation_dim}")

    # ======================================================
    # 6c. LOAD GENEFORMER GENE EMBEDDINGS
    # ======================================================
    geneformer_by_t = {}
    geneformer_dim = None

    if model_str == 'geneformer':
        if not os.path.exists(geneformer_path):
            raise FileNotFoundError(
                f"Missing Geneformer tensor: {geneformer_path}"
            )

        geneformer_tensor = torch.load(
            geneformer_path,
            map_location="cpu"
        )

        if not isinstance(geneformer_tensor, torch.Tensor):
            raise TypeError(
                f"Expected torch.Tensor in {geneformer_path}"
            )

        if geneformer_tensor.ndim != 3:
            raise ValueError(
                f"Expected Geneformer tensor shape [T, G, D], "
                f"got {tuple(geneformer_tensor.shape)}"
            )

        if geneformer_tensor.shape[0] != len(timestamps):
            raise ValueError(
                f"Geneformer T mismatch: got {geneformer_tensor.shape[0]}, "
                f"expected {len(timestamps)}"
            )

        geneformer_dim = int(geneformer_tensor.shape[2])

        # --------------------------------------------------
        # Case 1: embeddings already aligned to all GRN nodes
        # --------------------------------------------------
        if geneformer_tensor.shape[1] == num_nodes:
            for idx, t in enumerate(timestamps):
                geneformer_by_t[int(t)] = (
                    geneformer_tensor[idx].float()
                )

            print(
                f"[INFO] Loaded aligned Geneformer embeddings from: "
                f"{geneformer_path}"
            )
            print(f"[INFO] Geneformer dim: {geneformer_dim}")

        # --------------------------------------------------
        # Case 2: Geneformer contains only a subset of genes
        # --------------------------------------------------
        else:
            if not os.path.exists(geneformer_genes_path):
                raise FileNotFoundError(
                    f"Partial Geneformer tensor requires gene list: "
                    f"{geneformer_genes_path}"
                )

            if not os.path.exists(node_path):
                raise FileNotFoundError(
                    f"Partial Geneformer tensor requires node mapping: "
                    f"{node_path}"
                )

            # ----------------------------------------------
            # Load Geneformer gene list
            # ----------------------------------------------
            df_gf_genes = pd.read_csv(geneformer_genes_path)

            if "gene_name" in df_gf_genes.columns:
                gf_gene_col = "gene_name"
            elif "gene" in df_gf_genes.columns:
                gf_gene_col = "gene"
            elif "ensembl_id" in df_gf_genes.columns:
                gf_gene_col = "ensembl_id"
            else:
                raise ValueError(
                    f"{geneformer_genes_path} must contain one of: "
                    f"'gene_name', 'gene', 'ensembl_id'"
                )

            gf_genes = (
                df_gf_genes[gf_gene_col]
                .astype(str)
                .tolist()
            )

            if len(gf_genes) != geneformer_tensor.shape[1]:
                raise ValueError(
                    f"Gene list length mismatch: CSV has {len(gf_genes)}, "
                    f"tensor has {geneformer_tensor.shape[1]}"
                )

            # ----------------------------------------------
            # Load GRN node mapping
            # ----------------------------------------------
            df_node_map = pd.read_csv(
                node_path,
                usecols=["node_id", "gene"]
            )

            df_node_map["node_id"] = (
                df_node_map["node_id"].astype(int)
            )

            df_node_map["gene"] = (
                df_node_map["gene"].astype(str)
            )

            if df_node_map["node_id"].duplicated().any():
                raise ValueError(
                    f"Duplicate node_id values found in {node_path}"
                )

            gene_to_node = dict(
                zip(
                    df_node_map["gene"],
                    df_node_map["node_id"]
                )
            )

            # ----------------------------------------------
            # Compare gene sets
            # ----------------------------------------------
            node_genes = set(df_node_map["gene"])
            gf_gene_set = set(gf_genes)

            missing_node_genes = sorted(
                node_genes - gf_gene_set
            )

            extra_gf_genes = sorted(
                gf_gene_set - node_genes
            )

            print(
                f"[INFO] Genes in GRN node file: "
                f"{len(node_genes)}"
            )
            print(
                f"[INFO] Genes in Geneformer gene list: "
                f"{len(gf_gene_set)}"
            )
            print(
                f"[INFO] GRN genes without Geneformer embedding: "
                f"{len(missing_node_genes)}"
            )
            print(
                f"[INFO] Geneformer genes not present in GRN nodes: "
                f"{len(extra_gf_genes)}"
            )
            print(
                f"[INFO] First missing GRN genes: "
                f"{missing_node_genes[:20]}"
            )

            # ----------------------------------------------
            # Align Geneformer rows -> GRN node IDs
            # ----------------------------------------------
            matched_pairs = []

            for gf_idx, gene in enumerate(gf_genes):
                if gene in gene_to_node:
                    node_id = gene_to_node[gene]

                    if 0 <= node_id < num_nodes:
                        matched_pairs.append(
                            (gf_idx, node_id)
                        )

            if len(matched_pairs) == 0:
                raise ValueError(
                    "No Geneformer genes aligned to GRN node IDs. "
                    "Check whether geneformer_genes.csv contains "
                    "Ensembl IDs while the GRN node file contains "
                    "gene symbols."
                )

            matched_gf_idx = torch.tensor(
                [p[0] for p in matched_pairs],
                dtype=torch.long
            )

            matched_node_idx = torch.tensor(
                [p[1] for p in matched_pairs],
                dtype=torch.long
            )

            # ----------------------------------------------
            # Build full [num_nodes, D] matrices
            # ----------------------------------------------
            for idx, t in enumerate(timestamps):
                full_emb = torch.zeros(
                    (num_nodes, geneformer_dim),
                    dtype=torch.float
                )

                full_emb[matched_node_idx] = (
                    geneformer_tensor[
                        idx,
                        matched_gf_idx
                    ].float()
                )

                geneformer_by_t[int(t)] = full_emb

            print(
                f"[INFO] Loaded partial Geneformer embeddings from: "
                f"{geneformer_path}"
            )
            print(
                f"[INFO] Loaded Geneformer gene list from: "
                f"{geneformer_genes_path}"
            )
            print(
                f"[INFO] Matched Geneformer genes to nodes: "
                f"{len(matched_pairs)} / {num_nodes}"
            )
            print(
                f"[INFO] Missing node embeddings filled with zeros: "
                f"{num_nodes - len(matched_pairs)}"
            )
            print(
                f"[INFO] Geneformer dim: {geneformer_dim}"
            )

    # ======================================================
    # 7. BUILD TEMPORAL SNAPSHOTS
    # ======================================================
    temporal_graphs = []

    for t in timestamps:
        df_t = df_edges[df_edges["T"] == t]

        edge_index = torch.tensor(
            df_t[["SRC", "DST"]].values.T,
            dtype=torch.long,
        )

        edge_attr = torch.tensor(
            df_t[["W"]].values,
            dtype=torch.float,
        )

        data = Data(
            edge_index=edge_index,
            edge_attr=edge_attr,
            x=x_by_t[int(t)],
            y_outdeg=y_outdeg_by_t[int(t)],
            y_pagerank=y_pagerank_by_t[int(t)],
        )

        if model_str == 'scgpt':
            data.scgpt_bin_emb = scgpt_by_t[int(t)]

        if model_str == 'scfoundation':
            data.scfoundation_gene_emb = scfoundation_by_t[int(t)]

        if model_str == 'geneformer':
            data.geneformer_gene_emb = geneformer_by_t[int(t)]

        data.timestamp = int(t)
        temporal_graphs.append(data)

    # ======================================================
    # 8. RETURN
    # ======================================================
    out = {
        "graphs": temporal_graphs,
        "num_nodes": num_nodes,
        "num_timesteps": len(temporal_graphs),
        "weight_source": weight_source,
        "node_feature_source": node_feature_source,
        "node_feature_dim": node_feature_dim,
    }

    if model_str == 'scgpt':
        out["scgpt_dim"] = scgpt_dim

    if model_str == 'scfoundation':
        out["scfoundation_dim"] = scfoundation_dim
    
    if model_str == 'geneformer':
        out['geneformer_dim'] = geneformer_dim

    return out