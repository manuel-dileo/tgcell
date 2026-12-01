import os
import pandas as pd
import numpy as np
import networkx as nx


def compute_and_save_future_node_targets(name, fill_last_with=0.0):
    """
    Compute future node regression targets for a temporal GRN and save them to CSV.

    Input
    -----
    GRN/{name}.csv
        required columns: u,i,ts,label,feat

    Output
    ------
    GRN/{name}_y_outdeg.csv
    GRN/{name}_y_pagerank.csv

    Format of each output CSV
    -------------------------
    node_id,t000,t001,t002,...

    where:
        value at column t_k = centrality computed on snapshot k+1
        i.e. target for snapshot k is the next snapshot centrality

    Notes
    -----
    - Out-degree centrality is computed with NetworkX on a DiGraph:
          out_degree_centrality(G)
    - PageRank centrality is computed as:
          pagerank(G, alpha=0.85, personalization=None, max_iter=100, tol=1e-06, nstart=None, weight='weight', dangling=None)
    - The last snapshot has no next snapshot, so it is filled with fill_last_with.
    """

    edge_path = f"GRN/{name}.csv"
    if not os.path.exists(edge_path):
        raise FileNotFoundError(f"Edge file not found: {edge_path}")

    df_edges = pd.read_csv(edge_path)

    required_cols = {"u", "i", "ts", "label", "feat"}
    missing = required_cols - set(df_edges.columns)
    if missing:
        raise ValueError(f"Missing required columns in {edge_path}: {missing}")

    df_edges = df_edges.copy()
    df_edges["u"] = df_edges["u"].astype(int)
    df_edges["i"] = df_edges["i"].astype(int)
    df_edges["ts"] = df_edges["ts"].astype(int)

    num_nodes = int(max(df_edges["u"].max(), df_edges["i"].max()) + 1)
    timestamps = sorted(df_edges["ts"].unique().tolist())

    # Store centralities computed on each actual snapshot t
    outdeg_by_t = {}
    pagerank_by_t = {}

    for t in timestamps:
        df_t = df_edges[df_edges["ts"] == t]

        G = nx.DiGraph()
        G.add_nodes_from(range(num_nodes))
        G.add_edges_from(df_t[["u", "i"]].itertuples(index=False, name=None))

        # 1) out-degree centrality
        outdeg_dict = nx.out_degree_centrality(G)

        # 2) betweenness centrality
        pagerank_dict = nx.pagerank(G)

        outdeg_vec = np.array([outdeg_dict[n] for n in range(num_nodes)], dtype=float)
        pagerank_vec = np.array([pagerank_dict[n] for n in range(num_nodes)], dtype=float)

        outdeg_by_t[int(t)] = outdeg_vec
        pagerank_by_t[int(t)] = pagerank_vec

    # Shift targets so snapshot t gets values from snapshot t+1
    outdeg_target = {"node_id": np.arange(num_nodes, dtype=int)}
    pagerank_target = {"node_id": np.arange(num_nodes, dtype=int)}

    for idx, t in enumerate(timestamps):
        col = f"t{int(t):03d}"

        if idx < len(timestamps) - 1:
            t_next = timestamps[idx + 1]
            outdeg_target[col] = outdeg_by_t[int(t_next)]
            pagerank_target[col] = pagerank_by_t[int(t_next)]
        else:
            outdeg_target[col] = np.full(num_nodes, fill_last_with, dtype=float)
            pagerank_target[col] = np.full(num_nodes, fill_last_with, dtype=float)

    df_outdeg = pd.DataFrame(outdeg_target)
    df_pagerank = pd.DataFrame(pagerank_target)

    outdeg_path = f"GRN/{name}_y_outdeg.csv"
    pagerank_path = f"GRN/{name}_y_pagerank.csv"

    df_outdeg.to_csv(outdeg_path, index=False)
    df_pagerank.to_csv(pagerank_path, index=False)

    print(f"[INFO] Saved future out-degree targets to: {outdeg_path}")
    print(f"[INFO] Saved future pagerank targets to: {pagerank_path}")
    print(f"[INFO] num_nodes={num_nodes}, num_timesteps={len(timestamps)}")


if __name__ == "__main__":
    compute_and_save_future_node_targets("spatial_c034normal")