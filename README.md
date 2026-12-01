
# TGCell: Temporal Graph Learning for Modeling Cellular Dynamics

This repository contains the implementation and experimental code for **TGCell: Temporal Graph Learning for Modeling Cellular Dynamics**, currently under review.

TGCell models cellular dynamics through evolving gene regulatory networks (GRNs) inferred from single-cell transcriptomic data. The framework combines graph-based message passing with temporal modeling to forecast regulatory interactions, gene-expression changes, and future gene centrality.

![TGCell framework overview](tgcell-pipeline.png)

## 1. Download the datasets

To reproduce the results reported in the paper, first download the temporal GRN datasets and the precomputed cell/gene embeddings from:

**[TGCell datasets on Hugging Face](https://huggingface.co/datasets/manuel-dileo/temporal-grn/)**

Extract the downloaded archive into a directory named `GRN` at the repository root, preserving the dataset files and their directory structure.

The repository uses four developmental datasets:

- **Gastrulation:** mouse embryonic development.
- **Pancreas:** mouse pancreatic endocrine differentiation.
- **Gut:** human fetal intestinal development.
- **Lung:** human fetal lung development.

## 2. Installation

We recommend using [Conda](https://docs.conda.io/) to create a dedicated environment with the dependencies required to reproduce the experiments.

Clone the repository and navigate to its directory:

```bash
git clone [<repository-url>](https://github.com/manuel-dileo/tgcell.git)
cd tgcell
```

Create and activate the environment:

```bash
    # Create and activate the Conda environment
    conda env create -f environment.yml
    conda activate tgcell_env

    # Install PyTorch 2.5.1 with CUDA 12.1
    pip install torch==2.5.1 \
        --index-url https://download.pytorch.org/whl/cu121

    # Install PyTorch Geometric extensions
    pip install torch-scatter torch-sparse torch-cluster \
        torch-spline-conv \
        -f https://data.pyg.org/whl/torch-2.5.0+cu121.html

    # Install PyTorch Geometric
    pip install torch-geometric==2.5.0

    # Install PyTorch Geometric Temporal
    pip install torch-geometric-temporal==0.54.0
```

The `environment.yml` file specifies the dependencies used in our experimental setup.

## 3. Reproduce the results

The repository provides separate training scripts for the three forecasting tasks considered in the paper.

The examples below illustrate how to run experiments using different models and developmental datasets. Modify the `name` and `model` variables to select the desired configuration.

### 3.1. Regulatory interaction forecasting (link prediction)

To reproduce the link prediction experiments, run:

```bash
name="gut"
model="tgcell"

python train_lp.py \
    --model $model \
    --dataset grn \
    --name $name \
    --ns active
```

### 3.2. Gene-expression forecasting

To reproduce future gene-expression prediction experiments, run:

```bash
name="gastrulation-human"
model="tgcell"

python train_gene.py \
    --model $model \
    --dataset grn \
    --name $name \
    --gene_features
```

### 3.3. Future gene centrality forecasting

To reproduce future out-degree centrality prediction experiments, run:

```bash
name="gut"
model="tgcell"

python train_future_node_centrality.py \
    --dataset grn \
    --name $name \
    --target outdeg \
    --model $model
```

## 4. Implementation details

Our framework is implemented using [PyTorch Geometric (PyG)](https://pyg.org/). For temporal graph learning baselines, we use implementations from [PyTorch Geometric Temporal](https://pytorch-geometric-temporal.readthedocs.io/en/latest/).

The following table summarizes the training hyperparameters used in our experiments:

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.01 |
| Weight decay | 5e-3 |
| Maximum epochs | 1000 |
| Embedding dimension | 32 |



## 5. Custom datasets

TGCell can also be applied to custom single-cell transcriptomic datasets. We provide `grn-inference.py`, a general-purpose pipeline for constructing temporal gene regulatory networks (GRNs) from `.h5ad` files.

### 5.1. Constructing temporal GRNs

The pipeline performs four steps:

1. **Pseudotime inference:** Order cells along a developmental trajectory using Scanpy's Diffusion Pseudotime (DPT), or use an existing pseudotime annotation.
2. **Temporal discretization:** Divide the trajectory into successive pseudotime bins (10 snapshots by default).
3. **GRN inference:** Infer a regulatory network for each snapshot using GRNBoost2, the network-inference component of SCENIC.
4. **Feature extraction:** Aggregate gene-expression measurements within each snapshot and export temporal edge lists and time-aware node features.

For example, to construct a temporal GRN from `custom.h5ad`, using an existing pseudotime annotation:

```bash
python grn-inference.py \
    --input custom.h5ad \
    --output GRN/custom \
    --tf-list transcription_factors.txt \
    --pseudotime-key dpt_pseudotime \
    --n-snapshots 10
```

If pseudotime is not available, it can be inferred by specifying a biologically meaningful root population:

```bash
python grn-inference.py \
    --input custom.h5ad \
    --output GRN/custom \
    --tf-list transcription_factors.txt \
    --root-obs-key cell_type \
    --root-obs-value Progenitor \
    --n-snapshots 10
```

The transcription factor list must contain one gene identifier per line, matching the gene identifiers in the `.h5ad` file.

The script generates two main files:

- `temporal_edges.csv`: Directed regulatory interactions inferred at each snapshot.
- `temporal_node_features.csv`: Gene-expression features aggregated at each snapshot.

Additional metadata and cell-to-snapshot assignments are also saved.

### 5.2. Computing gene centrality

For experiments involving future gene centrality prediction, use the provided `grn_centrality.py` script to compute node-level centrality measures from the inferred temporal networks.

In particular, out-degree centrality corresponds to the number of outgoing regulatory interactions associated with each gene at a given snapshot.

### 5.3. Registering a custom dataset

Once the temporal GRN and node features have been generated:

1. Convert the generated CSV files to the input format expected by the TGCell dataset loader, if necessary.
2. Add `custom` to the available dataset names in the dataset-loading configuration.
3. Configure the temporal train/validation/test split boundaries.

TGCell follows a sequential evaluation protocol with live model updates, allowing the model to incorporate newly observed snapshots as the temporal sequence progresses.

### 5.4. Training TGCell

After registering the custom dataset, the same training scripts described in Section 3 can be used by specifying `--name custom`.

**Regulatory interaction forecasting:**

```bash
python train_lp.py \
    --model tgcell \
    --dataset grn \
    --name custom \
    --ns active
```

**Gene-expression forecasting:**

```bash
python train_gene.py \
    --model tgcell \
    --dataset grn \
    --name custom \
    --gene_features
```

**Future gene centrality forecasting:**

```bash
python train_future_node_centrality.py \
    --dataset grn \
    --name custom \
    --target outdeg \
    --model tgcell
```

**Note:** The inference pipeline is intended as a general-purpose starting point for applying TGCell to new developmental datasets. It does not necessarily reproduce the dataset-specific preprocessing procedures used in the paper. For exact reproduction of the published experiments, use the preprocessed datasets provided in this repository.

For any further information or collaboration on using TGCell on your single-cell data, please do not hesitate to drop a line to manuel dot dileo at fht dot org
