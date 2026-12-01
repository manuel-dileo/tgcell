import argparse
import torch
import random
import numpy as np
import warnings
from train_models_gene import train_dygformer_future_delta_ranking, train_graphevodiff_future_delta_ranking, train_graphgps_future_delta_ranking, train_tgcell_future_delta_ranking, train_stconv_future_delta_ranking, train_a3tgcn_future_delta_ranking, train_fm_future_delta_ranking, train_tgnn_mem_future_delta_ranking, train_roland_future_delta_ranking, train_evolvegcn_future_delta_ranking, train_tgcellcheb_future_delta_ranking, train_gnca_future_delta_ranking, train_linear_future_delta_ranking
from models_gene import save_trained_model_node

import json
import os

def save_results(results, model_str, dataset_str, dataset_name, result_type, topology='true', L=None):
    if topology == 'true':
        os.makedirs("logs-gene", exist_ok=True)
        if L is None:
            filename = f"logs-gene/gene_{result_type}_{model_str}_{dataset_str}_{dataset_name}.json"
        else:
            filename = f"logs-gene/gene_L{L}_{result_type}_{model_str}_{dataset_str}_{dataset_name}.json"

    else:
        os.makedirs("logs-gene-perturb", exist_ok=True)
        filename = f"logs-gene-perturb/gene_{topology}_{result_type}_{model_str}_{dataset_str}_{dataset_name}.json"

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

import time

def synchronize_device(device):
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def start_timer(device):
    synchronize_device(device)
    return time.perf_counter()


def stop_timer(start, device):
    synchronize_device(device)
    return time.perf_counter() - start


def main():
    warnings.filterwarnings("ignore")
    
    # Create the argument parser
    parser = argparse.ArgumentParser(description='Process some parameters.')

    # Add --dataset argument with choices
    parser.add_argument('--dataset', type=str, choices=['ppi','grn'], required=True)
    parser.add_argument('--name', type=str, required=True)

    # Add --model argument with choices
    parser.add_argument('--model', type=str, choices=['diffusion','geneformer_dcrnn','highpass','highlowpass','geneformer','dygformer','graphgps','tgcell','stconv','evolvegcn', 'tgcellcheb',\
                                                        'linear','roland','chebnet','gcn', 'mlp', 'gat', \
                                                        'tgnnmem','scgpt','scfoundation','atgcn', \
                                                        'graphevodiff_full', 'graphevodiff_selective',\
                                                        'graphevodiff_lowrank', 'graphevodiff_selective_delta', \
                                                        'graphevodiff_lowrank_delta', 'graphevodiff_full_delta'
                                                    ], 
                                                    required=True,
                        help='Choose the model from: [evolvegcn, gcrngru, roland, gcn, gat, chebnet, tgnnmem]')

    parser.add_argument('--seed', type=int, help='Random seed', default=1234)

    parser.add_argument(
        "--L",
        type=int,
        default=None,
        help=(
            "Temporal window for TGCell. "
            "1 = current snapshot only; "
            "3 = current + previous 2; "
            "None = full history."
        ),
    )

    parser.add_argument(
        "--topology",
        type=str,
        default="true",
        choices=["true", "random", "degree_preserving"],
    )

    parser.add_argument(
        '--gene_features',
        action='store_true',
        help='If set, use gene expression statistics as node features'
    )

    # Parse the arguments
    args = parser.parse_args()

    seed = args.seed
    #device = torch.device('cuda')
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.empty_cache()

    model_str = args.model
    dataset_str = args.dataset
    dataset_name = args.name
    use_gene_features = args.gene_features
    topology = args.topology

    # Print out the chosen options
    print(f"Model to train: {args.model}")
    print(f"Dataset: {args.dataset} - {args.name}")

    training_start = start_timer(device)
    if model_str == 'evolvegcn':
        model, auprc = train_evolvegcn_future_delta_ranking(model_str, dataset_str, dataset_name, use_gene_features, topology=topology, device=device)
    elif model_str == 'roland': #no topology shuffle option
        model, auprc = train_roland_future_delta_ranking(model_str, dataset_str, dataset_name, use_gene_features, device=device)
    elif model_str == 'diffusion' or model_str == 'chebnet' or model_str == 'gcn' or model_str == 'gat' or model_str == 'highpass' or model_str == 'highlowpass':
        model, auprc = train_gnca_future_delta_ranking(model_str, dataset_str, dataset_name, use_gene_features, topology=topology, device=device)
    elif model_str == 'tgnnmem': #no topology shuffle
        model, auprc = train_tgnn_mem_future_delta_ranking(model_str, dataset_str, dataset_name, use_gene_features, device=device)
    elif model_str == 'linear' or model_str == 'mlp':
        model, auprc = train_linear_future_delta_ranking(model_str, dataset_str, dataset_name, use_gene_features, topology=topology, device=device)
    elif model_str == 'scgpt' or model_str == 'scfoundation' or model_str == 'geneformer' or model_str == 'geneformer_dcrnn':
        model, auprc = train_fm_future_delta_ranking(model_str, dataset_str, dataset_name, use_gene_features, topology=topology, device=device)
    elif model_str == 'atgcn':
        model, auprc = train_a3tgcn_future_delta_ranking(model_str, dataset_str, dataset_name, use_gene_features, topology=topology, device=device)
    elif model_str == 'stconv': #no topology shuffle
        model, auprc = train_stconv_future_delta_ranking(model_str, dataset_str, dataset_name, use_gene_features, device=device)
    elif model_str == 'tgcell':
        model, auprc = train_tgcell_future_delta_ranking(model_str, dataset_str, dataset_name, use_gene_features, topology=topology, L=args.L, device=device)
    elif model_str == 'tgcellcheb':
        model, auprc = train_tgcellcheb_future_delta_ranking(model_str, dataset_str, dataset_name, use_gene_features, topology=topology, device=device)
    elif model_str == 'graphgps':
        model, auprc = train_graphgps_future_delta_ranking(model_str, dataset_str, dataset_name, use_gene_features, topology=topology, device=device)
    elif model_str == 'dygformer':
        model, auprc = train_dygformer_future_delta_ranking(model_str, dataset_str, dataset_name, use_gene_features, topology=topology, device=device)
    elif "graphevodiff" in model_str:
        model, auprc = train_graphevodiff_future_delta_ranking(model_str, dataset_str, dataset_name, use_gene_features, topology=topology, device=device)

    training_seconds = stop_timer(training_start, device)

    print(f"Training time: {training_seconds:.2f} seconds")
    print(f"Training time: {training_seconds / 60:.2f} minutes")
    print(f"Training time: {training_seconds / 3600:.3f} hours")

    print(f"Saving results in logs-node/gene_{model_str}_{dataset_str}_{dataset_name}.txt")

    print(f"Saving {model} as trained_models/gene_{model_str}_{dataset_str}_{dataset_name}.pt")
    if topology == 'true':
        save_trained_model_node(model, model_str, dataset_str, dataset_name)
    save_results(auprc, model_str, dataset_str, dataset_name, "regr", topology, args.L)
    
    print('Done')
    
if __name__ == '__main__':
    main()