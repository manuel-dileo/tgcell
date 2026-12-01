from __future__ import annotations
import torch
import torch.nn.functional as F
from torch.nn import BCEWithLogitsLoss, GRUCell, CrossEntropyLoss
from torch_geometric.data import Data

import torch_geometric.transforms as T
from torch_geometric.nn import GCNConv,SAGEConv,GATv2Conv, GINConv, Linear, GraphConv, ChebConv

import torch
import numpy as np

from torch_geometric_temporal.nn.recurrent import GConvGRU,  EvolveGCNH, EvolveGCNO, A3TGCN2, DCRNN
from torch_geometric_temporal.nn.attention import STConv
import torch.nn as nn

from collections import defaultdict

dataset_dim = {
    'ppi':{
        'input_dim': 1,
        'hidden_dim': 128,
        'output_dim': 1,
    },
    'grn':{
        'input_dim': 5,
        'hidden_dim': 32,
        'output_dim': 1 
    }
}

SCGPT_DIM = 512
SCFOUNDATION_DIM = 512
GENEFORMER_DIM = 768

GRAPHEVODIFF_CONFIGS = {
    "graphevodiff_full": {
        "adaptation_strategy": "full",
        "evolution_rule": "carry",
    },
    "graphevodiff_selective": {
        "adaptation_strategy": "selective",
        "evolution_rule": "carry",
    },
    "graphevodiff_lowrank": {
        "adaptation_strategy": "low_rank",
        "evolution_rule": "carry",
    },
    "graphevodiff_selective_delta": {
        "adaptation_strategy": "selective",
        "evolution_rule": "delta_momentum",
    },
    "graphevodiff_lowrank_delta": {
        "adaptation_strategy": "low_rank",
        "evolution_rule": "delta_momentum",
    },
    "graphevodiff_full_delta": {
        "adaptation_strategy": "full",
        "evolution_rule": "delta_momentum",
    },
}

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    print(f"Total parameters:     {total:,} ({total / 1e6:.3f}M)")
    print(f"Trainable parameters: {trainable:,} ({trainable / 1e6:.3f}M)")
    return total, trainable


def load_model_node(model_str, dataset, num_nodes=None):
    emb = None
    if model_str == 'evolvegcn':
        model = NodeEvolveGCN(input_dim = dataset_dim[dataset]['input_dim'], hidden_dim=dataset_dim[dataset]['hidden_dim'], output_dim=dataset_dim[dataset]['output_dim'])
    elif model_str == 'tgcellcheb':
        model = NodeTGCellCheb(input_dim = dataset_dim[dataset]['input_dim'], hidden_dim=dataset_dim[dataset]['hidden_dim'], output_dim=dataset_dim[dataset]['output_dim'])
    elif model_str == 'gcn' or model_str == 'chebnet' or model_str == 'gat' or model_str=='highpass' or model_str=='highlowpass' or model_str=='diffusion':
        model = NodeGNCA(input_dim = dataset_dim[dataset]['input_dim'], num_gnn_layers=2, hidden_dim=dataset_dim[dataset]['hidden_dim'], output_dim=dataset_dim[dataset]['output_dim'], model_str = model_str)
    elif model_str == 'roland':
        model = NodeROLAND(input_dim = dataset_dim[dataset]['input_dim'], num_gnn_layers=2, hidden_dim=dataset_dim[dataset]['hidden_dim'], output_dim=dataset_dim[dataset]['output_dim'])
    elif model_str == 'tgnnmem':
        model = NodeTGNNMem(input_dim = dataset_dim[dataset]['input_dim'], num_gnn_layers=2, hidden_dim=dataset_dim[dataset]['hidden_dim'], output_dim=dataset_dim[dataset]['output_dim'])
    elif model_str == 'linear':
        model = LinearModel(input_dim = dataset_dim[dataset]['input_dim'], hidden_dim=dataset_dim[dataset]['hidden_dim'], output_dim=dataset_dim[dataset]['output_dim'])
    elif model_str == 'mlp':
        model = MLPModel(input_dim = dataset_dim[dataset]['input_dim'], hidden_dim=dataset_dim[dataset]['hidden_dim'], output_dim=dataset_dim[dataset]['output_dim'])
    elif model_str == 'scgpt':
        model = NodeScGPTX(input_dim = dataset_dim[dataset]['input_dim'], scgpt_dim = SCGPT_DIM, hidden_dim=dataset_dim[dataset]['hidden_dim'], output_dim=dataset_dim[dataset]['output_dim'])
    elif model_str == 'scfoundation':
        model = NodeScFoundationX(input_dim = dataset_dim[dataset]['input_dim'], scfoundation_dim = SCFOUNDATION_DIM, hidden_dim=dataset_dim[dataset]['hidden_dim'], output_dim=dataset_dim[dataset]['output_dim'])
    elif model_str == 'geneformer':
        model = NodeGeneformerX(input_dim = dataset_dim[dataset]['input_dim'], geneformer_dim = GENEFORMER_DIM, hidden_dim=dataset_dim[dataset]['hidden_dim'], output_dim=dataset_dim[dataset]['output_dim'])
    elif model_str == 'atgcn':
        model = NodeA3TGCN(
            input_dim=dataset_dim[dataset]['input_dim'],
            hidden_dim=dataset_dim[dataset]['hidden_dim'],
            output_dim=dataset_dim[dataset]['output_dim'],
            periods=4,
            batch_size=1,
        )
    elif model_str == 'stconv':
        model = NodeSTConv(
            input_dim=dataset_dim[dataset]['input_dim'],
            hidden_dim=dataset_dim[dataset]['hidden_dim'],
            output_dim=dataset_dim[dataset]['output_dim'],
            num_nodes=num_nodes,
            kernel_size=2,
            K=2,
        )
    elif model_str == 'tgcell':
        model = NodeTGCell(
            input_dim=dataset_dim[dataset]['input_dim'],
            hidden_dim=dataset_dim[dataset]['hidden_dim'],
            output_dim=dataset_dim[dataset]['output_dim'],
            K=2,
        )
    elif model_str == 'dygformer':
        model = NodeDygformer(
            input_dim=dataset_dim[dataset]['input_dim'],
            hidden_dim=dataset_dim[dataset]['hidden_dim'],
        )
    elif model_str == "graphgps":
        model = NodeGraphGPS(
            input_dim=dataset_dim[dataset]["input_dim"],
            hidden_dim=dataset_dim[dataset]["hidden_dim"],
            output_dim=1,
            num_layers=2,
            heads=4,
            dropout=0.1,
            attn_type="performer",
            pe_dim=16,
        )
    elif model_str == "geneformer_dcrnn":
        model = NodeGeneformerDCRNN(
            input_dim=dataset_dim[dataset]["input_dim"],
            geneformer_dim=GENEFORMER_DIM,
            hidden_dim=dataset_dim[dataset]["hidden_dim"],
            output_dim=dataset_dim[dataset]["output_dim"],
            K=2,
        )

    elif model_str in GRAPHEVODIFF_CONFIGS:
        config = GRAPHEVODIFF_CONFIGS[model_str]

        model = NodeEvolvingDiffusion(
            input_dim=dataset_dim[dataset]["input_dim"],
            hidden_dim=dataset_dim[dataset]["hidden_dim"],
            output_dim=dataset_dim[dataset]["output_dim"],
            graph_operator="diffusion",   
            num_layers=1,
            K=4,
            dropout=0.0,

            adaptation_strategy=config["adaptation_strategy"],
            evolution_rule=config["evolution_rule"],

            #lowrank
            low_rank_rank=4,
            low_rank_alpha=1.0,

            #delta-evo
            dynamics_beta=0.2,
            dynamics_ema=0.9,
        )
    count_parameters(model)
    return model

def save_trained_model_node(model, model_str, dataset_str, dataset_name):
    base = 'trained_models/node_'
    if model_str == 'roland': 
        torch.save(model.get_memory(), f'{base}{model_str}_{dataset_str}_{dataset_name}_mem.pt')
    torch.save(model.state_dict(), f'{base}{model_str}_{dataset_str}_{dataset_name}.pt')

def load_trained_model_node(model_str, path_param, dataset_str, dataset_name):
    model = load_model_node(model_str, dataset_str)
    model.load_state_dict(torch.load(path_param, weights_only=False))
    memory = None
    if 'roland' == model_str:
        memory = torch.load(f'trained_models/node_{model_str}_{dataset_str}_{dataset_name}_mem.pt')
        model.set_memory(memory)
    return model

class NodeEvolveGCN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim=128, output_dim=1):
        super(NodeEvolveGCN, self).__init__()
        self.pre = torch.nn.Linear(input_dim,hidden_dim)
        self.evolve = EvolveGCNO(hidden_dim)
        self.mlp1 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.post = torch.nn.Linear(hidden_dim, output_dim)
        self.memory = None
        
    def reset_parameters(self):
        self.post.reset_parameters()

    def forward(self, x, edge_index, edge_attr, *args, **kwargs):
        h = self.pre(x.float())
        h = self.evolve(h, edge_index, edge_attr)
        h = F.relu(h)
        h = self.mlp1(h).relu()
        h = self.post(h)
        return h

class NodeTGCellCheb(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim=128, output_dim=1, loss_fn=BCEWithLogitsLoss):
        super(NodeTGCellCheb, self).__init__()
        self.pre = torch.nn.Linear(input_dim,hidden_dim)
        self.evolve = GConvGRU(hidden_dim, hidden_dim, 2)
        self.mlp1 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.post = torch.nn.Linear(hidden_dim, output_dim)
        
    def reset_parameters(self):
        self.pre.reset_parameters()
        self.mlp1.reset_parameters()
        self.post.reset_parameters()

    def forward(self, x, edge_index, edge_attr, *args, **kwargs):
        h = self.pre(x.float())
        h = self.evolve(h.float(), edge_index.long(), edge_attr)
        h = F.relu(h)
        h = self.mlp1(h).relu()
        h = self.post(h)

        return h.float()

from torch_geometric.nn import GCNConv
import torch
import torch.nn as nn
import torch.nn.functional as F


class HighPassConv(nn.Module):
    """
    High-pass graph convolution:

        H_high = X - A_norm X

    where A_norm is the same normalized propagation operator
    used by GCNConv.

    A GCNConv with fixed identity transformation is used only
    to obtain the normalized neighborhood aggregation.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.lowpass = GCNConv(
            in_channels,
            in_channels,
            bias=False,
        )

        self.lin = nn.Linear(
            in_channels,
            out_channels,
        )

        self.reset_parameters()

    def reset_parameters(self):
        self.lowpass.reset_parameters()

        # Force GCNConv to perform only normalized propagation.
        with torch.no_grad():
            self.lowpass.lin.weight.copy_(
                torch.eye(
                    self.lowpass.lin.weight.size(0),
                    device=self.lowpass.lin.weight.device,
                )
            )

        self.lowpass.lin.weight.requires_grad = False

        self.lin.reset_parameters()

    def forward(
        self,
        x,
        edge_index,
        edge_weight=None,
    ):
        low = self.lowpass(
            x,
            edge_index,
            edge_weight,
        )

        high = x - low

        return self.lin(high)

class HighLowPassConv(nn.Module):
    """
    Explicit low + high frequency convolution.

        low  = A_norm X
        high = X - A_norm X

    The two components are kept separate and then combined
    through a learnable projection:

        H = W [low || high]

    This avoids the trivial identity:
        low + high = X.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.lowpass = GCNConv(
            in_channels,
            in_channels,
            bias=False,
        )

        self.lin = nn.Linear(
            2 * in_channels,
            out_channels,
        )

        self.reset_parameters()

    def reset_parameters(self):
        self.lowpass.reset_parameters()

        with torch.no_grad():
            self.lowpass.lin.weight.copy_(
                torch.eye(
                    self.lowpass.lin.weight.size(0),
                    device=self.lowpass.lin.weight.device,
                )
            )

        self.lowpass.lin.weight.requires_grad = False

        self.lin.reset_parameters()

    def forward(
        self,
        x,
        edge_index,
        edge_weight=None,
    ):
        low = self.lowpass(
            x,
            edge_index,
            edge_weight,
        )

        high = x - low

        h = torch.cat(
            [low, high],
            dim=-1,
        )

        return self.lin(h)


class NodeGNCA(torch.nn.Module):
    def __init__(
        self,
        input_dim,
        num_gnn_layers,
        hidden_dim,
        output_dim=1,
        model_str="gcn",
    ):
        super(NodeGNCA, self).__init__()

        self.preprocess1 = Linear(
            input_dim,
            hidden_dim,
        )

        self.convs = nn.ModuleList()

        for _ in range(num_gnn_layers):

            if model_str == "gcn":
                self.convs.append(
                    GCNConv(
                        hidden_dim,
                        hidden_dim,
                    )
                )

            elif model_str == "chebnet":
                self.convs.append(
                    ChebConv(
                        hidden_dim,
                        hidden_dim,
                        K=2,
                    )
                )

            elif model_str == "gat":
                self.convs.append(
                    GATv2Conv(
                        hidden_dim,
                        hidden_dim,
                        edge_dim=1,
                    )
                )

            elif model_str == "highpass":
                self.convs.append(
                    HighPassConv(
                        hidden_dim,
                        hidden_dim,
                    )
                )

            elif model_str == "highlowpass":
                self.convs.append(
                    HighLowPassConv(
                        hidden_dim,
                        hidden_dim,
                    )
                )

            elif model_str == "diffusion":
                self.convs.append(
                    DirectedDiffusionConv(
                        in_channels=hidden_dim,
                        out_channels=hidden_dim,
                        K=2,
                        evolution_mode="static",
                        state_dim=1,
                        evolution_rank=1,
                        bias=True,
                    )
                )

            else:
                raise ValueError(
                    f"Unknown model_str: {model_str}"
                )

        self.mlp1 = Linear(
            hidden_dim,
            hidden_dim,
        )

        self.postprocess1 = Linear(
            hidden_dim,
            output_dim,
        )

        self.num_gnn_layers = num_gnn_layers
        self.model_str = model_str

        self.device = torch.device(
            "mps"
            if torch.backends.mps.is_available()
            else "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    def reset_parameters(self):
        self.preprocess1.reset_parameters()

        for i in range(
            self.num_gnn_layers
        ):
            self.convs[i].reset_parameters()

        self.mlp1.reset_parameters()
        self.postprocess1.reset_parameters()

    def forward(
        self,
        x,
        edge_index,
        edge_attr=None,
        *args,
        **kwargs
    ):
        # ----------------------------------------------
        # Preprocess node representations
        # ----------------------------------------------
        h = self.preprocess1(
            x.float()
        )

        h = h.relu()

        # ----------------------------------------------
        # Prepare edge weights
        # ----------------------------------------------
        edge_weight = edge_attr

        if edge_weight is not None:
            edge_weight = edge_weight.float()

            if edge_weight.dim() > 1:
                edge_weight = edge_weight.squeeze(-1)

        # ----------------------------------------------
        # Message passing
        # ----------------------------------------------
        for z in range(
            self.num_gnn_layers
        ):

            if self.model_str == "gat":
                # GATv2Conv expects edge attributes [E, edge_dim]
                gat_edge_attr = edge_attr

                if (
                    gat_edge_attr is not None
                    and gat_edge_attr.dim() == 1
                ):
                    gat_edge_attr = (
                        gat_edge_attr.unsqueeze(-1)
                    )

                h = self.convs[z](
                    h,
                    edge_index,
                    gat_edge_attr,
                )

            else:
                h = self.convs[z](
                    h,
                    edge_index,
                    edge_weight,
                )

            h = h.relu()

        # ----------------------------------------------
        # Downstream MLP
        # ----------------------------------------------
        h = self.mlp1(h).relu()

        h = self.postprocess1(h)

        return h

class LinearModel(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim=1):
        super(LinearModel, self).__init__()
        self.preprocess1 = Linear(input_dim, output_dim)

        #self.device = torch.device('cuda')
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        #self.device = 'cpu'
        
    def reset_parameters(self):
        self.preprocess1.reset_parameters()

    def forward(self, x, edge_index, edge_attr, *args, **kwargs):
        #Preprocess node repr
        h = self.preprocess1(x)

        return h

class MLPModel(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim=1):
        super(MLPModel, self).__init__()
        self.l1 = Linear(input_dim, hidden_dim)
        self.l2 = Linear(hidden_dim, hidden_dim)
        self.l3 = Linear(hidden_dim, output_dim)

        #self.device = torch.device('cuda')
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        #self.device = 'cpu'
        
    def reset_parameters(self):
        self.l1.reset_parameters()
        self.l2.reset_parameters()
        self.l3.reset_parameters()

    def forward(self, x, edge_index, edge_attr, *args, **kwargs):
        #Preprocess node repr
        h = self.l1(x).relu()
        h = self.l2(h).relu()
        h = self.l3(h)

        return h

class NodeROLAND(torch.nn.Module):
    def __init__(self, input_dim, num_gnn_layers, hidden_dim, output_dim=1, dropout=0.0,\
                 update='gru'):
        
        super(NodeROLAND, self).__init__()
        self.preprocess1 = Linear(input_dim, hidden_dim)
        self.convs = nn.ModuleList()
        for _ in range(num_gnn_layers):
            self.convs.append(ChebConv(hidden_dim, hidden_dim, K=2))
            #self.convs.append(GCNConv(hidden_dim, hidden_dim))
            #self.convs.append(GATv2Conv(hidden_dim, hidden_dim, edge_dim=1))
        self.mlp1 = Linear(hidden_dim, hidden_dim)
        self.postprocess1 = Linear(hidden_dim, output_dim)

        self.update = update
        self.num_gnn_layers = num_gnn_layers
        self.dropout = dropout
        
        self.updates = nn.ModuleList()
        if update=='avg':
            self.tau0 = torch.nn.Parameter(torch.Tensor([0.2]))
        else:
            for _ in range(num_gnn_layers):
                if update=='gru':
                    self.updates.append(GRUCell(hidden_dim, hidden_dim))
                elif update=='mlp':
                    self.updates.append(Linear(hidden_dim*2, hidden_dim))
        self.previous_embeddings = None
        #self.device = torch.device('cuda')
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        #self.device = 'cpu'
        
    def reset_parameters(self):
        self.preprocess1.reset_parameters()
        for i in range(self.num_gnn_layers):
            self.convs[i].reset_parameters()
            self.updates[i].reset_parameters()
        self.mlp1.reset_parameters()
        self.postprocess1.reset_parameters()

    def set_memory(self, embeddings):
        self.previous_embeddings = [embeddings[i].clone().detach() for i in range(self.num_gnn_layers)]

    def get_memory(self):
        return self.previous_embeddings

    def forward(self, x, edge_index, edge_attr, isnap=1, previous_embeddings=None, *args, **kwargs):
        #You do not need all the parameters to be different to None in test phase
        #You can just use the saved previous embeddings and tau
        if previous_embeddings is not None and isnap > 0: #None if test
            if isinstance(previous_embeddings, list):
                self.previous_embeddings = [previous_embeddings[i].clone() for i in range(self.num_gnn_layers)]
            
        current_embeddings = [torch.Tensor([]) for i in range(self.num_gnn_layers)]
        
        #Preprocess node repr
        h = self.preprocess1(x)
        h = h.relu()
        
        #ROLAND forward
        for z in range(self.num_gnn_layers):
            h = self.convs[z](h, edge_index, edge_attr)
            h = h.relu()
            #Embedding Update after first layer
            if isnap > 0:
                if self.update=='gru':
                    #h = h.to(self.device)
                    #self.previous_embeddings[z] = self.previous_embeddings[z].to(self.device)
                    h = torch.Tensor(self.updates[z](h, self.previous_embeddings[z].clone()).detach().cpu().numpy()).to(self.device)
                elif self.update=='mlp':
                    hin = torch.cat((h,self.previous_embeddings[z].clone()),dim=1)
                    if explain:
                        h = self.updates[z](hin)
                    else:
                        h = torch.Tensor(self.updates[z](hin).detach().cpu().numpy()).to(self.device)
                else:
                    h = torch.Tensor((self.tau0 * self.previous_embeddings[z].clone() + (1-self.tau0) * h.clone()).detach().cpu().numpy()).to(self.device)
            current_embeddings[z] = h.clone()

        self.set_memory(current_embeddings)
        
        #return both 
        #i)the predictions for the current snapshot 
        #ii) the embeddings of current snapshot

        h = self.mlp1(h).relu()
        h = self.postprocess1(h)
        #h = F.log_softmax(h)
                
        return h, current_embeddings, None
    
    def node_embed(self, x, edge_index, edge_attr, isnap=1, previous_embeddings=None, *args, **kwargs):
        #You do not need all the parameters to be different to None in test phase
        #You can just use the saved previous embeddings and tau
        if previous_embeddings is not None and isnap > 0: #None if test
            if isinstance(previous_embeddings, list):
                self.previous_embeddings = [previous_embeddings[i].clone() for i in range(self.num_gnn_layers)]
            
        current_embeddings = [torch.Tensor([]) for i in range(self.num_gnn_layers)]
        
        #Preprocess node repr
        h = self.preprocess1(x)
        h = h.relu()
        
        #ROLAND forward
        for z in range(self.num_gnn_layers):
            h = self.convs[z](h, edge_index, edge_attr)
            h = h.relu()
            #Embedding Update after first layer
            if isnap > 0:
                if self.update=='gru':
                    #h = h.to(self.device)
                    #self.previous_embeddings[z] = self.previous_embeddings[z].to(self.device)
                    h = torch.Tensor(self.updates[z](h, self.previous_embeddings[z].clone()).detach().cpu().numpy()).to(self.device)
                elif self.update=='mlp':
                    hin = torch.cat((h,self.previous_embeddings[z].clone()),dim=1)
                    if explain:
                        h = self.updates[z](hin)
                    else:
                        h = torch.Tensor(self.updates[z](hin).detach().cpu().numpy()).to(self.device)
                else:
                    h = torch.Tensor((self.tau0 * self.previous_embeddings[z].clone() + (1-self.tau0) * h.clone()).detach().cpu().numpy()).to(self.device)
            current_embeddings[z] = h.clone()

        self.set_memory(current_embeddings)
        
        #return both 
        #i)the predictions for the current snapshot 
        #ii) the embeddings of current snapshot

        h = self.mlp1(h)
                
        return h

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear, GRUCell
from torch_geometric.nn import GCNConv
from collections import defaultdict

class NodeTGNNMem(nn.Module):
    def __init__(self,
                 input_dim,
                 num_gnn_layers,
                 hidden_dim,
                 output_dim=1,
                 state_dim=64,
                 max_states=12,
                 dropout=0.0):

        super(NodeTGNNMem, self).__init__()

        # -------------------------------
        # Node encoder (GNN)
        # -------------------------------
        self.preprocess1 = nn.Linear(input_dim, hidden_dim)
        self.convs = nn.ModuleList([ChebConv(hidden_dim, hidden_dim, K=1)
                                    for _ in range(num_gnn_layers)])
        self.num_gnn_layers = num_gnn_layers
        
        # -------------------------------
        # Node regression head
        # -------------------------------
        self.mlp1 = nn.Linear(hidden_dim, hidden_dim)
        self.out_reg = nn.Linear(hidden_dim, output_dim)

        # -------------------------------
        # State memory
        # -------------------------------
        self.state_proj = nn.Linear(hidden_dim, state_dim)
        self.max_states = max_states
        self.state_memory = dict()  # state_id → {"state": tensor, "node_last": dict}
        
        # -------------------------------
        # Fusion weight (residual gating)
        # -------------------------------
        self.alpha = nn.Parameter(torch.tensor(-3.0))  # start giving priority to GNN

    # -------------------------------
    # Retrieve most similar state
    # -------------------------------
    def _retrieve_state(self, state_emb):
        if len(self.state_memory) == 0:
            return None, None

        sims = []
        for sid, proto in self.state_memory.items():
            sims.append(F.cosine_similarity(state_emb, proto["state"], dim=0))
        sims = torch.stack(sims)
        best_idx = sims.argmax().item()
        sid = list(self.state_memory.keys())[best_idx]
        return sid, sims[best_idx]

    # -------------------------------
    # Update memory (after backward)
    # -------------------------------
    @torch.no_grad()
    def update_memory(self, node_ids, targets, state_id):
        proto = self.state_memory[state_id]
        for i in range(node_ids.size(0)):
            nid = node_ids[i].item()
            val = targets[i].item()
            proto["node_last"][nid] = val  # save last target

    # -------------------------------
    # Reset
    # -------------------------------
    def reset_parameters(self):
        self.preprocess1.reset_parameters()
        for conv in self.convs:
            conv.reset_parameters()
        self.mlp1.reset_parameters()
        self.out_reg.reset_parameters()
        self.state_proj.reset_parameters()

    # -------------------------------
    # Forward
    # -------------------------------
    def forward(self, x, edge_index, edge_attr=None, isnap=1, previous_embeddings=None, *args, **kwargs):
        # -------- Node encoding (GNN) --------
        h = F.relu(self.preprocess1(x))
        for z in range(self.num_gnn_layers):
            h = F.relu(self.convs[z](h, edge_index))

        # -------- Snapshot state embedding --------
        state_emb = F.normalize(self.state_proj(h.mean(dim=0)), dim=0)
        state_id, sim = self._retrieve_state(state_emb)

        # -------- Create new state if needed --------
        if state_id is None or (sim is not None and sim < 0.8):
            if len(self.state_memory) < self.max_states:
                state_id = len(self.state_memory)
                self.state_memory[state_id] = {
                    "state": state_emb.detach().clone(),
                    "node_last": dict()
                }

        proto = self.state_memory[state_id]

        # -------- GNN node regression --------
        z = F.relu(self.mlp1(h))
        gnn_pred = self.out_reg(z).squeeze(-1)

        # -------- Memory prediction --------
        mem_pred = torch.zeros_like(gnn_pred)
        for i in range(h.size(0)):
            mem_pred[i] = proto["node_last"].get(i, 0.0)

        # Optional: normalize memory pred if needed
        mem_pred = torch.tanh(mem_pred)

        # -------- Residual fusion --------
        if sim is None:
            reliability = torch.zeros_like(gnn_pred)
        else:
            reliability = torch.full_like(gnn_pred, float(sim)).clamp(0.0, 1.0)

        beta = torch.sigmoid(self.alpha) * reliability
        final_pred = gnn_pred + beta * mem_pred
        
        return final_pred, [], state_id

    def node_embed(self, x, edge_index, edge_attr=None, isnap=1, previous_embeddings=None, *args, **kwargs):
        # -------- Node encoding (GNN) --------
        h = F.relu(self.preprocess1(x))
        for z in range(self.num_gnn_layers):
            h = F.relu(self.convs[z](h, edge_index))

        # -------- GNN node regression --------
        z = self.mlp1(h)

        return z

import torch
import torch.nn.functional as F


import torch
import torch.nn.functional as F


class NodeScGPTX(torch.nn.Module):
    def __init__(
        self,
        input_dim,
        scgpt_dim,
        hidden_dim=128,
        output_dim=1,
        dropout=0.1,
    ):
        super(NodeScGPTX, self).__init__()

        node_input_dim = input_dim + scgpt_dim

        self.pre = torch.nn.Linear(node_input_dim, hidden_dim)
        self.mlp1 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.post = torch.nn.Linear(hidden_dim, output_dim)

        self.dropout = torch.nn.Dropout(dropout)

    def reset_parameters(self):
        self.pre.reset_parameters()
        self.mlp1.reset_parameters()
        self.post.reset_parameters()

    def forward(
        self,
        x,
        edge_index,
        edge_attr=None,
        scgpt_bin_emb=None,
        *args,
        **kwargs
    ):
        """
        x: [num_genes, input_dim]
        scgpt_bin_emb: [scgpt_dim] or [1, scgpt_dim]
        """
        if x is None:
            raise ValueError("x must be provided")
        if scgpt_bin_emb is None:
            raise ValueError("scgpt_bin_emb must be provided")

        if scgpt_bin_emb.dim() == 1:
            scgpt_bin_emb = scgpt_bin_emb.unsqueeze(0)

        num_genes = x.size(0)
        scgpt_context = scgpt_bin_emb.repeat(num_genes, 1)

        h = torch.cat(
            [
                x.float(),
                scgpt_context.float(),
            ],
            dim=-1
        )

        h = self.pre(h)
        h = F.relu(h)
        h = self.dropout(h)

        h = self.mlp1(h)
        h = F.relu(h)
        h = self.dropout(h)

        h = self.post(h)

        return h.float()

import torch
import torch.nn.functional as F


class NodeScFoundationX(torch.nn.Module):
    def __init__(
        self,
        input_dim,
        scfoundation_dim,
        hidden_dim=128,
        output_dim=1,
        dropout=0.1,
    ):
        super(NodeScFoundationX, self).__init__()

        node_input_dim = input_dim + scfoundation_dim

        self.pre = torch.nn.Linear(node_input_dim, hidden_dim)
        self.mlp1 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.post = torch.nn.Linear(hidden_dim, output_dim)
        self.dropout = torch.nn.Dropout(dropout)

    def reset_parameters(self):
        self.pre.reset_parameters()
        self.mlp1.reset_parameters()
        self.post.reset_parameters()

    def forward(
        self,
        x,
        edge_index,
        edge_attr=None,
        scfoundation_gene_emb=None,
        *args,
        **kwargs
    ):
        """
        x: [num_nodes, input_dim]
        scfoundation_gene_emb: [num_nodes, scfoundation_dim]
        """
        if x is None:
            raise ValueError("x must be provided")

        if scfoundation_gene_emb is None:
            raise ValueError("scfoundation_gene_emb must be provided")

        if scfoundation_gene_emb.dim() != 2:
            raise ValueError(
                f"scfoundation_gene_emb must be 2D, got shape {tuple(scfoundation_gene_emb.shape)}"
            )

        if scfoundation_gene_emb.size(0) != x.size(0):
            raise ValueError(
                f"Mismatch in number of nodes: x has {x.size(0)}, "
                f"scfoundation_gene_emb has {scfoundation_gene_emb.size(0)}"
            )

        h = torch.cat(
            [
                x.float(),
                scfoundation_gene_emb.float(),
            ],
            dim=-1
        )

        h = self.pre(h)
        h = F.relu(h)
        h = self.dropout(h)

        h = self.mlp1(h)
        h = F.relu(h)
        h = self.dropout(h)

        h = self.post(h)

        return h.float()

class NodeGeneformerX(torch.nn.Module):
    def __init__(
        self,
        input_dim,
        geneformer_dim,
        hidden_dim=128,
        output_dim=1,
        dropout=0.1,
    ):
        super(NodeGeneformerX, self).__init__()

        node_input_dim = input_dim + geneformer_dim

        self.pre = torch.nn.Linear(node_input_dim, hidden_dim)
        self.mlp1 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.post = torch.nn.Linear(hidden_dim, output_dim)
        self.dropout = torch.nn.Dropout(dropout)

    def reset_parameters(self):
        self.pre.reset_parameters()
        self.mlp1.reset_parameters()
        self.post.reset_parameters()

    def forward(
        self,
        x,
        edge_index,
        edge_attr=None,
        geneformer_gene_emb=None,
        *args,
        **kwargs
    ):
        """
        x:
            [num_nodes, input_dim]

        geneformer_gene_emb:
            [num_nodes, geneformer_dim]

        edge_index / edge_attr:
            Accepted for interface compatibility with graph models,
            but not used by this model.
        """

        if x is None:
            raise ValueError("x must be provided")

        if geneformer_gene_emb is None:
            raise ValueError("geneformer_gene_emb must be provided")

        if x.dim() != 2:
            raise ValueError(
                f"x must be 2D, got shape {tuple(x.shape)}"
            )

        if geneformer_gene_emb.dim() != 2:
            raise ValueError(
                "geneformer_gene_emb must be 2D, "
                f"got shape {tuple(geneformer_gene_emb.shape)}"
            )

        if geneformer_gene_emb.size(0) != x.size(0):
            raise ValueError(
                f"Mismatch in number of nodes: "
                f"x has {x.size(0)}, "
                f"geneformer_gene_emb has "
                f"{geneformer_gene_emb.size(0)}"
            )

        h = torch.cat(
            [
                x.float(),
                geneformer_gene_emb.float(),
            ],
            dim=-1,
        )

        h = self.pre(h)
        h = F.relu(h)
        h = self.dropout(h)

        h = self.mlp1(h)
        h = F.relu(h)
        h = self.dropout(h)

        h = self.post(h)

        return h.float()


class NodeA3TGCN(torch.nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim=128,
        output_dim=1,
        periods=4,
        batch_size=1,
        dropout=0.1,
    ):
        super(NodeA3TGCN, self).__init__()

        self.periods = periods
        self.batch_size = batch_size

        self.pre = torch.nn.Linear(input_dim, hidden_dim)

        self.attn_tgcn = A3TGCN2(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            periods=periods,
            batch_size=batch_size,
        )

        self.mlp1 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.post = torch.nn.Linear(hidden_dim, output_dim)
        self.dropout = torch.nn.Dropout(dropout)

    def reset_parameters(self):
        self.pre.reset_parameters()
        self.mlp1.reset_parameters()
        self.post.reset_parameters()

    def _prepare_temporal_x(self, x):
        """
        Accepts:
        - x: [num_nodes, input_dim]
        - x: [num_nodes, input_dim, periods]
        - x: [batch_size, num_nodes, input_dim, periods]
        """
        if x.dim() == 2:
            x = x.unsqueeze(-1).repeat(1, 1, self.periods)
            x = x.unsqueeze(0)
        elif x.dim() == 3:
            x = x.unsqueeze(0)
        elif x.dim() != 4:
            raise ValueError(f"Unsupported x shape: {tuple(x.shape)}")

        return x.float()

    def forward(self, x, edge_index, edge_attr=None, *args, **kwargs):
        x = self._prepare_temporal_x(x)

        # [B, N, F, T] -> [B, N, T, F]
        x = x.transpose(2, 3)

        x = self.pre(x)
        x = F.relu(x)
        x = self.dropout(x)

        # [B, N, T, H] -> [B, N, H, T]
        x = x.transpose(2, 3).contiguous()

        edge_weight = edge_attr
        if edge_weight is not None:
            edge_weight = edge_weight.float()
            if edge_weight.dim() > 1:
                edge_weight = edge_weight.squeeze(-1)

        h = self.attn_tgcn(
            x,
            edge_index.long(),
            edge_weight,
        )

        h = F.relu(h)

        if h.dim() == 3:
            h = h[0]

        h = self.mlp1(h)
        h = F.relu(h)
        h = self.dropout(h)

        h = self.post(h)

        return h.float()

    def node_embed(self, x, edge_index, edge_attr=None, *args, **kwargs):
        x = self._prepare_temporal_x(x)

        x = x.transpose(2, 3)
        x = self.pre(x)
        x = F.relu(x)
        x = x.transpose(2, 3).contiguous()

        edge_weight = edge_attr
        if edge_weight is not None:
            edge_weight = edge_weight.float()
            if edge_weight.dim() > 1:
                edge_weight = edge_weight.squeeze(-1)

        h = self.attn_tgcn(
            x,
            edge_index.long(),
            edge_weight,
        )

        h = F.relu(h)

        if h.dim() == 3:
            h = h[0]

        h = self.mlp1(h)

        return h

class NodeSTConv(torch.nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim=128,
        output_dim=1,
        num_nodes=None,
        kernel_size=2,
        K=2,
        dropout=0.1,
    ):
        super(NodeSTConv, self).__init__()

        if num_nodes is None:
            raise ValueError("NodeSTConv requires num_nodes for STConv BatchNorm2d.")

        self.num_nodes = num_nodes

        self.stconv = STConv(
            num_nodes=num_nodes,
            in_channels=input_dim,
            hidden_channels=hidden_dim,
            out_channels=hidden_dim,
            kernel_size=kernel_size,
            K=K,
        )

        self.mlp1 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.post = torch.nn.Linear(hidden_dim, output_dim)
        self.dropout = torch.nn.Dropout(dropout)

    def reset_parameters(self):
        self.mlp1.reset_parameters()
        self.post.reset_parameters()

    def _prepare_temporal_x(self, x):
        """
        Expected:
        - x: [T, N, F]
        - x: [B, T, N, F]
        """
        if x.dim() == 3:
            x = x.unsqueeze(0)
        elif x.dim() != 4:
            raise ValueError(
                f"NodeSTConv requires x shape [T, N, F] or [B, T, N, F], got {tuple(x.shape)}"
            )

        if x.size(2) != self.num_nodes:
            raise ValueError(
                f"NodeSTConv expected {self.num_nodes} nodes, got {x.size(2)}."
            )

        return x.float()

    def forward(self, x, edge_index, edge_attr=None, *args, **kwargs):
        x = self._prepare_temporal_x(x)

        edge_weight = edge_attr
        if edge_weight is not None:
            edge_weight = edge_weight.float()
            if edge_weight.dim() > 1:
                edge_weight = edge_weight.squeeze(-1)

        h = self.stconv(
            x,
            edge_index.long(),
            edge_weight,
        )

        # STConv output: [B, T_out, N, H]
        h = h[:, -1, :, :]

        if h.dim() == 3:
            h = h[0]

        h = F.relu(h)
        h = self.dropout(h)

        h = self.mlp1(h)
        h = F.relu(h)
        h = self.dropout(h)

        h = self.post(h)

        return h.float()

    def node_embed(self, x, edge_index, edge_attr=None, *args, **kwargs):
        x = self._prepare_temporal_x(x)

        edge_weight = edge_attr
        if edge_weight is not None:
            edge_weight = edge_weight.float()
            if edge_weight.dim() > 1:
                edge_weight = edge_weight.squeeze(-1)

        h = self.stconv(
            x,
            edge_index.long(),
            edge_weight,
        )

        h = h[:, -1, :, :]

        if h.dim() == 3:
            h = h[0]

        h = F.relu(h)
        h = self.mlp1(h)

        return h

class NodeTGCell(torch.nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim=128,
        output_dim=1,
        K=2,
        dropout=0.1,
    ):
        super(NodeTGCell, self).__init__()

        self.pre = torch.nn.Linear(
            input_dim,
            hidden_dim,
        )

        self.dcrnn = DCRNN(
            hidden_dim,
            hidden_dim,
            K,
        )

        self.mlp1 = torch.nn.Linear(
            hidden_dim,
            hidden_dim,
        )

        self.post = torch.nn.Linear(
            hidden_dim,
            output_dim,
        )

        self.dropout = torch.nn.Dropout(
            dropout
        )

    def reset_parameters(self):
        self.pre.reset_parameters()

        if hasattr(self.dcrnn, "reset_parameters"):
            self.dcrnn.reset_parameters()

        self.mlp1.reset_parameters()
        self.post.reset_parameters()

    def _prepare_edge_weight(
        self,
        edge_attr,
    ):
        if edge_attr is None:
            return None

        edge_weight = edge_attr.float()

        if edge_weight.dim() > 1:
            edge_weight = edge_weight.squeeze(-1)

        return edge_weight

    def recurrent_step(
        self,
        x,
        edge_index,
        edge_attr=None,
        hidden=None,
    ):
        """
        Process one snapshot and return the new DCRNN hidden state.
        """

        h = self.pre(
            x.float()
        )

        h = F.relu(h)
        h = self.dropout(h)

        edge_weight = self._prepare_edge_weight(
            edge_attr
        )

        h = self.dcrnn(
            h,
            edge_index.long(),
            edge_weight,
            hidden,
        )

        return h

    def decode_hidden(
        self,
        hidden,
    ):
        h = F.relu(hidden)
        h = self.dropout(h)

        h = self.mlp1(h)
        h = F.relu(h)
        h = self.dropout(h)

        h = self.post(h)

        return h.float()

    def forward(
        self,
        x,
        edge_index,
        edge_attr=None,
        hidden=None,
        return_hidden=False,
        *args,
        **kwargs
    ):
        hidden = self.recurrent_step(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            hidden=hidden,
        )

        out = self.decode_hidden(
            hidden
        )

        if return_hidden:
            return out, hidden

        return out

    def node_embed(
        self,
        x,
        edge_index,
        edge_attr=None,
        hidden=None,
        *args,
        **kwargs
    ):
        hidden = self.recurrent_step(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            hidden=hidden,
        )

        h = F.relu(hidden)
        h = self.mlp1(h)

        return h

import torch
import torch.nn.functional as F

from torch_geometric.nn import ChebConv, GPSConv


import torch
import torch.nn.functional as F

from torch_geometric.nn import GINEConv, GPSConv


class NodeGraphGPS(torch.nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim=128,
        output_dim=1,
        num_layers=2,
        heads=4,
        dropout=0.1,
        attn_type="performer",
        pe_dim=16,
        edge_dim=1,
    ):
        super(NodeGraphGPS, self).__init__()

        if hidden_dim % heads != 0:
            raise ValueError(
                f"hidden_dim={hidden_dim} must be divisible by heads={heads}"
            )

        if pe_dim <= 0:
            raise ValueError("pe_dim must be greater than 0")

        if pe_dim >= hidden_dim:
            raise ValueError(
                f"pe_dim={pe_dim} must be smaller than hidden_dim={hidden_dim}"
            )

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.heads = heads
        self.dropout_p = dropout
        self.attn_type = attn_type
        self.pe_dim = pe_dim
        self.edge_dim = edge_dim

        node_hidden_dim = hidden_dim - pe_dim

        self.pre = torch.nn.Linear(
            input_dim,
            node_hidden_dim,
        )

        self.pe_encoder = torch.nn.Linear(
            pe_dim,
            pe_dim,
        )

        self.pe_norm = torch.nn.LayerNorm(pe_dim)

        #
        # Edge encoder for GINE
        #
        self.edge_encoder = torch.nn.Linear(
            edge_dim,
            hidden_dim,
        )

        self.gps_layers = torch.nn.ModuleList()

        for _ in range(num_layers):

            local_mlp = torch.nn.Sequential(
                torch.nn.Linear(hidden_dim, hidden_dim),
                torch.nn.ReLU(),
                torch.nn.Dropout(dropout),
                torch.nn.Linear(hidden_dim, hidden_dim),
            )

            local_conv = GINEConv(
                nn=local_mlp,
                edge_dim=hidden_dim,
            )

            gps_layer = GPSConv(
                channels=hidden_dim,
                conv=local_conv,
                heads=heads,
                dropout=dropout,
                attn_type=attn_type,
                attn_kwargs={"dropout": dropout},
                norm="layer_norm",
            )

            self.gps_layers.append(gps_layer)

        self.mlp1 = torch.nn.Linear(
            hidden_dim,
            hidden_dim,
        )

        self.post = torch.nn.Linear(
            hidden_dim,
            output_dim,
        )

        self.dropout = torch.nn.Dropout(dropout)

    def reset_parameters(self):
        self.pre.reset_parameters()
        self.pe_encoder.reset_parameters()
        self.pe_norm.reset_parameters()
        self.edge_encoder.reset_parameters()

        for layer in self.gps_layers:
            layer.reset_parameters()

        self.mlp1.reset_parameters()
        self.post.reset_parameters()

    def forward(
        self,
        x,
        edge_index,
        edge_attr=None,
        pe=None,
        batch=None,
        *args,
        **kwargs,
    ):

        if pe is None:
            raise ValueError(
                "NodeGraphGPS requires positional encoding `pe`."
            )

        h = self.pre(x.float())
        h = F.relu(h)
        h = self.dropout(h)

        pe = pe.to(
            device=h.device,
            dtype=h.dtype,
        )

        if pe.dim() != 2:
            raise ValueError(
                f"`pe` must have shape [num_nodes, pe_dim], "
                f"received {tuple(pe.shape)}"
            )

        if pe.size(0) != x.size(0):
            raise ValueError(
                f"`pe` has {pe.size(0)} nodes, while x has {x.size(0)}"
            )

        if pe.size(1) != self.pe_dim:
            raise ValueError(
                f"Expected PE dimension {self.pe_dim}, "
                f"received {pe.size(1)}"
            )

        pe = self.pe_encoder(pe)
        pe = self.pe_norm(pe)
        pe = self.dropout(pe)

        h = torch.cat(
            [h, pe],
            dim=-1,
        )

        edge_index = edge_index.long()

        #
        # GINE edge features
        #
        if edge_attr is None:

            edge_attr = torch.ones(
                edge_index.size(1),
                self.edge_dim,
                device=h.device,
                dtype=h.dtype,
            )

        else:

            edge_attr = edge_attr.float()

            if edge_attr.dim() == 1:
                edge_attr = edge_attr.unsqueeze(-1)

            edge_attr = edge_attr.to(
                device=h.device,
                dtype=h.dtype,
            )

        edge_attr = self.edge_encoder(edge_attr)

        if batch is None:

            batch = torch.zeros(
                x.size(0),
                dtype=torch.long,
                device=x.device,
            )

        else:

            batch = batch.to(
                device=x.device,
                dtype=torch.long,
            )

        for gps_layer in self.gps_layers:

            h = gps_layer(
                h,
                edge_index,
                batch=batch,
                edge_attr=edge_attr,
            )

        h = F.relu(h)
        h = self.dropout(h)

        h = self.mlp1(h)
        h = F.relu(h)
        h = self.dropout(h)

        h = self.post(h)

        return h.float()

    def node_embed(
        self,
        x,
        edge_index,
        edge_attr=None,
        pe=None,
        batch=None,
        *args,
        **kwargs,
    ):

        if pe is None:
            raise ValueError(
                "NodeGraphGPS requires positional encoding `pe`."
            )

        h = self.pre(x.float())
        h = F.relu(h)

        pe = pe.to(
            device=h.device,
            dtype=h.dtype,
        )

        pe = self.pe_encoder(pe)
        pe = self.pe_norm(pe)

        h = torch.cat(
            [h, pe],
            dim=-1,
        )

        edge_index = edge_index.long()

        if edge_attr is None:

            edge_attr = torch.ones(
                edge_index.size(1),
                self.edge_dim,
                device=h.device,
                dtype=h.dtype,
            )

        else:

            edge_attr = edge_attr.float()

            if edge_attr.dim() == 1:
                edge_attr = edge_attr.unsqueeze(-1)

            edge_attr = edge_attr.to(
                device=h.device,
                dtype=h.dtype,
            )

        edge_attr = self.edge_encoder(edge_attr)

        if batch is None:

            batch = torch.zeros(
                x.size(0),
                dtype=torch.long,
                device=x.device,
            )

        else:

            batch = batch.to(
                device=x.device,
                dtype=torch.long,
            )

        for gps_layer in self.gps_layers:

            h = gps_layer(
                h,
                edge_index,
                batch=batch,
                edge_attr=edge_attr,
            )

        h = F.relu(h)
        h = self.mlp1(h)

        return h

class NodeDygformer(torch.nn.Module):
    """
    Snapshot-based DyGFormer-style model for node-level regression.

    For each node v, the model builds a temporal sequence of structural
    embeddings across the recent snapshot history:

        [CLS,
         v_(t-K+1),
         ...,
         v_(t)]

    Each snapshot embedding is obtained with a shared GCN encoder.

    The Transformer operates over the temporal dimension, independently
    for each node. Nodes are processed in chunks along the batch dimension
    to avoid CUDA SDPA issues for very large graphs.

    Optional historical inputs:
        x_history
        edge_index_history
        edge_attr_history

    Historical lists are expected in chronological order:
        oldest -> newest

    and should normally NOT include the current snapshot, which is appended
    automatically.
    """

    def __init__(
        self,
        input_dim,
        hidden_dim=128,
        output_dim=1,
        num_heads=4,
        num_layers=2,
        dropout=0.1,
        history_size=4,
        transformer_chunk_size=8192,
    ):
        super(NodeDygformer, self).__init__()

        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.history_size = history_size
        self.transformer_chunk_size = transformer_chunk_size

        # Shared structural encoder across snapshots.
        self.preprocess1 = Linear(input_dim, hidden_dim)
        self.struct_conv = GCNConv(hidden_dim, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        # Temporal position embeddings.
        self.temporal_embedding = nn.Parameter(
            torch.randn(1, history_size, hidden_dim)
        )

        # Optional node-role embedding.
        # Here all temporal tokens correspond to the same target node,
        # but keeping a learned role embedding makes the representation
        # analogous to the link-prediction counterpart.
        self.node_role = nn.Parameter(
            torch.randn(1, 1, hidden_dim)
        )

        # Sequence summary token.
        self.cls_token = nn.Parameter(
            torch.randn(1, 1, hidden_dim)
        )

        self.mlp1 = Linear(hidden_dim, hidden_dim)
        self.postprocess1 = Linear(hidden_dim, output_dim)

        self.reset_parameters()

    def reset_parameters(self):
        self.preprocess1.reset_parameters()
        self.struct_conv.reset_parameters()
        self.mlp1.reset_parameters()
        self.postprocess1.reset_parameters()

        nn.init.normal_(self.node_role, std=0.02)
        nn.init.normal_(self.temporal_embedding, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)

        for module in self.transformer.modules():
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()

    def _edge_weight(self, edge_attr):
        if edge_attr is None:
            return None

        if edge_attr.dim() > 1 and edge_attr.size(-1) == 1:
            return edge_attr.view(-1).float()

        if edge_attr.dim() == 1:
            return edge_attr.float()

        return None

    def _encode_snapshot(
        self,
        x,
        edge_index,
        edge_attr=None,
    ):
        """
        Structural encoding for one snapshot.
        """

        h = self.preprocess1(x.float())
        h = F.relu(h)

        edge_weight = self._edge_weight(edge_attr)

        h = self.struct_conv(
            h,
            edge_index.long(),
            edge_weight,
        )

        h = F.relu(h)

        return h

    def _build_snapshot_history(
        self,
        x,
        edge_index,
        edge_attr=None,
        x_history=None,
        edge_index_history=None,
        edge_attr_history=None,
    ):
        """
        Encode the recent snapshot sequence.

        If x_history is omitted but historical graphs are available,
        reuse the current x for all historical snapshots. This is useful
        when node features are static across time.
        """

        if edge_index_history is None:
            edge_index_history = []

        # Reuse current node features if features are static.
        if x_history is None:
            x_history = [
                x for _ in edge_index_history
            ]

        if edge_attr_history is None:
            edge_attr_history = [
                None for _ in edge_index_history
            ]

        if len(x_history) != len(edge_index_history):
            raise ValueError(
                "x_history and edge_index_history must have the same length."
            )

        if len(edge_attr_history) != len(edge_index_history):
            raise ValueError(
                "edge_attr_history and edge_index_history must have "
                "the same length."
            )

        snapshot_x = list(x_history) + [x]
        snapshot_edges = list(edge_index_history) + [edge_index]
        snapshot_attrs = list(edge_attr_history) + [edge_attr]

        # Keep only the latest history_size snapshots.
        snapshot_x = snapshot_x[-self.history_size:]
        snapshot_edges = snapshot_edges[-self.history_size:]
        snapshot_attrs = snapshot_attrs[-self.history_size:]

        encoded_history = []

        for x_s, edge_index_s, edge_attr_s in zip(
            snapshot_x,
            snapshot_edges,
            snapshot_attrs,
        ):
            h_s = self._encode_snapshot(
                x_s,
                edge_index_s,
                edge_attr_s,
            )

            encoded_history.append(h_s)

        return encoded_history

    def _make_node_tokens(
        self,
        encoded_history,
    ):
        """
        Construct one temporal sequence per node.

        encoded_history:
            list of T tensors [N, D]

        output:
            [N, 1 + T, D]

        sequence:
            [CLS, v_(t-T+1), ..., v_t]
        """

        T = len(encoded_history)

        if T > self.history_size:
            raise ValueError(
                f"History length {T} exceeds configured "
                f"history_size={self.history_size}"
            )

        # [N, T, D]
        tokens = torch.stack(
            encoded_history,
            dim=1,
        )

        # Align recent snapshots to the final temporal positions.
        temporal = self.temporal_embedding[
            :,
            self.history_size - T:,
            :,
        ]

        tokens = (
            tokens
            + temporal
            + self.node_role
        )

        N = tokens.size(0)

        cls = self.cls_token.expand(
            N,
            -1,
            -1,
        )

        tokens = torch.cat(
            [
                cls,
                tokens,
            ],
            dim=1,
        )

        return tokens

    def _run_transformer_chunked(
        self,
        tokens,
    ):
        """
        Run independent node sequences in chunks.

        tokens:
            [N, T, D]

        Chunking is along N, not along the temporal dimension.
        """

        chunk_size = self.transformer_chunk_size

        if (
            chunk_size is None
            or chunk_size <= 0
            or tokens.size(0) <= chunk_size
        ):
            return self.transformer(tokens)

        z_chunks = []

        for start in range(
            0,
            tokens.size(0),
            chunk_size,
        ):
            end = min(
                start + chunk_size,
                tokens.size(0),
            )

            z_chunk = self.transformer(
                tokens[start:end]
            )

            z_chunks.append(z_chunk)

        return torch.cat(
            z_chunks,
            dim=0,
        )

    def _temporal_encode(
        self,
        x,
        edge_index,
        edge_attr=None,
        x_history=None,
        edge_index_history=None,
        edge_attr_history=None,
    ):
        """
        Compute temporally contextualized node representations.
        """

        encoded_history = self._build_snapshot_history(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            x_history=x_history,
            edge_index_history=edge_index_history,
            edge_attr_history=edge_attr_history,
        )

        tokens = self._make_node_tokens(
            encoded_history
        )

        z = self._run_transformer_chunked(
            tokens
        )

        # CLS summarizes the temporal trajectory of each node.
        h = z[:, 0, :]

        return h

    def forward(
        self,
        x,
        edge_index,
        edge_attr=None,
        isnap=1,
        previous_embeddings=None,
        *args,
        **kwargs,
    ):
        """
        Predict one output vector/value per node.

        Optional kwargs:
            x_history
            edge_index_history
            edge_attr_history

        `isnap` and `previous_embeddings` are kept for compatibility with
        the existing training framework.
        """

        x_history = kwargs.get(
            "x_history",
            None,
        )

        edge_index_history = kwargs.get(
            "edge_index_history",
            None,
        )

        edge_attr_history = kwargs.get(
            "edge_attr_history",
            None,
        )

        h = self._temporal_encode(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            x_history=x_history,
            edge_index_history=edge_index_history,
            edge_attr_history=edge_attr_history,
        )

        h = self.mlp1(h)
        h = F.relu(h)

        h = self.postprocess1(h)

        return h

    def node_embed(
        self,
        x,
        edge_index,
        edge_attr=None,
        isnap=1,
        previous_embeddings=None,
        *args,
        **kwargs,
    ):
        """
        Return the temporal node representation before the final
        regression layer.
        """

        x_history = kwargs.get(
            "x_history",
            None,
        )

        edge_index_history = kwargs.get(
            "edge_index_history",
            None,
        )

        edge_attr_history = kwargs.get(
            "edge_attr_history",
            None,
        )

        h = self._temporal_encode(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            x_history=x_history,
            edge_index_history=edge_index_history,
            edge_attr_history=edge_attr_history,
        )

        h = self.mlp1(h)

        return h

### EvoDiff

from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Module
from torch_geometric.nn.conv import MessagePassing


class DirectedDiffusionConv(MessagePassing):
    """
    Directed bidirectional diffusion convolution with optional parameter evolution.

    The layer computes a shared identity term and separate forward/backward
    diffusion terms:

        H = T_0(X) W_0
            + sum_k T_k(P_out) X W_out,k
            + sum_k T_k(P_in)  X W_in,k

    where T_k follows the recurrence used by DConv:

        T_0(X) = X
        T_1(P, X) = P X
        T_k(P, X) = 2 P T_{k-1}(P, X) - T_{k-2}(P, X)

    K is the total number of diffusion orders, including order zero.
    Therefore:
        K=1 -> identity only
        K=2 -> identity + one-hop diffusion
        K=3 -> identity + one-hop + second-order recurrence

    Evolution modes
    ---------------
    static:
        Standard shared parameters across all snapshots.

    operator:
        The temporal state gates each diffusion term, while the projection
        matrices remain shared.

    low_rank:
        The temporal state produces low-rank adaptations of each projection
        matrix.
    """

    SUPPORTED_EVOLUTION_MODES = {"static", "operator", "low_rank"}

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        K: int = 2,
        evolution_mode: str = "static",
        state_dim: int = 8,
        evolution_rank: int = 4,
        bias: bool = True,
    ) -> None:
        super().__init__(aggr="add", flow="source_to_target")

        if K < 1:
            raise ValueError("K must be at least 1.")

        if evolution_mode not in self.SUPPORTED_EVOLUTION_MODES:
            raise ValueError(
                f"Unsupported evolution_mode={evolution_mode!r}. "
                f"Choose from {sorted(self.SUPPORTED_EVOLUTION_MODES)}."
            )

        if evolution_mode != "static" and state_dim < 1:
            raise ValueError("state_dim must be positive for evolving models.")

        if evolution_rank < 1:
            raise ValueError("evolution_rank must be positive.")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.K = K
        self.evolution_mode = evolution_mode
        self.state_dim = state_dim
        self.evolution_rank = evolution_rank

        # One identity term plus forward/backward terms for orders 1,...,K-1.
        self.num_terms = 1 + 2 * (K - 1)

        self.weight = torch.nn.Parameter(
            torch.empty(
                self.num_terms,
                in_channels,
                out_channels,
            )
        )

        if bias:
            self.bias = torch.nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter("bias", None)

        if evolution_mode == "operator":
            # Initialized to zero, so gates initially equal one:
            # gate = 1 + tanh(0) = 1.
            self.operator_state_projection = torch.nn.Linear(
                state_dim,
                self.num_terms,
            )
        else:
            self.operator_state_projection = None

        if evolution_mode == "low_rank":
            # For each diffusion term:
            #
            # delta W_t = U diag(c_t) V
            #
            # where c_t is generated from the temporal state.
            self.adapter_u = torch.nn.Parameter(
                torch.empty(
                    self.num_terms,
                    in_channels,
                    evolution_rank,
                )
            )
            self.adapter_v = torch.nn.Parameter(
                torch.empty(
                    self.num_terms,
                    evolution_rank,
                    out_channels,
                )
            )

            self.adapter_state_projection = torch.nn.Linear(
                state_dim,
                self.num_terms * evolution_rank,
            )
        else:
            self.register_parameter("adapter_u", None)
            self.register_parameter("adapter_v", None)
            self.adapter_state_projection = None

        self.reset_parameters()

    def reset_parameters(self) -> None:
        torch.nn.init.xavier_uniform_(self.weight)

        if self.bias is not None:
            torch.nn.init.zeros_(self.bias)

        if self.operator_state_projection is not None:
            torch.nn.init.zeros_(self.operator_state_projection.weight)
            torch.nn.init.zeros_(self.operator_state_projection.bias)

        if self.adapter_u is not None:
            torch.nn.init.xavier_uniform_(self.adapter_u)

        if self.adapter_v is not None:
            torch.nn.init.zeros_(self.adapter_v)

        if self.adapter_state_projection is not None:
            torch.nn.init.zeros_(self.adapter_state_projection.weight)
            torch.nn.init.zeros_(self.adapter_state_projection.bias)

    def message(self, x_j: Tensor, norm: Tensor) -> Tensor:
        return norm.unsqueeze(-1) * x_j

    @staticmethod
    def _prepare_edge_weight(
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Optional[Tensor],
    ) -> Tensor:
        num_edges = edge_index.size(1)

        if edge_weight is None:
            return torch.ones(
                num_edges,
                device=x.device,
                dtype=x.dtype,
            )

        edge_weight = edge_weight.to(
            device=x.device,
            dtype=x.dtype,
        )

        if edge_weight.dim() > 1:
            edge_weight = edge_weight.squeeze(-1)

        if edge_weight.dim() != 1:
            raise ValueError(
                "edge_weight must have shape [num_edges] or [num_edges, 1]."
            )

        if edge_weight.numel() != num_edges:
            raise ValueError(
                "edge_weight and edge_index contain different numbers of edges."
            )

        return edge_weight

    @staticmethod
    def _compute_transition_data(
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Returns:
            norm_out:
                Normalization for original source -> target edges.

            reverse_edge_index:
                Edges target -> source.

            norm_in:
                Normalization for the reversed edges.

        For edge source -> target:

            norm_out = w(source, target) / out_degree(source)

        For the reverse transition target -> source:

            norm_in = w(source, target) / in_degree(target)
        """
        num_nodes = x.size(0)
        source, target = edge_index

        out_degree = torch.zeros(
            num_nodes,
            device=x.device,
            dtype=x.dtype,
        )
        in_degree = torch.zeros(
            num_nodes,
            device=x.device,
            dtype=x.dtype,
        )

        out_degree.scatter_add_(0, source, edge_weight)
        in_degree.scatter_add_(0, target, edge_weight)

        out_degree_inv = torch.zeros_like(out_degree)
        in_degree_inv = torch.zeros_like(in_degree)

        nonzero_out = out_degree != 0
        nonzero_in = in_degree != 0

        out_degree_inv[nonzero_out] = 1.0 / out_degree[nonzero_out]
        in_degree_inv[nonzero_in] = 1.0 / in_degree[nonzero_in]

        norm_out = edge_weight * out_degree_inv[source]

        reverse_edge_index = torch.stack(
            [target, source],
            dim=0,
        )
        norm_in = edge_weight * in_degree_inv[target]

        return norm_out, reverse_edge_index, norm_in

    def _compute_diffusion_terms(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor,
    ) -> Tensor:
        """
        Compute all structural terms before feature projection.

        Output shape:
            [num_terms, num_nodes, in_channels]

        Term ordering:
            0: identity
            1,...,K-1: forward diffusion
            K,...,2K-2: backward diffusion
        """
        terms = [x]

        if self.K == 1:
            return torch.stack(terms, dim=0)

        norm_out, reverse_edge_index, norm_in = (
            self._compute_transition_data(
                x=x,
                edge_index=edge_index,
                edge_weight=edge_weight,
            )
        )

        out_previous_previous = x
        in_previous_previous = x

        out_previous = self.propagate(
            edge_index,
            x=x,
            norm=norm_out,
            size=None,
        )
        in_previous = self.propagate(
            reverse_edge_index,
            x=x,
            norm=norm_in,
            size=None,
        )

        forward_terms = [out_previous]
        backward_terms = [in_previous]

        for _ in range(2, self.K):
            out_current = self.propagate(
                edge_index,
                x=out_previous,
                norm=norm_out,
                size=None,
            )
            out_current = (
                2.0 * out_current
                - out_previous_previous
            )

            in_current = self.propagate(
                reverse_edge_index,
                x=in_previous,
                norm=norm_in,
                size=None,
            )
            in_current = (
                2.0 * in_current
                - in_previous_previous
            )

            forward_terms.append(out_current)
            backward_terms.append(in_current)

            out_previous_previous = out_previous
            out_previous = out_current

            in_previous_previous = in_previous
            in_previous = in_current

        terms.extend(forward_terms)
        terms.extend(backward_terms)

        return torch.stack(terms, dim=0)

    def _effective_weights(
        self,
        state: Optional[Tensor],
    ) -> Tensor:
        """
        Return effective projection matrices.

        Shape:
            [num_terms, in_channels, out_channels]
        """
        if self.evolution_mode != "low_rank":
            return self.weight

        if state is None:
            raise ValueError(
                "A temporal state is required when "
                "evolution_mode='low_rank'."
            )

        if state.dim() != 1:
            raise ValueError(
                "DirectedDiffusionConv currently expects one global "
                "state vector with shape [state_dim]."
            )

        coefficients = self.adapter_state_projection(state)
        coefficients = coefficients.view(
            self.num_terms,
            self.evolution_rank,
        )

        coefficients = torch.tanh(coefficients)

        delta_weight = torch.einsum(
            "tir,tr,tro->tio",
            self.adapter_u,
            coefficients,
            self.adapter_v,
        )

        return self.weight + delta_weight

    def _operator_gates(
        self,
        state: Optional[Tensor],
    ) -> Optional[Tensor]:
        if self.evolution_mode != "operator":
            return None

        if state is None:
            raise ValueError(
                "A temporal state is required when "
                "evolution_mode='operator'."
            )

        if state.dim() != 1:
            raise ValueError(
                "DirectedDiffusionConv currently expects one global "
                "state vector with shape [state_dim]."
            )

        logits = self.operator_state_projection(state)

        # Starts exactly from the static model and permits both suppression
        # and amplification of each structural term.
        return 1.0 + torch.tanh(logits)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Optional[Tensor] = None,
        state: Optional[Tensor] = None,
    ) -> Tensor:
        x = x.float()
        edge_index = edge_index.long()

        edge_weight = self._prepare_edge_weight(
            x=x,
            edge_index=edge_index,
            edge_weight=edge_weight,
        )

        terms = self._compute_diffusion_terms(
            x=x,
            edge_index=edge_index,
            edge_weight=edge_weight,
        )

        effective_weight = self._effective_weights(state)

        projected_terms = torch.einsum(
            "tni,tio->tno",
            terms,
            effective_weight,
        )

        gates = self._operator_gates(state)

        if gates is not None:
            projected_terms = (
                projected_terms
                * gates[:, None, None]
            )

        output = projected_terms.sum(dim=0)

        if self.bias is not None:
            output = output + self.bias

        return output


from typing import Dict, Iterable, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Module
from torch_geometric.nn import ChebConv


class LowRankAdapter(Module):
    """
    Residual low-rank adapter:

        Adapter(h) = scale * h A B

    with:
        A in R^{d_in x rank}
        B in R^{rank x d_out}

    B is initialized to zero, so the adapter initially contributes exactly
    zero and the model starts from the static backbone.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        rank: int = 4,
        alpha: float = 1.0,
        bias: bool = False,
    ) -> None:
        super().__init__()

        if rank < 1:
            raise ValueError("rank must be at least 1.")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank

        self.lora_a = torch.nn.Parameter(
            torch.empty(in_channels, rank)
        )
        self.lora_b = torch.nn.Parameter(
            torch.empty(rank, out_channels)
        )

        if bias:
            self.bias = torch.nn.Parameter(
                torch.zeros(out_channels)
            )
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        torch.nn.init.kaiming_uniform_(
            self.lora_a,
            a=5 ** 0.5,
        )

        # Zero initialization guarantees equivalence to the base model
        # before online adaptation.
        torch.nn.init.zeros_(self.lora_b)

        if self.bias is not None:
            torch.nn.init.zeros_(self.bias)

    def forward(self, x: Tensor) -> Tensor:
        output = self.scale * (
            (x @ self.lora_a) @ self.lora_b
        )

        if self.bias is not None:
            output = output + self.bias

        return output


class NodeEvolvingDiffusion(Module):
    """
    Node-level temporal graph forecaster with controlled parameter evolution.

    The graph forward pass is a standard multi-layer ChebNet or directed
    diffusion network. Temporal modelling is performed through parameter
    evolution across live-update snapshots rather than through recurrent
    node embeddings or graph-level state encoders.

    Parameters
    ----------
    graph_operator:
        "diffusion" or "cheb".

    num_layers:
        Number of graph convolution layers.

    adaptation_strategy:
        "full":
            All model parameters are updated during online adaptation.

        "selective":
            Only the modules listed in selective_modules are updated.

        "low_rank":
            The pretrained/static backbone is frozen and only residual
            low-rank adapters are updated.

    evolution_rule:
        "carry":
            The parameters obtained after snapshot t are directly used to
            initialize training at snapshot t+1.

        "delta_momentum":
            Before snapshot t+1, parameters are extrapolated along an EMA of
            previous parameter changes.

    selective_modules:
        Valid module groups are:
            "pre"
            "convs"
            "adapters"
            "mlp"
            "head"

        Used only when adaptation_strategy="selective".

    evolve_only:
        Optional finer filter over parameter names used by the parameter
        dynamics. For example:

            ("convs", "adapters")

        means that delta momentum is applied only to matching parameters.
        None means all currently trainable parameters.
    """

    SUPPORTED_GRAPH_OPERATORS = {
        "diffusion",
        "cheb",
    }

    SUPPORTED_ADAPTATION_STRATEGIES = {
        "full",
        "selective",
        "low_rank",
    }

    SUPPORTED_EVOLUTION_RULES = {
        "carry",
        "delta_momentum",
    }

    SUPPORTED_MODULE_GROUPS = {
        "pre",
        "convs",
        "adapters",
        "mlp",
        "head",
    }

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 1,
        K: int = 2,
        dropout: float = 0.0,
        graph_operator: str = "diffusion",
        num_layers: int = 2,
        adaptation_strategy: str = "full",
        evolution_rule: str = "carry",
        selective_modules: Sequence[str] = (
            "convs",
            "mlp",
            "head"
        ),
        low_rank_rank: int = 4,
        low_rank_alpha: float = 1.0,
        dynamics_beta: float = 0.5,
        dynamics_ema: float = 0.9,
        evolve_only: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__()

        if graph_operator not in self.SUPPORTED_GRAPH_OPERATORS:
            raise ValueError(
                f"Unsupported graph_operator={graph_operator!r}. "
                f"Choose from "
                f"{sorted(self.SUPPORTED_GRAPH_OPERATORS)}."
            )

        if (
            adaptation_strategy
            not in self.SUPPORTED_ADAPTATION_STRATEGIES
        ):
            raise ValueError(
                "Unsupported adaptation_strategy="
                f"{adaptation_strategy!r}. Choose from "
                f"{sorted(self.SUPPORTED_ADAPTATION_STRATEGIES)}."
            )

        if evolution_rule not in self.SUPPORTED_EVOLUTION_RULES:
            raise ValueError(
                f"Unsupported evolution_rule={evolution_rule!r}. "
                f"Choose from "
                f"{sorted(self.SUPPORTED_EVOLUTION_RULES)}."
            )

        if num_layers < 1:
            raise ValueError("num_layers must be at least 1.")

        if K < 1:
            raise ValueError("K must be at least 1.")

        if not 0.0 <= dynamics_ema < 1.0:
            raise ValueError(
                "dynamics_ema must be in [0, 1)."
            )

        unknown_groups = (
            set(selective_modules)
            - self.SUPPORTED_MODULE_GROUPS
        )

        if unknown_groups:
            raise ValueError(
                "Unknown selective module groups: "
                f"{sorted(unknown_groups)}."
            )

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.K = K
        self.dropout_rate = dropout

        self.graph_operator = graph_operator
        self.num_layers = num_layers

        self.adaptation_strategy = adaptation_strategy
        self.evolution_rule = evolution_rule
        self.selective_modules = tuple(selective_modules)

        self.low_rank_rank = low_rank_rank
        self.low_rank_alpha = low_rank_alpha

        self.dynamics_beta = dynamics_beta
        self.dynamics_ema = dynamics_ema

        self.evolve_only = (
            tuple(evolve_only)
            if evolve_only is not None
            else None
        )

        self.pre = torch.nn.Linear(
            input_dim,
            hidden_dim,
        )

        self.convs = torch.nn.ModuleList()

        for _ in range(num_layers):
            if graph_operator == "diffusion":
                conv = DirectedDiffusionConv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                    K=K,

                    # The new parameter evolution is external to the
                    # forward pass. The convolution itself is static.
                    evolution_mode="static",

                    # These values are irrelevant in static mode but may
                    # still be required by the existing constructor.
                    state_dim=1,
                    evolution_rank=1,
                    bias=True,
                )

            else:
                conv = ChebConv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                    K=K,
                )

            self.convs.append(conv)

        # One adapter after each graph convolution.
        #
        # With low-rank adaptation:
        #
        # h_l = Conv_l(h_{l-1}) + Adapter_l(h_{l-1})
        #
        # This is equivalent to learning a low-rank residual change to the
        # layer transformation while keeping the base operator frozen.
        self.adapters = torch.nn.ModuleList(
            [
                LowRankAdapter(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                    rank=low_rank_rank,
                    alpha=low_rank_alpha,
                    bias=False,
                )
                for _ in range(num_layers)
            ]
        )

        self.mlp1 = torch.nn.Linear(
            hidden_dim,
            hidden_dim,
        )

        self.post = torch.nn.Linear(
            hidden_dim,
            output_dim,
        )

        self.dropout = torch.nn.Dropout(dropout)

        # These dictionaries are deliberately not model parameters.
        # They describe the across-snapshot parameter dynamics.
        self._snapshot_start_parameters: Dict[str, Tensor] = {}
        self._parameter_velocity: Dict[str, Tensor] = {}

        self.reset_parameters()
        self.configure_trainable_parameters()

    def reset_parameters(self) -> None:
        self.pre.reset_parameters()

        for conv in self.convs:
            conv.reset_parameters()

        for adapter in self.adapters:
            adapter.reset_parameters()

        self.mlp1.reset_parameters()
        self.post.reset_parameters()

        self.reset_evolution_state()

    @staticmethod
    def _prepare_edge_weight(
        edge_attr: Optional[Tensor],
    ) -> Optional[Tensor]:
        if edge_attr is None:
            return None

        edge_weight = edge_attr.float()

        if edge_weight.dim() > 1:
            edge_weight = edge_weight.squeeze(-1)

        if edge_weight.dim() != 1:
            raise ValueError(
                "edge_attr must have shape [num_edges] "
                "or [num_edges, 1]."
            )

        return edge_weight

    def _parameter_group(
        self,
        parameter_name: str,
    ) -> str:
        if parameter_name.startswith("pre."):
            return "pre"

        if parameter_name.startswith("convs."):
            return "convs"

        if parameter_name.startswith("adapters."):
            return "adapters"

        if parameter_name.startswith("mlp1."):
            return "mlp"

        if parameter_name.startswith("post."):
            return "head"

        raise ValueError(
            f"Could not determine module group for "
            f"parameter {parameter_name!r}."
        )

    def configure_trainable_parameters(self) -> None:
        """
        Configure requires_grad according to the adaptation strategy.

        Call this again after changing adaptation_strategy manually.
        """
        if self.adaptation_strategy == "full":
            for parameter in self.parameters():
                parameter.requires_grad = True

            # Adapters are disabled in the forward pass under "full",
            # therefore there is no reason to optimize them.
            for parameter in self.adapters.parameters():
                parameter.requires_grad = False

            return

        if self.adaptation_strategy == "low_rank":
            # Freeze the full backbone.
            for parameter in self.parameters():
                parameter.requires_grad = False

            # Adapt graph transformations through low-rank residuals.
            for parameter in self.adapters.parameters():
                parameter.requires_grad = True

            # Keep the prediction head adaptable by default. This is useful
            # for temporal target drift and costs very few parameters.
            for parameter in self.post.parameters():
                parameter.requires_grad = True

            return

        # Selective adaptation.
        for name, parameter in self.named_parameters():
            group = self._parameter_group(name)

            parameter.requires_grad = (
                group in self.selective_modules
            )

    def trainable_parameter_names(self) -> Tuple[str, ...]:
        return tuple(
            name
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
        )

    def trainable_parameters(self) -> Iterable[Tensor]:
        return (
            parameter
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    def count_trainable_parameters(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    def _use_low_rank_adapters(self) -> bool:
        return self.adaptation_strategy == "low_rank" or (
            self.adaptation_strategy == "selective"
            and "adapters" in self.selective_modules
        )

    def _is_evolved_parameter(
        self,
        name: str,
        parameter: Tensor,
    ) -> bool:
        if not parameter.requires_grad:
            return False

        if self.evolve_only is None:
            return True

        return any(
            token in name
            for token in self.evolve_only
        )

    @torch.no_grad()
    def reset_evolution_state(self) -> None:
        """
        Remove parameter velocity and stored snapshot initialization.

        This should be called:
        - before a new independent run;
        - after reset_parameters();
        - when starting a new fold or random seed.
        """
        self._snapshot_start_parameters = {}
        self._parameter_velocity = {}

    @torch.no_grad()
    def prepare_for_snapshot(self) -> None:
        """
        Prepare model parameters before fitting the next snapshot.

        carry:
            No extrapolation. Current parameters are used directly.

        delta_momentum:
            Apply the previous velocity before optimization:

                theta <- theta + beta * velocity

        After optional extrapolation, store the initial parameter state used
        to fit the current snapshot.
        """
        if self.evolution_rule == "delta_momentum":
            for name, parameter in self.named_parameters():
                if not self._is_evolved_parameter(
                    name,
                    parameter,
                ):
                    continue

                velocity = self._parameter_velocity.get(name)

                if velocity is not None:
                    parameter.add_(
                        self.dynamics_beta
                        * velocity.to(
                            device=parameter.device,
                            dtype=parameter.dtype,
                        )
                    )

        self._snapshot_start_parameters = {
            name: parameter.detach().clone()
            for name, parameter in self.named_parameters()
            if self._is_evolved_parameter(
                name,
                parameter,
            )
        }

    @torch.no_grad()
    def finalize_snapshot(self) -> None:
        """
        Update the parameter velocity after fitting one snapshot.

        Let theta_start be the parameters immediately after
        prepare_for_snapshot(), and theta_end the parameters after online
        optimization.

            delta_t = theta_end - theta_start

            velocity_t =
                rho * velocity_{t-1}
                + (1-rho) * delta_t

        The resulting velocity is used to initialize the next snapshot when
        evolution_rule="delta_momentum".
        """
        if not self._snapshot_start_parameters:
            raise RuntimeError(
                "prepare_for_snapshot() must be called before "
                "finalize_snapshot()."
            )

        for name, parameter in self.named_parameters():
            start_parameter = (
                self._snapshot_start_parameters.get(name)
            )

            if start_parameter is None:
                continue

            delta = (
                parameter.detach()
                - start_parameter.to(
                    device=parameter.device,
                    dtype=parameter.dtype,
                )
            )

            previous_velocity = (
                self._parameter_velocity.get(name)
            )

            if previous_velocity is None:
                velocity = delta.clone()
            else:
                velocity = (
                    self.dynamics_ema
                    * previous_velocity.to(
                        device=delta.device,
                        dtype=delta.dtype,
                    )
                    + (1.0 - self.dynamics_ema)
                    * delta
                )

            self._parameter_velocity[name] = (
                velocity.detach().clone()
            )

        self._snapshot_start_parameters = {}

    def get_evolution_state(
        self,
        cpu: bool = True,
    ) -> Dict[str, Dict[str, Tensor]]:
        """
        Return parameter-dynamics state for checkpointing.
        """
        velocity = {}

        for name, value in self._parameter_velocity.items():
            copied = value.detach().clone()

            if cpu:
                copied = copied.cpu()

            velocity[name] = copied

        return {
            "parameter_velocity": velocity,
        }

    def load_evolution_state(
        self,
        state: Optional[Dict[str, Dict[str, Tensor]]],
    ) -> None:
        """
        Restore parameter velocity from a checkpoint.
        """
        self.reset_evolution_state()

        if state is None:
            return

        velocity = state.get(
            "parameter_velocity",
            {},
        )

        self._parameter_velocity = {
            name: value.detach().clone()
            for name, value in velocity.items()
        }

    def _encode(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Optional[Tensor],
        apply_dropout: bool,
    ) -> Tensor:
        h = self.pre(x.float())
        h = F.relu(h)

        if apply_dropout:
            h = self.dropout(h)

        use_adapters = self._use_low_rank_adapters()

        for conv, adapter in zip(
            self.convs,
            self.adapters,
        ):
            residual_input = h

            if self.graph_operator == "diffusion":
                h = conv(
                    x=h,
                    edge_index=edge_index.long(),
                    edge_weight=edge_weight,

                    # The convolution no longer receives temporal state.
                    state=None,
                )

            else:
                h = conv(
                    h,
                    edge_index.long(),
                    edge_weight,
                )

            if use_adapters:
                h = h + adapter(residual_input)

            h = F.relu(h)

            if apply_dropout:
                h = self.dropout(h)

        h = self.mlp1(h)
        h = F.relu(h)

        if apply_dropout:
            h = self.dropout(h)

        return h

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None,
        *args,
        **kwargs,
    ) -> Tensor:
        edge_weight = self._prepare_edge_weight(
            edge_attr
        )

        h = self._encode(
            x=x,
            edge_index=edge_index,
            edge_weight=edge_weight,
            apply_dropout=True,
        )

        return self.post(h).float()

    def node_embed(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None,
        *args,
        **kwargs,
    ) -> Tensor:
        edge_weight = self._prepare_edge_weight(
            edge_attr
        )

        return self._encode(
            x=x,
            edge_index=edge_index,
            edge_weight=edge_weight,
            apply_dropout=False,
        )

class NodeGeneformerDCRNN(torch.nn.Module):
    def __init__(
        self,
        input_dim,
        geneformer_dim=768,
        hidden_dim=128,
        output_dim=1,
        K=2,
        dropout=0.1,
    ):
        super(NodeGeneformerDCRNN, self).__init__()

        # --------------------------------------------------
        # Geneformer adapter
        # 3-layer MLP over pretrained gene embeddings
        # --------------------------------------------------
        self.gf_mlp1 = torch.nn.Linear(
            geneformer_dim,
            hidden_dim,
        )

        self.gf_mlp2 = torch.nn.Linear(
            hidden_dim,
            hidden_dim,
        )

        self.gf_mlp3 = torch.nn.Linear(
            hidden_dim,
            hidden_dim,
        )

        # --------------------------------------------------
        # Raw node feature projection
        # --------------------------------------------------
        self.x_proj = torch.nn.Linear(
            input_dim,
            hidden_dim,
        )

        # --------------------------------------------------
        # Fuse current expression/features + Geneformer
        # --------------------------------------------------
        self.fusion = torch.nn.Linear(
            2 * hidden_dim,
            hidden_dim,
        )

        # --------------------------------------------------
        # Temporal graph model
        # --------------------------------------------------
        self.dcrnn = DCRNN(
            hidden_dim,
            hidden_dim,
            K,
        )

        # --------------------------------------------------
        # Downstream prediction head
        # --------------------------------------------------
        self.mlp1 = torch.nn.Linear(
            hidden_dim,
            hidden_dim,
        )

        self.mlp2 = torch.nn.Linear(
            hidden_dim,
            hidden_dim,
        )

        self.post = torch.nn.Linear(
            hidden_dim,
            output_dim,
        )

        self.dropout = torch.nn.Dropout(dropout)

    def reset_parameters(self):
        self.gf_mlp1.reset_parameters()
        self.gf_mlp2.reset_parameters()
        self.gf_mlp3.reset_parameters()

        self.x_proj.reset_parameters()
        self.fusion.reset_parameters()

        # PyG Temporal DCRNN usually exposes reset_parameters
        if hasattr(self.dcrnn, "reset_parameters"):
            self.dcrnn.reset_parameters()

        self.mlp1.reset_parameters()
        self.mlp2.reset_parameters()
        self.post.reset_parameters()

    def _prepare_inputs(
        self,
        x,
        geneformer_gene_emb,
    ):
        if x is None:
            raise ValueError("x must be provided")

        if geneformer_gene_emb is None:
            raise ValueError(
                "geneformer_gene_emb must be provided"
            )

        if x.dim() != 2:
            raise ValueError(
                f"x must be 2D, got shape {tuple(x.shape)}"
            )

        if geneformer_gene_emb.dim() != 2:
            raise ValueError(
                "geneformer_gene_emb must be 2D, "
                f"got shape {tuple(geneformer_gene_emb.shape)}"
            )

        if geneformer_gene_emb.size(0) != x.size(0):
            raise ValueError(
                f"Mismatch in number of nodes: "
                f"x has {x.size(0)}, "
                f"geneformer_gene_emb has "
                f"{geneformer_gene_emb.size(0)}"
            )

        # ----------------------------------------------
        # Geneformer adapter
        # ----------------------------------------------
        gf = self.gf_mlp1(
            geneformer_gene_emb.float()
        )
        gf = F.relu(gf)
        gf = self.dropout(gf)

        gf = self.gf_mlp2(gf)
        gf = F.relu(gf)
        gf = self.dropout(gf)

        gf = self.gf_mlp3(gf)
        gf = F.relu(gf)
        gf = self.dropout(gf)

        # ----------------------------------------------
        # Current node features
        # ----------------------------------------------
        x_h = self.x_proj(x.float())
        x_h = F.relu(x_h)
        x_h = self.dropout(x_h)

        # ----------------------------------------------
        # Fusion
        # ----------------------------------------------
        h = torch.cat(
            [x_h, gf],
            dim=-1,
        )

        h = self.fusion(h)
        h = F.relu(h)
        h = self.dropout(h)

        return h

    def forward(
        self,
        x,
        edge_index,
        edge_attr=None,
        geneformer_gene_emb=None,
        *args,
        **kwargs
    ):
        """
        x:
            [num_nodes, input_dim]

        geneformer_gene_emb:
            [num_nodes, geneformer_dim]

        edge_index:
            [2, num_edges]

        edge_attr:
            optional edge weights
        """

        h = self._prepare_inputs(
            x=x,
            geneformer_gene_emb=geneformer_gene_emb,
        )

        # ----------------------------------------------
        # Edge weights
        # ----------------------------------------------
        edge_weight = edge_attr

        if edge_weight is not None:
            edge_weight = edge_weight.float()

            if edge_weight.dim() > 1:
                edge_weight = edge_weight.squeeze(-1)

        # ----------------------------------------------
        # DCRNN
        # ----------------------------------------------
        h = self.dcrnn(
            h,
            edge_index.long(),
            edge_weight,
        )

        h = F.relu(h)
        h = self.dropout(h)

        # ----------------------------------------------
        # Prediction head
        # ----------------------------------------------
        h = self.mlp1(h)
        h = F.relu(h)
        h = self.dropout(h)

        h = self.mlp2(h)
        h = F.relu(h)
        h = self.dropout(h)

        h = self.post(h)

        return h.float()

    def node_embed(
        self,
        x,
        edge_index,
        edge_attr=None,
        geneformer_gene_emb=None,
        *args,
        **kwargs
    ):
        """
        Return node embeddings after Geneformer fusion + DCRNN,
        before the final regression head.
        """

        h = self._prepare_inputs(
            x=x,
            geneformer_gene_emb=geneformer_gene_emb,
        )

        edge_weight = edge_attr

        if edge_weight is not None:
            edge_weight = edge_weight.float()

            if edge_weight.dim() > 1:
                edge_weight = edge_weight.squeeze(-1)

        h = self.dcrnn(
            h,
            edge_index.long(),
            edge_weight,
        )

        h = F.relu(h)

        h = self.mlp1(h)
        h = F.relu(h)

        h = self.mlp2(h)

        return h.float()