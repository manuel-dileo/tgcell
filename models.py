import torch
import torch.nn.functional as F
from torch.nn import BCEWithLogitsLoss, GRUCell, CrossEntropyLoss
from torch_geometric.data import Data

import torch_geometric.transforms as T
from torch_geometric.nn import GCNConv,SAGEConv,GATv2Conv, GINConv, Linear, GATConv, GraphConv, ChebConv

import torch
import numpy as np

from torch_geometric_temporal.nn.recurrent import GConvGRU,  EvolveGCNH, EvolveGCNO, A3TGCN2, DCRNN
from torch_geometric_temporal.nn.attention import STConv
import torch.nn as nn

from torch_geometric.transforms import AddRandomWalkPE

from collections import defaultdict

dataset_dim = {
    'bitcoinotc': {
        'input_dim': 1,
        'hidden_dim': 100
    },
    'reddit-title': {
        'input_dim': 1,
        'hidden_dim': 152,
    },
    'email-eu': {
        'input_dim': 1,
        'hidden_dim': 128
    },
    'ppi':{
        'input_dim': 1,
        'hidden_dim': 2
    },
    'grn':{
        'input_dim': 5,
        'hidden_dim': 32, 
    },
    'montevideobus':{
        'input_dim': 4,
        'hidden_dim': 128
    }
}

SCGPT_DIM = 512
SCFOUNDATION_DIM = 512
GENEFORMER_DIM = 768

def load_model(model_str, dataset, num_nodes=None):
    emb = None
    if model_str == 'evolvegcn':
        model = EvolveGCN(input_dim = dataset_dim[dataset]['input_dim'], hidden_dim=dataset_dim[dataset]['hidden_dim'])
    elif model_str == 'tgcellcheb':
        model = TGCellCheb(input_dim = dataset_dim[dataset]['input_dim'], hidden_dim=dataset_dim[dataset]['hidden_dim'])
    elif model_str == 'gcn' or model_str == 'chebnet' or model_str == 'gat':
        model = GNCA(input_dim = dataset_dim[dataset]['input_dim'], num_gnn_layers=2, hidden_dim=dataset_dim[dataset]['hidden_dim'], layer = model_str)
    elif model_str == 'roland':
        model = ROLAND(input_dim = dataset_dim[dataset]['input_dim'], num_gnn_layers=2, hidden_dim=dataset_dim[dataset]['hidden_dim'])
    elif model_str == 'tgnnmem':
        model = TGNNMEM(input_dim = dataset_dim[dataset]['input_dim'], num_gnn_layers=2, hidden_dim=dataset_dim[dataset]['hidden_dim'])
    elif model_str == 'scgpt':
        model = LinkScGPTX(input_dim = dataset_dim[dataset]['input_dim'], scgpt_dim = SCGPT_DIM, hidden_dim=dataset_dim[dataset]['hidden_dim'])
    elif model_str == 'scfoundation':
        model = LinkScFoundationX(input_dim = dataset_dim[dataset]['input_dim'], scfoundation_dim = SCFOUNDATION_DIM, hidden_dim=dataset_dim[dataset]['hidden_dim'])
    elif model_str == 'geneformer':
        model = LinkGeneformerX(input_dim = dataset_dim[dataset]['input_dim'], geneformer_dim = GENEFORMER_DIM, hidden_dim=dataset_dim[dataset]['hidden_dim'])
    elif model_str == 'dygformer':
        model = Dygformer(
            input_dim=dataset_dim[dataset]['input_dim'],
            hidden_dim=dataset_dim[dataset]['hidden_dim']
        )
    elif model_str == 'atgcn':
        model = A3TGCN(
            input_dim=dataset_dim[dataset]['input_dim'],
            hidden_dim=dataset_dim[dataset]['hidden_dim'],
            periods=4,
            batch_size=1,
        )
    elif model_str == 'stconv':
        model = STConvModel(
            input_dim=dataset_dim[dataset]['input_dim'],
            hidden_dim=dataset_dim[dataset]['hidden_dim'],
            num_nodes=num_nodes,
            kernel_size=2,
            K=2,
        )
    elif model_str == 'tgcell':
        model = TGCellModel(
            input_dim=dataset_dim[dataset]['input_dim'],
            hidden_dim=dataset_dim[dataset]['hidden_dim'],
            K=2,
        )

    elif model_str == 'graphgps':
        model = GraphGPSModel(
            input_dim=dataset_dim[dataset]['input_dim'],
            hidden_dim=dataset_dim[dataset]['hidden_dim'],
            num_layers=2,
            heads=4,
            dropout=0.1,
            attn_type="performer",
            pe_dim=16,
        )
    return model

def save_trained_model(model, model_str, dataset_str, dataset_name, ns, new_edges_only):
    base = 'trained_models/ne_' if new_edges_only else "trained_models/"
    if model_str == 'roland': 
        torch.save(model.get_memory(), f'{base}{model_str}_{dataset_str}_{dataset_name}_{ns}_mem.pt')
    torch.save(model.state_dict(), f'{base}{model_str}_{dataset_str}_{dataset_name}_{ns}.pt')

def load_trained_model(model_str, path_param, dataset_str, dataset_name, ns, new_edges_only):
    model = load_model(model_str, dataset_str)
    model.load_state_dict(torch.load(path_param, weights_only=False))
    memory = None
    if 'roland' == model_str:
        if new_edges_only:
            memory = torch.load(f'trained_models/ne_{model_str}_{dataset_str}_{dataset_name}_{ns}_mem.pt')
        else:
            memory = torch.load(f'trained_models/{model_str}_{dataset_str}_{dataset_name}_{ns}_mem.pt')
        model.set_memory(memory)
    return model

import torch
import torch.nn as nn
import torch.nn.functional as F

class EvolveGCN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim=128, loss_fn=BCEWithLogitsLoss):
        super(EvolveGCN, self).__init__()
        self.pre = torch.nn.Linear(input_dim,hidden_dim)
        self.evolve = EvolveGCNO(hidden_dim)
        #self.mlp1 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.mlp1 = torch.nn.Linear(4 * hidden_dim, hidden_dim)
        self.post = torch.nn.Linear(hidden_dim, 2)
        #self.post = torch.nn.Linear(hidden_dim, 2)
        
        self.loss_fn = loss_fn()
        self.memory = None
        
    def reset_parameters(self):
        self.post.reset_parameters()

    def forward(self, x, edge_index, edge_label_index, edge_attr, *args, **kwargs):
        h = self.pre(x.float())
        h = self.evolve(h, edge_index, edge_attr)
        h = F.relu(h)
        
        """
        #HADAMARD MLP
        h_src = h[edge_label_index[0]]
        h_dst = h[edge_label_index[1]]
        h_hadamard = torch.mul(h_src, h_dst) #hadamard product
        h = self.mlp1(h_hadamard.float())
        h = h.relu()
        h = self.post(h.float())
        h = torch.sum(h.clone(), dim=-1).clone()
        """

        #Directed decoder
        h_src = h[edge_label_index[0]]
        h_dst = h[edge_label_index[1]]

        h_hadamard = torch.mul(h_src, h_dst)  # hadamard product

        h_pair = torch.cat([h_src, h_dst, h_hadamard, h_src - h_dst], dim=-1)

        h = self.mlp1(h_pair.float())
        h = h.relu()
        h = self.post(h.float())
        h = torch.sum(h.clone(), dim=-1).clone()

        return h

    def node_embed(self, x, edge_index, node_index):
        #Method used by PGExplainer to create its input features
        h = self.pre(x.float())
        h = self.evolve(h, edge_index)
        h = F.relu(h)
        h = h[node_index]
        return h
    
    def loss(self, pred, link_label):
        return self.loss_fn(pred, link_label)

class TGCellCheb(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim=128, loss_fn=BCEWithLogitsLoss):
        super(TGCellCheb, self).__init__()
        self.pre = torch.nn.Linear(input_dim,hidden_dim)
        self.evolve = GConvGRU(hidden_dim, hidden_dim, 2)
        #self.mlp1 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.mlp1 = torch.nn.Linear(4 * hidden_dim, hidden_dim)
        self.post = torch.nn.Linear(hidden_dim, 2)
        
        self.loss_fn = loss_fn()
        
    def reset_parameters(self):
        self.pre.reset_parameters()
        self.mlp1.reset_parameters()
        self.post.reset_parameters()

    def forward(self, x, edge_index, edge_label_index, edge_attr, *args, **kwargs):
        h = self.pre(x.float())
        h = self.evolve(h.float(), edge_index.long(), edge_attr)
        h = F.relu(h)
        
        """
        #HADAMARD MLP
        h_src = h[edge_label_index[0]]
        h_dst = h[edge_label_index[1]]
        h_hadamard = torch.mul(h_src, h_dst) #hadamard product
        h = self.mlp1(h_hadamard.float())
        h = h.relu()
        h = self.post(h.float())
        h = torch.sum(h.clone(), dim=-1).clone()
        """
        
        #Directed decoder
        h_src = h[edge_label_index[0]]
        h_dst = h[edge_label_index[1]]

        h_hadamard = torch.mul(h_src, h_dst)  # hadamard product

        h_pair = torch.cat([h_src, h_dst, h_hadamard, h_src - h_dst], dim=-1)

        h = self.mlp1(h_pair.float())
        h = h.relu()
        h = self.post(h.float())
        h = torch.sum(h.clone(), dim=-1).clone()
        
        return h.float()

    def node_embed(self, x, edge_index, node_index):
        h = self.pre(x.float())
        h = self.evolve(h.double(), edge_index)
        h = F.relu(h)
        h = h[node_index]
        return h.float()
    
    def loss(self, pred, link_label):
        return self.loss_fn(pred, link_label)

class ROLAND(torch.nn.Module):
    def __init__(self, input_dim, num_gnn_layers, hidden_dim, dropout=0.0,\
                 update='gru', loss=BCEWithLogitsLoss):
        
        super(ROLAND, self).__init__()
        self.preprocess1 = Linear(input_dim, hidden_dim)
        self.convs = nn.ModuleList()
        for _ in range(num_gnn_layers):
            self.convs.append(ChebConv(hidden_dim, hidden_dim, K=2))
        self.mlp1 = Linear(4 * hidden_dim,hidden_dim)
        self.postprocess1 = Linear(hidden_dim, 2)
        
        #Initialize the loss function to BCEWithLogitsLoss
        self.loss_fn = loss()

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
                                    
        
    def reset_loss(self,loss=BCEWithLogitsLoss):
        self.loss_fn = loss()
        
    def reset_parameters(self):
        self.preprocess1.reset_parameters()
        for i in range(self.num_gnn_layers):
            self.convs[i].reset_parameters()
            self.updates[i].reset_parameters()
        self.postprocess1.reset_parameters()

    def set_memory(self, embeddings):
        self.previous_embeddings = [embeddings[i].clone().detach() for i in range(self.num_gnn_layers)]

    def get_memory(self):
        return self.previous_embeddings

    def node_embed(self, x, edge_index, node_index):
        current_embeddings = [torch.Tensor([]) for i in range(self.num_gnn_layers)]
        
        #Preprocess node repr
        h = self.preprocess1(x)
        h = h.relu()
        
        #ROLAND forward
        for z in range(self.num_gnn_layers):
            h = self.convs[z](h, edge_index)
            h = h.relu()
            #Embedding Update after first layer
            if self.update=='gru':
                h = self.updates[z](h.float(), self.previous_embeddings[z].float())
            elif self.update=='mlp':
                hin = torch.cat((h,self.previous_embeddings[z].clone()),dim=1)
                h = self.updates[z](hin)
            else:
                h = torch.Tensor((self.tau0 * self.previous_embeddings[z].clone() + (1-self.tau0) * h.clone()).detach().cpu().numpy()).to(self.device)
            current_embeddings[z] = h.clone()

        self.set_memory(current_embeddings)
        
        return h[node_index]

    def update_memory(self, a, b, c): pass

    def forward(self, x, edge_index, edge_attr, edge_label_index=None, isnap=1, previous_embeddings=None, explain=False, *args, **kwargs):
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
                    if explain:
                        h = self.updates[z](h.float(), self.previous_embeddings[z].float())
                    else:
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
            
        """
        
        #HADAMARD MLP
        h_src = h[edge_label_index[0]]
        h_dst = h[edge_label_index[1]]
        h_hadamard = torch.mul(h_src, h_dst) #hadamard product
        h = self.mlp1(h_hadamard.float())
        h = h.relu()
        h = self.postprocess1(h.float())
        h = torch.sum(h.clone(), dim=-1).clone()
        
        #return both 
        #i)the predictions for the current snapshot 
        #ii) the embeddings of current snapshot
        """
        #Directed decoder
        h_src = h[edge_label_index[0]]
        h_dst = h[edge_label_index[1]]

        h_hadamard = torch.mul(h_src, h_dst)  # hadamard product

        h_pair = torch.cat([h_src, h_dst, h_hadamard, h_src - h_dst], dim=-1)

        h = self.mlp1(h_pair.float())
        h = h.relu()
        h = self.postprocess1(h.float())
        h = torch.sum(h.clone(), dim=-1).clone()

        if explain:
            return h.float() #return tuple object may lead to errors for torch_geometric.explain
                
        return h.float(), current_embeddings, None
    
    def loss(self, pred, link_label):
        return self.loss_fn(pred, link_label)


class TGNNMEM(torch.nn.Module):
    def __init__(self,
                 input_dim,
                 num_gnn_layers,
                 hidden_dim,
                 state_dim=64,
                 max_states=1,
                 dropout=0.0,
                 update='gru',
                 loss=BCEWithLogitsLoss):

        super().__init__()

        # --- Node encoder ---
        self.preprocess1 = Linear(input_dim, hidden_dim)
        self.convs = nn.ModuleList([
            ChebConv(hidden_dim, hidden_dim, K=2)
            for _ in range(num_gnn_layers)
        ])

        self.updates = nn.ModuleList()
        self.update = update
        self.num_gnn_layers = num_gnn_layers

        self.previous_embeddings = None

        # --- Edge decoder ---
        self.mlp1 = Linear(hidden_dim, hidden_dim)
        self.postprocess1 = Linear(hidden_dim, 1)

        # --- State mechanism ---
        self.state_proj = Linear(hidden_dim, state_dim)
        self.max_states = max_states

        # state_id → { "state": tensor, "edge_score": dict }
        self.state_memory = dict()
        self.oldest_slot = 0

        # Learnable fusion weight
        self.tau = 2.0                     # decay novelty
        self.alpha = torch.nn.Parameter(torch.tensor(-2.0))  # Starting assigning more imp to GNN

        self.loss_fn = loss()
        #self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

    def _retrieve_state(self, state_emb):
        if len(self.state_memory) == 0:
            return None, None

        sims = []
        for sid, proto in self.state_memory.items():
            sims.append(F.cosine_similarity(state_emb, proto["state"], dim=0))

        sims = torch.stack(sims)
        best = sims.argmax().item()
        sid = list(self.state_memory.keys())[best]

        return sid, sims[best]

    @torch.no_grad()
    def update_memory(self, edge_label_index, link_label, state_id):
        proto = self.state_memory[state_id]
        src, dst = edge_label_index

        for i in range(src.size(0)):
            if link_label[i] == 1:
                u = src[i].item()
                v = dst[i].item()
                proto["edge_score"][(u, v)] += 1.0


    def reset_parameters(self):
        self.preprocess1.reset_parameters()
        for i in range(self.num_gnn_layers):
            self.convs[i].reset_parameters()
        self.postprocess1.reset_parameters()
        self.mlp1.reset_parameters()
        self.state_proj.reset_parameters()

    def forward(self, x, edge_index, edge_attr,
                edge_label_index,
                isnap=1, *args, **kwargs):

        # --- Node encoding ---
        h = F.relu(self.preprocess1(x))
        for z in range(self.num_gnn_layers):
            h = F.relu(self.convs[z](h, edge_index, edge_attr))

        # --- Snapshot state embedding ---
        state_emb = F.normalize(self.state_proj(h.mean(dim=0)), dim=0)
        state_id, sim = self._retrieve_state(state_emb)

        current_embeddings = []

        # --- Create new state if needed ---
        if (state_id is None or (sim is not None and sim < 0.8)):
            if len(self.state_memory) < self.max_states:
                # Memory not full → append new slot
                state_id = len(self.state_memory)
            else:
                # Memory full → overwrite oldest slot (FIFO)
                state_id = self.oldest_slot
                self.oldest_slot = (self.oldest_slot + 1) % self.max_states

            self.state_memory[state_id] = {
                "state": state_emb.detach().clone(),
                "edge_score": defaultdict(float)
            }

        proto = self.state_memory[state_id]

        # --- Edge embeddings ---
        src, dst = edge_label_index
        h_edge = h[src] * h[dst]

        # --- GNN score ---
        z = F.relu(self.mlp1(h_edge))
        gnn_logit = self.postprocess1(z).squeeze(-1)

        # --- Memory score + alpha novelty x reliability ---
        mem_score = torch.zeros_like(gnn_logit)
        alpha_e = torch.zeros_like(gnn_logit)

        tau = self.tau
        novelty = torch.zeros_like(gnn_logit)
        for i in range(src.size(0)):
            u, v = src[i].item(), dst[i].item()
            count = proto["edge_score"].get((u, v), 0.0)
            mem_score[i] = count
            novelty[i] = torch.exp(- torch.tensor(count, device=gnn_logit.device) / self.tau)

        # reliability from state retrieval
        if sim is None:
            reliability_e = torch.zeros_like(gnn_logit)
        else:
            reliability = torch.full_like(gnn_logit, float(sim)).clamp(0.0, 1.0)
            reliability_e = reliability * torch.sigmoid(h_edge.norm(dim=1))

        alpha_e = torch.sigmoid(self.alpha) * reliability_e * (1.0 - novelty)

        # --- Fusion ---
        logit = (1 - alpha_e) * gnn_logit + alpha_e * mem_score

        return logit, current_embeddings, state_id



    def loss(self, pred, link_label):
        return self.loss_fn(pred, link_label)


class GNCA(torch.nn.Module):
    def __init__(self, input_dim, num_gnn_layers, hidden_dim, layer='gcn', loss=BCEWithLogitsLoss):
        super(GNCA, self).__init__()
        self.preprocess1 = Linear(input_dim, hidden_dim)
        self.convs = nn.ModuleList()
        for _ in range(num_gnn_layers):
            if layer == 'chebnet':
                self.convs.append(ChebConv(hidden_dim, hidden_dim, K=2))
            elif layer == 'gcn':
                self.convs.append(GCNConv(hidden_dim, hidden_dim))
            elif layer == 'gat':
                self.convs.append(GATv2Conv(hidden_dim, hidden_dim, edge_dim=1))
        self.mlp1 = Linear(4 * hidden_dim,hidden_dim)
        self.postprocess1 = Linear(hidden_dim, 2)
        
        #Initialize the loss function to BCEWithLogitsLoss
        self.loss_fn = loss()

        self.num_gnn_layers = num_gnn_layers

        #self.device = torch.device('cuda')
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        #self.device = 'cpu'
                                    
        
    def reset_loss(self,loss=BCEWithLogitsLoss):
        self.loss_fn = loss()
        
    def reset_parameters(self):
        self.preprocess1.reset_parameters()
        for i in range(self.num_gnn_layers):
            self.convs[i].reset_parameters()
        self.postprocess1.reset_parameters()

    def node_embed(self, x, edge_index, node_index):
        #Preprocess node repr
        h = self.preprocess1(x)
        h = h.relu()
        
        #Message-passing
        for z in range(self.num_gnn_layers):
            h = self.convs[z](h, edge_index, edge_attr)
            h = h.relu()
        
        return h[node_index]

    def forward(self, x, edge_index, edge_label_index, edge_attr, *args, **kwargs):
        #Preprocess node repr
        h = self.preprocess1(x)
        h = h.relu()
        
        #message-passing
        for z in range(self.num_gnn_layers):
            h = self.convs[z](h, edge_index, edge_attr)
            h = h.relu()

        """
        #HADAMARD MLP
        h_src = h[edge_label_index[0]]
        h_dst = h[edge_label_index[1]]
        h_hadamard = torch.mul(h_src, h_dst) #hadamard product
        h = self.mlp1(h_hadamard)
        h = h.relu()
        h = self.postprocess1(h)
        h = torch.sum(h.clone(), dim=-1).clone()
        """
        #Directed decoder
        h_src = h[edge_label_index[0]]
        h_dst = h[edge_label_index[1]]

        h_hadamard = torch.mul(h_src, h_dst)  # hadamard product

        h_pair = torch.cat([h_src, h_dst, h_hadamard, h_src - h_dst], dim=-1)

        h = self.mlp1(h_pair.float())
        h = h.relu()
        h = self.postprocess1(h.float())
        h = torch.sum(h.clone(), dim=-1).clone()
                
        return h.float()
    
    def loss(self, pred, link_label):
        return self.loss_fn(pred, link_label)

import torch
import torch.nn.functional as F


import torch
import torch.nn.functional as F


class LinkScGPTX(torch.nn.Module):
    def __init__(
        self,
        input_dim,
        scgpt_dim,
        hidden_dim=128,
        output_dim=1,
        dropout=0.1,
        loss_fn=BCEWithLogitsLoss,
    ):
        super(LinkScGPTX, self).__init__()

        node_input_dim = input_dim + scgpt_dim

        self.pre = torch.nn.Linear(node_input_dim, hidden_dim)
        self.mlp1 = torch.nn.Linear(hidden_dim, hidden_dim)

        # directional edge decoder
        self.edge_mlp1 = torch.nn.Linear(4 * hidden_dim, hidden_dim)
        self.post = torch.nn.Linear(hidden_dim, output_dim)

        self.dropout = torch.nn.Dropout(dropout)
        self.loss_fn = loss_fn()

    def reset_parameters(self):
        self.pre.reset_parameters()
        self.mlp1.reset_parameters()
        self.edge_mlp1.reset_parameters()
        self.post.reset_parameters()

    def forward(
        self,
        x,
        edge_index,
        edge_label_index,
        edge_attr=None,
        scgpt_bin_emb=None,
        *args,
        **kwargs
    ):
        """
        x: [num_genes, input_dim]
        scgpt_bin_emb: [scgpt_dim] or [1, scgpt_dim]
        edge_label_index: [2, num_edges_to_score]
        """
        if x is None:
            raise ValueError("x must be provided")
        if scgpt_bin_emb is None:
            raise ValueError("scgpt_bin_emb must be provided")

        if scgpt_bin_emb.dim() == 1:
            scgpt_bin_emb = scgpt_bin_emb.unsqueeze(0)

        num_genes = x.size(0)
        scgpt_context = scgpt_bin_emb.repeat(num_genes, 1)

        # node representation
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

        # directional edge decoding
        h_src = h[edge_label_index[0]]
        h_dst = h[edge_label_index[1]]
        h_hadamard = torch.mul(h_src, h_dst)

        h_pair = torch.cat([h_src, h_dst, h_hadamard, h_src - h_dst], dim=-1)

        h_edge = self.edge_mlp1(h_pair.float())
        h_edge = F.relu(h_edge)
        h_edge = self.dropout(h_edge)

        h_edge = self.post(h_edge.float())
        h_edge = torch.sum(h_edge.clone(), dim=-1).clone()

        return h_edge.float()

    def loss(self, pred, link_label):
        return self.loss_fn(pred, link_label)

import torch
import torch.nn.functional as F


class LinkScFoundationX(torch.nn.Module):
    def __init__(
        self,
        input_dim,
        scfoundation_dim,
        hidden_dim=128,
        output_dim=1,
        dropout=0.1,
        loss_fn=BCEWithLogitsLoss,
    ):
        super(LinkScFoundationX, self).__init__()

        node_input_dim = input_dim + scfoundation_dim

        self.pre = torch.nn.Linear(node_input_dim, hidden_dim)
        self.mlp1 = torch.nn.Linear(hidden_dim, hidden_dim)

        # directional edge decoder
        self.edge_mlp1 = torch.nn.Linear(4 * hidden_dim, hidden_dim)
        self.post = torch.nn.Linear(hidden_dim, output_dim)

        self.dropout = torch.nn.Dropout(dropout)
        self.loss_fn = loss_fn()

    def reset_parameters(self):
        self.pre.reset_parameters()
        self.mlp1.reset_parameters()
        self.edge_mlp1.reset_parameters()
        self.post.reset_parameters()

    def forward(
        self,
        x,
        edge_index,
        edge_label_index,
        edge_attr=None,
        scfoundation_gene_emb=None,
        *args,
        **kwargs
    ):
        """
        x: [num_nodes, input_dim]
        scfoundation_gene_emb: [num_nodes, scfoundation_dim]
        edge_label_index: [2, num_edges_to_score]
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

        h_src = h[edge_label_index[0]]
        h_dst = h[edge_label_index[1]]
        h_hadamard = torch.mul(h_src, h_dst)

        h_pair = torch.cat([h_src, h_dst, h_hadamard, h_src - h_dst], dim=-1)

        h_edge = self.edge_mlp1(h_pair.float())
        h_edge = F.relu(h_edge)
        h_edge = self.dropout(h_edge)

        h_edge = self.post(h_edge.float())
        h_edge = torch.sum(h_edge.clone(), dim=-1).clone()

        return h_edge.float()

    def loss(self, pred, link_label):
        return self.loss_fn(pred, link_label)

class LinkGeneformerX(torch.nn.Module):
    def __init__(
        self,
        input_dim,
        geneformer_dim,
        hidden_dim=128,
        output_dim=1,
        dropout=0.1,
        loss_fn=BCEWithLogitsLoss,
    ):
        super(LinkGeneformerX, self).__init__()

        node_input_dim = input_dim + geneformer_dim

        self.pre = torch.nn.Linear(node_input_dim, hidden_dim)
        self.mlp1 = torch.nn.Linear(hidden_dim, hidden_dim)

        # directional edge decoder
        self.edge_mlp1 = torch.nn.Linear(4 * hidden_dim, hidden_dim)
        self.post = torch.nn.Linear(hidden_dim, output_dim)

        self.dropout = torch.nn.Dropout(dropout)
        self.loss_fn = loss_fn()

    def reset_parameters(self):
        self.pre.reset_parameters()
        self.mlp1.reset_parameters()
        self.edge_mlp1.reset_parameters()
        self.post.reset_parameters()

    def forward(
        self,
        x,
        edge_index,
        edge_label_index,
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

        edge_label_index:
            [2, num_edges_to_score]

        edge_index / edge_attr:
            Accepted for interface compatibility, but not used by this model.
        """
        if x is None:
            raise ValueError("x must be provided")

        if geneformer_gene_emb is None:
            raise ValueError(
                "geneformer_gene_emb must be provided"
            )

        if geneformer_gene_emb.dim() != 2:
            raise ValueError(
                f"geneformer_gene_emb must be 2D, "
                f"got shape {tuple(geneformer_gene_emb.shape)}"
            )

        if geneformer_gene_emb.size(0) != x.size(0):
            raise ValueError(
                f"Mismatch in number of nodes: "
                f"x has {x.size(0)}, "
                f"geneformer_gene_emb has "
                f"{geneformer_gene_emb.size(0)}"
            )

        # --------------------------------------------------
        # Node representations
        # --------------------------------------------------
        h = torch.cat(
            [
                x.float(),
                geneformer_gene_emb.float(),
            ],
            dim=-1
        )

        h = self.pre(h)
        h = F.relu(h)
        h = self.dropout(h)

        h = self.mlp1(h)
        h = F.relu(h)
        h = self.dropout(h)

        # --------------------------------------------------
        # Directional edge representations
        # --------------------------------------------------
        h_src = h[edge_label_index[0]]
        h_dst = h[edge_label_index[1]]

        h_hadamard = torch.mul(h_src, h_dst)

        h_pair = torch.cat(
            [
                h_src,
                h_dst,
                h_hadamard,
                h_src - h_dst,
            ],
            dim=-1
        )

        # --------------------------------------------------
        # Edge prediction
        # --------------------------------------------------
        h_edge = self.edge_mlp1(h_pair.float())
        h_edge = F.relu(h_edge)
        h_edge = self.dropout(h_edge)

        h_edge = self.post(h_edge.float())
        h_edge = torch.sum(h_edge.clone(), dim=-1).clone()

        return h_edge.float()

    def loss(self, pred, link_label):
        return self.loss_fn(pred, link_label)

class A3TGCN(torch.nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim=128,
        periods=4,
        batch_size=1,
        dropout=0.1,
        loss_fn=BCEWithLogitsLoss,
    ):
        super(A3TGCN, self).__init__()

        self.periods = periods
        self.batch_size = batch_size

        self.pre = torch.nn.Linear(input_dim, hidden_dim)
        self.attn_tgcn = A3TGCN2(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            periods=periods,
            batch_size=batch_size,
        )

        self.edge_mlp1 = torch.nn.Linear(4 * hidden_dim, hidden_dim)
        self.post = torch.nn.Linear(hidden_dim, 2)

        self.dropout = torch.nn.Dropout(dropout)
        self.loss_fn = loss_fn()

    def reset_parameters(self):
        self.pre.reset_parameters()
        self.edge_mlp1.reset_parameters()
        self.post.reset_parameters()

    def _prepare_temporal_x(self, x):
        """
        Accepts either:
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

    def forward(self, x, edge_index, edge_label_index, edge_attr=None, *args, **kwargs):
        x = self._prepare_temporal_x(x)

        batch_size, num_nodes, _, periods = x.size()

        x = self.pre(x.transpose(2, 3))          # [B, N, T, H]
        x = F.relu(x)
        x = self.dropout(x)
        x = x.transpose(2, 3).contiguous()       # [B, N, H, T]

        edge_weight = None
        if edge_attr is not None:
            edge_weight = edge_attr.float()
            if edge_weight.dim() > 1:
                edge_weight = edge_weight.squeeze(-1)

        h = self.attn_tgcn(x, edge_index.long(), edge_weight)
        h = F.relu(h)

        if h.dim() == 3:
            h = h[0]

        h_src = h[edge_label_index[0]]
        h_dst = h[edge_label_index[1]]
        h_hadamard = torch.mul(h_src, h_dst)

        h_pair = torch.cat(
            [h_src, h_dst, h_hadamard, h_src - h_dst],
            dim=-1,
        )

        h_edge = self.edge_mlp1(h_pair.float())
        h_edge = F.relu(h_edge)
        h_edge = self.dropout(h_edge)

        h_edge = self.post(h_edge.float())
        h_edge = torch.sum(h_edge.clone(), dim=-1).clone()

        return h_edge.float()

    def node_embed(self, x, edge_index, node_index, edge_attr=None):
        x = self._prepare_temporal_x(x)

        x = self.pre(x.transpose(2, 3))
        x = F.relu(x)
        x = x.transpose(2, 3).contiguous()

        edge_weight = None
        if edge_attr is not None:
            edge_weight = edge_attr.float()
            if edge_weight.dim() > 1:
                edge_weight = edge_weight.squeeze(-1)

        h = self.attn_tgcn(x, edge_index.long(), edge_weight)
        h = F.relu(h)

        if h.dim() == 3:
            h = h[0]

        return h[node_index]

    def loss(self, pred, link_label):
        return self.loss_fn(pred, link_label)

class STConvModel(torch.nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim=128,
        num_nodes=None,
        kernel_size=2,
        K=2,
        dropout=0.1,
        loss_fn=BCEWithLogitsLoss,
    ):
        super(STConvModel, self).__init__()

        if num_nodes is None:
            raise ValueError("STConvModel requires num_nodes for BatchNorm2d.")

        self.num_nodes = num_nodes

        self.stconv = STConv(
            num_nodes=num_nodes,
            in_channels=input_dim,
            hidden_channels=hidden_dim,
            out_channels=hidden_dim,
            kernel_size=kernel_size,
            K=K,
        )

        self.edge_mlp1 = torch.nn.Linear(4 * hidden_dim, hidden_dim)
        self.post = torch.nn.Linear(hidden_dim, 2)

        self.dropout = torch.nn.Dropout(dropout)
        self.loss_fn = loss_fn()

    def reset_parameters(self):
        self.edge_mlp1.reset_parameters()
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
                f"STConv requires temporal x with shape [T, N, F] or [B, T, N, F], got {tuple(x.shape)}"
            )

        if x.size(2) != self.num_nodes:
            raise ValueError(
                f"STConv expected {self.num_nodes} nodes, got {x.size(2)}."
            )

        return x.float()

    def forward(self, x, edge_index, edge_label_index, edge_attr=None, *args, **kwargs):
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

        h_src = h[edge_label_index[0]]
        h_dst = h[edge_label_index[1]]
        h_hadamard = torch.mul(h_src, h_dst)

        h_pair = torch.cat(
            [h_src, h_dst, h_hadamard, h_src - h_dst],
            dim=-1,
        )

        h_edge = self.edge_mlp1(h_pair.float())
        h_edge = F.relu(h_edge)
        h_edge = self.dropout(h_edge)

        h_edge = self.post(h_edge.float())
        h_edge = torch.sum(h_edge.clone(), dim=-1).clone()

        return h_edge.float()

    def node_embed(self, x, edge_index, node_index, edge_attr=None):
        x = self._prepare_temporal_x(x)

        edge_weight = edge_attr
        if edge_weight is not None:
            edge_weight = edge_weight.float()
            if edge_weight.dim() > 1:
                edge_weight = edge_weight.squeeze(-1)

        h = self.stconv(x, edge_index.long(), edge_weight)
        h = h[:, -1, :, :]

        if h.dim() == 3:
            h = h[0]

        h = F.relu(h)
        return h[node_index]

    def loss(self, pred, link_label):
        return self.loss_fn(pred, link_label)


class TGCellModel(torch.nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim=128,
        K=2,
        dropout=0.1,
        loss_fn=BCEWithLogitsLoss,
    ):
        super(TGCellModel, self).__init__()

        self.pre = torch.nn.Linear(input_dim, hidden_dim)

        self.dcrnn = DCRNN(
            hidden_dim,
            hidden_dim,
            K,
        )

        self.edge_mlp1 = torch.nn.Linear(4 * hidden_dim, hidden_dim)
        self.post = torch.nn.Linear(hidden_dim, 2)

        self.dropout = torch.nn.Dropout(dropout)
        self.loss_fn = loss_fn()

    def reset_parameters(self):
        self.pre.reset_parameters()
        self.edge_mlp1.reset_parameters()
        self.post.reset_parameters()

    def forward(self, x, edge_index, edge_label_index, edge_attr=None, *args, **kwargs):
        h = self.pre(x.float())
        h = F.relu(h)
        h = self.dropout(h)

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
        h = self.dropout(h)

        h_src = h[edge_label_index[0]]
        h_dst = h[edge_label_index[1]]
        h_hadamard = torch.mul(h_src, h_dst)

        h_pair = torch.cat(
            [h_src, h_dst, h_hadamard, h_src - h_dst],
            dim=-1,
        )

        h_edge = self.edge_mlp1(h_pair.float())
        h_edge = F.relu(h_edge)
        h_edge = self.dropout(h_edge)

        h_edge = self.post(h_edge.float())
        h_edge = torch.sum(h_edge.clone(), dim=-1).clone()

        return h_edge.float()

    def node_embed(self, x, edge_index, node_index, edge_attr=None):
        h = self.pre(x.float())
        h = F.relu(h)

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
        return h[node_index]

    def loss(self, pred, link_label):
        return self.loss_fn(pred, link_label)
    
import torch
import torch.nn.functional as F

from torch.nn import BCEWithLogitsLoss
from torch_geometric.nn import GINEConv, GPSConv
from torch_geometric.nn.attention import PerformerAttention


import torch
import torch.nn.functional as F

from torch.nn import BCEWithLogitsLoss
from torch_geometric.nn import ChebConv, GPSConv
from torch_geometric.nn.attention import PerformerAttention


import torch
import torch.nn.functional as F

from torch.nn import BCEWithLogitsLoss
from torch_geometric.nn import GINEConv, GPSConv
from torch_geometric.nn.attention import PerformerAttention


class GraphGPSModel(torch.nn.Module):
    """
    Static GraphGPS model for node embedding and link prediction.

    The model combines:
      1. A local GINE message-passing branch.
      2. A global Transformer/Performer attention branch.
      3. An edge decoder for future link prediction.

    For large single graphs, attn_type="performer" is strongly recommended.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        attn_type: str = "performer",
        edge_dim: int = 1,
        pe_dim: int = 0,
        loss_fn=BCEWithLogitsLoss,
    ):
        super().__init__()

        if hidden_dim % heads != 0:
            raise ValueError(
                f"hidden_dim={hidden_dim} must be divisible by heads={heads}."
            )

        if attn_type not in {"multihead", "performer"}:
            raise ValueError(
                "attn_type must be either 'multihead' or 'performer'."
            )

        if pe_dim < 0 or pe_dim >= hidden_dim:
            raise ValueError(
                "pe_dim must satisfy 0 <= pe_dim < hidden_dim."
            )

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout_p = dropout
        self.attn_type = attn_type
        self.edge_dim = edge_dim
        self.pe_dim = pe_dim

        # If positional encodings are used, reserve pe_dim channels for them.
        node_hidden_dim = hidden_dim - pe_dim

        self.pre = torch.nn.Linear(input_dim, node_hidden_dim)

        if pe_dim > 0:
            # LazyLinear allows the dimensionality of the supplied PE
            # to be inferred on the first forward pass.
            self.pe_norm = torch.nn.LayerNorm(pe_dim)
            self.pe_encoder = torch.nn.LazyLinear(pe_dim)
        else:
            self.pe_norm = None
            self.pe_encoder = None

        # GINE requires edge attributes in the same latent space as node
        # representations. Scalar GRN edge weights are projected here.
        self.edge_encoder = torch.nn.Linear(edge_dim, hidden_dim)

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

        # Same edge decoder used in your DCRNN model.
        self.edge_mlp1 = torch.nn.Linear(4 * hidden_dim, hidden_dim)
        self.post = torch.nn.Linear(hidden_dim, 2)

        self.dropout = torch.nn.Dropout(dropout)
        self.loss_fn = loss_fn()

        self.reset_parameters()

    def reset_parameters(self):
        self.pre.reset_parameters()
        self.edge_encoder.reset_parameters()

        if self.pe_encoder is not None and not isinstance(
            self.pe_encoder, torch.nn.LazyLinear
        ):
            self.pe_encoder.reset_parameters()

        for layer in self.gps_layers:
            layer.reset_parameters()

        self.edge_mlp1.reset_parameters()
        self.post.reset_parameters()

    @staticmethod
    def _prepare_batch(
        x: torch.Tensor,
        batch: torch.Tensor | None,
    ) -> torch.Tensor:
        """
        GPSConv needs graph-membership information for global attention.

        In the current setting, one call normally represents one complete GRN
        snapshot, so all nodes belong to graph 0.
        """
        if batch is None:
            batch = torch.zeros(
                x.size(0),
                dtype=torch.long,
                device=x.device,
            )

        return batch.long()

    def _prepare_edge_attr(
        self,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        num_edges = edge_index.size(1)

        if edge_attr is None:
            edge_attr = torch.ones(
                (num_edges, self.edge_dim),
                dtype=dtype,
                device=device,
            )
        else:
            edge_attr = edge_attr.to(device=device, dtype=dtype)

            if edge_attr.dim() == 1:
                edge_attr = edge_attr.unsqueeze(-1)

            if edge_attr.size(-1) != self.edge_dim:
                raise ValueError(
                    f"Expected edge_attr with {self.edge_dim} features, "
                    f"but received shape {tuple(edge_attr.shape)}."
                )

        return self.edge_encoder(edge_attr)

    def _encode_nodes(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        batch: torch.Tensor | None = None,
        pe: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x.float()
        edge_index = edge_index.long()
        batch = self._prepare_batch(x, batch)

        h = self.pre(x)
        h = F.relu(h)
        h = self.dropout(h)

        if self.pe_dim > 0:
            if pe is None:
                raise ValueError(
                    "This model was initialized with pe_dim > 0, "
                    "but no positional encoding `pe` was provided."
                )

            pe = pe.to(device=h.device, dtype=h.dtype)
            pe = self.pe_encoder(pe)

            # Normalize the projected positional encoding.
            pe = self.pe_norm(pe)

            h = torch.cat([h, pe], dim=-1)

        encoded_edge_attr = self._prepare_edge_attr(
            edge_index=edge_index,
            edge_attr=edge_attr,
            dtype=h.dtype,
            device=h.device,
        )

        for gps_layer in self.gps_layers:
            h = gps_layer(
                h,
                edge_index,
                batch=batch,
                edge_attr=encoded_edge_attr,
            )

        return h

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_label_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        batch: torch.Tensor | None = None,
        pe: torch.Tensor | None = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        h = self._encode_nodes(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            batch=batch,
            pe=pe,
        )

        edge_label_index = edge_label_index.long()

        h_src = h[edge_label_index[0]]
        h_dst = h[edge_label_index[1]]
        h_hadamard = h_src * h_dst
        h_difference = h_src - h_dst

        h_pair = torch.cat(
            [
                h_src,
                h_dst,
                h_hadamard,
                h_difference,
            ],
            dim=-1,
        )

        h_edge = self.edge_mlp1(h_pair.float())
        h_edge = F.relu(h_edge)
        h_edge = self.dropout(h_edge)

        h_edge = self.post(h_edge.float())

        # Preserved for compatibility with the current DCRNN decoder.
        logits = torch.sum(h_edge, dim=-1)

        return logits.float()

    def node_embed(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        node_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        batch: torch.Tensor | None = None,
        pe: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self._encode_nodes(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            batch=batch,
            pe=pe,
        )

        return h[node_index]

    def loss(
        self,
        pred: torch.Tensor,
        link_label: torch.Tensor,
    ) -> torch.Tensor:
        return self.loss_fn(
            pred,
            link_label.to(dtype=pred.dtype, device=pred.device),
        )

    @torch.no_grad()
    def redraw_projection_matrix(self):
        """
        Redraw Performer random projections.

        Call periodically during training, for example once every 1,000
        optimizer steps. It has no effect with standard multi-head attention.
        """
        if self.attn_type != "performer":
            return

        for module in self.modules():
            if isinstance(module, PerformerAttention):
                module.redraw_projection_matrix()

class Dygformer(torch.nn.Module):
    """
    Snapshot-based DyGFormer-style temporal Transformer.

    For each candidate edge (u, v), the model builds a temporal token sequence
    from structural node embeddings computed over the recent snapshot history:

        [u_{t-K+1}, ..., u_t, v_{t-K+1}, ..., v_t]

    Each snapshot embedding is obtained with a shared GCN encoder.
    Temporal position embeddings and source/destination role embeddings are
    added before a Transformer encoder.

    The candidate-edge batch is processed in chunks to avoid CUDA SDPA
    failures for very large edge_label_index tensors.

    Expected forward API
    --------------------
    Current snapshot:
        x
        edge_index
        edge_attr
        edge_label_index

    Optional historical snapshots:
        x_history
        edge_index_history
        edge_attr_history

    where histories are lists ordered from oldest to newest and should
    normally NOT include the current snapshot. The current snapshot is
    appended automatically.

    Example:
        x_history = [x_{t-2}, x_{t-1}]
        edge_index_history = [E_{t-2}, E_{t-1}]

    gives tokens:
        [u_{t-2}, u_{t-1}, u_t,
         v_{t-2}, v_{t-1}, v_t]
    """

    def __init__(
        self,
        input_dim,
        hidden_dim=128,
        num_heads=4,
        num_layers=2,
        dropout=0.1,
        history_size=4,
        transformer_chunk_size=8192,
        loss=BCEWithLogitsLoss,
    ):
        super(Dygformer, self).__init__()

        self.hidden_dim = hidden_dim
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

        # Node role: whether the temporal token belongs to source or target.
        self.src_role = nn.Parameter(
            torch.randn(1, 1, hidden_dim)
        )
        self.dst_role = nn.Parameter(
            torch.randn(1, 1, hidden_dim)
        )

        # Relative temporal position.
        # history_size positions are sufficient because source and target
        # use the same temporal coordinates.
        self.temporal_embedding = nn.Parameter(
            torch.randn(1, history_size, hidden_dim)
        )

        # Optional summary token similar to a CLS token.
        self.cls_token = nn.Parameter(
            torch.randn(1, 1, hidden_dim)
        )

        self.mlp1 = Linear(hidden_dim, hidden_dim)
        self.postprocess1 = Linear(hidden_dim, 1)

        self.loss_fn = loss()

        self.reset_parameters()

    def reset_parameters(self):
        self.preprocess1.reset_parameters()
        self.struct_conv.reset_parameters()
        self.mlp1.reset_parameters()
        self.postprocess1.reset_parameters()

        nn.init.normal_(self.src_role, std=0.02)
        nn.init.normal_(self.dst_role, std=0.02)
        nn.init.normal_(self.temporal_embedding, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)

        for module in self.transformer.modules():
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()

    def _encode_nodes(
        self,
        x,
        edge_index,
        edge_attr=None,
    ):
        """
        Compute structural node embeddings for one snapshot.
        """
        h = self.preprocess1(x.float())
        h = F.relu(h)

        if edge_attr is not None:
            if edge_attr.dim() > 1 and edge_attr.size(-1) == 1:
                edge_weight = edge_attr.view(-1).float()
            elif edge_attr.dim() == 1:
                edge_weight = edge_attr.float()
            else:
                edge_weight = None
        else:
            edge_weight = None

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
        Encode the most recent snapshots.

        Historical lists are assumed to be ordered:
            oldest -> newest

        Current snapshot is appended automatically.
        """

        if x_history is None:
            x_history = []

        if edge_index_history is None:
            edge_index_history = []

        if edge_attr_history is None:
            edge_attr_history = [None] * len(edge_index_history)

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

        # Keep only most recent snapshots.
        snapshot_x = snapshot_x[-self.history_size:]
        snapshot_edges = snapshot_edges[-self.history_size:]
        snapshot_attrs = snapshot_attrs[-self.history_size:]

        encoded_history = []

        for x_s, edge_index_s, edge_attr_s in zip(
            snapshot_x,
            snapshot_edges,
            snapshot_attrs,
        ):
            h_s = self._encode_nodes(
                x_s,
                edge_index_s,
                edge_attr_s,
            )

            encoded_history.append(h_s)

        return encoded_history

    def _make_pair_tokens(
        self,
        encoded_history,
        src,
        dst,
    ):
        """
        Build:

            [CLS,
             src(t-k), ..., src(t),
             dst(t-k), ..., dst(t)]

        Shape:
            [num_candidate_edges, 1 + 2*T, hidden_dim]
        """

        T = len(encoded_history)

        if T > self.history_size:
            raise ValueError(
                f"History length {T} exceeds configured "
                f"history_size={self.history_size}"
            )

        # [B, T, D]
        src_tokens = torch.stack(
            [h[src] for h in encoded_history],
            dim=1,
        )

        dst_tokens = torch.stack(
            [h[dst] for h in encoded_history],
            dim=1,
        )

        # We use the LAST T positions so that the most recent snapshot
        # always receives the same temporal embedding.
        temporal = self.temporal_embedding[
            :,
            self.history_size - T:,
            :,
        ]

        src_tokens = (
            src_tokens
            + temporal
            + self.src_role
        )

        dst_tokens = (
            dst_tokens
            + temporal
            + self.dst_role
        )

        B = src_tokens.size(0)

        cls = self.cls_token.expand(
            B,
            -1,
            -1,
        )

        tokens = torch.cat(
            [
                cls,
                src_tokens,
                dst_tokens,
            ],
            dim=1,
        )

        return tokens

    def _run_transformer_chunked(
        self,
        tokens,
    ):
        """
        Candidate edges are independent Transformer sequences.

        Chunk over batch dimension to prevent CUDA SDPA kernels from
        receiving extremely large batches.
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

    def forward(
        self,
        x,
        edge_index,
        edge_label_index,
        edge_attr=None,
        *args,
        **kwargs,
    ):
        """
        Snapshot-based temporal link prediction.

        Optional kwargs:
            x_history
            edge_index_history
            edge_attr_history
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

        encoded_history = self._build_snapshot_history(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            x_history=x_history,
            edge_index_history=edge_index_history,
            edge_attr_history=edge_attr_history,
        )

        src, dst = edge_label_index.long()

        tokens = self._make_pair_tokens(
            encoded_history,
            src,
            dst,
        )

        z = self._run_transformer_chunked(
            tokens
        )

        # CLS summarizes both temporal trajectories.
        pair_repr = z[:, 0, :]

        out = self.mlp1(pair_repr)
        out = F.relu(out)

        out = self.postprocess1(
            out
        ).squeeze(-1)

        return out

    def node_embed(
        self,
        x,
        edge_index,
        node_index,
        edge_attr=None,
    ):
        """
        Node embedding from the current snapshot.

        Kept compatible with the rest of the benchmark.
        """

        h = self._encode_nodes(
            x,
            edge_index,
            edge_attr,
        )

        return h[node_index]

    def loss(
        self,
        pred,
        link_label,
    ):
        return self.loss_fn(
            pred,
            link_label.float(),
        )