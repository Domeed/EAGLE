"""EAGLE with a shared GINE encoder, weighted motifs, and dual-view InfoNCE."""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import GINEConv, global_add_pool


class LocalEncoder(nn.Module):
    def __init__(self, edge_dim=7, hidden=64, dropout=0.1):
        super().__init__()
        self.degree = nn.Embedding(513, 16)
        self.inward = nn.Embedding(8, 16)
        self.outward = nn.Embedding(8, 16)
        self.node_type = nn.Embedding(3, 32)
        input_dim = 32 + 16 + 16 + 16 + 1 + 32
        mlp = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.gine = GINEConv(mlp, edge_dim=edge_dim)
        self.norm = nn.BatchNorm1d(hidden)
        self.read_input = nn.Linear(input_dim, hidden)
        self.read_hidden = nn.Linear(hidden, hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph):
        # Neighborhood discovery follows both directions. GINE uses the
        # original directed edges and each edge's own feature vector.
        degrees = torch.bincount(graph.edge_index[1], minlength=graph.num_nodes)
        x = torch.cat((
            graph.pos,
            self.degree(degrees.clamp(max=512)),
            self.inward(graph.inward.long() + 1),
            self.outward(graph.outward.long() + 1),
            graph.center[:, None].float(),
            self.node_type(graph.node_type),
        ), dim=1)
        h = F.relu(self.norm(self.gine(x, graph.edge_index, graph.edge_attr)))
        pooled_input = self.read_input(global_add_pool(x, graph.batch))
        pooled_hidden = self.read_hidden(global_add_pool(h, graph.batch))
        return F.normalize(self.dropout(pooled_input) + self.dropout(pooled_hidden), dim=1, eps=1e-5)


class EAGLE(nn.Module):
    def __init__(self, financial_dim=89, edge_dim=7, hidden=64, compress=6, dropout=0.1):
        super().__init__()
        self.local = LocalEncoder(edge_dim, hidden, dropout)
        self.finance = nn.Linear(financial_dim, hidden)
        self.attention = nn.ModuleList(nn.Linear(2 * hidden, hidden, bias=False) for _ in range(2))
        self.fusion = nn.Linear(2 * hidden, 2 * hidden)
        self.compress = nn.Parameter(torch.empty(2 * hidden, compress))
        self.compress_bias = nn.Parameter(torch.zeros(compress))
        self.reference = nn.ParameterList(
            nn.Parameter(torch.empty(13, 2 * hidden, compress)) for _ in range(13)
        )
        self.reference_bias = nn.Parameter(torch.zeros(13, compress))
        self.norm = nn.BatchNorm1d(13 * compress)
        self.classifier = nn.Linear(13 * compress, 1)
        self.dropout = nn.Dropout(dropout)
        nn.init.kaiming_uniform_(self.compress)
        for weight in self.reference:
            nn.init.kaiming_uniform_(weight.view(-1, compress))

    def forward(self, financial, local, motif_matrices):
        finance = F.normalize(self.finance(financial), dim=1, eps=1e-8)
        joined = torch.cat((finance, local), dim=1)
        levels = torch.stack([layer(joined) for layer in self.attention], dim=-1)
        weights = F.leaky_relu(levels, negative_slope=0.2).softmax(dim=-1)
        fused = self.fusion(torch.cat((finance * weights[..., 0], local * weights[..., 1]), dim=1))
        fused = self.dropout(fused)
        # No pre-projection: each of the 13 operators aggregates fused features.
        responses = [torch.sparse.mm(matrix, fused) for matrix in motif_matrices]
        # Put a zero block at each reference's own motif slot. This implements
        # all 13 concatenated references using one matrix multiplication.
        reference_weights = []
        for index, weight in enumerate(self.reference, start=1):
            zero = torch.zeros_like(weight[:1])
            reference_weights.append(torch.cat((weight[:index], zero, weight[index:]), dim=0).flatten(0, 1))
        reference = torch.cat((fused, *responses), dim=1) @ torch.cat(reference_weights, dim=1)
        own = torch.stack([
            response @ self.dropout(self.compress) + self.compress_bias for response in responses
        ], dim=1)
        difference = own - reference.view_as(own) - self.reference_bias
        # The adaptive motif gate is 1. Retain dropout at its original location.
        difference = difference * self.dropout(torch.ones_like(difference[:, :, :1]))
        return self.classifier(self.dropout(F.relu(self.norm(difference.flatten(1))))).squeeze(1)


def info_nce(query, key, temperature=0.07, block_size=256):
    """One-way cosine InfoNCE across all training centers, evaluated in blocks."""
    def loss_block(queries, keys, targets):
        logits = queries @ keys.T / temperature
        return F.cross_entropy(logits, targets, reduction="sum")

    query = F.normalize(query, dim=1)
    key = F.normalize(key, dim=1)
    targets = torch.arange(query.size(0), device=query.device)
    losses = [
        checkpoint(loss_block, q, key, target, use_reentrant=False)
        for q, target in zip(query.split(block_size), targets.split(block_size))
    ]
    return torch.stack(losses).sum() / query.size(0)
