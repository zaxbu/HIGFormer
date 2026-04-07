import torch
import torch.nn as nn
from torch_geometric.data import Data

class LearnableGraph(nn.Module):
    def __init__(self, num_nodes, num_features, num_edge_features):
        super(LearnableGraph, self).__init__()

        # Learnable parameters
        self.learnable_features = nn.Parameter(torch.rand(num_nodes, num_features))
        self.learnable_edge_attr = nn.Parameter(torch.rand(num_edge_features))
        # self.learnable_features = torch.rand(num_nodes, num_features)
        # self.learnable_edge_attr = torch.rand(num_edge_features)

    def forward(self):
        # Create a dummy graph using learnable parameters
        num_nodes = self.learnable_features.size(0)
        num_edges = num_nodes * 2
        edge_index = torch.randint(0, num_nodes, (2, num_nodes * 2))  # Example: random undirected edges
        edge_attr = self.learnable_edge_attr.repeat(num_edges, 1)
        x = self.learnable_features

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, num_nodes=num_nodes)