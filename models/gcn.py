import torch 
import torch.nn as nn
from torch_geometric.nn import GCNConv, global_mean_pool
import torch_geometric.transforms as T
from torch_geometric.datasets import OGB_MAG
from torch_geometric.nn import HeteroConv, GCNConv, SAGEConv, GATConv, Linear


class GCNModel(nn.Module):
    def __init__(self):
        super(GCNModel, self).__init__()
        self.conv1 = GCNConv(15, 64)
        self.conv2 = GCNConv(64, 64)
        self.fc = nn.Linear(64, 3)

    def forward(self, data):
        # 1. get match info
        match_id = data['match_id']
        
        # 2. get graph transformer
        batched_graph_data = data['graph']

        x, edge_index, batch = batched_graph_data.x, batched_graph_data.edge_index, batched_graph_data.batch

        x = self.conv1(x, edge_index)
        x = torch.relu(x)
        x = self.conv2(x, edge_index)
        x = torch.relu(x)

        # Global pooling (mean pooling in this example)
        x = global_mean_pool(x, batch)

        # Graph-level prediction head
        x = self.fc(x)

        return x



class HeteroGNN(torch.nn.Module):
    def __init__(self, hidden_channels, out_channels, num_layers, dropout=0.3):
        super().__init__()
        self.convs = torch.nn.ModuleList()
        self.dropout = nn.Dropout(dropout)

        for _ in range(num_layers):
            add_self_loops = False
            conv = HeteroConv({
                ('A', 'pass', 'A'): GATConv((-1, -1), hidden_channels, add_self_loops=add_self_loops),
                ('B', 'pass', 'B'): GATConv((-1, -1), hidden_channels,  add_self_loops=add_self_loops),
                ('A', 'grab', 'B'): GATConv((-1, -1), hidden_channels,  add_self_loops=add_self_loops),
                ('B', 'grab', 'A'): GATConv((-1, -1), hidden_channels,  add_self_loops=add_self_loops)
            }, aggr='sum')
            self.convs.append(conv)

        self.lin = Linear(hidden_channels, out_channels)

    def forward(self, data):

        # 1. Obtain data
        match_id = data['match_id']
        outcome = data['outcome']
        batched_graph_data = data['graph']
        x_dict, edge_index_dict = batched_graph_data.x_dict, batched_graph_data.edge_index_dict
        A_batch = batched_graph_data['A'].batch
        B_batch = batched_graph_data['B'].batch

        # 2. Conv Layers
        for conv in self.convs:
            x_dict = conv(x_dict, edge_index_dict)
            x_dict = {key: self.dropout(x.relu()) for key, x in x_dict.items()}

        # 3 Get aggregated representation for each node type (Aplayer_strength, Bplayer_strength)
        Aplayer_rep = global_mean_pool(x_dict['A'], A_batch) # [1, hidden_dim]
        Bplayer_rep = global_mean_pool(x_dict['B'], B_batch) # [1, hidden_dim]

        # 4. Predict the match outcome
        output = self.lin(Aplayer_rep - Bplayer_rep)
        # print("x_dict['A'].shape: ", x_dict['A'].shape) # [bsize * num_players, hidden_dim]
        return x_dict['A'], x_dict['B'], output