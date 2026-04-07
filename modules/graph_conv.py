import torch
from torch.nn import Linear
from torch_geometric.nn import GCNConv
from torch.nn import functional as F


class GCN_Team(torch.nn.Module):
  def __init__(self, config, hidden_channels):
    super(GCN_Team, self).__init__()
    self.hidden_channels = hidden_channels
    self.conv1 = GCNConv(config.model.graph_embdim, hidden_channels)
    self.conv2 = GCNConv(hidden_channels, hidden_channels)
    self.conv3 = GCNConv(hidden_channels, hidden_channels)
    self.lin = Linear(hidden_channels, config.model.graph_embdim)
    self.device = config.trainer.device

  def forward(self, data, team_node_idx):
    x = data.x.float()
    edge_index = data.edge_index
    edge_attr = data.edge_attr.float()

    h = self.conv1(x, edge_index, edge_attr)
    h = h.relu()
    h = self.conv2(h, edge_index, edge_attr)
    h = h.relu()
    h = self.conv3(h, edge_index, edge_attr)

    graph_index = data.batch
    res = torch.zeros((len(team_node_idx), 2, self.hidden_channels)).to(self.device)
    for i in range(len(team_node_idx)):
      index = (graph_index == i)
      res[i, 0, :] = h[index][team_node_idx[i][0]]
      res[i, 1, :] = h[index][team_node_idx[i][1]]
    team_embeds = res

    h = F.dropout(team_embeds, p=0.5, training=self.training)
    h = self.lin(h)

    return h
