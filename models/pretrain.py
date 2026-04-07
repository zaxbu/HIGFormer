import torch
from modules.draftrec import DraftRec
from modules.graph_conv import GCN_Team


class PretrainedModel(torch.nn.Module):
  def __init__(self, conf):
    super(PretrainedModel, self).__init__()
    self.draftrec = DraftRec(conf)
    self.gcn_team = GCN_Team(conf, hidden_channels=32)


  def forward(self, batch):

    player_ids = batch['player_ids']
    team_ids = batch['team_ids']
    home_indicators = batch['home_indicators']
    coach_ids = batch['coach_ids']
    player_stats = batch['player_stats']
    player_roles = batch['player_roles']
    pembed_global = batch['pembed_global']
    pembed_local = batch['pembed_local']
    pfeat = batch['pfeat']
    team_graph = batch['team_graph']
    team_node_index = batch['team_index']

    team_embed = self.gcn_team(team_graph, team_node_index)

    return self.draftrec(player_ids, team_ids,
                         home_indicators, coach_ids,
                         team_embeds=team_embed,
                         player_stats=player_stats,
                         player_roles=player_roles,
                         pembed_global=pembed_global,
                         pembed_local=pembed_local,
                         node_feat=pfeat)