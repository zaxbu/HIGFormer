import torch
import torch.nn as nn
import numpy as np
from .transformer_block import PositionalEncoding, NormInitializer, LinearPredictionHead, NoneLinearPredictionHead, LayerNorm, TransformerBlock

class DraftRec(nn.Module):
  def __init__(self, conf):

    super(DraftRec, self).__init__()
    num_blocks = conf.model.num_blocks
    hidden_dim = conf.model.hidden_dim
    max_seq_len = conf.dataloader.max_seq_len
    dropout = conf.model.dropout
    player_use = conf.model.player_use
    value_head = conf.model.value_head
    loss_type = conf.trainer.loss_type

    self.hidden_dim = hidden_dim
    self.player_use = player_use
    self.num_teams = conf.dataset.total_num_teams
    self.num_coaches = conf.dataset.total_num_coaches
    self.num_players = conf.dataset.total_num_players
    self.num_roles = conf.dataset.total_num_roles
    self.team_embdim = conf.model.team_embdim
    self.coach_embdim = conf.model.coach_embdim
    self.player_embdim = conf.model.player_embdim
    self.role_embdim = conf.model.role_embdim
    self.pt_embdim = conf.model.pt_embdim
    self.p_stats_embdim = conf.model.p_stats_embdim

    # learnable embedding layers
    self.player_roles_embedding = nn.Embedding(self.num_roles + 1, self.role_embdim, padding_idx=0)
    self.team_embedding = nn.Embedding(self.num_teams + 1, self.team_embdim, padding_idx=0)
    self.coach_embedding = nn.Embedding(self.num_coaches + 1, self.coach_embdim, padding_idx=0)
    self.player_embedding = nn.Embedding(self.num_players + 1, self.player_embdim, padding_idx=0)

    # input layers
    self.home_indicator_fc = nn.Linear(1, self.team_embdim)
    self.player_stats_fc = nn.Linear(3, self.p_stats_embdim)
    self.player_embed_fc = nn.Linear(self.pt_embdim, self.hidden_dim)

    # MoE routing network for combining local and global embeddings
    self.moe = nn.Sequential(
      nn.Linear(15, 32),
      nn.ReLU(),
      nn.Linear(32, 32),
      nn.ReLU(),
      nn.Linear(32, 2),
      nn.Softmax(dim=-1)
    )

    self.exp_name = conf.global_env.exp_name

    # projection layers
    p_dim = self.player_embdim + self.role_embdim + self.p_stats_embdim + self.hidden_dim
    t_dim = self.team_embdim + self.coach_embdim + self.team_embdim + self.team_embdim
    self.player_proj = nn.Linear(p_dim, self.hidden_dim)
    self.team_proj = nn.Linear(t_dim, self.hidden_dim)

    # transformer blocks
    self.history_positional_embedding = PositionalEncoding(max_seq_len, hidden_dim)
    self.dropout = nn.Dropout(p=dropout)
    self.match_blocks = nn.ModuleList(
      [TransformerBlock(conf) for _ in range(num_blocks)])
    self.history_blocks = nn.ModuleList(
      [TransformerBlock(conf) for _ in range(num_blocks)])
    self.match_output_norm = LayerNorm(hidden_dim)
    self.history_output_norm = LayerNorm(hidden_dim)

    # prediction head: (B, H) -> (B, num_classes)
    if value_head == 'oc':
      if loss_type == 'ce':
        self.value_head = LinearPredictionHead(hidden_dim, 3)
      elif loss_type == 'mse':
        self.value_head = NoneLinearPredictionHead(hidden_dim, 1)
    elif value_head == 'sd':
      self.value_head = LinearPredictionHead(hidden_dim, 9)

    self.apply(NormInitializer(hidden_dim))

  def get_hist_embedding(self, hist_embedding, shape):
    """Process player history through transformer blocks."""
    for block in self.history_blocks:
      hist_embedding, p_attn = block(hist_embedding, attn_mask=None)
    hist_embedding = hist_embedding.reshape(shape)
    hist_embedding = hist_embedding[:, :, -1, :]
    hist_embedding = self.history_output_norm(hist_embedding)
    return hist_embedding, p_attn

  def forward(self,
              player_ids,
              team_ids,
              home_indicators,
              coach_ids,
              team_embeds,
              player_stats,
              player_roles,
              pembed_global=None,
              pembed_local=None,
              node_feat=None):
    """
    Forward pass for match outcome prediction.
    Args:
        player_ids: tensor of player ids, (batch_size, 46)
        team_ids: tensor of team ids, (batch_size, 2)
        home_indicators: tensor of home indicators, (batch_size, 2)
        coach_ids: tensor of coach ids, (batch_size, 2)
        team_embeds: team graph embeddings from GCN_Team, (batch_size, 2, embdim)
        player_stats: player statistics (weight, height, age), (batch_size, 46, 3)
        player_roles: encoded player roles, (batch_size, 46, 1)
        pembed_global: global pretrained player embeddings, (batch_size, 46, seq_len, pt_embdim)
        pembed_local: local pretrained player embeddings, (batch_size, 46, seq_len, pt_embdim)
        node_feat: node features for MoE routing, (batch_size, 46, seq_len, 15)
    """

    # 1. select/combine pretrained player embeddings
    if 'local' in self.exp_name:
      player_embed = pembed_local
    elif 'global' in self.exp_name:
      player_embed = pembed_global
    elif 'moe' in self.exp_name:
      moe_coe = self.moe(node_feat)
      coeff_1 = moe_coe[..., 0].unsqueeze(-1)
      coeff_2 = moe_coe[..., 1].unsqueeze(-1)
      player_embed = coeff_1 * pembed_global + coeff_2 * pembed_local

    # 2. history embedding via transformer
    pembd_input = self.player_embed_fc(player_embed.float())
    B, T, S, ST = pembd_input.shape
    input_shape = B, T, S, self.hidden_dim
    his_embedding = pembd_input.reshape(B*T, S, ST)
    his_embedding = self.history_positional_embedding(his_embedding)
    his_embedding = self.dropout(his_embedding)
    his_embedding, _ = self.get_hist_embedding(his_embedding, input_shape)

    # 3. player match embedding
    player_embeddings = self.player_embedding(player_ids)
    player_role_embeddings = self.player_roles_embedding(player_roles.squeeze(dim=-1).long())
    player_stats_embeddings = self.player_stats_fc(player_stats.float())
    match_embedding = torch.cat((player_embeddings, his_embedding, player_role_embeddings, player_stats_embeddings), 2)
    match_embedding = self.dropout(match_embedding)
    match_embedding = self.player_proj(match_embedding)

    # 4. team embedding
    tid_embedding = self.team_embedding(team_ids)
    cid_embedding = self.coach_embedding(coach_ids)
    hid_embedding = self.home_indicator_fc(home_indicators.unsqueeze(-1).float())
    tc_embedding = torch.cat((tid_embedding, cid_embedding, hid_embedding, team_embeds), 2)
    tc_embedding = self.dropout(tc_embedding)
    tc_embedding = self.team_proj(tc_embedding)

    # 5. combine player and team embeddings
    A_team = match_embedding[:, :self.player_use, :] + tc_embedding[:, 0:1, :]
    B_team = match_embedding[:, self.player_use:self.player_use*2, :] + tc_embedding[:, 1:2, :]
    match_embedding = torch.cat((A_team, B_team), 1)

    # 6. match comparison transformer
    for block in self.match_blocks:
      match_embedding, match_attn = block(match_embedding, attn_mask=None)
    match_embedding = self.match_output_norm(match_embedding)

    # 7. aggregate team representations and predict
    home_emb = match_embedding[:, :self.player_use, :]
    away_emb = match_embedding[:, self.player_use:self.player_use*2, :]
    Ateam_emb = torch.squeeze(torch.mean(home_emb, axis=1))
    Bteam_emb = torch.squeeze(torch.mean(away_emb, axis=1))

    match_embedding = Ateam_emb - Bteam_emb
    v = self.value_head(match_embedding)
    return v, match_attn
