import torch 
import torch.nn as nn
from modules.batch_obj import add_graph_token
from modules.encoder import Encoder
from modules.batch_obj import make_batch_concatenated, batch_like
from modules.encoding import get_pe_2d
from torch_geometric.data import Batch



class TokenGt(torch.nn.Module):
  def __init__(self, config, predict=False):

    super(TokenGt, self).__init__()
    self.n_layers = config.n_layers
    self.dim_hidden = config.dim_hidden 
    self.dim_qk = config.dim_qk
    self.dim_v = config.dim_v
    self.dim_ff = config.dim_ff
    self.n_heads = config.n_heads
    self.input_dropout_rate = config.input_dropout_rate
    self.dropout_rate = config.dropout_rate
    self.last_layer_n_heads = config.last_layer_n_heads
    self.conv_type = config.conv_type
    self.lap_node_id = config.lap_node_id
    self.type_id = config.type_id
    self.lap_node_id_dim = config.lap_node_id_dim
    self.num_class = config.num_class
    self.device = config.device
    self.predict = predict


    self.global_attention = Encoder(self.n_layers,
                           self.dim_hidden,
                           self.dim_hidden,
                           self.dim_hidden,
                           self.dim_qk,
                           self.dim_v,
                           self.dim_ff,
                           self.n_heads,
                           self.input_dropout_rate,
                           self.dropout_rate,
                           last_layer_n_heads=self.last_layer_n_heads)
    self.local_attention = Encoder(self.n_layers,
                           self.dim_hidden,
                           self.dim_hidden,
                           self.dim_hidden,
                           self.dim_qk,
                           self.dim_v,
                           self.dim_ff,
                           self.n_heads,
                           self.input_dropout_rate,
                           self.dropout_rate,
                           last_layer_n_heads=self.last_layer_n_heads)


    # transform node_feature & edge_feature dimension
    self.trans_nf_layer = nn.Linear(15, self.dim_hidden)
    self.trans_ef_layer = nn.Linear(1, self.dim_hidden)

    # initalize embedding layers
    if self.lap_node_id == True:
        self.lap_node_id_dim = self.lap_node_id_dim
        self.laplacian_encoder = nn.Linear(self.lap_node_id_dim, self.dim_hidden)
    if self.type_id == True:
        self.type_embedding = nn.Embedding(2, self.dim_hidden)
    self.graph_token = nn.Embedding(1, self.dim_hidden)
    self.node_type_embedding = nn.Embedding(2, self.dim_hidden)
    self.edge_type_embedding = nn.Embedding(2, self.dim_hidden)

    # initialize final prediction head (2-layer MLP)
    self.ffn = nn.Sequential(
      nn.Linear(self.dim_hidden, self.dim_hidden),
      nn.ReLU(),
      nn.Dropout(self.dropout_rate),
      nn.Linear(self.dim_hidden, self.num_class),
    )

  def make_data_batch(self, batched_graph_data):
      node_feature = batched_graph_data.node_feature.to(self.device)
      node_feature_index = batched_graph_data.node_feature_index.to(self.device)
      edge_index = batched_graph_data.edge_index
      edge_feature = batched_graph_data.edge_feature.to(self.device)
      edge_feature_index = batched_graph_data.edge_feature_index.to(self.device)
      node_num = batched_graph_data.node_num
      edge_num = batched_graph_data.edge_num
      node_feature = self.trans_nf_layer(node_feature) # [bsize*num_player, hidden_dim]
      edge_feature = self.trans_ef_layer(edge_feature.float()) # [E, hidden_dim]
      G = make_batch_concatenated(node_feature, edge_index, edge_feature, node_num, edge_num,
                              null_params={'use_null_node': False, 'null_feature': None})
      return G
  
  
  def encode_node(self, batched_graph_data, G):
    bsize, E = G.mask.shape
    edge_index = batched_graph_data.edge_index
    edge_num = batched_graph_data.edge_num
    node_num = batched_graph_data.node_num
    edge_index = edge_index.split(edge_num, 1)
    pe_list = []
    for i in range(bsize):
      pe_list.append(get_pe_2d(edge_index[i], G.indices[i],
                                node_num[i], G.n_edges[i],
                                half_pos_enc_dim=self.lap_node_id_dim // 2))
      pe = torch.cat(pe_list)  # [bsize, |E|, lap_node_id_dim]
      pe = self.laplacian_encoder(pe)  # [bsize, |E|, dim_hidden]
      G_pe_value = G.values + pe  # [bsize, |E|, dim_hidden]
      G = batch_like(G, G_pe_value, skip_masking=False)
      return G


  def encode_type(self, batched_graph_data, G):
    bsize, E = G.mask.shape
    node_num = batched_graph_data.node_num

    type_embedding = torch.zeros(bsize, E, self.dim_hidden, dtype=torch.float,
                                  device=G.device)  # [bsize, |E|, dim_hidden]
    for i in range(bsize):
      num_node_i = node_num[i]
      num_edge12_i = G.n_edges[i]
      edge_type_index = torch.ones(G.n_edges[i], dtype=torch.long, device=G.device)
      edge_type_index[:num_node_i] = torch.zeros(num_node_i, dtype=torch.long, device=G.device)
      type_emb_arr = self.type_embedding(edge_type_index)  # [num_edge12_i , dim_hidden]
      type_embedding[i, :num_edge12_i, :] = type_emb_arr

    G_type_value = G.values + type_embedding
    G = batch_like(G, G_type_value, skip_masking=False)
    return G 


  def forward(self, batch):

    # 1. get match info
    match_id = batch['match_id']

    # 2. graph transformer
    if self.conv_type == 'global': 
      batched_graph_data = batch['graph']
      G = self.make_data_batch(batched_graph_data)
      if self.lap_node_id: # add input embedding (Laplacian)
        G = self.encode_node(batched_graph_data, G)
      if self.type_id: # add type embedding
        G = self.encode_type(batched_graph_data, G)
      attn_map, output = self.global_attention(G) # (B, T, D)
      node_num = batched_graph_data.node_num
      bsize, _ = G.mask.shape
      teamA_rep = torch.empty(bsize, 23, self.dim_hidden).to(self.device)
      teamB_rep = torch.empty(bsize, 23, self.dim_hidden).to(self.device)
      for i in range(bsize):
        num_node_i = node_num[i] 
        num_edge12_i = G.n_edges[i]
        batch_node_features = output.values[i, :num_node_i, :] #[num_node_i, dim_hidden]
        tA_nf = batch_node_features[:23,:] 
        tB_nf = batch_node_features[23:46,:]
        teamA_rep[i, :, :] = tA_nf #[bsize*num_player, dim_hidden]
        teamB_rep[i, :, :] = tB_nf
      mean_teamA_rep = torch.mean(teamA_rep, dim=1)
      meam_teamB_rep = torch.mean(teamB_rep, dim=1)
      ret = self.ffn(mean_teamA_rep - meam_teamB_rep)
      return teamA_rep, teamB_rep, ret, attn_map

    elif self.conv_type == 'local':
      batched_neighbors_A = batch['A_neighbor']
      batched_neighbors_B = batch['B_neighbor']
      G_A = self.make_data_batch(batched_neighbors_A)
      G_B = self.make_data_batch(batched_neighbors_B)
      if self.lap_node_id: # add input embedding (Laplacian)
        G_A = self.encode_node(batched_neighbors_A, G_A)
        G_B = self.encode_node(batched_neighbors_B, G_B)
      if self.type_id: # add type embedding
        G_A = self.encode_type(batched_neighbors_A, G_A)
        G_B = self.encode_type(batched_neighbors_B, G_B)

      attn_map, typeA_output = self.global_attention(G_A) 
      attn_map, typeB_output = self.local_attention(G_B) 

      mean_teamA_rep = torch.mean(typeA_output.values, dim=1)
      mean_teamB_rep = torch.mean(typeB_output.values, dim=1)
      ret = self.ffn(mean_teamA_rep - mean_teamB_rep)
      return mean_teamA_rep, mean_teamB_rep, ret, None

    else:
      raise NotImplemented
