import os
import logging
import pickle
from torch_geometric.data import HeteroData
from torch_geometric.utils import to_networkx
import pandas as pd
import json
from datetime import datetime
from collections import defaultdict
from sklearn.preprocessing import LabelEncoder
import torch
import torch.nn as nn
from .df_helper import PlayerHistoryArray

logger = logging.getLogger(__name__)


def get_node_features(match_id, player_ids, player_df, player2hist_path):
  """
  :params match_id: current match_id
  :params player_ids: a list contains player_ids [pid_1, pid_2, ...]
  :params player_df: datafraome contains player information [weight, height, age, role]
  :return node_features: torch.tensor(num_players, node_feature_dim)
  """
  events_hist = PlayerHistoryArray(player2hist_path) 

  node_features = []
  player_roles = []

  for p in player_ids:
    # add player statsitic into node features
    player_info = player_df.loc[player_df['pid'] == p]
    if not player_info.empty:
      stats = [player_info['weight'].item(), player_info['height'].item(), player_info['age'].item()]
      # append events count into node features
      p_m_eids = events_hist.get_value(p, match_id).tolist()
      player_roles.append(player_info['role'].item())
      node_features.append(stats+p_m_eids)
    else:
      player_roles.append(0) # goalkeeper: 3, defender:1, midfielder:4, forward:2, 0 reserves for unknown.
      node_features.append([0]*13)

  # convert player role to learnable Embeddings
  node_features = torch.tensor(node_features)
  num_categories = 5  # The number of categories
  embedding_dim = 2  # The dimension of the embedding
  embedding_layer = nn.Embedding(num_categories, embedding_dim)

  # add role Embeddings to node_feautres
  role_embeddings = embedding_layer(torch.tensor(player_roles))
  node_features = torch.cat((node_features, role_embeddings), dim=1)
  return node_features




def construct_Hetgraph(pass_count_df, grab_count_df, matches_df, player_df):
  """
  :params pass_count_df: dataframe contains players passing interactions [playerID, nextPlayerID, count]
  :params grab_count_df: dataframe contains players grabing interactions [playerID, nextPlayerID, count]
  :params matches_df: dataframe contains match information [match_id, Atid, Btid, Acid, Bcid, pid0-pid22, outcome]
  :params player_df: datafraome contains player information [weight, height, age, role]
  :return hetgraph_dict: dictionary contains heterogeneous graph for each match {mathch_id: hetdata, ...}
  :return A_nodemap: dictionary contains mapped Apid to enc_Apid {match_id: {teamB_pid_i: encoded_teamB_pid_i, ...}, match_id: {}, ...}
  :return B_nodemap: dictionary contains mapped Bpid to enc_Bpid {match_id: {teamA_pid_i: encoded_teamA_pid_i, ...}, match_id: {}, ...}
  :return A_id2index: dictionary contains mapped enc_Apid to A_index {match_id: {encoded_teamA_pid_i: Atype_node_index, ...}, match_id: {}, ...}
  :return B_id2index: dictionary contains mapped enc_Bpid to B_index {match_id: {encoded_teamB_pid_i: Btype_node_index, ...}, match_id: {}, ...}
  """


  # 1. define return list 
  hetgraph_dict={} # {match_id : Hetgraph, ...}
  A_nodemap = {} # {match_id: {teamB_pid_i: encoded_teamB_pid_i, ...}, match_id: {}, ...}
  B_nodemap = {} # {match_id: {teamA_pid_i: encoded_teamA_pid_i, ...}, match_id: {}, ...}
  A_id2index = {} # {match_id: {encoded_teamA_pid_i: Atype_node_index, ...}, match_id: {}, ...}
  B_id2index = {} # {match_id: {encoded_teamB_pid_i: Btype_node_index, ...}, match_id: {}, ...}


  # 2. loop through the every match 
  for index, row in matches_df.iterrows():
    Aencoder = LabelEncoder()
    Bencoder = LabelEncoder()
    
    match_id = row['match_id']
    teamA_pids = [row[f'Apid{i}'] for i in range(23)]
    teamB_pids = [row[f'Bpid{i}'] for i in range(23)]


    # 3. construct sub_dataframes for ApassA, BpassB, AgrabB, BgrabA
    # df contains all pass interactions happened within team A
    ApassA_df = pass_count_df[(pass_count_df['matchId'] == match_id) &
                                    (pass_count_df['playerId'].isin(teamA_pids)) & 
                                    (pass_count_df['next_playerId'].isin(teamA_pids))]

    # df contains all pass interactions happened within team B
    BpassB_df = pass_count_df[(pass_count_df['matchId'] == match_id) &
                                    (pass_count_df['playerId'].isin(teamB_pids)) & 
                                    (pass_count_df['next_playerId'].isin(teamB_pids))]

    # df contains all grab interactions A grabs B
    AgrabB_df = grab_count_df[(grab_count_df['matchId'] == match_id) &
                                    (grab_count_df['playerId'].isin(teamA_pids)) & 
                                    (grab_count_df['next_playerId'].isin(teamB_pids))]

    # df contains all grab interactions B grabs A
    BgrabA_df = grab_count_df[(grab_count_df['matchId'] == match_id) &
                                    (grab_count_df['playerId'].isin(teamB_pids)) & 
                                    (grab_count_df['next_playerId'].isin(teamA_pids))]


    # 4. record node index for each node type
    enc_Apids = Aencoder.fit_transform(teamA_pids)
    enc_Bpids = Bencoder.fit_transform(teamB_pids)
    tmpA_dict = {teamA_pids[i] : enc_Apids[i] for i in range(len(teamA_pids))}
    tmpB_dict = {teamB_pids[i] : enc_Bpids[i] for i in range(len(teamB_pids))}
    A_nodemap[match_id] = tmpA_dict
    B_nodemap[match_id] = tmpB_dict
    A_id2index[match_id] = {Anode_id : index for index, Anode_id in enumerate(enc_Apids)}
    B_id2index[match_id] = {Bnode_id : index for index, Bnode_id in enumerate(enc_Bpids)}


    # 5. Construct heterogeneous graph
    Hetgraph = HeteroData()

    # 5.1. add node features for each node type 
    A_node_features = get_node_features(match_id, teamA_pids, player_df)
    B_node_features = get_node_features(match_id, teamB_pids, player_df)
    Hetgraph['A'].x = A_node_features # [num_player_from_teamA, node_features_dim]
    Hetgraph['B'].x = B_node_features # [num_player_from_teamB, node_features_dim]

    # 5.2. add edge_index for each edge type
    A_pass_source = Aencoder.transform(ApassA_df['playerId'].tolist())
    A_pass_target = Aencoder.transform(ApassA_df['next_playerId'].tolist())
    ApassA_edgeindex = torch.tensor([A_pass_source, A_pass_target],dtype=torch.long)
    Hetgraph['A', 'pass', 'A'].edge_index = ApassA_edgeindex # [2, num_edges_teamA_pass]

    B_pass_source = Bencoder.transform(BpassB_df['playerId'].tolist())
    B_pass_target = Bencoder.transform(BpassB_df['next_playerId'].tolist())
    BpassB_edgeindex = torch.tensor([B_pass_source, B_pass_target],dtype=torch.long)
    Hetgraph['B', 'pass', 'B'].edge_index = BpassB_edgeindex # [2, num_edges_teamB_pass]

    A_grab_source = Aencoder.transform(AgrabB_df['playerId'].tolist())
    B_grab_target = Bencoder.transform(AgrabB_df['next_playerId'].tolist())
    AgrabB_edgeindex = torch.tensor([A_grab_source, B_grab_target],dtype=torch.long)
    Hetgraph['A', 'grab', 'B'].edge_index = AgrabB_edgeindex # [2, num_edges_AgrabB]

    B_grab_source = Bencoder.transform(BgrabA_df['playerId'].tolist())
    A_grab_target = Aencoder.transform(BgrabA_df['next_playerId'].tolist())
    BgrabA_edgeindex = torch.tensor([B_grab_source, A_grab_target],dtype=torch.long)
    Hetgraph['B', 'grab', 'A'].edge_index = BgrabA_edgeindex # [2, num_edges_BgrabA]

    # 5.3 add edge_attr for each edge type
    ApassA_cnt = ApassA_df['cnt'].tolist()
    ApassA_edgeattr = torch.unsqueeze(torch.tensor(ApassA_cnt, dtype=torch.long), 1)
    Hetgraph['A', 'pass', 'A'].edge_attr = ApassA_edgeattr # [num_edges_teamA_pass, edge_feature_dim]

    BpassB_cnt = BpassB_df['cnt'].tolist()
    BpassB_edgeattr = torch.unsqueeze(torch.tensor(BpassB_cnt, dtype=torch.long), 1)
    Hetgraph['B', 'pass', 'B'].edge_attr = BpassB_edgeattr # [num_edges_teamB_pass, edge_feature_dim]

    AgrabB_cnt = AgrabB_df['cnt'].tolist()
    AgrabB_edgeattr = torch.unsqueeze(torch.tensor(AgrabB_cnt, dtype=torch.long), 1)
    Hetgraph['A', 'grab', 'B'].edge_attr = AgrabB_edgeattr # [num_edges_AgrabB, edge_feature_dim]

    BgrabA_cnt = BgrabA_df['cnt'].tolist()
    BgrabA_edgeattr = torch.unsqueeze(torch.tensor(BgrabA_cnt, dtype=torch.long), 1)
    Hetgraph['B', 'grab', 'A'].edge_attr = BgrabA_edgeattr # [num_edges_BgrabA, edge_feature_dim]


    # 6. add to dictionary 
    hetgraph_dict[match_id]=Hetgraph

  return hetgraph_dict, A_nodemap, B_nodemap, A_id2index, B_id2index



def load_hetplayer_graph(root, sub_root):
  hetgraph_dict_path = os.path.join(root, sub_root, 'hetgraph_dict_full.pkl')
  A_nodemap_path = os.path.join(root, sub_root, 'A_nodemap_full.pkl')
  B_nodemap_path = os.path.join(root, sub_root, 'B_nodemap_full.pkl')
  A_id2index_path = os.path.join(root, sub_root, 'A_id2index_full.pkl')
  B_id2index_path = os.path.join(root, sub_root, 'B_id2index_full.pkl')

  with open(hetgraph_dict_path,'rb') as f0:
    hetgraph_dict = pickle.load(f0)
  
  with open(A_nodemap_path,'rb') as f1:
    A_nodemap = pickle.load(f1)

  with open(B_nodemap_path,'rb') as f2:
    B_nodemap = pickle.load(f2)

  with open(A_id2index_path,'rb') as f3:
    A_id2index = pickle.load(f3)

  with open(B_id2index_path,'rb') as f4:
    B_id2index = pickle.load(f4)

  logger.info(f"Total matches in hetgraph_dict: {len(hetgraph_dict)}")

  return hetgraph_dict, A_nodemap, B_nodemap, A_id2index, B_id2index
