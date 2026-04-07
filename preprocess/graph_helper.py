from sklearn.preprocessing import LabelEncoder
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.data import Data


def is_reverse_key_present(my_dict, key):
    reverse_key = (key[1], key[0])
    return reverse_key in my_dict


def preprocess_data(df):
  """Construct team match pairs from match dataframe."""
  matches_df = df.copy()
  match_team_df = matches_df[['match_id', 'Atid', 'Btid', 'scorediff']]
  condition = [(match_team_df['scorediff'] < 0), (match_team_df['scorediff'] == 0), (match_team_df['scorediff'] < 0)]
  outcome_labels = [0, 1, 2] #[lose, draw, win]
  match_team_df['outcome'] = np.select(condition, outcome_labels)
  match_team_df.drop(columns=['scorediff'], inplace=True)
  tmp = match_team_df.to_dict()
  tmp_dict = {str(match_id): {'Atid': atid, 'Btid': btid, 'outcome': oc} for match_id, atid, btid, oc in zip(
      tmp['match_id'].values(),
      tmp['Atid'].values(),
      tmp['Btid'].values(),
      tmp['outcome'].values()
  )}

  pairs = {}
  for match_data in tmp_dict.values():
    tup = (match_data['Atid'], match_data['Btid'])
    reverse_tup = (match_data['Btid'], match_data['Atid'])
    if match_data['outcome'] == 2:
      if tup in pairs:
        pairs[tup] += match_data['outcome']
      else:
        pairs[tup] = match_data['outcome']
    elif match_data['outcome'] == 1:
       if tup in pairs and reverse_tup in pairs:
          pairs[tup] += match_data['outcome']
          pairs[reverse_tup] += match_data['outcome']
       elif tup not in pairs:
          pairs[tup] = match_data['outcome']
       elif reverse_tup not in pairs:
          pairs[reverse_tup] = match_data['outcome']
    elif match_data['outcome'] == 0:
       if reverse_tup in pairs:
          pairs[reverse_tup] += match_data['outcome']
       else:
          pairs[reverse_tup] = match_data['outcome']

  merged_dict = {}
  for key, value in pairs.items():
    if is_reverse_key_present(pairs, key):
      reverse_key = (key[1], key[0])
      if key not in merged_dict and reverse_key not in merged_dict:
        if pairs[key] - pairs[reverse_key] > 0:
          merged_dict[key] = pairs[key]/(pairs[key] + pairs[reverse_key])
        elif pairs[key] == pairs[reverse_key]:
          merged_dict[key] = 1/2
        else:
          merged_dict[reverse_key] = pairs[reverse_key]/(pairs[reverse_key] + pairs[key])
    else:
      merged_dict[key] = value

  return merged_dict


def construct_team_graph(hiddem_dim, matches_df):
  """
  Construct a team-level graph from match data.
  :params hiddem_dim: embedding dimension for team nodes
  :params matches_df: pd.DataFrame with match information
  :return: (Data, node_map, id2idx)
  """

  merged_dict = preprocess_data(matches_df)

  tids = list(set(matches_df.Atid.unique()) | set(matches_df.Btid.unique()))
  pencoder = LabelEncoder()
  encoded_tids = pencoder.fit_transform(tids)
  node_map = {tids[i] : encoded_tids[i] for i in range(len(tids))}
  id2idx = {encoded_id: index for index, encoded_id in enumerate(encoded_tids)}

  embedding_layer = nn.Embedding(len(tids), hiddem_dim)
  node_features = embedding_layer(torch.tensor(encoded_tids))

  source_node = np.array(pencoder.transform([key[0] for key in merged_dict.keys()]))
  target_node = np.array(pencoder.transform([key[1] for key in merged_dict.keys()]))
  edge_index=torch.tensor([source_node,target_node],dtype=torch.long)
  edge_attr=list(merged_dict.values())
  edge_attr=torch.unsqueeze(torch.tensor(edge_attr,dtype=torch.float), 1)

  data=Data(x=node_features,edge_index=edge_index,edge_attr=edge_attr, num_nodes=len(tids))
  return data, node_map, id2idx
