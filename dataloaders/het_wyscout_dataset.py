import pickle 
import torch 
import numpy as np 
import pandas as pd 
from torch_geometric.data import Batch
from torch.utils.data import Dataset
from .dummy_graph import LearnableGraph
from preprocess.df_helper import PlayerHistoryArray
from preprocess import graph_helper


class ConstructHetDataset(Dataset):
    def __init__(self,
                 config,
                 matches_df,
                 player_df,
                 het_graph_dict,
                 A_nodemap,
                 B_nodemap,
                 A_id2index,
                 B_id2index,
                 pid_map,
                 tid_map,
                 cid_map,
                 player2hist_path,
                 global_pembed,
                 local_pembed):

      # Configuration and settings
      self.tokenized_graph = config.global_env.tokenized_graph
      self.loss_type = config.trainer.loss_type
      self.max_hist_len = config.dataloader.max_seq_len
      self.pt_embdim = config.model.pt_embdim
      self.player_use = config.model.player_use
      self.team_graph_dim = config.model.graph_embdim

      # Data frames and basic data
      self.data = matches_df.copy()
      self.player_df = player_df
      self.data['scorediff'] = self.data['Ascore'] - self.data['Bscore']

      # Mapping dictionaries
      self.A_nodemap = A_nodemap
      self.B_nodemap = B_nodemap
      self.A_id2index = A_id2index
      self.B_id2index = B_id2index
      self.tid_map = tid_map
      self.cid_map = cid_map
      self.pid_map = pid_map

      # Graph and embeddings data
      self.het_graph_dict = het_graph_dict
      self.global_pembed = global_pembed
      self.local_pembed = local_pembed

      # Player history data
      with open(player2hist_path, 'rb') as f:
        self.player_match_history = pickle.load(f)
      self.player_eids_history = PlayerHistoryArray(player2hist_path)

      # 3 classes label
      # set outcome labels: only use score during the match to determine the outcome
      condition2 = [(self.data['scorediff'] < 0), (self.data['scorediff'] == 0), (self.data['scorediff'] > 0)]
      if self.loss_type == 'ce':
        outcome_labels = [0, 1, 2]  #[lose, draw, win]
        self.data['outcome'] = np.select(condition2, outcome_labels)
      elif self.loss_type == 'mse':
        outcome_labels = [0, 0.5, 1] #[lose, draw, win]
        self.data['outcome'] = np.select(condition2, outcome_labels)

      # --- Pre-compute lookups for __getitem__ speedup ---

      # 1. pid -> team lookup: {match_id: {pid: 'A' or 'B'}}
      self.pid_team_lookup = {}
      apid_cols = [c for c in self.data.columns if c.startswith('Apid')]
      bpid_cols = [c for c in self.data.columns if c.startswith('Bpid')]
      for _, row in self.data.iterrows():
          mid = row['match_id']
          pid_to_team = {}
          for c in apid_cols:
              pid_to_team[row[c]] = 'A'
          for c in bpid_cols:
              pid_to_team[row[c]] = 'B'
          self.pid_team_lookup[mid] = pid_to_team

      # 2. Team graph: computed once (same for all samples), detach from autograd
      team_data, self._team_node_map, self._team_id2index = \
          graph_helper.construct_team_graph(self.team_graph_dim, self.data)
      from torch_geometric.data import Data
      self._team_data = Data(
          x=team_data.x.detach().clone(),
          edge_index=team_data.edge_index.clone(),
          edge_attr=team_data.edge_attr.detach().clone() if team_data.edge_attr is not None else None,
          num_nodes=team_data.num_nodes
      )

      # 3. Player info dict: {pid: (stats_tensor, role_tensor)}
      self.player_info_dict = {}
      for _, prow in self.player_df.iterrows():
          pid = prow['pid']
          self.player_info_dict[pid] = (
              torch.tensor([prow['weight'], prow['height'], prow['age']], dtype=torch.float32),
              torch.tensor([prow['role']], dtype=torch.float32),
          )

      # 4. Shared dummy graph for padding slots (detach nn.Parameters to plain tensors)
      num_nodes, num_features, num_edge_features = 46, 15, 1
      learnable_graph_model = LearnableGraph(num_nodes, num_features, num_edge_features)
      raw_dummy = learnable_graph_model()
      self._dummy_graph = Data(
          x=raw_dummy.x.detach().clone(),
          edge_index=raw_dummy.edge_index.clone(),
          edge_attr=raw_dummy.edge_attr.detach().clone(),
          num_nodes=raw_dummy.num_nodes
      )

      # 5. Cached zero tensors for padding
      self._zero_embed = torch.zeros(self.pt_embdim)
      self._zero_feat = torch.zeros(15)
      self._zero_event = torch.zeros(10)
      self._zero_stats = torch.zeros(3)
      self._zero_role = torch.zeros(1)

      # 6. Data augmentation config
      self._augment = getattr(config.dataloader, 'augment_swap', False)
      self._original_len = len(self.data)

    def __len__(self):
      return 2 * self._original_len if self._augment else self._original_len

    def __whichteam__(self, match_id, pid):
        return self.pid_team_lookup.get(match_id, {}).get(pid, 'None')

    def __getitem__(self, idx):

        # Handle augmented (swapped) samples
        is_swapped = self._augment and idx >= self._original_len
        actual_idx = idx - self._original_len if is_swapped else idx
        sample = self.data.iloc[actual_idx]

        # Swap team order for augmented samples: B becomes first, A becomes second
        if is_swapped:
            teams = ['B', 'A']
            home_indicators = np.array([0, 1])
            raw_outcome = sample['outcome']
            # Flip outcome: win <-> loss, draw stays draw
            if self.loss_type == 'ce':
                outcome = torch.tensor(2 - raw_outcome, dtype=torch.float32)
            else:
                outcome = torch.tensor(1.0 - raw_outcome, dtype=torch.float32)
        else:
            teams = ['A', 'B']
            home_indicators = np.array([1, 0])
            outcome = torch.tensor(sample['outcome'], dtype=torch.float32)

        # match info
        mathch_id = torch.tensor(sample['match_id'],  dtype=torch.int32)
        dateutc = pd.to_datetime(sample['dateutc'])
        nation = torch.tensor(sample['nation'], dtype=torch.int32)

        # initialize tensor for storing team formation info
        or_team_ids = []
        team_ids = np.empty(2, dtype=int)
        coach_ids = np.empty(2, dtype=int)
        player_ids = np.empty(46, dtype=int)

        # initialize arrays for storing retrieved info
        all_player_event_counts = []
        all_player_stats = []
        all_player_roles = []
        all_pembed_global = []
        all_pembed_local = []
        all_node_features = []
        team_graph = []
        all_player_hetero_graph = []

        # loop through all players in both teams and extract info
        for i in range(2):
            team_ids[i] = self.tid_map[sample['{}tid'.format(teams[i])]]
            coach_ids[i] = self.cid_map[sample['{}cid'.format(teams[i])]]
            or_team_ids.append(sample['{}tid'.format(teams[i])])

            for j in range(self.player_use):

                # 1. retrieve recent K match ids
                recent_match_ids = []
                player_ids[self.player_use*i + j] = sample['{}pid{}'.format(teams[i], j)]
                cur_pid = player_ids[self.player_use*i + j]

                if self.player_match_history.get(cur_pid):
                    prev_matches = {}
                    for item in self.player_match_history.get(cur_pid):
                        if item['dateutc'] < dateutc:
                            prev_matches[item['match_id']] = item['dateutc']
                        if len(prev_matches) == self.max_hist_len:
                            break

                    sorted_prev_matches = dict(sorted(prev_matches.items(), key=lambda x:x[1], reverse=True))
                    recent_match_ids = list(sorted_prev_matches.items())

                # pad to max_hist_len
                while len(recent_match_ids) < self.max_hist_len:
                    recent_match_ids.append((0, 0))

                # 2. retrieve pre-trained player embeddings and graphs
                player_embedding_global = []
                player_embedding_local = []
                player_node_features = []
                player_event_counts = []
                player_hetero_graph = []

                for m in recent_match_ids:
                    if m[0] == 0:  # padding
                        player_embedding_global.append(self._zero_embed)
                        player_embedding_local.append(self._zero_embed)
                        player_node_features.append(self._zero_feat)
                        player_event_counts.append(self._zero_event)
                        player_hetero_graph.append(self._dummy_graph)
                    else:
                        player_hetero_graph.append(self.het_graph_dict.get(m[0]))
                        team_side = self.__whichteam__(m[0], cur_pid)
                        if team_side == 'A':
                            A_encoded_pid = self.A_nodemap.get(m[0], -1).get(cur_pid, -1)
                            A_node_index = self.A_id2index.get(m[0], -1).get(A_encoded_pid, -1)
                            player_embedding_global.append(self.global_pembed.get(m[0]).get('A')[A_node_index])
                            player_embedding_local.append(self.local_pembed.get(m[0]).get('A')[A_node_index])
                            player_node_features.append(self.het_graph_dict.get(m[0])['A'].x[A_node_index])
                        elif team_side == 'B':
                            B_encoded_pid = self.B_nodemap.get(m[0], -1).get(cur_pid, -1)
                            B_node_index = self.B_id2index.get(m[0], -1).get(B_encoded_pid, -1)
                            player_embedding_global.append(self.global_pembed.get(m[0]).get('B')[B_node_index])
                            player_embedding_local.append(self.local_pembed.get(m[0]).get('B')[B_node_index])
                            player_node_features.append(self.het_graph_dict.get(m[0])['B'].x[B_node_index])
                        else:
                            player_embedding_global.append(self._zero_embed)
                            player_embedding_local.append(self._zero_embed)
                            player_node_features.append(self._zero_feat)

                        event_counts = self.player_eids_history.get_value(cur_pid, m[0])
                        player_event_counts.append(event_counts)

                all_pembed_global.append(torch.stack(player_embedding_global, dim=0))
                all_pembed_local.append(torch.stack(player_embedding_local, dim=0))
                all_node_features.append(torch.stack(player_node_features, dim=0))
                all_player_event_counts.append(torch.stack(player_event_counts, dim=0))
                all_player_hetero_graph.extend(player_hetero_graph)

                # 3. retrieve player stats & role (from pre-computed dict)
                pinfo = self.player_info_dict.get(cur_pid)
                if pinfo is not None:
                    all_player_stats.append(pinfo[0])
                    all_player_roles.append(pinfo[1])
                else:
                    all_player_stats.append(self._zero_stats)
                    all_player_roles.append(self._zero_role)

        # use the encoded pid
        encoded_player_ids = np.array([self.pid_map.get(pid) for pid in player_ids])

        # get team_graph (pre-computed in __init__)
        encoded_team_node = [self._team_node_map.get(tid) for tid in or_team_ids]
        team_node_idx = torch.tensor([self._team_id2index.get(etid) for etid in encoded_team_node])
        team_graph.append(self._team_data)

        ret = {
          # Match information
          'outcome': outcome,
          'match_id': mathch_id,
          'nation': nation,

          # Team information
          'team_ids': torch.from_numpy(team_ids).long(),
          'home_indicators': torch.from_numpy(home_indicators).long(),
          'coach_ids': torch.from_numpy(coach_ids).long(),
          'team_graph': team_graph,
          'team_node_idx': team_node_idx,

          # Player basic information
          'player_ids': torch.from_numpy(encoded_player_ids).long(),
          'all_player_stats': torch.stack(all_player_stats, dim=0),
          'all_player_roles': torch.stack(all_player_roles, dim=0),

          # Player historical and performance data
          'all_pembed_global': torch.stack(all_pembed_global, dim=0),
          'all_pembed_local': torch.stack(all_pembed_local, dim=0),
          'all_pfeat': torch.stack(all_node_features, dim=0),
          'all_player_event_counts': torch.stack(all_player_event_counts, dim=0),
          'all_player_hetero_graph': all_player_hetero_graph,
        }

        return ret


def custom_collate_pretrained(batch):
    # Match information
    outcome = torch.stack([item['outcome'] for item in batch])
    match_id = torch.stack([item['match_id'] for item in batch])
    nation = torch.stack([item['nation'] for item in batch])
    
    # Team information
    team_ids = torch.stack([item['team_ids'] for item in batch])
    home_indicators = torch.stack([item['home_indicators'] for item in batch])
    coach_ids = torch.stack([item['coach_ids'] for item in batch])
    team_index = torch.stack([item['team_node_idx'] for item in batch])
    
    # Player basic information
    player_ids = torch.stack([item['player_ids'] for item in batch])
    player_stats = torch.stack([item['all_player_stats'] for item in batch])
    player_roles = torch.stack([item['all_player_roles'] for item in batch])
    
    # Player historical and performance data
    all_pembed_global = torch.stack(([item['all_pembed_global'] for item in batch]))
    all_pembed_local = torch.stack(([item['all_pembed_local'] for item in batch]))
    all_pfeat = torch.stack(([item['all_pfeat'] for item in batch]))
    event_counts = torch.stack([item['all_player_event_counts'] for item in batch])

    # get player graph
    batched_player_graph = Batch()

    # get team graph
    team_batch = []
    for item in batch:
        team_graph_list = Batch.from_data_list([tg for tg in item['team_graph']])
        team_batch.append(team_graph_list)
    batched_team_graph = Batch.from_data_list(team_batch)

    result = {
        'outcome': outcome,
        'match_id': match_id,
        'nation': nation,
        'team_ids': team_ids,
        'home_indicators': home_indicators,
        'coach_ids': coach_ids,
        'player_ids': player_ids,
        'player_stats': player_stats,
        'player_roles': player_roles,
        'event_counts': event_counts,
        'pembed_global': all_pembed_global, 
        'pembed_local': all_pembed_local, 
        'pfeat': all_pfeat,
        'team_graph': batched_team_graph,
        'team_index': team_index,
        'graph': batched_player_graph,  # to match name of HeteroGCN forward
    }
    
    return result

