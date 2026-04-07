import json
import os 
from collections import defaultdict
from datetime import datetime
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import numpy as np
import pickle
import torch

def load_dataframes(root, sub_folder):
    """
    load data of matches, pass events and grab events 
    """
    matches_df = pd.read_csv(os.path.join(root,  sub_folder, 'matches_df_full.csv')) 
    pass_count_df = pd.read_csv(os.path.join(root,  sub_folder, 'pass_count_df.csv')) 
    grab_count_df = pd.read_csv(os.path.join(root,  sub_folder, 'grab_count_df.csv')) 

    return matches_df, pass_count_df, grab_count_df


def load_player2hist_path(root, sub_folder):
    """
    load dictionary which stores all match_id associated with a player_id
    """
    player2hist_path = os.path.join(root,  sub_folder, 'player_to_history.pickle')
    return player2hist_path


def load_player_df(root, sub_folder):
    """
    load data of player info 
    """
    file_path = os.path.join(root, sub_folder, 'players.json')
    players = {}
    with open(file_path) as json_data:
        players = json.load(json_data)
    
    columns = ['pid', 'weight', 'height', 'age', 'role']
    player_dic = defaultdict(list)
    for item in players:
        pid = item['wyId']
        weight = item['weight']
        height = item['height']
        birthDate = datetime.strptime(item['birthDate'], '%Y-%m-%d')
        currentDate = datetime.now()
        age = currentDate.year - birthDate.year
        if currentDate.month < birthDate.month or (currentDate.month == birthDate.month and currentDate.day < birthDate.day):
            age -= 1
        role = item['role']['name']

        player_dic['pid'].append(pid)
        player_dic['weight'].append(weight)
        player_dic['height'].append(height)
        player_dic['age'].append(age)
        player_dic['role'].append(role)

    player_df = pd.DataFrame({column: player_dic[column] for column in columns})

    # normalizating the player features: weight, height, age
    player_df_normalized = player_df.copy(deep=True)
    player_df_normalized['weight'] = (player_df_normalized['weight'] - player_df_normalized['weight'].min()) / (player_df_normalized['weight'].max() - player_df_normalized['weight'].min())
    player_df_normalized['height'] = (player_df_normalized['height'] - player_df_normalized['height'].min()) / (player_df_normalized['height'].max() - player_df_normalized['height'].min())
    player_df_normalized['age'] = (player_df_normalized['age'] - player_df_normalized['age'].min()) / (player_df_normalized['age'].max() - player_df_normalized['age'].min())
    
    # transform player role to categorical var
    rencoder = LabelEncoder()
    rencoder.fit(player_df_normalized['role'].unique())
    player_df_normalized['role'] = rencoder.transform(player_df_normalized['role'])+1 # goalkeeper: 3, defender:1, midfielder:4, forward:2, 0 reserves for unknown.

    return player_df_normalized


def get_allid_targets(matches_df):

  allid_targets = {}
  allid_targets['mid'] = np.concatenate([matches_df['match_id'].values])
  allid_targets['tid'] = np.concatenate([matches_df['Atid'].values, matches_df['Btid'].values])
  allid_targets['cid'] = np.concatenate([matches_df['Acid'].values, matches_df['Bcid'].values])
  allid_targets['pid'] = np.concatenate([matches_df['{}pid{}'.format(T, i)].values for T in ['A', 'B'] for i in range(23)])

  return allid_targets


def transform_ids(matches_df):
    
    mid_map = {}
    tid_map = {}
    cid_map = {}
    pid_map = {}

    # Get the total number of unique match, teams, coaches, and players, respectively.

    le_targets = ['mid', 'tid', 'cid', 'pid']

    labelEncoders = {k: LabelEncoder() for k in le_targets}

    # 计算matchId数据概况
    allid_targets = get_allid_targets(matches_df)

    for k in le_targets:
        labelEncoders[k].fit(allid_targets[k])

    # Transform Match IDs
    uniq_mid = matches_df.match_id.unique()
    labelEncoders['mid'].fit(uniq_mid)
    encoded_mid = labelEncoders['mid'].transform(uniq_mid) + 1
    original_mid = labelEncoders['mid'].inverse_transform(encoded_mid-1)
    mid_map = dict(zip(original_mid, encoded_mid))

    # Transform Team IDs 
    uniq_tid = list(np.unique(np.concatenate([matches_df['Atid'].values, matches_df['Btid'].values])))
    labelEncoders['tid'].fit(uniq_tid)
    encoded_tid = labelEncoders['tid'].transform(uniq_tid) + 1
    original_tid = labelEncoders['tid'].inverse_transform(encoded_tid-1)
    tid_map = dict(zip(original_tid, encoded_tid))

    # Transform Coach IDs
    uniq_cid = list(set(matches_df.Acid.unique()) | set(matches_df.Bcid.unique()))
    labelEncoders['cid'].fit(uniq_cid)
    encoded_cid = labelEncoders['cid'].transform(uniq_cid) + 1
    original_cid = labelEncoders['cid'].inverse_transform(encoded_cid-1)
    cid_map = dict(zip(original_cid, encoded_cid))

    # Transform Player IDs
    uniq_pid = list(np.unique(np.concatenate([matches_df['{}pid{}'.format(T, i)].values for T in ['A', 'B'] for i in range(23)])))
    labelEncoders['pid'].fit(uniq_pid)
    encoded_pid = labelEncoders['pid'].transform(uniq_pid) + 1
    original_pid = labelEncoders['pid'].inverse_transform(encoded_pid-1)
    pid_map = dict(zip(original_pid, encoded_pid))

    return mid_map, tid_map, cid_map, pid_map


class PlayerHistoryArray():
  '''
    function to return the event counts given player_id and match_id
  '''
  def __init__(self, player_to_history_path):
    with open(player_to_history_path, 'rb') as f:
      self.player_to_history = pickle.load(f)

  def get_value(self, player_id, match_id):
    res = torch.zeros(10)
    for item in self.player_to_history.get(player_id):
      if item['match_id'].item() == match_id:
        res =  torch.tensor(item['eids_count'])
        break
    return res
  def get_dict(self):
    return self.player_to_history