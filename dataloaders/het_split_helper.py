from dataloaders.het_wyscout_dataset import ConstructHetDataset,custom_collate_pretrained
import logging
import numpy as np
from torch.utils.data.sampler import WeightedRandomSampler
from torch.utils.data import DataLoader, random_split
import torch
import random

logger = logging.getLogger(__name__)


def get_sample_weights(labels):
  class_sample_count = np.array(
      [len(np.where(labels == t)[0]) for t in np.unique(labels)])
  values, counts = np.unique(labels, return_counts=True)
  logger.info(f'outcome classes: {values}, counts: {counts}')
  # check label types: float (0.5) -> mse loss, int -> ce loss
  is_mse = any(element == 0.5 for element in labels)
  if is_mse:
    weight = 1. / class_sample_count
    samples_weight = np.array([weight[int(t*2)] for t in labels])
  else:
    weight = 1. / class_sample_count
    samples_weight = np.array([weight[int(t)] for t in labels])
  samples_weight = torch.from_numpy(samples_weight).double()
  return samples_weight


def _get_outcomes_fast(dataset, indices, value_head):
  """Get outcome labels directly from underlying DataFrame without calling __getitem__."""
  underlying = dataset.dataset if hasattr(dataset, 'dataset') else dataset
  original_len = getattr(underlying, '_original_len', len(underlying.data))
  loss_type = underlying.loss_type
  targets = []
  for i in indices:
    actual_i = i - original_len if i >= original_len else i
    outcome = underlying.data.iloc[actual_i]['outcome']
    if i >= original_len:
      # Flip outcome for augmented (swapped) samples
      outcome = (2 - outcome) if loss_type == 'ce' else (1.0 - outcome)
    targets.append(outcome)
  return np.array(targets, dtype=np.float32)

def create_dataset(config,
                   matches_df,
                   player_df_normalized, 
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
    """
    function to create train & validation dataloaders
    ::param config: global configuration
    ::param matches_df: matches dataframe
    ::param player_df_normalized: player dataframe
    ::param het_graph_dict: constructed heterogeneous graph for each match
    ::param A_nodemap: home_team node mapping from player_id to encoded_id of the graph
    ::param B_nodemap: away_team node mapping from player_id to encoded_id of the graph
    ::param A_id2index: home_team node mapping from encoded_id of the graph to node index
    ::param B_id2index: away_team node mapping from encoded_id of the graph to node index
    ::param pid_map: mapping from p_id to encoded_pid
    ::param tid_map: mapping from t_id to encoded_tid
    ::param cid_map: mapping from t_id to encoded_cid
    ::param player2hist_path: player2hist_path storing match histories for each player 
    ::param global_pembed: pretrained player embedding using hetgraph transformer 
    ::param local_pembed: pretrained player embedding using hetgcn
    """
    
    dataset = ConstructHetDataset(config, 
                                  matches_df, 
                                  player_df_normalized,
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
                                  local_pembed) 
 
    # dataloader config
    batch_size = config.dataloader.batch_size
    split_type = config.dataloader.split_type
    validation_split = 0.8

    ## randomly split into train & test dataset 
    train_size = int(np.floor(len(dataset) * validation_split))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size], generator=torch.Generator().manual_seed(config.global_env.seed))
    
    logger.info(f'Split Type is {split_type}')

    if split_type == 'rs':
      train_loader = DataLoader(train_dataset, batch_size=batch_size, collate_fn=custom_collate_pretrained)
      validation_loader = DataLoader(test_dataset, batch_size=batch_size, collate_fn=custom_collate_pretrained, shuffle=False, drop_last=False)
      return train_loader, validation_loader

    elif split_type == 'wrs':
      value_head = config.model.value_head
      train_targets = _get_outcomes_fast(train_dataset, train_dataset.indices, value_head)

      samples_weight = get_sample_weights(train_targets)
      train_sampler = WeightedRandomSampler(samples_weight, len(train_dataset), replacement=True)
      train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler, collate_fn=custom_collate_pretrained)
      validation_loader = DataLoader(test_dataset, batch_size=batch_size, collate_fn=custom_collate_pretrained, shuffle=False, drop_last=False)
      return train_loader, validation_loader

    elif split_type == 'time':
      raise NotImplementedError
    
    elif split_type == 'wtime':

      split_point = int(validation_split * len(dataset))
      train = list(range(0, split_point))
      val = list(range(split_point, len(dataset)))

      train_dataset = torch.utils.data.Subset(dataset, train)
      test_dataset = torch.utils.data.Subset(dataset, val)

      value_head = config.model.value_head
      train_targets = _get_outcomes_fast(train_dataset, train, value_head)

      samples_weight = get_sample_weights(train_targets)
      train_sampler = WeightedRandomSampler(samples_weight, len(train_dataset), replacement=True)
      train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler, collate_fn=custom_collate_pretrained)
      validation_loader = DataLoader(test_dataset, batch_size=batch_size, collate_fn=custom_collate_pretrained, shuffle=False, drop_last=False)
      return train_loader, validation_loader

    elif split_type == 'wtimenation':
      original_len = getattr(dataset, '_original_len', len(dataset.data))
      nation_idx = {}
      for i in range(original_len):
        nation = dataset.data.iloc[i]['nation']
        if nation in nation_idx.keys():
          nation_idx[nation].append(i)
        else:
          nation_idx[nation] = [i]

      train = []
      val = []
      for key, value in nation_idx.items():
        split_point = int(validation_split * len(value))
        train.extend(value[:split_point])
        val.extend(value[split_point:])

      # Add augmented (swapped) indices for training only
      if getattr(dataset, '_augment', False):
        augmented_train = [i + original_len for i in train]
        train.extend(augmented_train)
        logger.info(f'Augmentation: {len(train) - len(augmented_train)} original + {len(augmented_train)} swapped = {len(train)} train samples')

      train_dataset = torch.utils.data.Subset(dataset, train)
      test_dataset = torch.utils.data.Subset(dataset, val)

      value_head = config.model.value_head
      train_targets = _get_outcomes_fast(train_dataset, train, value_head)

      samples_weight = get_sample_weights(train_targets)
      train_sampler = WeightedRandomSampler(samples_weight, len(train_dataset), replacement=True)
      train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler, collate_fn=custom_collate_pretrained)
      validation_loader = DataLoader(test_dataset, batch_size=batch_size, collate_fn=custom_collate_pretrained, shuffle=False, drop_last=False)
      return train_loader, validation_loader


    else:
      raise ValueError('create_type must be random or weighted')