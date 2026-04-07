"""
File: main.py
Description: Match outcome prediction with HIGFormer
"""

import warnings
import os
import sys
import logging
import torch
from dotmap import DotMap
import yaml
import numpy as np
import pickle
from preprocess import df_helper, hetgraph_helper
from dataloaders import het_split_helper
from utils.trainers import train_model
from utils.output import save_result, save_result_nation, visualization
from utils.utils import fixseed

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
logger = logging.getLogger(__name__)


def warn(*args, **kwargs):
    pass
warnings.warn = warn


def load_config(file_path):
    with open(file_path, "r") as config_file:
        config_data = yaml.safe_load(config_file)
    return DotMap(config_data)

def main():

    if sys.argv[1] is None:
        raise ValueError("Configuration File Needed")
    config_fp = os.path.join(os.curdir, 'templates', f'{sys.argv[1]}.yaml')
    args = load_config(config_fp)

    # Dataset
    logger.info('Loading dataframes')
    matches_df, pass_count_df, grab_count_df = df_helper.load_dataframes(args.global_env.DATA_ROOT, args.global_env.processed_data_root)

    player2hist_path = df_helper.load_player2hist_path(args.global_env.DATA_ROOT, args.global_env.processed_data_root)
    player_df = df_helper.load_player_df(args.global_env.DATA_ROOT, args.global_env.dataset_root)
    id_maps = df_helper.transform_ids(matches_df=matches_df)
    mid_map = id_maps[0]
    tid_map = id_maps[1]
    cid_map = id_maps[2]
    pid_map = id_maps[3]

    # fill dataset info
    allid_targets = df_helper.get_allid_targets(matches_df=matches_df)
    args.dataset.total_num_teams = len(np.unique(allid_targets['tid']))
    args.dataset.total_num_coaches = len(np.unique(allid_targets['cid']))
    args.dataset.total_num_players = len(np.unique(allid_targets['pid']))
    args.dataset.total_num_roles = len(np.unique(player_df['role']))

    hetgraph_dict, A_nodemap, B_nodemap, A_id2index, B_id2index = hetgraph_helper.load_hetplayer_graph(args.global_env.DATA_ROOT, args.global_env.graphsave_root)

    # load pretrained embeddings (paths configured in YAML)
    local_file_path = os.path.join(args.global_env.OUTPUT_ROOT, args.global_env.local_embed_path)
    global_file_path = os.path.join(args.global_env.OUTPUT_ROOT, args.global_env.global_embed_path)

    if os.path.isfile(local_file_path):
        with open(local_file_path, 'rb') as handle1:
            local_pembed = pickle.load(handle1)
    else:
        raise ValueError(f'Local embedding file not found: {local_file_path}')

    if os.path.isfile(global_file_path):
        with open(global_file_path, 'rb') as handle2:
            global_pembed = pickle.load(handle2)
    else:
        raise ValueError(f'Global embedding file not found: {global_file_path}')

    # Move embeddings to CPU (they may be CUDA tensors from pretraining)
    for mid in local_pembed:
        for team in local_pembed[mid]:
            if local_pembed[mid][team].is_cuda:
                local_pembed[mid][team] = local_pembed[mid][team].cpu()
    for mid in global_pembed:
        for team in global_pembed[mid]:
            if global_pembed[mid][team].is_cuda:
                global_pembed[mid][team] = global_pembed[mid][team].cpu()

    fixseed(args.global_env.seed)

    # check if loaders exist
    logger.info('Splitting into train & test dataset')
    tr_dl_fn = os.path.join(args.global_env.DATA_ROOT, args.global_env.dataloader, "trainset_{}_{}_{}.pth".format(args.model.pt_embdim, args.trainer.loss_type, args.dataloader.split_type))
    te_dl_fn = os.path.join(args.global_env.DATA_ROOT, args.global_env.dataloader, "testset_{}_{}_{}.pth".format(args.model.pt_embdim, args.trainer.loss_type, args.dataloader.split_type))

    if os.path.isfile(tr_dl_fn) and os.path.isfile(te_dl_fn):
        logger.info(f'Loading existing dataset: {tr_dl_fn}, {te_dl_fn}')
        train_loader = torch.load(tr_dl_fn)
        validation_loader = torch.load(te_dl_fn)
    else:
        logger.info('Constructing new dataset')
        train_loader, validation_loader = het_split_helper.create_dataset(
            args,
            matches_df,
            player_df,
            hetgraph_dict,
            A_nodemap,
            B_nodemap,
            A_id2index,
            B_id2index,
            pid_map,
            tid_map,
            cid_map,
            player2hist_path,
            global_pembed,
            local_pembed,
            )
        torch.save(train_loader, tr_dl_fn)
        torch.save(validation_loader, te_dl_fn)

    logger.info('Start training')
    args.trainer.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, start_stp = train_model(args, train_loader=train_loader, validation_loader=validation_loader, save=True)
    logger.info(f'Model identifier: {start_stp}')

    logger.info('Evaluating')
    save_result(config=args, timestamp=start_stp)

    logger.info('Evaluating each division')
    save_result_nation(config=args, timestamp=start_stp)

    logger.info('Finished.')


if __name__ == "__main__":
    main()
