import os
import logging
import numpy as np
import torch
import pandas as pd
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
from datetime import datetime
from models.pretrain import PretrainedModel
from .trainers import validate_model, test_nations
from utils.utils import fixseed
import seaborn as sns
from dataloaders import het_split_helper

logger = logging.getLogger(__name__)


def get_confusion_matrix(config, cm, cmsave=True, postfix=''):

    title = "{}{}".format(config.global_env.exp_name, postfix)
    img_save_path = os.path.join(config.global_env.DATA_ROOT, config.global_env.eval_save_root, title)

    classes = ['Lose', 'Draw', 'Win']
    plt.figure(figsize=(3, 2), dpi=300)
    np.set_printoptions(precision=2)

    ind_array = np.arange(len(classes))
    x, y = np.meshgrid(ind_array, ind_array)
    for x_val, y_val in zip(x.flatten(), y.flatten()):
        c = cm[y_val][x_val]
        plt.text(x_val, y_val, "%0.2f" % (c,), color="white"  if c > cm.max()/2 else "black", fontsize=10, va='center', ha='center')

    plt.title(title)
    xlocations = np.array(range(len(classes)))
    plt.xticks(xlocations, classes)
    plt.yticks(xlocations, classes)
    plt.ylabel('Ground truth')
    plt.xlabel('Predict')

    tick_marks = np.array(range(len(classes))) + 0.5
    plt.gca().set_xticks(tick_marks, minor=True)
    plt.gca().set_yticks(tick_marks, minor=True)
    plt.gca().xaxis.set_ticks_position('none')
    plt.gca().yaxis.set_ticks_position('none')
    plt.grid(True, which='minor', color="gray", linestyle='-')
    plt.gcf().subplots_adjust(bottom=0.05)

    if cmsave:
      plt.savefig(img_save_path, bbox_inches='tight')

    plt.close()


def load_best_model(config, timestamp):

    DEVICE = config.trainer.device
    exp_name = config.global_env.exp_name

    model = PretrainedModel(config).to(DEVICE)
    ml_log_name = f"{exp_name}_{timestamp}.pt"
    model_path = os.path.join(config.global_env.OUTPUT_ROOT, config.global_env.model_save_root, ml_log_name)
    model.load_state_dict(torch.load(model_path))
    return model


def save_result(config, timestamp):
    best_model = load_best_model(config, timestamp)
    fixseed(config.global_env.seed)

    te_dl_fn = os.path.join(config.global_env.DATA_ROOT, config.global_env.dataloader, "testset_{}_{}_{}.pth".format(config.model.pt_embdim, config.trainer.loss_type, config.dataloader.split_type))
    logger.info(f'Loading test set for evaluation from {te_dl_fn}')
    validation_loader = torch.load(te_dl_fn)
    test_acc, test_loss, cm, f1 = validate_model(config, best_model, validation_loader, pred_model=True)
    norm_cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    val_log_name = f"{config.global_env.exp_name}_{timestamp}"
    vfp = os.path.join(config.global_env.OUTPUT_ROOT, config.global_env.val_log_root, val_log_name)
    with open(vfp, 'w') as file:
        file.write(f'model_setting: {config.model}\n')
        file.write(f'exp_name {config.global_env.exp_name}\n')
        file.write(f'test_loss: {test_loss:.4f}, test_acc: {test_acc:.4f}\n')
        file.write(f'cm: \n')
        file.write(f'{cm}\n')
        file.write(f'norm_cm: \n')
        file.write(f'{norm_cm}\n')
        file.write(f'f1: \n')
        file.write(f'{f1}\n')
        file.write('\n')
        logger.info(f"Evaluation results saved to: {vfp}")


def save_result_nation(config, timestamp):
    best_model = load_best_model(config, timestamp)
    fixseed(config.global_env.seed)

    te_dl_fn = os.path.join(config.global_env.DATA_ROOT, config.global_env.dataloader, "testset_{}_{}_{}.pth".format(config.model.pt_embdim, config.trainer.loss_type, config.dataloader.split_type))
    logger.info(f'Loading test set for nation evaluation from {te_dl_fn}')
    validation_loader = torch.load(te_dl_fn)

    pred_list, label_list, nation_list = test_nations(config, best_model, validation_loader)

    uniq_nation = np.arange(7) # {0: 'England', 1: 'European_Championship', 2: 'France', 3: 'Germany', 4: 'Italy', 5: 'Spain', 6: 'World_Cup'}
    vfn = f"{config.global_env.exp_name}_{timestamp}_division"
    vfp = os.path.join(config.global_env.OUTPUT_ROOT, config.global_env.val_log_root, vfn)

    with open(vfp, 'a') as file:
        file.write(f'model_setting: {config.model}\n')
        file.write(f'exp_name {config.global_env.exp_name}\n')
        for nation in uniq_nation:
            nation_indices = np.where(nation_list== nation)[0]
            logger.info(f'nation: {nation} ({len(nation_indices)} samples)')
            if len(nation_indices) == 0:
                continue

            nation_predictions = [pred_list[i] for i in nation_indices]
            nation_ground_truth = [label_list[i] for i in nation_indices]

            correct = sum(1 for pred, truth in zip(nation_predictions, nation_ground_truth) if pred == truth)
            accuracy = correct / len(nation_indices)

            nation_cm = confusion_matrix(nation_ground_truth, nation_predictions)
            norm_nation_cm = nation_cm.astype('float') / nation_cm.sum(axis=1)[:, np.newaxis]

            file.write(f"<============>\n")
            file.write(f'Division: {nation}\n')
            file.write(f'test_acc: {accuracy:.4f}\n')
            file.write(f'cm: \n')
            file.write(f'{nation_cm}\n')
            file.write(f'norm_cm: \n')
            file.write(f'{norm_nation_cm}\n')
            file.write(f"<============>\n")
            file.write('\n')
            logger.info(f"Division evaluation results saved to: {vfp}")


def update_attn(attention_map, batch_attns, batch_roles):

    updated_attn_map = attention_map
    bsize = batch_attns.size(0)

    for b in range(bsize):
        b_attn_score = batch_attns[b,:,:,:]
        b_roles = batch_roles[b, :]
        b_attn_score = b_attn_score.mean(dim=0, keepdim=True).squeeze(0)
        A_roles = b_roles[:23]
        B_roles = b_roles[23:]
        A_mask = A_roles != 0
        A_roles = A_roles[A_mask]
        B_mask = B_roles != 0
        B_roles = B_roles[B_mask]

        columns = []
        role_mapping = {3:'GK', 1:'DF', 4:"MF", 2:"FW"}
        columns.extend([f"HM_{role_mapping[num.item()]}" for num in A_roles])
        columns.extend([f"AW_{role_mapping[num.item()]}" for num in B_roles])

        roles = ['HM_FW','HM_MF', 'HM_DF', 'HM_GK', 'AW_FW', 'AW_MF', 'AW_DF', 'AW_GK']
        tmp_aggr_attns = np.zeros((len(b_attn_score), 8))
        for i in range(len(b_attn_score)):
            for j in range(8):
                col_name = roles[j]
                indices = [y for y, x in enumerate(columns) if x == col_name]
                attn_score = b_attn_score[i, indices].sum()
                tmp_aggr_attns[i, j] = attn_score

        aggr_attns = np.zeros((8, 8))
        tmp_aggr_attns = tmp_aggr_attns.transpose()
        for i in range(len(tmp_aggr_attns)):
            for j in range(8):
                col_name = roles[j]
                indices = [y for y, x in enumerate(columns) if x == col_name]
                attn_score = tmp_aggr_attns[i, indices].sum()
                aggr_attns[i, j] = attn_score

        updated_attn_map += aggr_attns

    return updated_attn_map



def visualization(config, timestamp):
    DEVICE = config.trainer.device

    te_dl_fn = os.path.join(config.global_env.DATA_ROOT, config.global_env.dataloader, "testset_{}_{}_{}.pth".format(config.model.pt_embdim, config.trainer.loss_type, config.dataloader.split_type))
    logger.info(f'Loading test set for visualization from {te_dl_fn}')
    validation_loader = torch.load(te_dl_fn)

    best_model = load_best_model(config, timestamp)
    fixseed(config.global_env.seed)

    attn_map = np.zeros((8, 8))
    with torch.no_grad():
        for i, data in enumerate(validation_loader):
            inputs = {key: value.to(DEVICE)for key, value in data.items()}
            roles = inputs['player_roles'].squeeze(dim=2)
            _, match_attn = best_model(inputs)
            updated_attn_map = update_attn(attn_map, match_attn, roles)
            attn_map = updated_attn_map

    attn_map = attn_map/len(validation_loader)
    attn_map = np.exp(attn_map) / np.sum(np.exp(attn_map), axis=-1, keepdims=True)
    plt.figure(figsize = (8,6))
    roles = ['HM_FW','HM_MF', 'HM_DF', 'HM_GK', 'AW_FW', 'AW_MF', 'AW_DF', 'AW_GK']
    plt.rcParams.update({'font.size': 10})
    sns.heatmap(attn_map, cmap = 'YlGnBu', annot=True, fmt=".2f", square=True, linewidths=.5, xticklabels=roles, yticklabels=roles)
    plt.savefig('Match Comparison Attention')
