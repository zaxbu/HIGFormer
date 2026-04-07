
import sys
import os
import logging
import torch.nn.functional as F
from dotmap import DotMap
import yaml
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from torch import optim
import pickle
from preprocess import df_helper, hetgraph_helper
from torch.utils.data.sampler import WeightedRandomSampler
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import f1_score, confusion_matrix
from utils.utils import EarlyStopper, AverageMeter, write_metrics_to_file
from utils.evaluate import cal_acc
from models.tokengt import TokenGt
from datetime import datetime
import seaborn as sns
import matplotlib.pyplot as plt
from torch_geometric.loader import NeighborLoader

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
logger = logging.getLogger(__name__)


## reproducible result
seed = 5704
torch.manual_seed(seed)
np.random.seed(seed)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class GraphDataset(Dataset):
    def __init__(self, matches_df, player_df, hetgraph_dict, A_nodemap, B_nodemap, A_id2index, B_id2index):
        self.data = matches_df.copy()
        self.player_df = player_df
        self.hetgraph_dict = hetgraph_dict
        self.A_nodemap = A_nodemap
        self.B_nodemap = B_nodemap
        self.A_id2index = A_id2index
        self.B_id2index = B_id2index

        # re-encode outcome 
        self.data['scorediff'] = self.data['Ascore'] - self.data['Bscore']
        condition = [(self.data['scorediff'] < 0), (self.data['scorediff'] == 0), (self.data['scorediff'] > 0)]
        outcome_labels = [0, 1, 2] #[lose, draw, win]
        self.data['outcome'] = np.select(condition, outcome_labels)

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data.iloc[idx]
        teams = ['A', 'B']
        A_player_ids = [] 
        B_player_ids = []

        # match info 
        outcome = torch.tensor(sample['outcome'], dtype=torch.float32)
        match_id = torch.tensor(sample['match_id'], dtype=torch.int32)

        # player info
        # get home team player ids
        enc_Apids = []
        if self.A_id2index.get(sample['match_id']): # if match exists 
            for id, index in sorted(self.A_id2index.get(sample['match_id']).items(), key=lambda x: x[1]):
                enc_Apids.append(id)
        else:
            raise ValueError(f"Match {match_id} Does Not Exists")
        if self.A_nodemap.get(sample['match_id']): # if match exists 
            encid2pid = {v: k for k, v in self.A_nodemap.get(sample['match_id']).items()}
            for ecpid in enc_Apids:
                A_player_ids.append(encid2pid.get(ecpid))
        
        # get away team player ids 
        enc_Bpids = []
        if self.B_id2index.get(sample['match_id']): # if match exists 
            for id, index in sorted(self.B_id2index.get(sample['match_id']).items(), key=lambda x: x[1]):
                enc_Bpids.append(id)
        else:
            raise ValueError(f"Match {match_id} Does Not Exists")
        if self.B_nodemap.get(sample['match_id']): # if match exists 
            encid2pid = {v: k for k, v in self.B_nodemap.get(sample['match_id']).items()}
            for ecpid in enc_Bpids:
                B_player_ids.append(encid2pid.get(ecpid))
        
        Apids = np.zeros(23)
        Bpids = np.zeros(23)
        Apids[:len(A_player_ids)] = A_player_ids
        Bpids[:len(B_player_ids)] = B_player_ids
        
        # get home team player roles 
        A_roles = self.player_df.loc[self.player_df['pid'].isin(A_player_ids), 'role'].tolist()   # locate home team player info
        B_roles = self.player_df.loc[self.player_df['pid'].isin(B_player_ids), 'role'].tolist()   # locate home team player info
        Aroles = np.zeros(23)
        Broles = np.zeros(23)
        Aroles[:len(A_roles)] = A_roles
        Broles[:len(B_roles)] = B_roles

        # graph info 
        data = self.hetgraph_dict.get(sample['match_id'])

        # get subsampled neibhors 
        A_localSampler = NeighborLoader(data,
            num_neighbors={key: [2] * 2 for key in data.edge_types}, # Sample 2 neighbors for each node and each edge type for 2 iterations
            batch_size=1, # Use a batch size of 128 for sampling training nodes of type paper
            input_nodes=('A', [i for i in range(23)]),  # Use all node in type A as starter 
        )

        B_localSampler = NeighborLoader(data,
            num_neighbors={key: [2] * 2 for key in data.edge_types}, # Sample 2 neighbors for each node and each edge type for 2 iterations
            batch_size=1, # Use a batch size of 128 for sampling training nodes of type paper
            input_nodes=('B', [i for i in range(23)]),  # Use all node in type B as starter 
        )

        ret = {
            'match_id': match_id,
            'outcome': outcome, 
            'hetdata': data,
            'Apids': torch.tensor(Apids),
            'Bpids': torch.tensor(Bpids),
            'A_roles': torch.tensor(Aroles),  
            'B_roles': torch.tensor(Broles), 
            'A_localSampler': A_localSampler, 
            'B_localSampler': B_localSampler, 
        }
        return ret 


class DataBatch:
    def __init__(self, 
                 node_feature, 
                 edge_feature, 
                 node_feature_index, 
                 edge_feature_index, 
                 edge_index, 
                 node_num, 
                 edge_num):
        super(DataBatch, self).__init__()
        self.node_feature = node_feature
        self.edge_feature = edge_feature
        self.node_feature_index = node_feature_index
        self.edge_feature_index =edge_feature_index
        self.edge_index = edge_index
        self.node_num = node_num
        self.edge_num = edge_num

    def to(self, device):
        self.edge_index = self.edge_index.to(device)
        return self
    
    def __len__(self):
        return len(self.node_num)
    

def batched_graph_data(graph_data):
    # get node num & edge num 
    node_num = [item['A'].num_nodes + item['B'].num_nodes for item in graph_data]
    edge_num = [item['A', 'pass', 'A'].num_edges + item['B', 'pass', 'B'].num_edges + item['A', 'grab', 'B'].num_edges + item['B', 'grab', 'A'].num_edges for item in graph_data]
    
    # get all node_features
    A_node_features = torch.cat([item['A'].x for item in graph_data], dim=0)
    B_node_features = torch.cat([item['B'].x for item in graph_data], dim=0)
    node_features = torch.cat([A_node_features, B_node_features], dim=0)
    node_feature_index = torch.ones(node_features.size(0), dtype=torch.long)
    node_feature_index[:A_node_features.size(0)] = torch.zeros(A_node_features.size(0), dtype=torch.long) # team A index as 0, team B index as 1
    
    # get all edge_indices
    AA = tuple([item['A', 'pass', 'A'].edge_index for item in graph_data]) #[AA, 2]
    BB = tuple([item['B', 'pass', 'B'].edge_index for item in graph_data]) #[BB, 2]
    AB = tuple([item['A', 'grab', 'B'].edge_index for item in graph_data])
    BA = tuple([item['B', 'grab', 'A'].edge_index for item in graph_data])
    edge_indices = AA + BB + AB + BA #[(AA+BB+AB+BA), 2]
    edge_index = torch.cat(edge_indices, dim=1)  # [2, E]

    # get all edge_feautres
    AA_edgeattr = torch.cat([item['A', 'pass', 'A'].edge_attr for item in graph_data], dim=0)
    BB_edgeattr = torch.cat([item['B', 'pass', 'B'].edge_attr for item in graph_data], dim=0)
    AB_edgeattr = torch.cat([item['A', 'grab', 'B'].edge_attr for item in graph_data], dim=0)
    BA_edgeattr = torch.cat([item['B', 'grab', 'A'].edge_attr for item in graph_data], dim=0)
    edge_features = torch.cat([AA_edgeattr, BB_edgeattr, AB_edgeattr, BA_edgeattr], dim=0)
    edge_feature_index = torch.ones(edge_features.size(0), dtype=torch.long)
    edge_feature_index[:AA_edgeattr.size(0)+BB_edgeattr.size(0)] = torch.zeros(AA_edgeattr.size(0)+BB_edgeattr.size(0), dtype=torch.long) # 0 as pass type, 1 as grab type

    return node_features, edge_features, node_feature_index, edge_feature_index, edge_index, node_num, edge_num

# customized collate_fn function
def custom_collate(batch):
    outcome = torch.stack([item['outcome'] for item in batch])
    match_id = torch.stack([item['match_id'] for item in batch])

    Apids = torch.stack([item['Apids'] for item in batch])
    Bpids = torch.stack([item['Bpids'] for item in batch])
    A_roles = torch.stack([item['A_roles'] for item in batch])
    B_roles = torch.stack([item['B_roles'] for item in batch])

    graph_data = [item['hetdata'] for item in batch]   

    node_features, edge_features, node_feature_index, edge_feature_index, edge_index, node_num, edge_num =  batched_graph_data(graph_data=graph_data)

    # whole graph
    graph_batch = DataBatch(node_feature=node_features,
                            edge_feature=edge_features,
                            node_feature_index=node_feature_index, 
                            edge_feature_index=edge_feature_index,
                            edge_index=edge_index,
                            node_num=node_num,
                            edge_num=edge_num)
    
    # subsample neighbors for both type of nodes 
    typeA_neighbor = [item['A_localSampler'](torch.tensor([i for i in range (23)])) for item in batch]
    typeB_neighbor = [item['B_localSampler'](torch.tensor([i for i in range (23)])) for item in batch]   

    max_num_nodes = 20
    for neighbors in typeA_neighbor:
        for node_type in neighbors.node_types:
            features = neighbors[node_type].x
            num_nodes = features.size(0)
            padded_features = F.pad(features, (0, 0, 0, max_num_nodes - num_nodes))
            neighbors[node_type].x = padded_features
            for edge_type in neighbors.edge_types:
                src_type, _, dst_type = edge_type
                edge_index = neighbors[edge_type].edge_index
                num_edges = edge_index.size(1)
        
                # Create padded edge index tensor
                padded_edge_index = torch.zeros((2, max_num_nodes * max_num_nodes), dtype=edge_index.dtype)
                padded_edge_index[:, :num_edges] = edge_index
                neighbors[edge_type].edge_index = padded_edge_index

                # If there are edge attributes, pad them too
                if 'edge_attr' in neighbors[edge_type]:
                    edge_attr = neighbors[edge_type].edge_attr
                    padded_edge_attr = F.pad(edge_attr, (0, 0, 0, max_num_nodes * max_num_nodes - num_edges))
                    neighbors[edge_type].edge_attr = padded_edge_attr

    an_nf, an_ef, an_nfi, an_efi, an_ei, an_nn, an_en =  batched_graph_data(graph_data=typeA_neighbor)
    bn_nf, bn_ef, bn_nfi, bn_efi, bn_ei, bn_nn, bn_en =  batched_graph_data(graph_data=typeB_neighbor)

    A_neighbor_batch = DataBatch(node_feature=an_nf,
                            edge_feature=an_ef,
                            node_feature_index=an_nfi, 
                            edge_feature_index=an_efi,
                            edge_index=an_ei,
                            node_num=an_nn,
                            edge_num=an_en)
    
    B_neighbor_batch = DataBatch(node_feature=bn_nf,
                            edge_feature=bn_ef,
                            node_feature_index=bn_nfi, 
                            edge_feature_index=bn_efi,
                            edge_index=bn_ei,
                            node_num=bn_nn,
                            edge_num=bn_en)


    return {
        'match_id': match_id, 
        'outcome': outcome, 
        'graph': graph_batch, 
        'A_neighbor': A_neighbor_batch,
        'B_neighbor': B_neighbor_batch,
        'Apids': Apids, 
        'Bpids': Bpids, 
        'A_roles': A_roles, 
        'B_roles': B_roles,
    }



def get_sample_weights(labels):
    class_sample_count = np.array(
        [len(np.where(labels == t)[0]) for t in np.unique(labels)])
    weight = 1. / class_sample_count
    samples_weight = np.array([weight[t] for t in labels])
    samples_weight = torch.from_numpy(samples_weight)
    samples_weight = samples_weight.double()
    return samples_weight


def loader(batch_size, 
           matches_df, 
           player_df, 
           hetgraph_dict, 
           A_nodemap, 
           B_nodemap, 
           A_id2index, 
           B_id2index, 
           split_type='rs', 
           val_split = 0.8):
    """
    construct training and evaluation data loader 
    """
    # function to split the matches graph into train & validation loader 
    dataset = GraphDataset(matches_df, player_df, hetgraph_dict, A_nodemap, B_nodemap, A_id2index, B_id2index)
    
    ## randomly split into train & test dataset
    validation_split = val_split
    train_size = int(np.floor(len(dataset) * validation_split))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size], generator=torch.Generator().manual_seed(seed))
    
    if split_type == 'rs': 
        train_loader = DataLoader(train_dataset, batch_size=batch_size, collate_fn=custom_collate)
        validation_loader = DataLoader(test_dataset, batch_size=batch_size, collate_fn=custom_collate, shuffle=False, drop_last=False)
        return train_loader, validation_loader
    
    elif split_type == 'wrs':
        train_targets = [data.get('outcome') for data in train_dataset]
        train_targets = np.array(train_targets, dtype=np.int32)
        ## calculate weights for each sample
        samples_weight = get_sample_weights(train_targets)
        ## WeightedRandomSampler
        train_sampler = WeightedRandomSampler(samples_weight, len(train_dataset), replacement=True)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler, collate_fn=custom_collate)
        validation_loader = DataLoader(test_dataset, batch_size=batch_size, collate_fn=custom_collate, shuffle=False, drop_last=False)
        
        return train_loader, validation_loader
    
    elif split_type == 'time':
        split_point = int(val_split * len(dataset))
        train = list(range(0, split_point))
        val = list(range(split_point, len(dataset)))

        train_dataset = torch.utils.data.Subset(dataset, train)
        test_dataset = torch.utils.data.Subset(dataset, val)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, collate_fn=custom_collate)
        validation_loader = DataLoader(test_dataset, batch_size=batch_size, collate_fn=custom_collate, shuffle=False, drop_last=False)
        return train_loader, validation_loader
    
    elif split_type == 'wtime':
        split_point = int(val_split * len(dataset))
        train = list(range(0, split_point))
        val = list(range(split_point, len(dataset)))

        train_dataset = torch.utils.data.Subset(dataset, train)
        test_dataset = torch.utils.data.Subset(dataset, val)

        train_targets = [data.get('outcome') for data in train_dataset]
        train_targets = np.array(train_targets, dtype=np.int32)
        ## calculate weights for each sample
        samples_weight = get_sample_weights(train_targets)
        ## WeightedRandomSampler
        train_sampler = WeightedRandomSampler(samples_weight, len(train_dataset), replacement=True)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler, collate_fn=custom_collate)
        validation_loader = DataLoader(test_dataset, batch_size=batch_size, collate_fn=custom_collate, shuffle=False, drop_last=False)
        
        return train_loader, validation_loader
    
    elif split_type == 'wtimenation':
      nation_idx = {}
      for i in range(len(dataset)):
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

      train_dataset = torch.utils.data.Subset(dataset, train)
      test_dataset = torch.utils.data.Subset(dataset, val)

      ## get all outcomes
      train_targets = [data.get('outcome') for data in train_dataset]
      train_targets = np.array(train_targets, dtype=np.int32)

      ## calculate weights for each sample
      samples_weight = get_sample_weights(train_targets)

      ## WeightedRandomSampler
      train_sampler = WeightedRandomSampler(samples_weight, len(train_dataset), replacement=True)
      ## train & test loader
      train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler, collate_fn=custom_collate)
      validation_loader = DataLoader(test_dataset, batch_size=batch_size, collate_fn=custom_collate, shuffle=False, drop_last=False)
      return train_loader, validation_loader



def update_attn(attention_map, attn_score, A_role, B_role):
    """
    helper function to aggregate attention values based on roles
    """

    # average multi-heads attn
    attn_score = attn_score.squeeze(0) # (n_heads, n_tokens, n_tokens)
    attn_score = attn_score.mean(dim=0, keepdim=True).squeeze(0)
    # get player_attn 
    player_attn = attn_score[:46, :46]
    player_attn = player_attn / player_attn.sum(axis=-1, keepdims=True)
    # get role
    A_lineup_role = A_role.squeeze(0)
    B_lineup_role = B_role.squeeze(0)
    A_mask = A_lineup_role != 0 # exclude unknown role
    A_lineup_role = A_lineup_role[A_mask]
    B_mask = B_lineup_role != 0
    B_lineup_role = B_lineup_role[B_mask]
    columns = []
    role_mapping = {3:'GK', 1:'DF', 4:"MF", 2:"FW"}
    columns.extend([f"HM_{role_mapping[num.item()]}" for num in A_lineup_role])
    columns.extend([f"AW_{role_mapping[num.item()]}" for num in B_lineup_role])
    
    roles = ['HM_FW','HM_MF', 'HM_DF', 'HM_GK', 'AW_FW', 'AW_MF', 'AW_DF', 'AW_GK']
    tmp_aggr_attns = np.zeros((len(player_attn), 8)) 
    for i in range(len(player_attn)):
        for j in range(8):
            attn_score = 0
            col_name = roles[j]
            indices = [y for y, x in enumerate(columns) if x == col_name]
            attn_score = player_attn[i, indices].sum()
            tmp_aggr_attns[i, j] = attn_score
    
    aggr_attns = np.zeros((8, 8))
    tmp_aggr_attns = tmp_aggr_attns.transpose()
    for i in range(len(tmp_aggr_attns)):
        for j in range(8):
            attn_score = 0
            col_name = roles[j]
            indices = [y for y, x in enumerate(columns) if x == col_name]
            attn_score = tmp_aggr_attns[i, indices].sum()
            aggr_attns[i, j] = attn_score 
    
    updated_attn_map = attention_map + aggr_attns
    
    return updated_attn_map



def validate(config, model, test_loader, pred_model=False):
    model.eval()
    pred=[]
    labels=[]
    test_loss_meter = AverageMeter()
    test_acc_meter = AverageMeter()
    if config.loss_type == 'ce':
        criterion = nn.CrossEntropyLoss()
    elif config.loss_type == 'mse':
        criterion = nn.MSELoss()

    with torch.no_grad():
        for data in test_loader:
            test_inputs = data
            test_inputs = {key: value.to(DEVICE) for key, value in test_inputs.items()}
            test_labels = data['outcome'].to(DEVICE)
            ## forward propogation
            teamA_rep, teamB_rep, test_outputs, _ = model(test_inputs)
            if config.loss_type == 'ce':
                loss = criterion(test_outputs, test_labels.to(torch.long))
                _,test_predicted = torch.max(test_outputs, 1) #(bsize,)
                [top1_acc] = cal_acc(test_outputs, test_labels, topk=(1,))
            elif config.loss_type == 'mse':
                loss = criterion(test_outputs.squeeze(), test_labels)
                intervals = torch.tensor([0, 0.55, 0.65, 1], device=DEVICE)
                test_predicted = torch.where(test_outputs < intervals[1], torch.tensor(0, device=DEVICE),
                                                torch.where(test_outputs < intervals[2], torch.tensor(0.5, device=DEVICE), torch.tensor(1, device=DEVICE)))
                # exception check 
                if len(test_predicted.size()) > 1:
                    [top1_acc] = cal_acc(test_predicted, test_labels.unsqueeze(1), topk=(1,), loss_type=config.loss_type)
                    test_predicted = test_predicted.squeeze()
                else:
                    [top1_acc] = cal_acc(test_predicted.view(1,1), test_labels.unsqueeze(1), topk=(1,), loss_type=config.loss_type)               
            ## update
            min_batch_size = test_labels.size(0)
            test_acc_meter.update(top1_acc.item(), min_batch_size)
            test_loss_meter.update(loss.item(), min_batch_size)
            ## keep track of predicted value
            pred.extend(test_predicted.tolist())
            labels.extend(test_labels.tolist())
        # average metrics
        epoch_test_acc = test_acc_meter.avg
        epoch_test_loss = test_loss_meter.avg
        if config.loss_type == 'ce':
            cm = confusion_matrix(labels, pred)
            f1 = f1_score(np.array(labels), np.array(pred), average=None)
        elif config.loss_type == 'mse':
            mapped_pred = [int(value * 2) for value in pred]
            mapped_labels = [int(value * 2) for value in labels]
            cm = confusion_matrix(mapped_labels, mapped_pred)
            f1 = f1_score(np.array(mapped_labels), np.array(mapped_pred), average=None)
    
    if pred_model:
        return epoch_test_acc, epoch_test_loss, cm, f1
    else:
        return epoch_test_acc, epoch_test_loss


def train(config, train_set, val_set): 
    # net config 
    n_epochs = config.num_epoch 
    lr = config.lr 
    DEVICE = config.device

    # define model 
    model = TokenGt(config).to(DEVICE)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Trainable parameters: {trainable_params:,}")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    # cosine annealing LR scheduler with warmup
    warmup_epochs = 5
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs - warmup_epochs, eta_min=1e-5)
    warmup_scheduler = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)
    lr_scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup_scheduler, scheduler], milestones=[warmup_epochs])
    early_stopper = EarlyStopper(tolerance=15, min_delta=0.0008)     ## define EarlyStopper
    best_val_loss = float('inf') # define best model loss

    # define dir
    start_stp= datetime.now().strftime("%Y%m%d_%H%M%S")
    models_dir = config.model_dir
    log_dir = os.path.join(config.log_dir, 'pretrained_global_{}_{}'.format(config.dim_hidden, start_stp))
    
    if not os.path.exists(config.model_dir):
        os.makedirs(config.model_dir)
    if not os.path.exists(config.log_dir):
        os.makedirs(config.log_dir)
    if not os.path.exists(config.val_logs):
        os.makedirs(config.val_logs)
    
    # training loop
    for epoch in range(n_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        loop = tqdm(enumerate(train_set), total=len(train_set))

        for step, data in loop:
            inputs = {key: value.to(DEVICE) for key, value in data.items()}
            labels = data['outcome'].to(DEVICE)

            # forward
            teamA_rep, teamB_rep, outputs, _= model(inputs)
            loss = criterion(outputs, labels.to(torch.long))
            
            # backward
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss = running_loss + loss.item()

            # calculte metrics 
            _, predicted = torch.max(outputs,1) #(bszie, )
            total = total + labels.size(0)
            correct = correct + (predicted.squeeze() == labels.squeeze()).sum().item()
            accuracy = 100 * correct / total

            loop.set_description(f"EPOCH [{epoch+1}/{n_epochs}]")
            loop.set_postfix(loss=running_loss/(step+1), dif=running_loss/total, acc=accuracy)
            
        # validation
        epoch_test_acc, epoch_test_loss = validate(config, model, val_set)
        logger.info(f'epoch :{epoch+1} | test_acc: {epoch_test_acc:.3f} | test_loss: {epoch_test_loss:.3f} | lr: {optimizer.param_groups[0]["lr"]:.6f}')
        write_metrics_to_file(epoch+1, epoch_test_loss, epoch_test_acc, log_dir)
        lr_scheduler.step()
        
        # save best model
        if epoch_test_loss < best_val_loss:
            best_val_loss = epoch_test_loss
            torch.save(model.state_dict(), models_dir + "/pretrained_global_best_{}_{}.pt".format(config.dim_hidden, start_stp))
        # early stop is loss is not decreasing
        if early_stopper.early_stop(epoch_test_loss):
            logger.info(f'Early Stop Triggered - Whole Model at {epoch+1} Epoch')
            break
    
    return model, start_stp


def save_results(args, test_loader, timestamp):
    best_pt_path = os.path.join(args.model_dir, 'pretrained_global_best_{}_{}.pt'.format(args.dim_hidden, timestamp))
    pretrained_model = TokenGt(args, predict=True).to(DEVICE)
    pretrained_model.load_state_dict(torch.load(best_pt_path))
    test_acc, test_loss, cm, f1 = validate(args, pretrained_model, test_loader, pred_model=True)
    norm_cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    vfp = os.path.join(args.val_logs, 'global_best_pretrained_{}_{}'.format(args.dim_hidden, timestamp))
    with open(vfp, 'w') as file:
        file.write(f'exp_name: global_best_pretrained\n')
        file.write(f'test_loss: {test_loss:.4f}, test_acc: {test_acc:.4f}\n')
        file.write(f'cm: \n')
        file.write(f'{cm}\n')
        file.write(f'norm_cm: \n')
        file.write(f'{norm_cm}\n')
        file.write(f'f1: \n')
        file.write(f'{f1}\n')
        file.write('\n')

    file.close()
         
def save_embds(args, 
               matches_df,
               player_df,
               hetgraph_dict, 
               A_nodemap, 
               B_nodemap, 
               A_id2index, 
               B_id2index, 
               timestamp):
    
    # 1. load dataset 
    batch_size = 1 
    train_loader, test_loader = loader(batch_size, 
                                 matches_df, 
                                 player_df,
                                 hetgraph_dict, 
                                 A_nodemap, 
                                 B_nodemap, 
                                 A_id2index, 
                                 B_id2index, 
                                 split_type='rs', 
                                 val_split = 1)
    
    # 2. load the best model 
    model_path = os.path.join(args.model_dir, 'pretrained_global_best_{}_{}.pt'.format(args.dim_hidden, timestamp))
    tkgt_model = TokenGt(args, predict=True).to(DEVICE)
    tkgt_model.load_state_dict(torch.load(model_path))

    # 3. test & save
    all_match_embedding = {}
    with torch.no_grad():
        for i, data in enumerate(train_loader):
            team_dict = {}
            inputs = {key: value.to(DEVICE)for key, value in data.items()}
            mid = inputs['match_id']
            A_role = inputs['A_roles']
            B_role = inputs['B_roles']
            Aembeds, Bembeds, outputs, _ = tkgt_model(inputs) # attn_score : [bsize, last_layer_n_heads, |E|, |E|] 
            team_dict['A'] = Aembeds.squeeze()
            team_dict['B'] = Bembeds.squeeze()
            all_match_embedding[int(mid)] = team_dict
    file_path = os.path.join('outputs', 'pembed_global_{}_{}.pickle'.format(args.dim_hidden, timestamp))
    with open(file_path, 'wb') as handle:
        pickle.dump(all_match_embedding, handle, protocol=pickle.HIGHEST_PROTOCOL)


def visualize(args, 
               matches_df,
               player_df,
               hetgraph_dict, 
               A_nodemap, 
               B_nodemap, 
               A_id2index, 
               B_id2index,
               timestamp):
    # 1. load dataset 
    batch_size = 1
    train_loader, test_loader = loader(batch_size, 
                                 matches_df, 
                                 player_df,
                                 hetgraph_dict, 
                                 A_nodemap, 
                                 B_nodemap, 
                                 A_id2index, 
                                 B_id2index, 
                                 split_type='wtimenation', 
                                 val_split = 0.8)
    
    # 2. load the best model 
    model_path = os.path.join(args.model_dir, 'pretrained_global_best_{}_{}.pt'.format(args.dim_hidden, timestamp))
    tkgt_model = TokenGt(args, predict=True).to(DEVICE)
    tkgt_model.load_state_dict(torch.load(model_path))
    
    # 3. test & save
    attn_map = np.zeros((8, 8))
    with torch.no_grad():
        for i, data in enumerate(test_loader):
            inputs = {key: value.to(DEVICE)for key, value in data.items()}
            A_role = inputs['A_roles']
            B_role = inputs['B_roles']
            _,_,_, attn_score = tkgt_model(inputs) # attn_score : [bsize, last_layer_n_heads, |E|, |E|] 
            updated_attn_map = update_attn(attn_map, attn_score[0], A_role, B_role)
            attn_map = updated_attn_map
    attn_map = attn_map/len(test_loader)
    attn_map = np.exp(attn_map) / np.sum(np.exp(attn_map), axis=-1, keepdims=True)
    plt.figure(figsize = (8,6))
    roles = ['HM_FW','HM_MF', 'HM_DF', 'HM_GK', 'AW_FW', 'AW_MF', 'AW_DF', 'AW_GK']
    plt.rcParams.update({'font.size': 10})
    sns.heatmap(attn_map, cmap = 'YlGnBu', annot=True, fmt=".2f", square=True, linewidths=.5, xticklabels=roles, yticklabels=roles)
    file_name = os.path.join(args.val_logs, 'Player-Interaction Attention_First_Layer_{}_{}'.format(args.dim_hidden, timestamp))
    plt.savefig(file_name)


def main():
    # Parser
    if sys.argv[1] is None:
        raise ValueError("Configuration File Needed")
    config_fp = os.path.join(os.curdir, 'templates', f'{sys.argv[1]}.yaml')
    with open(config_fp, "r") as config_file:
        config_data = yaml.safe_load(config_file)
    args = DotMap(config_data)
    logger.info('Configuration file loaded')

    # Load Data
    matches_df, _, _ = df_helper.load_dataframes(args.root, args.df_dir)
    player_df = df_helper.load_player_df(args.root, 'dataset')
    hetgraph_dict, A_nodemap, B_nodemap, A_id2index, B_id2index = hetgraph_helper.load_hetplayer_graph(args.root, args.graph_dir)

    train_loader, test_loader = loader(args.batch_size,
                                matches_df,
                                player_df,
                                hetgraph_dict,
                                A_nodemap,
                                B_nodemap,
                                A_id2index,
                                B_id2index,
                                split_type='wtimenation',
                                val_split = 0.8)


    logger.info('Dataset loaded')

    # Train
    logger.info('Training...')
    model, start_stp = train(args, train_loader, test_loader)
    logger.info(f'Model identifier: {start_stp}')

    logger.info('Saving results...')
    save_results(args, test_loader, start_stp)


    logger.info('Saving embeddings...')
    save_embds(args,
               matches_df,
               player_df,
               hetgraph_dict,
               A_nodemap,
               B_nodemap,
               A_id2index,
               B_id2index,
               start_stp)
    visualize(args,
               matches_df,
               player_df,
               hetgraph_dict,
               A_nodemap,
               B_nodemap,
               A_id2index,
               B_id2index,
               start_stp)
    logger.info('Finished.')
main()
