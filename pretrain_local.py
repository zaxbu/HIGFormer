import sys
import os
import logging
from dotmap import DotMap
import yaml
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from torch import optim
from datetime import datetime
import pickle
from preprocess import df_helper, hetgraph_helper
from torch.utils.data.sampler import WeightedRandomSampler
import torch_geometric.data as tg_data
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import f1_score, confusion_matrix
from utils.utils import EarlyStopper, AverageMeter, write_metrics_to_file
from utils.evaluate import cal_acc
from torch_geometric.loader import HGTLoader
from models.gcn import GCNModel, HeteroGNN

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
logger = logging.getLogger(__name__)

## Set seeds for reproducibility
seed = 5704
torch.manual_seed(seed)
np.random.seed(seed)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class GraphDataset(Dataset):
    """
    Custom dataset for processing match data and heterogeneous graphs.
    Prepares match outcomes as categorical labels for classification.
    """
    def __init__(self, 
                 matches_df, 
                 hetgraph_dict):
        self.data = matches_df.copy()
        self.hetgraph_dict = hetgraph_dict

        # Convert score differences to categorical outcomes (0=lose, 1=draw, 2=win)
        self.data['scorediff'] = self.data['Ascore'] - self.data['Bscore']
        condition = [(self.data['scorediff'] < 0), (self.data['scorediff'] == 0), (self.data['scorediff'] > 0)]
        outcome_labels = [0, 1, 2] #[lose, draw, win]
        self.data['outcome'] = np.select(condition, outcome_labels)

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data.iloc[idx]
        teams = ['A', 'B']

        # match info 
        outcome = torch.tensor(sample['outcome'], dtype=torch.float32)
        match_id = torch.tensor(sample['match_id'], dtype=torch.int32)

        # Get heterogeneous graph for this match and create loaders for sampling neighbors
        hetgraph = self.hetgraph_dict.get(sample['match_id'])

        # Sample neighbors for team A players
        typeA_loader = HGTLoader(hetgraph, 
                                num_samples=[23] * 4,  # 23 nodes per type and per iteraction for 4 iterations
                                shuffle=True, 
                                input_nodes='A')
        # Sample neighbors for team B players
        typeB_loader = HGTLoader(hetgraph, 
                                num_samples=[23] * 4, 
                                shuffle=True, 
                                input_nodes='B')

        ret = {
            'match_id': match_id,
            'outcome': outcome, 
            'hetdata': hetgraph, 
            'typeAloader': typeA_loader, 
            'typeBloader': typeB_loader, 
        }
        return ret 


def custom_collate(batch):
    """
    Custom collate function to handle batching of heterogeneous graph data.
    Creates batches for match information and team-specific graph neighborhoods.
    """
    outcome = torch.stack([item['outcome'] for item in batch])
    match_id = torch.stack([item['match_id'] for item in batch])

    # Batch the heterogeneous graphs
    graph_batch = tg_data.Batch.from_data_list([item['hetdata'] for item in batch])


    return {
        'match_id': match_id, 
        'outcome': outcome, 
        'graph': graph_batch, 
    }


def get_sample_weights(labels):
    """
    Calculate weights for each class to handle class imbalance.
    Assigns higher weights to under-represented classes.
    """
    class_sample_count = np.array(
        [len(np.where(labels == t)[0]) for t in np.unique(labels)])
    weight = 1. / class_sample_count
    samples_weight = np.array([weight[t] for t in labels])
    samples_weight = torch.from_numpy(samples_weight)
    samples_weight = samples_weight.double()
    return samples_weight


def loader(batch_size, matches_df, hetgraph_dict, split_type='wtimenation', val_split = 0.8):
    """
    Construct training and evaluation data loaders with different splitting strategies:
    - wtimenation: Weighted split by nation with temporal order
    """
    dataset = GraphDataset(matches_df, hetgraph_dict)
    
    # Basic random split into train & test datasets
    validation_split = val_split
    train_size = int(np.floor(len(dataset) * validation_split))
    test_size = len(dataset) - train_size
    
    if split_type == 'wtimenation':  # Split by nation while preserving temporal order within each nation
      # Group indices by nation
      nation_idx = {}
      for i in range(len(dataset)):
        nation = dataset.data.iloc[i]['nation']
        if nation in nation_idx.keys():
          nation_idx[nation].append(i)
        else:
          nation_idx[nation] = [i]

      # For each nation, split chronologically
      train = []
      val = []
      for key, value in nation_idx.items():
        split_point = int(validation_split * len(value))
        train.extend(value[:split_point])
        val.extend(value[split_point:])

      train_dataset = torch.utils.data.Subset(dataset, train)
      test_dataset = torch.utils.data.Subset(dataset, val)

      # Apply class weighting
      train_targets = [data.get('outcome') for data in train_dataset]
      train_targets = np.array(train_targets, dtype=np.int32)
      samples_weight = get_sample_weights(train_targets)
      train_sampler = WeightedRandomSampler(samples_weight, len(train_dataset), replacement=True)
      
      train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler, collate_fn=custom_collate)
      validation_loader = DataLoader(test_dataset, batch_size=batch_size, collate_fn=custom_collate, shuffle=False, drop_last=False)
      return train_loader, validation_loader
    
    else:  # Default random split
        train_dataset, test_dataset = random_split(dataset, [train_size, test_size])
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=custom_collate)
        validation_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=custom_collate)
        return train_loader, validation_loader


def validate(config, model, test_loader, pred_model=False):
    """
    Evaluate model on validation/test data.
    Calculates accuracy, loss, confusion matrix, and F1 scores.
    """
    model.eval()
    pred=[]
    labels=[]
    test_loss_meter = AverageMeter()
    test_acc_meter = AverageMeter()
    
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for data in test_loader:
            test_inputs = data
            test_inputs = {key: value.to(DEVICE) for key, value in test_inputs.items()}
            test_labels = data['outcome'].to(DEVICE)

            # Get team embeddings and predictions
            A_embeds, B_embeds, test_outputs = model(test_inputs)
        
            loss = criterion(test_outputs, test_labels.to(torch.long))
            _,test_predicted = torch.max(test_outputs, 1) #(bsize,)
            [top1_acc] = cal_acc(test_outputs, test_labels, topk=(1,))

            # Update metrics
            min_batch_size = test_labels.size(0)
            test_acc_meter.update(top1_acc.item(), min_batch_size)
            test_loss_meter.update(loss.item(), min_batch_size)

            # Track predictions for later evaluation
            pred.extend(test_predicted.tolist())
            labels.extend(test_labels.tolist())

        # Calculate final metrics
        epoch_test_acc = test_acc_meter.avg
        epoch_test_loss = test_loss_meter.avg

        cm = confusion_matrix(labels, pred)
        f1 = f1_score(np.array(labels), np.array(pred), average=None)

    
    if pred_model:
        return epoch_test_acc, epoch_test_loss, cm, f1
    else:
        return epoch_test_acc, epoch_test_loss


def train(config, train_set, val_set): 
    """
    Train the heterogeneous graph neural network model.
    Uses early stopping based on validation loss.
    Saves the best model based on validation performance.
    """
    # Set up training parameters
    n_epochs = config.num_epoch 
    lr = config.lr 
    DEVICE = config.device

    # Initialize model, loss function, optimizer, and early stopping
    model = HeteroGNN(config.hidden_dim, config.num_class, config.num_layers, dropout=config.get('dropout', 0.3)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    # cosine annealing LR scheduler with warmup
    warmup_epochs = 5
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs - warmup_epochs, eta_min=1e-5)
    warmup_scheduler = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)
    lr_scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup_scheduler, scheduler], milestones=[warmup_epochs])
    early_stopper = EarlyStopper(tolerance=15, min_delta=0.0008)
    best_val_loss = float('inf')

    # Set up directories for saving models and logs
    start_stp= datetime.now().strftime("%Y%m%d_%H%M%S")
    models_dir = config.model_dir
    log_dir = os.path.join(config.log_dir, 'pretrained_local_{}_{}'.format(config.hidden_dim, start_stp))

    if not os.path.exists(config.model_dir):
        os.makedirs(config.model_dir)
    if not os.path.exists(config.log_dir):
        os.makedirs(config.log_dir)
    if not os.path.exists(config.val_logs):
        os.makedirs(config.val_logs)

    # Training loop
    for epoch in range(n_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        loop = tqdm(enumerate(train_set), total=len(train_set))

        for step, data in loop:
            inputs = {key: value.to(DEVICE) for key, value in data.items()}
            labels = data['outcome'].to(DEVICE)

            # Forward pass
            Aembeds, Bembeds, outputs = model(inputs)
            loss = criterion(outputs, labels.to(torch.long))

            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss = running_loss + loss.item()

            # Calculate accuracy
            _,predicted = torch.max(outputs,1)
            total = total + labels.size(0)
            correct = correct + (predicted.squeeze() == labels.squeeze()).sum().item()
            accuracy = 100 * correct / total

            # Update progress bar
            loop.set_description(f"EPOCH [{epoch+1}/{n_epochs}]")
            loop.set_postfix(loss=running_loss/(step+1), dif=running_loss/total, acc=accuracy)

        # Validate after each epoch
        epoch_test_acc, epoch_test_loss = validate(config, model, val_set)
        logger.info(f'epoch :{epoch+1} | test_acc: {epoch_test_acc:.3f} | test_loss: {epoch_test_loss:.3f} | lr: {optimizer.param_groups[0]["lr"]:.6f}')
        write_metrics_to_file(epoch+1, epoch_test_loss, epoch_test_acc, log_dir)
        lr_scheduler.step()

        # Save model if it's the best so far
        if epoch_test_loss < best_val_loss:
            best_val_loss = epoch_test_loss
            torch.save(model.state_dict(), models_dir + "/pretrained_local_best_{}_{}.pt".format(config.hidden_dim, start_stp))
        
        # Check for early stopping
        if early_stopper.early_stop(epoch_test_loss):
            logger.info(f'Early Stop Triggered - Whole Model at {epoch+1} Epoch')
            break
    
    return model, start_stp

def save_results(args, test_loader, timestamp):
    """
    Evaluate the best model and save detailed metrics including
    confusion matrix and F1 scores.
    """
    best_pt_path = os.path.join(args.model_dir, "pretrained_local_best_{}_{}.pt".format(args.hidden_dim, timestamp))
    pretrained_model = HeteroGNN(args.hidden_dim, args.num_class, args.num_layers, dropout=args.get('dropout', 0.3)).to(args.device)
    pretrained_model.load_state_dict(torch.load(best_pt_path))
    
    # Get detailed evaluation metrics
    test_acc, test_loss, cm, f1 = validate(args, pretrained_model, test_loader, pred_model=True)
    norm_cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Save metrics to file
    vfp = os.path.join(args.val_logs, 'local_best_pretrained_{}_{}'.format(args.hidden_dim, timestamp))
    with open(vfp, 'w') as file:
        file.write(f'exp_name: local_best_pretrained\n')
        file.write(f'test_loss: {test_loss:.4f}, test_acc: {test_acc:.4f}\n')
        file.write(f'cm: \n')
        file.write(f'{cm}\n')
        file.write(f'norm_cm: \n')
        file.write(f'{norm_cm}\n')
        file.write(f'f1: \n')
        file.write(f'{f1}\n')
        file.write('\n')

    file.close()


def save_embds(args, matches_df, hetgraph_dict, timestamp):
    """
    Extract and save team embeddings from the trained model
    for each match in the dataset.
    """
    # Load all matches with batch size 1 to process each match individually
    batch_size = 1  # batch_size=1 to save embedding for each match 
    train_loader, test_loader = loader(batch_size, matches_df, hetgraph_dict, split_type='rs', val_split=1)  # val_split=1 to process all data

    # Load the best model
    model_path = os.path.join(args.model_dir, "pretrained_local_best_{}_{}.pt".format(args.hidden_dim, timestamp))
    model = HeteroGNN(args.hidden_dim, args.num_class, args.num_layers, dropout=args.get('dropout', 0.3)).to(DEVICE)
    model.load_state_dict(torch.load(model_path))

    # Extract embeddings for each match
    all_match_embedding = {}
    with torch.no_grad():
        for i, data in enumerate(train_loader):
            team_dict = {}
            inputs = {key: value.to(DEVICE) for key, value in data.items()}
            mid = inputs['match_id']
            # Get team embeddings
            Aembeds, Bembeds, outputs = model(inputs)
            team_dict['A'] = Aembeds
            team_dict['B'] = Bembeds
            all_match_embedding[mid.item()] = team_dict
            
    # Save embeddings to file
    file_path = os.path.join('outputs', 'pembed_local_{}_{}.pickle'.format(args.hidden_dim, timestamp))
    with open(file_path, 'wb') as handle:
        pickle.dump(all_match_embedding, handle, protocol=pickle.HIGHEST_PROTOCOL)


def main():
    """
    Main function to orchestrate the entire training process:
    1. Load configuration
    2. Load and process match data
    3. Train the model
    4. Save results and embeddings
    """
    # Load configuration from YAML file
    if sys.argv[1] is None:
        raise ValueError("Configuration File Needed")
    config_fp = os.path.join(os.curdir, 'templates', f'{sys.argv[1]}.yaml')
    with open(config_fp, "r") as config_file:
        config_data = yaml.safe_load(config_file)
    args = DotMap(config_data)
    logger.info('Configuration file loaded')

    # Load match and player data
    matches_df, pass_count_df, grab_count_df = df_helper.load_dataframes(args.root, args.df_dir)
    hetgraph_dict, A_nodemap, B_nodemap, A_id2index, B_id2index = hetgraph_helper.load_hetplayer_graph(args.root, args.graph_dir)
    # Create data loaders with weighted split by nation
    train_set, test_set = loader(args.batch_size, matches_df, hetgraph_dict, split_type='wtimenation', val_split = 0.8)
    logger.info('Dataset loaded')

    # Train the model
    logger.info('Training...')
    model, start_stp = train(args, train_set, test_set)
    logger.info(f'Model identifier: {start_stp}')

    # Save evaluation results
    logger.info('Saving results...')
    save_results(args, test_set, start_stp)

    # Extract and save team embeddings
    logger.info('Saving embeddings...')
    save_embds(args, matches_df, hetgraph_dict, start_stp)

    logger.info('Finished.')


main()
