import os
import sys
import logging
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
import torch.optim as optim
from sklearn.metrics import f1_score, confusion_matrix
from datetime import datetime
from models.pretrain import PretrainedModel
from .utils import AverageMeter, WeightedFocalLoss, EarlyStopper, write_metrics_to_file
from .evaluate import cal_acc

logger = logging.getLogger(__name__)

mse_interval = [0, 3/7, 4/7, 1]

def validate_model(conf, model, test_loader, pred_model=False):
    """
    Validate on test set after training 1 epoch.
    Args:
        conf: configuration
        model: instantiated model
        test_loader: test dataset
        pred_model: whether to return confusion matrix and f1 score
    Return:
        test_accuracy, test_loss (and optionally cm, f1)
    """

    model.eval()
    pred=[]
    labels=[]
    test_loss_meter = AverageMeter()
    test_acc_meter = AverageMeter()

    loss_type = conf.trainer.loss_type
    value_head = conf.model.value_head
    DEVICE = conf.trainer.device

    label_smoothing = getattr(conf.trainer, 'label_smoothing', 0.0)
    if loss_type == 'ce':
        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    elif loss_type == 'fl':
        alpha = conf.trainer.alpha
        gamma = conf.trainer.gamma
        criterion = WeightedFocalLoss(conf, alpha, gamma, reduction='mean')
    elif loss_type == 'mse':
        criterion = nn.MSELoss()
    elif loss_type == 'hl':
        criterion = nn.MultiMarginLoss()

    with torch.no_grad():
      for data in tqdm(test_loader, desc='Evaluate'):

        test_inputs = data
        test_inputs = {key: value.to(DEVICE) for key, value in test_inputs.items()}

        if value_head == 'oc':
            test_labels = data['outcome'].to(DEVICE)
        elif value_head == 'sd':
            test_labels = data['label_type1'].to(DEVICE)

        test_outputs, _ = model(test_inputs)
        if loss_type == 'ce' or loss_type == 'fl' or loss_type == 'hl':
            loss = criterion(test_outputs, test_labels.to(torch.long))
            _,test_predicted = torch.max(test_outputs, 1)
            [top1_acc] = cal_acc(test_outputs, test_labels, topk=(1,))
        elif loss_type == 'mse':
            loss = criterion(test_outputs.squeeze(), test_labels)
            intervals = torch.tensor(mse_interval,  device=DEVICE)
            test_predicted = torch.where(test_outputs < intervals[1], torch.tensor(0, device=DEVICE),
                                            torch.where(test_outputs < intervals[2], torch.tensor(0.5, device=DEVICE), torch.tensor(1, device=DEVICE)))

            if len(test_predicted.size()) > 1:
                [top1_acc] = cal_acc(test_predicted, test_labels.unsqueeze(1), topk=(1,), loss_type=loss_type)
                test_predicted = test_predicted.squeeze()
            else:
                [top1_acc] = cal_acc(test_predicted.view(1,1), test_labels.unsqueeze(1), topk=(1,), loss_type=loss_type)

        min_batch_size = test_labels.size(0)
        test_acc_meter.update(top1_acc.item(), min_batch_size)
        test_loss_meter.update(loss.item(), min_batch_size)

        pred.extend(test_predicted.tolist())
        labels.extend(test_labels.tolist())

    epoch_test_acc = test_acc_meter.avg
    epoch_test_loss = test_loss_meter.avg

    # get confusion matrix
    if value_head == 'oc':
        if loss_type == 'ce' or loss_type == 'fl' or loss_type == 'hl':
            cm = confusion_matrix(labels, pred)
            f1 = f1_score(np.array(labels), np.array(pred), average=None)
        elif loss_type == 'mse':
            mapped_pred = [int(value * 2) for value in pred]
            mapped_labels = [int(value * 2) for value in labels]
            cm = confusion_matrix(mapped_labels, mapped_pred)
            f1 = f1_score(np.array(mapped_labels), np.array(mapped_pred), average=None)
    elif value_head == 'sd':
        class_mapping = {0: -1, 1: -1, 2: -1, 3: -1, 4: 0, 5: 1, 6: 1, 7: 1, 8: 1}
        class_order = [0, 1, -1]
        mapped_actual_labels = np.vectorize(class_mapping.get)(labels)
        mapped_predicted_labels = np.vectorize(class_mapping.get)(pred)
        cm = confusion_matrix(mapped_actual_labels, mapped_predicted_labels, labels=class_order)
        f1 = f1_score(np.array(labels), np.array(pred), average=None)

    if pred_model:
      return epoch_test_acc, epoch_test_loss, cm, f1
    else:
      return epoch_test_acc, epoch_test_loss



def train_model(conf, train_loader, validation_loader, save=True, u_model=None):
    """
    Train the model.
    Args:
        conf: configuration
        train_loader: train dataset
        validation_loader: validation dataset
        save: save the final model
        u_model: optional pre-instantiated model
    """

    model_type = conf.model.model_type
    value_head = conf.model.value_head
    loss_type = conf.trainer.loss_type
    learning_rate = conf.trainer.lr
    num_epochs = conf.trainer.num_epochs
    DEVICE = conf.trainer.device
    exp_name = conf.global_env.exp_name
    models_root = os.path.join(conf.global_env.OUTPUT_ROOT, conf.global_env.model_save_root)

    if not os.path.exists(models_root):
        os.makedirs(models_root)

    if u_model is None:
        if model_type == 'pt':
            model = PretrainedModel(conf).to(DEVICE)
            logger.info('HIGFormer Model')
        else:
            raise ValueError(f'Invalid Model Type: {model_type}')
    else:
        model = u_model

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f'Model Size: {total_params:,} trainable parameters')

    label_smoothing = getattr(conf.trainer, 'label_smoothing', 0.0)
    if loss_type == 'ce':
        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    elif loss_type == 'fl':
        alpha = conf.trainer.alpha
        gamma = conf.trainer.gamma
        criterion = WeightedFocalLoss(alpha, gamma, reduction='mean')
    elif loss_type == 'mse':
        criterion = nn.MSELoss()
    elif loss_type == 'hl':
        criterion = nn.MultiMarginLoss()
    else:
        raise ValueError(f'Invalid Loss Type: {loss_type}')

    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=conf.trainer.weight_decay)

    # LR scheduler
    scheduler_type = getattr(conf.trainer, 'scheduler', 'none')
    min_lr = getattr(conf.trainer, 'min_lr', 1e-6)
    if scheduler_type == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=min_lr)
    elif scheduler_type == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, min_lr=min_lr)
    else:
        scheduler = None

    early_stopper = EarlyStopper(tolerance=15, min_delta=0.0008)
    best_val_acc = -float('inf')

    start_stp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tr_log_name = f"{exp_name}_{start_stp}"
    train_log_path = os.path.join(conf.global_env.OUTPUT_ROOT, conf.global_env.train_log_root, tr_log_name)
    if not os.path.exists(os.path.join(conf.global_env.OUTPUT_ROOT, conf.global_env.train_log_root)):
        os.makedirs(os.path.join(conf.global_env.OUTPUT_ROOT, conf.global_env.train_log_root))

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        loop = tqdm(enumerate(train_loader), total=len(train_loader))

        for step, data in loop:
            inputs = data
            inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

            if value_head == 'oc':
                labels = data['outcome'].to(DEVICE)
            elif value_head == 'sd':
                labels = data['label_type1'].to(DEVICE)

            outputs, _ = model(inputs)
            if loss_type == 'ce':
                loss = criterion(outputs, labels.to(torch.long))
            elif loss_type == 'mse':
                loss = criterion(outputs.squeeze(), labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss = running_loss + loss.item()

            if loss_type == 'ce' or loss_type == 'fl' or loss_type == 'hl':
                _,predicted = torch.max(outputs,1)
                total = total + labels.size(0)
                correct = correct + (predicted.squeeze() == labels.squeeze()).sum().item()
                accuracy = 100 * correct / total
            elif loss_type == 'mse':
                total = total + labels.size(0)
                intervals = torch.tensor(mse_interval, device=DEVICE)
                predicted = torch.where(outputs < intervals[1], torch.tensor(0, device=DEVICE),
                                         torch.where(outputs < intervals[2], torch.tensor(0.5, device=DEVICE), torch.tensor(1, device=DEVICE))).squeeze()
                correct = correct + (predicted.squeeze() == labels.squeeze()).sum().item()
                accuracy = 100 * correct / total
            else:
                return ValueError("Invalid Loss Type")

            loop.set_description(f"EPOCH [{epoch+1}/{num_epochs}]")
            loop.set_postfix(loss=running_loss/(step+1), dif=running_loss/total, acc=accuracy)

        # validation for each epoch
        epoch_test_acc, epoch_test_loss, cm, f1 = validate_model(conf, model, validation_loader, pred_model=True)
        norm_cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        write_metrics_to_file(epoch+1, epoch_test_loss, epoch_test_acc, train_log_path, test_cm=cm, test_f1=f1)
        cur_lr = optimizer.param_groups[0]['lr']
        logger.info(f'test_acc: {epoch_test_acc:.3f} | test_loss: {epoch_test_loss:.3f} | lr: {cur_lr:.6f}')
        logger.info(f'test_norm_cm:\n{norm_cm}')

        # step LR scheduler
        if scheduler is not None:
            if scheduler_type == 'plateau':
                scheduler.step(epoch_test_loss)
            else:
                scheduler.step()

        # save best model (accuracy based)
        if epoch_test_acc >= best_val_acc:
            best_val_acc = epoch_test_acc
            torch.save(model.state_dict(), models_root + "/{}_{}.pt".format(exp_name, start_stp))

        if early_stopper.early_stop(epoch_test_loss):
            logger.info(f'Early Stop Triggered - Whole Model at {epoch} Epoch')
            break

    return model, start_stp



def test_nations(conf, model, test_loader):
    """
    Validate on test set for each division.
    Args:
        conf: configuration
        model: instantiated model
        test_loader: test dataset
    Return:
        mapped_pred, mapped_labels, nations
    """

    model.eval()
    pred=[]
    labels=[]
    nations=[]
    test_loss_meter = AverageMeter()
    test_acc_meter = AverageMeter()

    loss_type = conf.trainer.loss_type
    value_head = conf.model.value_head
    DEVICE = conf.trainer.device

    label_smoothing = getattr(conf.trainer, 'label_smoothing', 0.0)
    if loss_type == 'ce':
        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    elif loss_type == 'fl':
        alpha = conf.trainer.alpha
        gamma = conf.trainer.gamma
        criterion = WeightedFocalLoss(conf, alpha, gamma, reduction='mean')
    elif loss_type == 'mse':
        criterion = nn.MSELoss()
    elif loss_type == 'hl':
        criterion = nn.MultiMarginLoss()

    with torch.no_grad():
      for data in tqdm(test_loader, desc='Evaluate Division'):

        test_inputs = data
        test_inputs = {key: value.to(DEVICE) for key, value in test_inputs.items()}

        if value_head == 'oc':
            test_labels = data['outcome'].to(DEVICE)
        elif value_head == 'sd':
            test_labels = data['label_type1'].to(DEVICE)
        test_nations = data['nation'].to(DEVICE)

        test_outputs, _ = model(test_inputs)
        if loss_type == 'ce' or loss_type == 'fl' or loss_type == 'hl':
            loss = criterion(test_outputs, test_labels.to(torch.long))
            _,test_predicted = torch.max(test_outputs, 1)
            [top1_acc] = cal_acc(test_outputs, test_labels, topk=(1,))
        elif loss_type == 'mse':
            loss = criterion(test_outputs.squeeze(), test_labels)
            intervals = torch.tensor(mse_interval,  device=DEVICE)
            test_predicted = torch.where(test_outputs < intervals[1], torch.tensor(0, device=DEVICE),
                                            torch.where(test_outputs < intervals[2], torch.tensor(0.5, device=DEVICE), torch.tensor(1, device=DEVICE)))

            if len(test_predicted.size()) > 1:
                [top1_acc] = cal_acc(test_predicted, test_labels.unsqueeze(1), topk=(1,), loss_type=loss_type)
                test_predicted = test_predicted.squeeze()
            else:
                [top1_acc] = cal_acc(test_predicted.view(1,1), test_labels.unsqueeze(1), topk=(1,), loss_type=loss_type)

        min_batch_size = test_labels.size(0)
        test_acc_meter.update(top1_acc.item(), min_batch_size)
        test_loss_meter.update(loss.item(), min_batch_size)

        pred.extend(test_predicted.tolist())
        labels.extend(test_labels.tolist())
        nations.extend(test_nations.tolist())

    epoch_test_acc = test_acc_meter.avg
    epoch_test_loss = test_loss_meter.avg

    if value_head == 'oc':
        if loss_type == 'ce' or loss_type == 'fl' or loss_type == 'hl':
            mapped_pred = pred
            mapped_labels = labels
            cm = confusion_matrix(labels, pred)
            f1 = f1_score(np.array(labels), np.array(pred), average=None)
        elif loss_type == 'mse':
            mapped_pred = [int(value * 2) for value in pred]
            mapped_labels = [int(value * 2) for value in labels]
            cm = confusion_matrix(mapped_labels, mapped_pred)
            f1 = f1_score(np.array(mapped_labels), np.array(mapped_pred), average=None)
    elif value_head == 'sd':
        class_mapping = {0: -1, 1: -1, 2: -1, 3: -1, 4: 0, 5: 1, 6: 1, 7: 1, 8: 1}
        class_order = [0, 1, -1]
        mapped_actual_labels = np.vectorize(class_mapping.get)(labels)
        mapped_predicted_labels = np.vectorize(class_mapping.get)(pred)
        cm = confusion_matrix(mapped_actual_labels, mapped_predicted_labels, labels=class_order)
        f1 = f1_score(np.array(labels), np.array(pred), average=None)

    return mapped_pred, mapped_labels, nations
