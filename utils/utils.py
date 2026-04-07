import torch
import torch.nn as nn 
import random 
import numpy as np 


# A helper function which is used to record the experiment results.
class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, num):
        self.val = val
        self.sum += val * num
        self.count += num
        self.avg = self.sum / self.count


# define a class for earlystopping the training process
class EarlyStopper(object):
    def __init__(self, tolerance=1, min_delta=0.0):
        self.patience = tolerance
        self.min_delta = min_delta
        self.counter = 0
        self.min_validation_loss = float('inf')

    def early_stop(self, validation_loss):
        # return True when validation loss is not decreased by the `min_delta` for `patience` times
        if ((validation_loss+self.min_delta) < self.min_validation_loss):
            self.min_validation_loss = validation_loss
            self.counter = 0
        elif ((validation_loss+self.min_delta) > self.min_validation_loss):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False


# Calculate the weighted focal loss
# https://discuss.pytorch.org/t/focal-loss-for-imbalanced-multi-class-classification-in-pytorch/61289
# https://pytorch.org/vision/0.12/_modules/torchvision/ops/focal_loss.html
class WeightedFocalLoss(nn.Module):
  def __init__(self, config, alpha=None, gamma=2, reduction='mean'):
    super(WeightedFocalLoss, self).__init__()
    self.alpha = torch.tensor(alpha).to(config.device)
    self.gamma = gamma
    self.reduction = reduction

  def forward(self, outputs, targets):
    ce_loss = torch.nn.functional.cross_entropy(outputs, targets.to(torch.long), reduction='none') # important to add reduction='none' to keep per-batch-item loss
    pt = torch.exp(-ce_loss)
    focal_loss = (1 - pt) ** self.gamma * ce_loss

    if self.alpha is not None:
      alpha_t = self.alpha[targets.to(torch.long)]
      focal_loss = alpha_t * focal_loss

    if self.reduction == 'mean':
      return focal_loss.mean()
    elif self.reduction == 'sum':
      return focal_loss.sum()
    else:
      return focal_loss


def write_metrics_to_file(epoch, test_loss, test_acc, file_path, test_cm=None, test_f1=None):
  
    with open(file_path, 'a') as file:
        file.write(f'Epoch {epoch}:\n')
        file.write(f'Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}\n')
        if test_cm is not None:
          norm_cm = test_cm.astype('float') / test_cm.sum(axis=1)[:, np.newaxis]
          file.write(f'cm: \n')
          file.write(f'{test_cm}\n')
          file.write(f'norm_cm: \n')
          file.write(f'{norm_cm}\n')
          file.write('\n')
        if test_f1 is not None:
          file.write(f'f1: \n')
          file.write(f'{test_f1}\n')
      
    file.close()

def fixseed(seed):
    torch.backends.cudnn.benchmark=False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)