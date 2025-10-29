import torch
import torch.nn as nn
import torch.nn.functional as F

class BCELoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, y_pred, y_true):
        loss = F.binary_cross_entropy_with_logits(y_pred, y_true)
        return loss

class DiceLoss(nn.Module):
    def __init__(self, epsilon=1e-5):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, y_pred, y_true):
        y_pred_prob = torch.sigmoid(y_pred)
        
        numerator = torch.mean(2 * y_pred_prob * y_true) + self.epsilon
        denominator = torch.mean(y_pred_prob + y_true) + self.epsilon
        
        dice_loss = 1 - (numerator / denominator)
        return dice_loss

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, y_pred, y_true):
        # Apply sigmoid to get probabilities
        p = torch.sigmoid(y_pred)
        
        # Binary cross-entropy (element-wise, no reduction)
        bce = F.binary_cross_entropy_with_logits(y_pred, y_true, reduction='none')
        
        # Focal loss: weight hard examples more
        focal_weight = (1 - p) ** self.gamma
        focal_loss = focal_weight * bce
        
        return torch.mean(focal_loss)

class BCELoss_TotalVariation(nn.Module):
    def __init__(self, lambda_tv=0.1):
        super().__init__()
        self.lambda_tv = lambda_tv

    def forward(self, y_pred, y_true):
        # Base BCE loss
        bce_loss = F.binary_cross_entropy_with_logits(y_pred, y_true)
        
        # Apply sigmoid for TV calculation
        y_pred_prob = torch.sigmoid(y_pred)
        
        # Total Variation: horizontal differences
        # y_pred_prob shape: [batch, channels, height, width]
        tv_h = torch.abs(y_pred_prob[:, :, 1:, :] - y_pred_prob[:, :, :-1, :])
        
        # Total Variation: vertical differences
        tv_v = torch.abs(y_pred_prob[:, :, :, 1:] - y_pred_prob[:, :, :, :-1])
        
        # Total variation regularization
        tv_loss = torch.mean(tv_h) + torch.mean(tv_v)
        
        # Combined loss
        total_loss = bce_loss + self.lambda_tv * tv_loss
        
        return total_loss

