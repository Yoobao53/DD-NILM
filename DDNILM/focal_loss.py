import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss_cro(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0, reduction='mean'):
        super(FocalLoss_cro, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        inputs_ce = inputs.permute(0, 3, 1, 2)
        # inputs_ce = inputs.permute(0, 2, 1)
        ce_loss = F.cross_entropy(inputs_ce, targets, reduction='none')

        pt = torch.exp(-ce_loss)

        alpha_t = torch.where(targets == 1,
                              torch.tensor(self.alpha, device=inputs.device, dtype=inputs.dtype),
                              torch.tensor(1 - self.alpha, device=inputs.device, dtype=inputs.dtype)
                              )

        F_loss = alpha_t * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return F_loss.mean()
        elif self.reduction == 'sum':
            return F_loss.sum()
        else:
            return F_loss