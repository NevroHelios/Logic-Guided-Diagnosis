import torch
from torch import nn
from typing import Any


class Criterion:
    def __init__(self) -> None:
        self.criterion = nn.BCEWithLogitsLoss()
    def __call__(self, y_pred: torch.Tensor, y_true: torch.Tensor, x=None) -> torch.Tensor:
        return self.criterion(y_pred.squeeze(), y_true)
    


class AwareLoss(nn.Module):
    def __init__(self, lambda_rule: float = 0.1, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.loss = nn.BCEWithLogitsLoss()
        self.lambda_rule = lambda_rule

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor, x) -> torch.Tensor:
        base_loss = self.loss(y_pred.squeeze(), y_true)
        
        p = torch.sigmoid(y_pred.squeeze())
        chol_high = torch.sigmoid((x[:, 4] - 240)/10)
        st_high   = torch.sigmoid((x[:, 9] - 1.0)/0.5)
        slope_high = torch.sigmoid((x[:, 10] - 2)/0.5)
        vessels_high = torch.sigmoid((x[:, 11] - 1)/0.5)

        rule_activation = chol_high * st_high * slope_high * vessels_high

        rule_penalty = rule_activation * (1 - p)

        return base_loss + self.lambda_rule * rule_penalty.mean()