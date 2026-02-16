import torch
from torch import nn
import pytorch_lightning as pl
from torchmetrics import F1Score
from typing import Any

from src.models import BaseLineModel
from src.criterions import Criterion



class LitModel(pl.LightningModule):
    def __init__(self, model=None, criterion=None, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.model = model if model is not None else BaseLineModel()
        self.criterion = criterion if criterion is not None else Criterion()
        self.train_f1_macro = F1Score(num_classes=2, average='macro', task='binary')
        self.val_f1_macro = F1Score(num_classes=2, average='macro', task='binary')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
    
    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        x, y = batch
        y_pred = self(x)
        y_pred = y_pred.squeeze()
        loss = self.criterion(y_pred, y, x)
        self.log('train_loss', loss, prog_bar=True)
        y_pred_binary = (y_pred > 0.5).int()
        self.train_f1_macro.update(y_pred_binary, y)
        return loss
    
    def validation_step(self, batch: Any, batch_idx: int) -> None:
        x, y = batch
        y_pred = self(x)
        y_pred = y_pred.squeeze()
        loss = self.criterion(y_pred, y, x)
        self.log('val_loss', loss, prog_bar=True)
        y_pred_binary = (y_pred > 0.5).int()
        self.val_f1_macro.update(y_pred_binary, y)

    def on_train_epoch_end(self) -> None:
        f1 = self.train_f1_macro.compute()
        self.log('train_f1_macro', f1, prog_bar=True)
        self.train_f1_macro.reset()

    def on_validation_epoch_end(self) -> None:
        f1 = self.val_f1_macro.compute()
        self.log('val_f1_macro', f1, prog_bar=True)
        self.val_f1_macro.reset()
        
    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.Adam(self.parameters(), lr=1e-3)