
import torch
from torch.utils.data import DataLoader, TensorDataset

def get_dataloader(X_train_scaled, y_train, X_val_scaled, y_val):
    train_dataset = TensorDataset(torch.tensor(X_train_scaled, dtype=torch.float32), 
                              torch.tensor(y_train.values, dtype=torch.float32))
    val_dataset = TensorDataset(torch.tensor(X_val_scaled, dtype=torch.float32), 
                                torch.tensor(y_val.values, dtype=torch.float32))

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=8, persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=64, num_workers=8, persistent_workers=True)
    return train_loader, val_loader
