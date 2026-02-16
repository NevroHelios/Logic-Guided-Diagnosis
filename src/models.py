import torch
from torch import nn

class BaseLineModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(13, 64)
        self.fc3 = nn.Linear(64, 32)
        self.out = nn.Linear(32, 1)

    def forward(self, x, return_latent=False):
        x = torch.relu(self.fc1(x))
        # x = torch.relu(self.fc2(x))
        latent = torch.relu(self.fc3(x))
        output = torch.sigmoid(self.out(latent))

        if return_latent:
            return output, latent
        return output