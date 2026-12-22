import torch
import torch.nn as nn

class Fraud(nn.Module):
    def __init__(self, in_features: int = 30):
        super().__init__()
        self.layer1 = nn.Linear(in_features, 32)
        self.bn1 = nn.BatchNorm1d(32)
        self.drop = nn.Dropout(0.2)
        self.layer2 = nn.Linear(32, 1)

    def forward(self, x):
        x = self.layer1(x)
        x = self.bn1(x)
        x = torch.relu(x)
        x = self.drop(x)
        return self.layer2(x).squeeze(-1)