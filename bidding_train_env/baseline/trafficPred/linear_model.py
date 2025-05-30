import torch
import torch.nn as nn
from torch.utils.data import Dataset


class LinearDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# 6. 定义DeepFM模型
class LinearModel(nn.Module):
    def __init__(self, num_features, dropout=0.2):
        super().__init__()
        self.linear = nn.Linear(num_features, 1)

    def forward(self, x):
        return self.linear(x).squeeze()
