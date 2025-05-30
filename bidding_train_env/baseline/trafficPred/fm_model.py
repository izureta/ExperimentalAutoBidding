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
class FmModel(nn.Module):
    def __init__(self, num_features, latent_dim=4):
        super().__init__()
        self.linear = nn.Linear(num_features, 1)
        self.v = nn.Parameter(torch.randn(num_features, latent_dim))  # 隐向量矩阵
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.v)
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.constant_(self.linear.bias, 0.0)

    def forward(self, x):
        # 线性部分
        linear_part = self.linear(x)

        # FM交叉项计算
        square_of_sum = torch.mm(x, self.v).pow(2).sum(1, keepdim=True)
        sum_of_square = torch.mm(x.pow(2), self.v.pow(2)).sum(1, keepdim=True)
        cross_part = 0.5 * (square_of_sum - sum_of_square)

        # 输出
        output = linear_part + cross_part
        return output.squeeze()
