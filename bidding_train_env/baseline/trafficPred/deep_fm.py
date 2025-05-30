import torch
import torch.nn as nn
from torch.utils.data import Dataset


class DeepFMDataset(Dataset):
    def __init__(self, X, y, categorical_features, numerical_features):
        self.X_cat = torch.LongTensor(X[categorical_features].values)
        self.X_num = torch.FloatTensor(X[numerical_features].values)
        self.y = torch.FloatTensor(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return {
            'cat': self.X_cat[idx],
            'num': self.X_num[idx]
        }, self.y[idx]


# 6. 定义DeepFM模型
class DeepFM(nn.Module):
    def __init__(self,
                 categorical_sizes,
                 num_numerical,
                 embedding_dim=8,
                 hidden_dims=[64, 32],
                 dropout=0.2):
        super().__init__()

        # 为每个类别特征创建 Embedding 层
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_embeddings=size, embedding_dim=embedding_dim)
            for size in categorical_sizes
        ])

        # FM 部分的线性项
        # self.linear = nn.Linear(num_numerical + sum(categorical_sizes), 1)
        self.linear = nn.Linear(num_numerical, 1)

        # DNN部分
        self.num_categorical = len(categorical_sizes)
        self.dnn_input_dim = self.num_categorical * embedding_dim + num_numerical

        self.dnn = nn.Sequential(
            nn.Linear(self.dnn_input_dim, hidden_dims[0]),
            # nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(),
            # nn.Dropout(dropout),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], 1)
        )

        # 最终回归层
        self.final_layer = nn.Linear(2, 1)  # FM项 + DNN输出

    def forward(self, cat_features, num_features):
        # 处理类别特征嵌入
        embeddings = [emb(cat_features[:, i]) for i, emb in enumerate(self.embeddings)]

        # FM 二阶交互项
        sum_square = torch.sum(torch.stack(embeddings), dim=0) ** 2
        square_sum = torch.sum(torch.stack([e ** 2 for e in embeddings]), dim=0)
        fm_interaction = 0.5 * (sum_square - square_sum).sum(dim=1, keepdim=True)

        # 线性项
        # one_hot_lst = [nn.functional.one_hot(cat_features[:, i], num_classes=emb.num_embeddings) for i, emb in enumerate(self.embeddings)]
        # linear_output = self.linear(torch.cat([num_features] + one_hot_lst, dim=1))
        linear_output = self.linear(num_features)

        # DNN 部分
        dnn_input = torch.cat([num_features] + embeddings, dim=1)
        dnn_output = self.dnn(dnn_input)

        # 合并结果
        combined = torch.cat([fm_interaction + linear_output, dnn_output], dim=1)
        return self.final_layer(combined).squeeze()
