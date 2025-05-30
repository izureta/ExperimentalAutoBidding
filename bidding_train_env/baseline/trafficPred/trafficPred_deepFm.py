import os
import glob
import json
import pandas as pd
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, mean_absolute_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from bidding_train_env.baseline.trafficPred.deep_fm import DeepFMDataset, DeepFM

def read_csv_files(csv_files_path, **kwargs):
    csv_files = glob.glob(csv_files_path)
    dataframes = []
    for file in csv_files:
        df = pd.read_csv(file, **kwargs)  # 读取CSV文件
        dataframes.append(df)
    combined_df = pd.concat(dataframes, ignore_index=True)
    return combined_df


def eval_by_order(df: pd.DataFrame, label_col, pred_col, cost_col):
    paras = {
        "{}_sum".format(label_col): (label_col, "sum"),
        "{}_sum".format(pred_col): (pred_col, "sum"),
        "cost_sum".format(cost_col): (cost_col, "sum")
    }
    order_stat = df.groupby("advertiserNumber").agg(**paras).reset_index()
    order_stat["mape"] = 100 * abs(
        (order_stat["{}_sum".format(pred_col)] - order_stat["{}_sum".format(label_col)]) / order_stat[
            "{}_sum".format(label_col)])
    bins = [0.0, 10, 20, 50, 80, 100, 120, 150, 180, 200, 300, 500, 800, 1000, 2000, 5000, 1000000000]
    order_stat["mape_bin"] = pd.cut(order_stat["mape"], bins=bins, right=False)
    bins_stat = (
        order_stat.groupby("mape_bin")
        .agg(order_num=("advertiserNumber", "count"), total_cost=("cost_sum", "sum"))
        .reset_index()
    )
    bins_stat["order_num_cum"] = bins_stat["order_num"].cumsum()
    bins_stat["order_num_total"] = bins_stat["order_num"].sum()
    bins_stat["order_num_ratio"] = bins_stat["order_num_cum"] / bins_stat["order_num_total"]

    bins_stat["total_cost_cum"] = bins_stat["total_cost"].cumsum()
    bins_stat["total_cost_total"] = bins_stat["total_cost"].sum()
    bins_stat["total_cost_ratio"] = bins_stat["total_cost_cum"] / bins_stat["total_cost_total"]
    return order_stat, bins_stat


class TrafficPred:
    def __init__(self, dataPath):
        self.dataPath = dataPath

    def train(self, save_path):
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        # cat_features = ["advertiserNumber", "advertiserCategoryIndex", "budget_bin", "CPAConstraint_bin", "alpha_bin", "timeStepIndex_bin"]
        cat_features = ["advertiserNumber", "advertiserCategoryIndex", "budget_bin", "CPAConstraint_bin", "timeStepIndex_bin"]
        numeric_features = ["budget", "CPAConstraint", "timeStepIndex", "alpha"]
        feature_cols = cat_features + numeric_features
        # train_df = read_csv_files("./{}/gbm_training_data_folder/period-12-gbmData.csv".format(self.dataPath))
        train_df = read_csv_files("./{}/gbm_training_data_folder/*.csv".format(self.dataPath))
        test_df = read_csv_files("./{}/gbm_test_data_folder/*.csv".format(self.dataPath))

        # train_df = train_df[(train_df["tag"] == "bcb") | (train_df["tag"] == "mcb")]
        test_df = test_df[(test_df["tag"] == "bcb")]

        # 分位数会有重复的，所以先求分割点，再计算属于哪个分段
        _, budget_bin_edges = pd.qcut(train_df["budget"], q=50, labels=False, retbins=True,
                                                          precision=6, duplicates="drop")
        _, CPAConstraint_bin_edges = pd.qcut(train_df["CPAConstraint"], q=50, labels=False,
                                                                        retbins=True, precision=6, duplicates="drop")
        _, alpha_bin_edges = pd.qcut(train_df["alpha"], q=1000000, labels=False, retbins=True,
                                                        precision=8, duplicates="drop")
        budget_bin_edges = [0.0] + budget_bin_edges.tolist() + [1000000.0]
        CPAConstraint_bin_edges = [0.0] + CPAConstraint_bin_edges.tolist() + [1000000.0]
        alpha_bin_edges = [0.0] + alpha_bin_edges.tolist() + [1000000.0]
        train_df["budget_bin"] = pd.cut(train_df["budget"], bins=budget_bin_edges, labels=False, right=True, include_lowest=True)
        train_df["CPAConstraint_bin"] = pd.cut(train_df["CPAConstraint"], bins=CPAConstraint_bin_edges, labels=False,
                                             right=True, include_lowest=True)
        train_df["alpha_bin"] = pd.cut(train_df["alpha"], bins=alpha_bin_edges, labels=False, right=True, include_lowest=True)

        train_df["timeStepIndex_bin"] = train_df["timeStepIndex"]

        test_df["budget_bin"] = pd.cut(test_df["budget"], bins=budget_bin_edges, labels=False, right=True, include_lowest=True)
        test_df["CPAConstraint_bin"] = pd.cut(test_df["CPAConstraint"], bins=CPAConstraint_bin_edges, labels=False,
                                             right=True, include_lowest=True)
        test_df["alpha_bin"] = pd.cut(test_df["alpha"], bins=alpha_bin_edges, labels=False, right=True, include_lowest=True)
        test_df["timeStepIndex_bin"] = test_df["timeStepIndex"]
        print(train_df.sample(frac=0.01).head())

        X_train = train_df[feature_cols]
        y_train_cost = train_df["pcost_sum"]
        y_train_value = train_df["pvalue_sum"]

        X_test = test_df[feature_cols]
        y_test_cost = test_df["pcost_sum"]
        y_test_value = test_df["pvalue_sum"]

        categorical_sizes = [X_train[feat].nunique() for feat in cat_features]
        categorical_sizes[cat_features.index("budget_bin")] = len(budget_bin_edges) - 1
        categorical_sizes[cat_features.index("CPAConstraint_bin")] = len(CPAConstraint_bin_edges) - 1
        # categorical_sizes[cat_features.index("alpha_bin")] = len(alpha_bin_edges) - 1
        categorical_sizes[cat_features.index("timeStepIndex_bin")] = 48

        print(categorical_sizes)
        model = DeepFM(
            categorical_sizes=categorical_sizes,
            num_numerical=len(numeric_features),
            embedding_dim=2,
            hidden_dims=[2, 1],
            dropout=0.3
        )

        # 8. 训练配置
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        torch.set_num_threads(os.cpu_count())
        model.to(device)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.003)
        batch_size = 512
        epochs = 20

        train_dataset = DeepFMDataset(X_train, y_train_cost, categorical_features=cat_features,
                                      numerical_features=numeric_features)
        test_dataset = DeepFMDataset(X_test, y_test_cost, categorical_features=cat_features,
                                     numerical_features=numeric_features)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size)

        for epoch in range(epochs):
            model.train()
            train_loss = 0

            for batch, (inputs, target) in enumerate(train_loader):
                cat = inputs['cat'].to(device)
                num = inputs['num'].to(device)
                target = target.to(device)

                optimizer.zero_grad()
                # print(cat.numpy())

                outputs = model(cat, num)
                loss = criterion(outputs, target)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()

                if batch % 50 == 0:
                    print(
                        f'Epoch [{epoch + 1}/{epochs}] | Batch [{batch}/{len(train_loader)}] | Loss: {loss.item():.4f}')

            # 验证
            model.eval()
            test_loss = 0
            with torch.no_grad():
                for inputs, target in test_loader:
                    cat = inputs['cat'].to(device)
                    num = inputs['num'].to(device)
                    target = target.to(device)

                    outputs = model(cat, num)
                    test_loss += criterion(outputs, target).item()

            avg_train_loss = train_loss / len(train_loader)
            avg_test_loss = test_loss / len(test_loader)
            print(f'Epoch [{epoch + 1}/{epochs}] | Train Loss: {avg_train_loss:.4f} | Test Loss: {avg_test_loss:.4f}')
            print('-' * 50)

            y_pred = None
            with torch.no_grad():
                cat_tensor = torch.LongTensor(X_test[cat_features].values)
                num_tensor = torch.FloatTensor(X_test[numeric_features].values)
                y_pred = model(cat_tensor, num_tensor).numpy()
            mape = mean_absolute_percentage_error(y_test_cost, y_pred)
            mse = mean_squared_error(y_test_cost, y_pred)
            mae = mean_absolute_error(y_test_cost, y_pred)
            print("mape: {} mse: {} mae: {}".format(mape, mse, mae), flush=True)
            test_df["pcost"] = y_pred
            order_stat, bins_stat = eval_by_order(test_df, "pcost_sum", "pcost", "pcost_sum")
            print(order_stat.head(20), flush=True)
            print(bins_stat, flush=True)

        # 10. 保存模型
        torch.save(model.state_dict(), "./{}/deepfm_regression.pth".format(save_path))
        model_conf = {
            "cat_features": cat_features,
            "numeric_features": numeric_features,
            "categorical_sizes": categorical_sizes,
            "num_numerical": len(numeric_features),
            "embedding_dim": 4,
            "hidden_dims": [16, 8],
            "dropout": 0.3
        }
        with open("./{}/deepfm_regression.json".format(save_path), "w") as f:
            json.dump(model_conf, f)
