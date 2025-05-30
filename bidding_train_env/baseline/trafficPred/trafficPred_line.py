import sys
import os
import time
import datetime
import glob
import json
import pickle
import lightgbm as lgb
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, mean_absolute_error
# from sklearn.preprocessing import OrdinalEncoder
# from sklearn.pipeline import Pipeline
# from sklearn.compose import ColumnTransformer
from sklearn.model_selection import ParameterGrid
from sklearn_pandas import DataFrameMapper
from sklearn2pmml import sklearn2pmml
from sklearn2pmml.decoration import CategoricalDomain, ContinuousDomain
from sklearn2pmml.pipeline import PMMLPipeline
from sklearn2pmml.preprocessing import PMMLLabelEncoder
from pypmml import Model
import shutil
import nacos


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
    order_stat["mape"] = 100 * abs((order_stat["{}_sum".format(pred_col)] - order_stat["{}_sum".format(label_col)]) / order_stat["{}_sum".format(label_col)])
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
        cat_features = ["advertiserNumber", "advertiserCategoryIndex"]
        numeric_features = ["budget", "CPAConstraint", "timeStepIndex", "alpha"]
        feature_cols = cat_features + numeric_features
        # train_df = read_csv_files("./{}/gbm_training_data_folder/period-12-gbmData.csv".format(self.dataPath))
        train_df = read_csv_files("./{}/gbm_training_data_folder/*.csv".format(self.dataPath))
        test_df = read_csv_files("./{}/gbm_test_data_folder/*.csv".format(self.dataPath))

        # train_df = train_df[(train_df["tag"] == "bcb") | (train_df["tag"] == "mcb")]
        test_df = test_df[(test_df["tag"] == "bcb")]

        X_train = train_df[feature_cols]
        y_train_cost = train_df["pcost_sum"]
        y_train_value = train_df["pvalue_sum"]

        X_test = test_df[feature_cols]
        y_test_cost = test_df["pcost_sum"]
        y_test_value = test_df["pvalue_sum"]

        # 创建预处理管道
        preprocessor = ColumnTransformer([
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features),
            ('num', "passthrough", numeric_features)
        ])
        # 定义不同迭代次数列表
        max_iter_list = [1]
        models = []
        metrics = []
        params_lst = []
        cnt = 0
        for max_iter in max_iter_list:
            model = Pipeline([
                ('preprocessor', preprocessor),
                ('classifier', LinearRegression())
            ])
            cnt += 1
            print("{} train {}".format(datetime.datetime.now(), cnt), flush=True)
            # 训练模型
            model.fit(X_train, y_train_cost)
            y_pred = model.predict(X_test)
            mape = mean_absolute_percentage_error(y_test_cost, y_pred)
            mse = mean_squared_error(y_test_cost, y_pred)
            mae = mean_absolute_error(y_test_cost, y_pred)
            print("mape: {} mse: {} mae: {}".format(mape, mse, mae), flush=True)
            test_df["pcost"] = y_pred
            order_stat, bins_stat = eval_by_order(test_df, "pcost_sum", "pcost", "pcost_sum")
            print(order_stat.head(20), flush=True)
            print(bins_stat, flush=True)
            models.append(model)
            metrics.append(mse)
            # metrics.append(mae)
            params_lst.append(model.get_params())
        best_metric = min(metrics)
        print("best_metric: {}".format(best_metric))
        print("best_params: {}".format(params_lst[metrics.index(best_metric)]))
        best_model = models[metrics.index(best_metric)]
        pickle.dump(best_model, open("./{}/Linear_model.pkl".format(save_path), "wb"))
