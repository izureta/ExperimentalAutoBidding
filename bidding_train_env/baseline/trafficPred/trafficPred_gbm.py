import sys
import os
import time
import datetime
import glob
import json
import pickle
import lightgbm as lgb
import pandas as pd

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


class ReduceLrCallback(object):
    def __init__(self, reduce_every_n_iters=100):
        self.reduce_every_n_iters = reduce_every_n_iters

    def __call__(self, env: lgb.callback.CallbackEnv):
        # 每reduce_every_n_iters次更新学习率
        if env.iteration > 0 and env.iteration % self.reduce_every_n_iters == 0:
            current_lr = env.params["learning_rate"]
            current_lr *= 0.5
            # 减半学习率
            env.params["learning_rate"] = current_lr
            env.model.reset_parameter(env.params)
            print(f"Iteration {env.iteration}: Learning Rate reduced to {current_lr}", flush=True)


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

        param_grid = {
            # "max_depth": [6, 10, 13],
            "max_depth": [8],
            # "num_leaves": [30, 60, 120],
            "num_leaves": [120],
            # "learning_rate": [0.03, 0.01, 0.005],
            "learning_rate": [0.003],
            "n_estimators": [1000],
            "min_child_samples": [1],
            # "min_child_samples": [10, 100, 500],
            "min_data_per_group": [1],
            # "min_data_per_group": [10, 100, 500],
            # "max_bin": [256, 1024, 2048],
            "max_bin": [1024],
            "min_data_in_bin": [1],
            # "min_data_in_bin": [10, 100, 500],
            "max_bin_by_feature": [8192],
            # "max_bin_by_feature": [16384],
            # "bagging_fraction": [0.75],
            # "bagging_fraction": [1.0, 0.8, 0.6],
            # "bagging_freq": [5],
            # "bagging_freq": [0, 5],
            # "max_cat_threshold": [32, 64, 128],
            "max_cat_threshold": [256],
        }
        # X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        models = []
        metrics = []
        params_lst = []
        param_space = ParameterGrid(param_grid)
        cnt = 0
        for params in param_space:
            cnt += 1
            print("{} train {}".format(datetime.datetime.now(), cnt), flush=True)
            num_leaves = min((1 << params["max_depth"]) - 1, params["num_leaves"])
            params["num_leaves"] = num_leaves
            if params["max_bin_by_feature"]:
                max_bin_by_feature = [params["max_bin"]] * len(feature_cols)
                for feat in ["alpha"]:
                    max_bin_by_feature[feature_cols.index(feat)] = params["max_bin_by_feature"]
                params["max_bin_by_feature"] = max_bin_by_feature
            if "bagging_freq" not in params:
                pass
            elif params["bagging_freq"] == 0 and params["bagging_fraction"] < 1.0:
                continue
            elif params["bagging_freq"] > 0 and params["bagging_fraction"] > 0.99:
                continue
            model = lgb.LGBMRegressor(
                boosting_type="gbdt",
                subsample_for_bin=50000000,
                objective="mse",
                metric="None",  # 不加这个配置会导致mse的优先级降到最低，影响early stopp
                early_stopping_round=100,
                first_metric_only=True,
                histogram_pool_size=81920,
                is_provide_training_metric=True,
                force_row_wise=True,
                n_jobs=max(os.cpu_count() - 1, 1),
                verbosity=2,
                **params
            )
            print("{} train start".format(datetime.datetime.now()), flush=True)
            print("para: {}".format(model.get_params()), flush=True)
            model.fit(
                X_train,
                y_train_cost,
                feature_name=feature_cols,
                categorical_feature=cat_features,
                eval_set=[(X_train, y_train_cost), (X_test, y_test_cost)],
                eval_names=["train_set", "valid_set"],
                eval_metric=["mse", "mape"],
                callbacks=[
                    lgb.log_evaluation(1),
                    ReduceLrCallback(reduce_every_n_iters=500)
                ]
            )
            print("{} train end".format(datetime.datetime.now()), flush=True)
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
        feat_importances = list(zip(feature_cols, best_model.feature_importances_.tolist()))
        feat_importances.sort(key=lambda x: -x[-1])
        print("=======Feature importance=======", flush=True)
        for feature_name, importance in feat_importances:
            print("{}\t{}".format(feature_name, importance), flush=True)
        pickle.dump(best_model, open("./{}/model.pkl".format(save_path), "wb"))
