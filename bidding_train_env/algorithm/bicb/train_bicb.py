import os
import datetime
import glob
import lightgbm as lgb
import pandas as pd
import numpy as np

from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, mean_absolute_error
from sklearn.model_selection import ParameterGrid



class ReduceLrCallback(object):
    def __init__(self, reduce_every_n_iters=100):
        self.reduce_every_n_iters = reduce_every_n_iters

    def __call__(self, env: lgb.callback.CallbackEnv):
        # every reduce_every_n_iters update learning rate
        if env.iteration > 0 and env.iteration % self.reduce_every_n_iters == 0:
            current_lr = env.params["learning_rate"]
            current_lr *= 0.5
            env.params["learning_rate"] = current_lr
            env.model.reset_parameter(env.params)
            print(f"Iteration {env.iteration}: Learning Rate reduced to {current_lr}", flush=True)


def read_csv_files(csv_files_path, **kwargs):
    csv_files = glob.glob(csv_files_path)
    print("{} reading csv files: {}".format(datetime.datetime.now(), csv_files), flush=True)
    dataframes = []
    for file in csv_files:
        df = pd.read_csv(file, **kwargs)  # 读取CSV文件
        dataframes.append(df)
    combined_df = pd.concat(dataframes, ignore_index=True)
    return combined_df


def eval_by_advertiser(df: pd.DataFrame, label_col, pred_col, cost_col):
    paras = {
        "{}_sum".format(label_col): (label_col, "sum"),
        "{}_sum".format(pred_col): (pred_col, "sum"),
        "cost_sum".format(cost_col): (cost_col, "sum")
    }
    order_stat = df.groupby("advertiser_id").agg(**paras).reset_index()
    order_stat["mape"] = 100 * abs((order_stat["{}_sum".format(pred_col)] - order_stat["{}_sum".format(label_col)]) / order_stat["{}_sum".format(label_col)])
    bins = [0.0, 10, 20, 50, 80, 100, 120, 150, 180, 200, 300, 500, 800, 1000, 2000, 5000, 1000000000]
    order_stat["mape_bin"] = pd.cut(order_stat["mape"], bins=bins, right=False)
    bins_stat = (
        order_stat.groupby("mape_bin")
        .agg(order_num=("advertiser_id", "count"), total_cost=("cost_sum", "sum"))
        .reset_index()
    )
    bins_stat["order_num_cum"] = bins_stat["order_num"].cumsum()
    bins_stat["order_num_total"] = bins_stat["order_num"].sum()
    bins_stat["order_num_ratio"] = bins_stat["order_num_cum"] / bins_stat["order_num_total"]

    bins_stat["total_cost_cum"] = bins_stat["total_cost"].cumsum()
    bins_stat["total_cost_total"] = bins_stat["total_cost"].sum()
    bins_stat["total_cost_ratio"] = bins_stat["total_cost_cum"] / bins_stat["total_cost_total"]
    return order_stat, bins_stat


class BiCB:
    def __init__(self, data_path):
        self.data_path = data_path

    def train(self, save_path):
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        cat_features = ["advertiser_id"]
        numeric_features = ["budget", "time_step_index", "cpc_upper", "cpc_lower", "p", "qu", "ql", "alpha", "beta"]
        feature_cols = cat_features + numeric_features
        train_df = read_csv_files("{}/bidding_period_[0-4]_training.csv".format(self.data_path))
        test_df = read_csv_files("{}/bidding_period_5_training.csv".format(self.data_path))

        test_df = test_df[(test_df["tag"] == "opt")]

        X_train = train_df[feature_cols]
        y_train_cost = train_df["pcost_sum"]
        y_train_clk = train_df["pclk_sum"]
        y_train_cost_label = np.log(y_train_cost + 1)
        y_train_clk_label = np.log(y_train_clk + 1)

        X_test = test_df[feature_cols]
        y_test_cost = test_df["pcost_sum"]
        y_test_clk = test_df["pclk_sum"]
        y_test_cost_label = np.log(y_test_cost + 1)
        y_test_clk_label = np.log(y_test_clk + 1)

        param_grid = {
            "max_depth": [8],
            "num_leaves": [120],
            "learning_rate": [0.003],
            "n_estimators": [200],
            "min_child_samples": [1],
            "min_data_per_group": [1],
            "max_bin": [1024],
            "min_data_in_bin": [1],
            "max_bin_by_feature": [8192],
            "max_cat_threshold": [256],
        }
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
                for feat in ["p", "qu", "ql", "alpha", "beta"]:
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
                tweedie_variance_power=1.5,
                metric="None",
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
                y_train_cost_label,
                feature_name=feature_cols,
                categorical_feature=cat_features,
                eval_set=[(X_train, y_train_cost_label), (X_test, y_test_cost_label)],
                eval_names=["train_set", "valid_set"],
                eval_metric=["mse", "mape"],
                callbacks=[
                    lgb.log_evaluation(5),
                    ReduceLrCallback(reduce_every_n_iters=500)
                ]
            )
            print("{} train end".format(datetime.datetime.now()), flush=True)
            y_pred = model.predict(X_test)
            mape = mean_absolute_percentage_error(y_test_cost_label, y_pred)
            mse = mean_squared_error(y_test_cost_label, y_pred)
            mae = mean_absolute_error(y_test_cost_label, y_pred)
            print("mape: {} mse: {} mae: {}".format(mape, mse, mae), flush=True)
            models.append(model)
            metrics.append(mse)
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
        y_pred = best_model.predict(X_test)
        test_df["pcost"] = np.exp(y_pred) - 1
        advertiser_stat, bins_stat = eval_by_advertiser(test_df, "pcost_sum", "pcost", "pcost_sum")
        advertiser_stat.to_csv("{}/pcost_advertiser_stat.csv".format(save_path), index=False)
        print(bins_stat, flush=True)
        best_model.booster_.save_model("{}/cost_model.txt".format(save_path))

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
                for feat in ["p", "qu", "ql", "alpha", "beta"]:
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
                tweedie_variance_power=1.5,
                metric="None",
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
                y_train_clk_label,
                feature_name=feature_cols,
                categorical_feature=cat_features,
                eval_set=[(X_train, y_train_clk_label), (X_test, y_test_clk_label)],
                eval_names=["train_set", "valid_set"],
                eval_metric=["mse", "mape"],
                callbacks=[
                    lgb.log_evaluation(5),
                    ReduceLrCallback(reduce_every_n_iters=500)
                ]
            )
            print("{} train end".format(datetime.datetime.now()), flush=True)
            y_pred = model.predict(X_test)
            mape = mean_absolute_percentage_error(y_test_clk_label, y_pred)
            mse = mean_squared_error(y_test_clk_label, y_pred)
            mae = mean_absolute_error(y_test_clk_label, y_pred)
            print("mape: {} mse: {} mae: {}".format(mape, mse, mae), flush=True)
            models.append(model)
            metrics.append(mse)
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
        y_pred = best_model.predict(X_test)
        test_df["pclk"] = np.exp(y_pred) - 1
        advertiser_stat, bins_stat = eval_by_advertiser(test_df, "pclk_sum", "pclk", "pcost_sum")
        advertiser_stat.to_csv("{}/pclk_advertiser_stat.csv".format(save_path), index=False)
        print(bins_stat, flush=True)
        best_model.booster_.save_model("{}/clk_model.txt".format(save_path))
        bst = lgb.Booster(model_file="{}/clk_model.txt".format(save_path))
        test_df["pclk_"] = np.exp(bst.predict(X_test)) - 1
        diff = (test_df["pclk"] - test_df["pclk_"]).sum()
        print("diff {}".format(diff), flush=True)
