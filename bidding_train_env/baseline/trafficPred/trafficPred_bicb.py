import os
import datetime
import glob
import pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
import xlearn as xl
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, mean_absolute_error


class PureFm:
    def __init__(self, bias, weight_vec, weight_mat, norm=False):
        self.bias = bias
        self.weight_vec = weight_vec
        self.weight_mat = weight_mat
        self.norm = norm
        # print("bias = ", self.bias)
        # print("weight_vec = ", self.weight_vec.tolist())
        # print("weight_mat = ", self.weight_mat.tolist())

    def predict(self, X):
        """
            批量计算 FM 预测值

            参数:
                X (np.ndarray): 输入特征矩阵, 形状 (batch_size, n)

            返回:
                np.ndarray: 预测值, 形状 (batch_size,)
            """
        # print("X shape: ", X.shape)
        # 一阶项 (batch_size,)
        # print("some x: ", X[:10, :].tolist())
        if self.norm:
            norm = 1.0 / np.sum(X ** 2, axis=1)
            sqrt_norm = np.sqrt(norm)[:, np.newaxis]  # 形状 (batch_size, 1)
            scaled_X = X * sqrt_norm  # 线性项归一化（逐元素乘sqrt_norm） 形状 (batch_size, n)

            first_order = scaled_X @ self.weight_vec

            # 二阶项
            X_norm = X * norm[:, np.newaxis]  # 形状 (batch_size, n)

            # 计算 sum(v_j * x_j * norm)
            sum_vx = X_norm @ self.weight_mat  # 形状 (batch_size, k)

            # 计算二阶项的两部分
            sum_vx_squared = np.sum(sum_vx ** 2, axis=1)  # 形状 (batch_size,) sum[(sum v_jx_j)^2]
            sum_squared_vx = np.dot(X ** 2 * (norm[:, np.newaxis]**2), np.sum(self.weight_mat ** 2, axis=1))  # 形状 (batch_size,) sum(v_j^2x_j^2)
        else:
            first_order = X @ self.weight_vec
            # 计算 sum(v_j * x_j * norm)
            sum_vx = X @ self.weight_mat  # 形状 (batch_size, k)

            # 计算二阶项的两部分
            sum_vx_squared = np.sum(sum_vx ** 2, axis=1)  # 形状 (batch_size,) sum[(sum v_jx_j)^2]
            sum_squared_vx = np.dot(X ** 2, np.sum(self.weight_mat ** 2, axis=1))  # 形状 (batch_size,) sum(v_j^2x_j^2)

        second_order = 0.5 * (sum_vx_squared - sum_squared_vx)
        # print("first_order shape: ", first_order.shape)
        # print("sum_squared_vx shape: ", sum_squared_vx.shape)
        # print("sum_squared_vx shape: ", sum_squared_vx.shape)
        # print("bias: ", self.bias)
        return first_order + second_order + self.bias

    def show_model(self):
        print("bias = ", self.bias)
        print("weight_vec = ", self.weight_vec.tolist())
        print("weight_mat = ", self.weight_mat.tolist())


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
        numeric_features = ["budget", "timeStepIndex", "cpm_upper", "cpm_lower", "p", "qu", "ql"]
        # numeric_features = ["budget", "timeStepIndex", "cpm_upper", "cpm_lower", "p", "qu", "ql"]
        feature_cols = cat_features + numeric_features
        train_df = read_csv_files("./{}/bicb_model_training_data_folder/*.csv".format(self.dataPath))
        test_df = read_csv_files("./{}/bicb_model_test_data_folder/*.csv".format(self.dataPath))

        # train_df = train_df[(train_df["tag"] == "bcb") | (train_df["tag"] == "mcb")]
        test_df = test_df[(test_df["tag"] == "opt")]

        X_train = train_df[feature_cols]
        y_train_cost = train_df["pcost_sum"]
        y_train_pv = train_df["ppv_sum"]

        X_test = test_df[feature_cols]
        y_test_cost = test_df["pcost_sum"]
        y_test_pv = test_df["ppv_sum"]

        # 创建预处理管道
        preprocessor = ColumnTransformer([
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features),
            ('num', "passthrough", numeric_features)
        ])
        X_train = preprocessor.fit_transform(X_train).toarray()
        X_test = preprocessor.transform(X_test).toarray()

        # 定义不同迭代次数列表
        max_iter_list = [1]
        models = []
        metrics = []
        params_lst = []
        cnt = 0
        for max_iter in max_iter_list:
            param = {'task': 'reg',  # task 可以为 'binary' 或者 'reg',
                     'lr': 0.003,
                     'lambda': 0.02,  # 参数L2正则系数
                     'metric': 'mae',
                     'n_jobs': os.cpu_count(),  # 使用线程数
                     'epoch': 100,
                     'stop_window': 50,  # 10个epoch未提升早停
                     'opt': 'adagrad'
                     }
            model = xl.FMModel(**param)
            cnt += 1
            print("{} train {}".format(datetime.datetime.now(), cnt), flush=True)
            # 训练模型
            model.fit(X_train, y_train_cost, eval_set=[X_test, y_test_cost], is_instance_norm=False)
            y_pred = model.predict(X_test)
            # print("model y_pred: {} shape {}".format(y_pred[:10].tolist(), y_pred.shape), flush=True)

            weight_vec, weight_mtx = model.weights
            fm = PureFm(bias=weight_vec[0, 1], weight_vec=np.squeeze(weight_vec[1:, 1:]), weight_mat=weight_mtx[:, 1:])
            # y_pred = fm.predict(X_test)
            # print("fm y_pred: {} shape {}".format(y_pred[:10].tolist(), y_pred.shape), flush=True)
            mape = mean_absolute_percentage_error(y_test_cost, y_pred)
            mse = mean_squared_error(y_test_cost, y_pred)
            mae = mean_absolute_error(y_test_cost, y_pred)
            print("cost mape: {} mse: {} mae: {}".format(mape, mse, mae), flush=True)
            test_df["pcost"] = y_pred
            order_stat, bins_stat = eval_by_order(test_df, "pcost_sum", "pcost", "pcost_sum")
            print(order_stat.head(20), flush=True)
            print(bins_stat, flush=True)
            models.append(fm)
            metrics.append(mse)
            # metrics.append(mae)
            params_lst.append(model.get_params())
        best_metric = min(metrics)
        print("cost best_metric: {}".format(best_metric))
        print("cost best_params: {}".format(params_lst[metrics.index(best_metric)]))
        best_model = models[metrics.index(best_metric)]
        pickle.dump(best_model, open(save_path + "/fm_model_cost.pkl", "wb"))
        pickle.dump(preprocessor, open(save_path + "/fm_pre.pkl", "wb"))
        best_model.show_model()

        for max_iter in max_iter_list:
            param = {'task': 'reg',  # task 可以为 'binary' 或者 'reg',
                     'lr': 0.003,
                     'lambda': 0.02,  # 参数L2正则系数
                     'metric': 'mae',
                     'n_jobs': os.cpu_count(),  # 使用线程数
                     'epoch': 100,
                     'stop_window': 50,  # 10个epoch未提升早停
                     'opt': 'adagrad'
                     }
            model = xl.FMModel(**param)
            cnt += 1
            print("{} train {}".format(datetime.datetime.now(), cnt), flush=True)
            # 训练模型
            model.fit(X_train, y_train_pv, eval_set=[X_test, y_test_pv], is_instance_norm=False)
            y_pred = model.predict(X_test)
            # print("model y_pred: {} shape {}".format(y_pred[:10].tolist(), y_pred.shape), flush=True)

            weight_vec, weight_mtx = model.weights
            fm = PureFm(bias=weight_vec[0, 1], weight_vec=np.squeeze(weight_vec[1:, 1:]), weight_mat=weight_mtx[:, 1:])
            # y_pred = fm.predict(X_test)
            # print("fm y_pred: {} shape {}".format(y_pred[:10].tolist(), y_pred.shape), flush=True)
            mape = mean_absolute_percentage_error(y_test_pv, y_pred)
            mse = mean_squared_error(y_test_pv, y_pred)
            mae = mean_absolute_error(y_test_pv, y_pred)
            print("ppv mape: {} mse: {} mae: {}".format(mape, mse, mae), flush=True)
            test_df["ppv"] = y_pred
            order_stat, bins_stat = eval_by_order(test_df, "ppv_sum", "ppv", "pcost_sum")
            print(order_stat.head(20), flush=True)
            print(bins_stat, flush=True)
            models.append(fm)
            metrics.append(mse)
            # metrics.append(mae)
            params_lst.append(model.get_params())
        best_metric = min(metrics)
        print("ppv best_metric: {}".format(best_metric))
        print("ppv best_params: {}".format(params_lst[metrics.index(best_metric)]))
        best_model = models[metrics.index(best_metric)]
        pickle.dump(best_model, open(save_path + "/fm_model_pv.pkl", "wb"))
        best_model.show_model()



def main():
    X = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2900.0, 100.0, 8.0, 67.79994113746294], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2900.0, 100.0, 9.0, 67.79994113746294], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2900.0, 100.0, 10.0, 67.79994113746294], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2900.0, 100.0, 11.0, 67.79994113746294], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2900.0, 100.0, 12.0, 67.79994113746294], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2900.0, 100.0, 13.0, 67.79994113746294], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2900.0, 100.0, 14.0, 67.79994113746294], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2900.0, 100.0, 15.0, 67.79994113746294], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2900.0, 100.0, 16.0, 67.79994113746294], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2900.0, 100.0, 17.0, 67.79994113746294]])
    bias = 7.21127
    weight_vec = np.array([0.0130435, 0.0118844, 0.0131653, 0.0116505, 0.00959971, 0.0148492, 0.0135851, 0.00994814, 0.0117267,
                  0.0126253, 0.00912382, 0.0121257, 0.0151264, 0.0102012, 0.00874634, 0.0116596, 0.0163011, 0.012775,
                  0.0161284, 0.0116924, 0.00969393, 0.0149437, 0.0114264, 0.00934199, 0.0141248, 0.00897148, 0.00961196,
                  0.00917648, 0.0123849, 0.011715, 0.0126173, 0.00898405, 0.0161678, 0.0118823, 0.0112903, 0.0111392,
                  0.0124434, 0.0156878, 0.0103209, 0.0167219, 0.0120974, 0.0100864, 0.0142046, 0.00917044, 0.0105401,
                  0.0113196, 0.0144814, 0.011785, 0.0983751, 0.0914844, 0.101891, 0.0881173, 0.106267, 0.0937436,
                  6.94912, 6.05447, 5.22924, 5.98083])
    weight_mat = np.array([[2.31915e-42, 2.31775e-42, 2.34577e-42, 2.33176e-42],
                  [2.34577e-42, 2.33176e-42, 2.33176e-42, 2.35979e-42],
                  [2.35979e-42, 2.3738e-42, 2.34577e-42, 2.34577e-42],
                  [2.34717e-42, 2.33176e-42, 2.33176e-42, 2.34577e-42],
                  [2.35979e-42, 2.33176e-42, 2.34577e-42, 2.33176e-42],
                  [2.34577e-42, 2.35979e-42, 2.34577e-42, 2.3738e-42],
                  [2.35839e-42, 2.33176e-42, 2.31775e-42, 2.33456e-42],
                  [2.34577e-42, 2.35979e-42, 2.3738e-42, 2.35979e-42],
                  [2.31775e-42, 2.32896e-42, 2.35418e-42, 2.32616e-42],
                  [2.33176e-42, 2.34017e-42, 2.35979e-42, 2.31775e-42],
                  [2.31915e-42, 2.3738e-42, 2.35979e-42, 2.35979e-42],
                  [2.34577e-42, 2.33176e-42, 2.34577e-42, 2.3738e-42],
                  [2.33176e-42, 2.34577e-42, 2.35979e-42, 2.34577e-42],
                  [2.33176e-42, 2.33176e-42, 2.33176e-42, 2.33176e-42],
                  [2.34577e-42, 2.3738e-42, 2.3738e-42, 2.33176e-42],
                  [2.3738e-42, 2.34577e-42, 2.34577e-42, 2.33176e-42],
                  [2.3738e-42, 2.34577e-42, 2.33176e-42, 2.33176e-42],
                  [2.3738e-42, 2.33176e-42, 2.34577e-42, 2.34577e-42],
                  [2.33176e-42, 2.3738e-42, 2.34577e-42, 2.34577e-42],
                  [2.3738e-42, 2.33176e-42, 2.35979e-42, 2.35979e-42],
                  [2.35979e-42, 2.33176e-42, 2.33176e-42, 2.35979e-42],
                  [2.3738e-42, 2.34577e-42, 2.35979e-42, 2.35979e-42],
                  [2.38781e-42, 2.3738e-42, 2.33176e-42, 2.33176e-42],
                  [2.32475e-42, 2.33176e-42, 2.33176e-42, 2.34717e-42],
                  [2.33036e-42, 2.35839e-42, 2.32756e-42, 2.34577e-42],
                  [2.34577e-42, 2.34577e-42, 2.33176e-42, 2.33176e-42],
                  [2.33176e-42, 2.34577e-42, 2.35979e-42, 2.33176e-42],
                  [2.32756e-42, 2.32756e-42, 2.35839e-42, 2.34437e-42],
                  [2.34577e-42, 2.3738e-42, 2.34577e-42, 2.35979e-42],
                  [2.33036e-42, 2.33176e-42, 2.35979e-42, 2.33176e-42],
                  [2.33176e-42, 2.33176e-42, 2.33176e-42, 2.34577e-42],
                  [2.33176e-42, 2.35979e-42, 2.3738e-42, 2.33176e-42],
                  [2.32475e-42, 2.33176e-42, 2.3738e-42, 2.34577e-42],
                  [2.33176e-42, 2.35979e-42, 2.34577e-42, 2.34577e-42],
                  [2.34577e-42, 2.33176e-42, 2.34577e-42, 2.35979e-42],
                  [2.34577e-42, 2.3738e-42, 2.34577e-42, 2.33176e-42],
                  [2.3738e-42, 2.34437e-42, 2.32616e-42, 2.34437e-42],
                  [2.33176e-42, 2.34577e-42, 2.34577e-42, 2.3738e-42],
                  [2.33176e-42, 2.33176e-42, 2.33176e-42, 2.34577e-42],
                  [2.33176e-42, 2.34577e-42, 2.34577e-42, 2.35979e-42],
                  [2.33176e-42, 2.34577e-42, 2.34577e-42, 2.33176e-42],
                  [2.32756e-42, 2.36819e-42, 2.33176e-42, 2.31775e-42],
                  [2.3738e-42, 2.34577e-42, 2.33176e-42, 2.3738e-42],
                  [2.33176e-42, 2.33176e-42, 2.33176e-42, 2.33176e-42],
                  [2.32616e-42, 2.32195e-42, 2.35138e-42, 2.33596e-42],
                  [2.33176e-42, 2.34577e-42, 2.35979e-42, 2.3738e-42],
                  [2.34577e-42, 2.33176e-42, 2.35979e-42, 2.3738e-42],
                  [2.33176e-42, 2.3738e-42, 2.34577e-42, 2.34577e-42],
                  [2.34577e-42, 2.35979e-42, 2.35979e-42, 2.34577e-42],
                  [2.3738e-42, 2.34577e-42, 2.34577e-42, 2.35979e-42],
                  [2.35979e-42, 2.35979e-42, 2.3738e-42, 2.3738e-42],
                  [2.3738e-42, 2.33176e-42, 2.34577e-42, 2.34577e-42],
                  [2.33176e-42, 2.34577e-42, 2.34577e-42, 2.3738e-42],
                  [2.34577e-42, 2.35979e-42, 2.3738e-42, 2.35979e-42],
                  [2.35979e-42, 2.35979e-42, 2.35979e-42, 2.33176e-42],
                  [2.3738e-42, 2.34577e-42, 2.34577e-42, 2.33176e-42],
                  [2.35979e-42, 2.34577e-42, 2.35979e-42, 2.35979e-42],
                  [2.33176e-42, 2.3738e-42, 2.3738e-42, 2.3738e-42]])
    model = PureFm(bias=bias, weight_vec=weight_vec, weight_mat=weight_mat)
    ret = model.predict(X)
    print(ret)


if __name__ == "__main__":
    main()
