import pandas as pd
import glob
import os
import numpy as np
import datetime
import sys
sys.path.append(".")
from bidding_train_env.strategy.god_pid_bidding_strategy_bicb import GodPidBiddingStrategy
from concurrent.futures import ProcessPoolExecutor

def calc_one_row(df, base_row, p, qu, ql, tag):
    cpm_upper = base_row["cpm_upper"]
    cpm_lower = base_row["cpm_lower"]
    df["lp_bid"] = (cpm_upper * df["pValue"] + cpm_upper * qu - cpm_lower * ql) / (p + qu - ql + 1e-8) + 1e-5
    pcost_sum = df[df["lp_bid"] > df["leastWinningCost"]]["leastWinningCost"].sum()
    ppv_sum = df[df["lp_bid"] > df["leastWinningCost"]]["leastWinningCost"].count().tolist()

    row = base_row.copy()
    row["p"] = p
    row["qu"] = qu
    row["ql"] = ql
    row["alpha"] = cpm_upper / (p + qu - ql + 1e-8)
    row["beta"] = (cpm_upper * qu - cpm_lower * ql) / (p + qu - ql + 1e-8)
    row["pcost_sum"] = pcost_sum
    row["ppv_sum"] = ppv_sum
    row["tag"] = tag
    return row


def expand_data(df, base_row, p, qu, ql, tag):
    lst = []
    row = calc_one_row(df, base_row, p, qu, ql, tag)
    if row is not None:
        lst.append(row)
    delta = 0.001  # 步长
    num_points = 5  # 生成的点数
    # 计算起点和终点
    start_p = p - (num_points // 2) * delta
    end_p = p + (num_points // 2) * delta

    start_qu = qu - (num_points // 2) * delta
    end_qu = qu + (num_points // 2) * delta

    start_ql = qu - (num_points // 2) * delta
    end_ql = qu + (num_points // 2) * delta

    for p_ex in np.arange(start_p, end_p, delta).tolist():
        if p_ex < 0:
            continue
        for qu_ex in np.arange(start_qu, end_qu, delta).tolist():
            if qu_ex < 0:
                continue
            row = calc_one_row(df, base_row, p_ex, qu_ex, 0, "{}_ex".format(tag))
            if row is not None:
                lst.append(row)
        for ql_ex in np.arange(start_ql, end_ql, delta).tolist():
            if ql_ex < 0:
                continue
            row = calc_one_row(df, base_row, p_ex, 0, ql_ex, "{}_ex".format(tag))
            if row is not None:
                lst.append(row)
    delta = 0.01  # 步长
    num_points = 5  # 生成的点数
    # 计算起点和终点
    start_p = p - (num_points // 2) * delta
    end_p = p + (num_points // 2) * delta

    start_qu = qu - (num_points // 2) * delta
    end_qu = qu + (num_points // 2) * delta

    start_ql = qu - (num_points // 2) * delta
    end_ql = qu + (num_points // 2) * delta

    for p_ex in np.arange(start_p, end_p, delta).tolist():
        if p_ex < 0:
            continue
        for qu_ex in np.arange(start_qu, end_qu, delta).tolist():
            if qu_ex < 0:
                continue
            row = calc_one_row(df, base_row, p_ex, qu_ex, 0, "{}_ex".format(tag))
            if row is not None:
                lst.append(row)
        for ql_ex in np.arange(start_ql, end_ql, delta).tolist():
            if ql_ex < 0:
                continue
            row = calc_one_row(df, base_row, p_ex, 0, ql_ex, "{}_ex".format(tag))
            if row is not None:
                lst.append(row)

    delta = 0.1  # 步长
    num_points = 10  # 生成的点数
    # 计算起点和终点
    start_p = p - (num_points // 2) * delta
    end_p = p + (num_points // 2) * delta

    start_qu = qu - (num_points // 2) * delta
    end_qu = qu + (num_points // 2) * delta

    start_ql = qu - (num_points // 2) * delta
    end_ql = qu + (num_points // 2) * delta

    for p_ex in np.arange(start_p, end_p, delta).tolist():
        if p_ex < 0:
            continue
        for qu_ex in np.arange(start_qu, end_qu, delta).tolist():
            if qu_ex < 0:
                continue
            row = calc_one_row(df, base_row, p_ex, qu_ex, 0, "{}_ex".format(tag))
            if row is not None:
                lst.append(row)
        for ql_ex in np.arange(start_ql, end_ql, delta).tolist():
            if ql_ex < 0:
                continue
            row = calc_one_row(df, base_row, p_ex, 0, ql_ex, "{}_ex".format(tag))
            if row is not None:
                lst.append(row)

    delta = 1  # 步长
    num_points = 20  # 生成的点数
    # 计算起点和终点
    start_p = p - (num_points // 2) * delta
    end_p = p + (num_points // 2) * delta

    start_qu = qu - (num_points // 2) * delta
    end_qu = qu + (num_points // 2) * delta

    start_ql = qu - (num_points // 2) * delta
    end_ql = qu + (num_points // 2) * delta

    for p_ex in np.arange(start_p, end_p, delta).tolist():
        if p_ex < 0:
            continue
        for qu_ex in np.arange(start_qu, end_qu, delta).tolist():
            if qu_ex < 0:
                continue
            row = calc_one_row(df, base_row, p_ex, qu_ex, 0, "{}_ex".format(tag))
            if row is not None:
                lst.append(row)
        for ql_ex in np.arange(start_ql, end_ql, delta).tolist():
            if ql_ex < 0:
                continue
            row = calc_one_row(df, base_row, p_ex, 0, ql_ex, "{}_ex".format(tag))
            if row is not None:
                lst.append(row)
    return lst


def process_one_file(csv_path, training_data_path):
    training_data_list = []
    df = pd.read_csv(csv_path)
    for (
    advertiserNumber, budget, advertiserCategoryIndex, deliveryPeriodIndex, cpm_upper, cpm_lower), group in df.groupby(
            ["advertiserNumber", "budget", "advertiserCategoryIndex", "deliveryPeriodIndex", "cpm_upper", "cpm_lower"]):
        GodPidBiddingStrategy.df = group
        agent = GodPidBiddingStrategy(budget=budget, name="GodPidBiddingStrategy_bicb",
                                      category=advertiserCategoryIndex, advertiserId=advertiserNumber,
                                      cpm_upper=cpm_upper, cpm_lower=cpm_lower)
        p = agent.p
        qu = agent.qu
        ql = agent.ql
        print("{} csv_path: {} advertiserNumber: {} start".format(datetime.datetime.now(), csv_path, advertiserNumber),
              flush=True)

        for timeStepIndex, ts_group in group.groupby("timeStepIndex"):
            base_row = {
                "deliveryPeriodIndex": deliveryPeriodIndex,
                "advertiserNumber": advertiserNumber,
                "budget": budget,
                "advertiserCategoryIndex": advertiserCategoryIndex,
                "timeStepIndex": timeStepIndex,
                "cpm_upper": cpm_upper,
                "cpm_lower": cpm_lower
            }
            lst = expand_data(ts_group, base_row, p, qu, ql, "opt")
            training_data_list.extend(lst)
        print("{} csv_path: {} advertiserNumber: {} done".format(datetime.datetime.now(), csv_path, advertiserNumber), flush=True)
    csv_filename = os.path.basename(csv_path)
    trainData_filename = csv_filename.replace('.csv', '-trainData.csv')
    trainData_path = os.path.join(training_data_path, trainData_filename)
    training_data = pd.DataFrame(training_data_list)
    training_data = training_data.sort_values(
        by=['tag', 'deliveryPeriodIndex', 'advertiserNumber', 'timeStepIndex', 'alpha'])
    training_data.to_csv(trainData_path, index=False)


def main():
    file_folder_path = "./data/traffic/bicb_training_data_folder"
    training_data_path = file_folder_path + "/" + "bicb_model_training_data_folder"
    os.makedirs(training_data_path, exist_ok=True)
    csv_files = glob.glob(os.path.join(file_folder_path, 'period-*-small.csv'))
    print(csv_files)
    pool = ProcessPoolExecutor(max_workers=10)
    lst = []
    for csv_path in csv_files:
        print("开始处理文件：", csv_path)
        ft = pool.submit(process_one_file, csv_path, training_data_path)
        lst.append(ft)
    for ft in lst:
        ft.result()
    pool.shutdown()


if __name__ == "__main__":
    main()
