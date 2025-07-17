import pandas as pd
import glob
import os
import numpy as np
import datetime
import sys
sys.path.append(".")
from bidding_train_env.strategy.god_bidding_strategy import GodBiddingStrategy
from concurrent.futures import ProcessPoolExecutor

def calc_one_row(df, base_row, p, qu, ql, tag):
    cpc_upper = base_row["cpc_upper"]
    cpc_lower = base_row["cpc_lower"]
    df["lp_bid"] = (cpc_upper * df["p_value"] + cpc_upper * qu - cpc_lower * ql) / (p + qu - ql + 1e-8) + 1e-5
    win_df = df[df["lp_bid"] >= df["least_winning_cost"]]
    pcost_sum = (win_df["least_winning_cost"] * win_df["pctr"]).sum()
    pclk_sum = win_df["pctr"].sum()

    row = base_row.copy()
    row["p"] = p
    row["qu"] = qu
    row["ql"] = ql
    row["alpha"] = cpc_upper / (p + qu - ql + 1e-8)
    row["beta"] = (cpc_upper * qu - cpc_lower * ql) / (p + qu - ql + 1e-8)
    row["pcost_sum"] = pcost_sum
    row["pclk_sum"] = pclk_sum
    row["tag"] = tag
    return row


def expand_data(df, base_row, p, qu, ql, tag):
    lst = []
    row = calc_one_row(df, base_row, p, qu, ql, tag)
    if row is not None:
        lst.append(row)
    delta = 0.001
    num_points = 5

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
    delta = 0.01
    num_points = 5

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

    delta = 0.1
    num_points = 10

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

    delta = 1
    num_points = 20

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

    delta = 10
    num_points = 5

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

    delta = 100
    num_points = 5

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

    delta = 1000
    num_points = 5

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


def process_one_file(csv_path, training_data_path, executor):
    training_data_list = []
    df = pd.read_csv(csv_path)
    for (
    advertiser_id, budget, deliveryPeriodIndex, cpc_upper, cpc_lower, max_ts), group in df.groupby(
            ["advertiser_id", "budget", "delivery_period_index", "cpc_upper", "cpc_lower", "max_time_step_index"]):
        GodBiddingStrategy.init()
        GodBiddingStrategy.df = group
        agent = GodBiddingStrategy(budget=budget, name="GodPidBiddingStrategy", max_ts=max_ts,
                                   advertiser_id=advertiser_id,
                                   cpc_upper=cpc_upper, cpc_lower=cpc_lower)
        p = agent.p
        qu = agent.qu
        ql = agent.ql
        print("{} csv_path: {} advertiser_id: {} start p {} qu {} ql {}".format(datetime.datetime.now(), csv_path, advertiser_id, p, qu, ql),
              flush=True)
        ft_lst = []
        for timeStepIndex, ts_group in group.groupby("time_step_index"):
            base_row = {
                "delivery_period_index": deliveryPeriodIndex,
                "advertiser_id": advertiser_id,
                "budget": budget,
                "time_step_index": timeStepIndex,
                "cpc_upper": cpc_upper,
                "cpc_lower": cpc_lower
            }
            ft = executor.submit(expand_data, ts_group, base_row, p, qu, ql, "opt")
            ft_lst.append(ft)
        for ft in ft_lst:
            lst = ft.result()
            training_data_list.extend(lst)
        print("{} csv_path: {} advertiser_id: {} done".format(datetime.datetime.now(), csv_path, advertiser_id), flush=True)
    csv_filename = os.path.basename(csv_path)
    training_data_filename = csv_filename.replace(".csv", "_training.csv")
    training_data_path = os.path.join(training_data_path, training_data_filename)
    training_data = pd.DataFrame(training_data_list)
    training_data = training_data.sort_values(
        by=["tag", "delivery_period_index", "advertiser_id", "time_step_index", "alpha"])
    training_data.to_csv(training_data_path, index=False)


def main():
    file_folder_path = "./data"
    training_data_path = file_folder_path + "/" + "bicb_training_data_folder"
    os.makedirs(training_data_path, exist_ok=True)
    csv_files = glob.glob(os.path.join(file_folder_path, "bidding_period_*.csv"))
    print(csv_files)

    with ProcessPoolExecutor(max_workers=64) as executor:
        for csv_path in csv_files:
            print("begin to process file: ", csv_path, flush=True)
            process_one_file(csv_path, training_data_path, executor)

if __name__ == "__main__":
    main()
