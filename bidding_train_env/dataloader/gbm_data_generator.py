import pandas as pd
import glob
import os
import numpy as np


def calc_one_row(df, base_row, alpha, tag):
    target_df = df[df['realCPA'] <= alpha]
    if not target_df.empty:
        pcost_sum = target_df.iloc[-1]['cum_cost']
        pvalue_sum = target_df.iloc[-1]['cum_pValue']
        row = base_row.copy()
        row["alpha"] = alpha
        row["pcost_sum"] = pcost_sum
        row["pvalue_sum"] = pvalue_sum
        row["tag"] = tag
        return row
    return None


def expand_data(df, base_row, alpha, tag):
    lst = []
    row = calc_one_row(df, base_row, alpha, tag)
    if row is not None:
        lst.append(row)
    delta = 0.001  # 步长
    num_points = 5  # 生成的点数
    # 计算起点和终点
    start = alpha - (num_points // 2) * delta
    end = alpha + (num_points // 2) * delta
    for alpha_ex in np.arange(start, end, delta).tolist():
        row = calc_one_row(df, base_row, alpha_ex, "{}_ex".format(tag))
        if row is not None:
            lst.append(row)
    delta = 0.01  # 步长
    num_points = 20  # 生成的点数
    # 计算起点和终点
    start = alpha - (num_points // 2) * delta
    end = alpha + (num_points // 2) * delta
    for alpha_ex in np.arange(start, end, delta).tolist():
        row = calc_one_row(df, base_row, alpha_ex, "{}_ex".format(tag))
        if row is not None:
            lst.append(row)
    delta = 0.1  # 步长
    num_points = 50  # 生成的点数
    # 计算起点和终点
    start = alpha - (num_points // 2) * delta
    end = alpha + (num_points // 2) * delta
    for alpha_ex in np.arange(start, end, delta).tolist():
        row = calc_one_row(df, base_row, alpha_ex, "{}_ex".format(tag))
        if row is not None:
            lst.append(row)
    delta = 1  # 步长
    num_points = 200  # 生成的点数
    # 计算起点和终点
    start = alpha - (num_points // 2) * delta
    end = alpha + (num_points // 2) * delta
    for alpha_ex in np.arange(start, end, delta).tolist():
        row = calc_one_row(df, base_row, alpha_ex, "{}_ex".format(tag))
        if row is not None:
            lst.append(row)
    return lst


def main():
    file_folder_path = "./data/traffic"
    training_data_path = file_folder_path + "/" + "gbm_training_data_folder"
    os.makedirs(training_data_path, exist_ok=True)
    csv_files = glob.glob(os.path.join(file_folder_path, '*.csv'))
    print(csv_files)
    for csv_path in csv_files:
        print("开始处理文件：", csv_path)
        training_data_list = []
        df = pd.read_csv(csv_path)
        for (advertiserNumber, budget, CPAConstraint, advertiserCategoryIndex, deliveryPeriodIndex), group in df.groupby(["advertiserNumber", "budget", "CPAConstraint", "advertiserCategoryIndex", "deliveryPeriodIndex"]):
            group['realCPA'] = group['leastWinningCost'] / group['pValue']
            group = group.sort_values(by='realCPA').reset_index(drop=True)
            group["cum_cost"] = group['leastWinningCost'].cumsum()
            group["cum_pValue"] = group['pValue'].cumsum()
            group["cum_cpa"] = group["cum_cost"] / group["cum_pValue"]
            bcb_opt_alpha = None
            mcb_opt_alpha = None
            target_df = group[group["cum_cost"] <= budget]
            if not target_df.empty:
                bcb_opt_alpha = target_df.iloc[-1]['realCPA']
            target_df = group[(group["cum_cost"] <= budget) & (group["cum_cpa"] <= 1.1 * CPAConstraint)]
            if not target_df.empty:
                mcb_opt_alpha = target_df.iloc[-1]['realCPA']
            for timeStepIndex, ts_group in group.groupby("timeStepIndex"):
                base_row = {
                    "deliveryPeriodIndex": deliveryPeriodIndex,
                    "advertiserNumber": advertiserNumber,
                    "budget": budget,
                    "CPAConstraint": CPAConstraint,
                    "advertiserCategoryIndex": advertiserCategoryIndex,
                    "timeStepIndex": timeStepIndex
                }
                ts_group = ts_group.sort_values(by='realCPA').reset_index(drop=True)
                ts_group["cum_cost"] = ts_group['leastWinningCost'].cumsum()
                ts_group["cum_pValue"] = ts_group['pValue'].cumsum()
                total_bid = ts_group['bid'].sum()
                total_value = ts_group['pValue'].sum()
                raw_alpha = total_bid / total_value if total_value > 0 else 0
                if raw_alpha > 0:
                    lst = expand_data(ts_group, base_row, raw_alpha, "raw")
                    training_data_list.extend(lst)
                if bcb_opt_alpha is not None:
                    lst = expand_data(ts_group, base_row, bcb_opt_alpha, "bcb")
                    training_data_list.extend(lst)
                if mcb_opt_alpha is not None and abs(mcb_opt_alpha - bcb_opt_alpha) > 0.1:
                    lst = expand_data(ts_group, base_row, mcb_opt_alpha, "mcb")
                    training_data_list.extend(lst)
        csv_filename = os.path.basename(csv_path)
        trainData_filename = csv_filename.replace('.csv', '-gbmData.csv')
        trainData_path = os.path.join(training_data_path, trainData_filename)
        training_data = pd.DataFrame(training_data_list)
        training_data = training_data.sort_values(by=['tag', 'deliveryPeriodIndex', 'advertiserNumber', 'timeStepIndex', 'alpha'])
        training_data.to_csv(trainData_path, index=False)


if __name__ == "__main__":
    main()
