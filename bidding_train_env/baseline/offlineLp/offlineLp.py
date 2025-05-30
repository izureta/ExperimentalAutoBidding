import os
import pandas as pd
import glob


class OfflineLp:
    '''
    OnlineLp model
    '''

    def __init__(self, dataPath):
        self.dataPath = dataPath

    def train(self, save_path):
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        # csv_files = glob.glob(os.path.join(self.dataPath, '*.csv'))
        csv_files = glob.glob(os.path.join(self.dataPath, 'period-13.csv'))
        print(csv_files)
        csv_files = sorted(csv_files)
        # select episode-0
        for i, csv_file_path in enumerate(csv_files[0:1]):
            print("开始分析" + csv_file_path)
            df = pd.read_csv(csv_file_path)
            episodeRes = self.offlinelp_for_specific_episode(df)
            episodeRes.to_csv(f'{save_path}/period.csv', index=False)
            print("完成分析" + csv_file_path)

    def offlinelp_for_specific_episode(self, df):
        df_filter = df[(df["pValue"] > 0) & (df["leastWinningCost"] > 0.0001)]
        grouped_df = df_filter.groupby("advertiserNumber")
        max_budget = 6000
        interval = 0.1
        result_dfs = []

        for advertiserNumber, group in grouped_df:
            print("advertiserNumber构建开始:", advertiserNumber)
            group['realCPA'] = group['leastWinningCost'] / group['pValue']
            group = group.sort_values(by='realCPA').reset_index(drop=True)
            column_list = ["deliveryPeriodIndex", "advertiserNumber", "realCPA", "cum_cost", "cum_pValue", "cum_cpa"]
            group["cum_cost"] = group['leastWinningCost'].cumsum()
            group["cum_pValue"] = group['pValue'].cumsum()
            group["cum_cpa"] = group["cum_cost"] / group["cum_pValue"]
            group = group[column_list]
            group = group[group["cum_cost"] < max_budget]
            last_selected = 0
            result = []
            for index, row in group.iterrows():
                if row["cum_cost"] - last_selected >= interval:
                    result.append(row)
                    last_selected = row['cum_cost']
                elif index == len(group) - 1:
                    result.append(row)
                    last_selected = row['cum_cost']
            final_df = pd.DataFrame(result)
            result_dfs.append(final_df)

        # 合并所有结果 DataFrames
        final_result_df = pd.concat(result_dfs).reset_index(drop=True)
        return final_result_df
