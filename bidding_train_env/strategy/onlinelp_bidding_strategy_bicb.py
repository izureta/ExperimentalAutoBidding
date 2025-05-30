import pandas as pd
import os

from bidding_train_env.strategy.base_bidding_strategy_bicb import BaseBiddingStrategy


class OnlineLpBiddingStrategy(BaseBiddingStrategy):
    """
    OnlineLpBidding Strategy
    """
    file_name = os.path.dirname(os.path.realpath(__file__))
    dir_name = os.path.dirname(file_name)
    dir_name = os.path.dirname(dir_name)
    df = pd.read_csv(os.path.join(dir_name, "data", "traffic", "bicb_training_data_folder", f"period-9-small.csv"))

    def __init__(self, budget=100, name="OnlineLpBiddingStrategy_bicb", category=1, advertiserId=-1, cpm_upper=1e8, cpm_lower=0):
        super().__init__(budget, name, category, advertiserId, cpm_upper, cpm_lower)
        self.local_df = self.df[self.df["advertiserNumber"] == advertiserId]
        p, qu, ql = self.calc_opt_param(self.local_df)
        self.p = p
        self.qu = qu
        self.ql = ql

    def reset(self):
        self.remaining_budget = self.budget

    def calc_opt_param(self, df):
        cost_upper, pv = self.calc_cost_and_pv(df, 0, 0, 0)
        if cost_upper < self.remaining_budget:
            p = 0
            if cost_upper - pv * self.cpm_upper > 0:
                qu = self.calc_opt_qu(df, p, 0)
                ql = 0
            elif cost_upper - pv * self.cpm_lower < 0:
                ql = self.calc_opt_ql(df, p, 0)
                qu = 0
            else:
                qu = 0
                ql = 0
            return p, qu, ql
        else:
            p = self.calc_opt_p(df, 0, 0)
            cost, pv = self.calc_cost_and_pv(df, p, 0, 0)
            if cost - pv * self.cpm_upper > 0:  # 超上界
                left = 0
                right = 1e5
                while right - left > 1e-4:
                    mid = (left + right) / 2
                    p = self.calc_opt_p(df, mid, 0)
                    cost, pv = self.calc_cost_and_pv(df, p, mid, 0)
                    if cost - pv * self.cpm_upper > 0:
                        left = mid
                    else:
                        right = mid
                return self.calc_opt_p(df, left, 0), left, 0
            elif cost - pv * self.cpm_lower < 0:  # 超下界
                left = 0
                right = 1e5
                while right - left > 1e-4:
                    mid = (left + right) / 2
                    p = self.calc_opt_p(df, 0, mid)
                    cost, pv = self.calc_cost_and_pv(df, p, 0, mid)
                    if cost - pv * self.cpm_lower < 0:
                        left = mid
                    else:
                        right = mid
                return self.calc_opt_p(df, 0, left), 0, left
            else:
                return p, 0, 0

    def calc_opt_p(self, df, qu, ql):
        left = 0
        right = 1e5
        while right - left > 1e-4:
            mid = (left + right) / 2
            cost, pv = self.calc_cost_and_pv(df, mid, qu, ql)
            if cost < self.remaining_budget:
                right = mid
            else:
                left = mid
        return left

    def calc_opt_qu(self, df, p, ql):
        left = 0
        right = 1e5
        while right - left > 1e-4:
            mid = (left + right) / 2
            cost, pv = self.calc_cost_and_pv(df, p, mid, ql)
            if cost - pv * self.cpm_upper > 0:
                left = mid
            else:
                right = mid
        return left

    def calc_opt_ql(self, df, p, qu):
        left = 0
        right = 1e5
        while right - left > 1e-4:
            mid = (left + right) / 2
            cost, pv = self.calc_cost_and_pv(df, p, qu, mid)
            if cost - pv * self.cpm_lower < 0:
                left = mid
            else:
                right = mid
        return left

    def calc_cost_and_pv(self, df, p, qu, ql):
        df["bid"] = (self.cpm_upper * df["pValue"] + self.cpm_upper * qu - self.cpm_lower * ql) / (p + qu - ql + 1e-9) + 1e-9
        cost = df[df["bid"] > df["leastWinningCost"]]["leastWinningCost"].sum()
        pv = df[df["bid"] > df["leastWinningCost"]]["leastWinningCost"].count()
        return cost, pv

    def bidding(self, timeStepIndex, pValues, pValueSigmas, historyPValueInfo, historyBid,
                historyAuctionResult, historyImpressionResult, historyLeastWinningCost):
        """
        Bids for all the opportunities in a delivery period

        parameters:
         @timeStepIndex: the index of the current decision time step.
         @pValues: the conversion action probability.
         @pValueSigmas: the prediction probability uncertainty.
         @historyPValueInfo: the history predicted value and uncertainty for each opportunity.
         @historyBid: the advertiser's history bids for each opportunity.
         @historyAuctionResult: the history auction results for each opportunity.
         @historyImpressionResult: the history impression result for each opportunity.
         @historyLeastWinningCosts: the history least wining costs for each opportunity.

        return:
            Return the bids for all the opportunities in the delivery period.
        """
        # p, qu, ql = self.calc_opt_param(self.local_df[self.local_df['timeStepIndex'] >= timeStepIndex])
        p, qu, ql = self.p, self.qu, self.ql
        bids = (self.cpm_upper * pValues + self.cpm_upper * qu - self.cpm_lower * ql) / (p + qu - ql)
        return bids
