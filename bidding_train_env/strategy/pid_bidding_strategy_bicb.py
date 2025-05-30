import pandas as pd
import os

from bidding_train_env.strategy.base_bidding_strategy_bicb import BaseBiddingStrategy
from bidding_train_env.strategy.pid_controler import PidController


class PidBiddingStrategy(BaseBiddingStrategy):
    """
    OnlineLpBidding Strategy
    """
    file_name = os.path.dirname(os.path.realpath(__file__))
    dir_name = os.path.dirname(file_name)
    dir_name = os.path.dirname(dir_name)
    df = pd.read_csv(os.path.join(dir_name, "data", "traffic", "bicb_training_data_folder", f"period-12-small.csv"))

    def __init__(self, budget=100, name="PidBiddingStrategy_bicb", category=1, advertiserId=-1, cpm_upper=1e8, cpm_lower=0):
        super().__init__(budget, name, category, advertiserId, cpm_upper, cpm_lower)
        local_df = self.df[self.df["advertiserNumber"] == advertiserId]
        p, qu, ql = self.calc_opt_param(local_df)
        self.init_p = p
        self.init_qu = qu
        self.init_ql = ql

        self.p_controller = PidController(param=p, Kp=0.01, Ki=0.1, Kd=0.1, smooth_i=0.8, max_output=2000,
                                    min_output=0)
        self.qu_controller = PidController(param=qu, Kp=0.02, Ki=0.1, Kd=0.02, smooth_i=0.8, max_output=2000,
                                          min_output=0)
        self.ql_controller = PidController(param=ql, Kp=0.02, Ki=0.1, Kd=0.02, smooth_i=0.8, max_output=2000,
                                           min_output=0)
        self.pre_remaining_budget = budget

    def reset(self):
        self.remaining_budget = self.budget

    def calc_opt_param(self, df):
        cost_upper, pv = self.calc_cost_and_pv(df, 0, 0, 0)
        if cost_upper < self.budget:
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
            if cost < self.budget:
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
        if len(historyAuctionResult) == 0:
            p, qu, ql = self.init_p, self.init_qu, self.init_ql
        else:
            lst = historyAuctionResult
            total_cost = 0
            total_pv = 0
            for step_row in lst:
                for row in step_row:
                    tick_status, tick_cost, _ = row
                    if tick_status:
                        total_pv += 1
                        total_cost += tick_cost
            expect_value = (self.remaining_budget + 1e-5) / (48 - timeStepIndex)
            actual_value = self.pre_remaining_budget - self.remaining_budget + 1e-5
            self.pre_remaining_budget = self.remaining_budget
            p = self.p_controller.update(actual_value, expect_value, pos_relation=True)
            actual_value = total_cost / (total_pv + 1e-6)
            qu = self.qu_controller.update(actual_value, self.cpm_upper, pos_relation=True)
            ql = self.ql_controller.update(actual_value, self.cpm_lower, pos_relation=False)
        bids = (self.cpm_upper * pValues + self.cpm_upper * qu - self.cpm_lower * ql) / (p + qu - ql)
        return bids
