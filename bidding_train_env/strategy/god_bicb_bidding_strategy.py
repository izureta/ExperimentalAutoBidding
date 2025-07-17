import pandas as pd
import os

from bidding_train_env.strategy.base_bidding_strategy import BaseBiddingStrategy


class GodBiCBStrategy(BaseBiddingStrategy):
    """
    GodBiCB Strategy
    """
    _initialized = False

    @classmethod
    def _initialize(cls):
        if cls._initialized:
            return
        cls._initialized = True
        file_name = os.path.dirname(os.path.realpath(__file__))
        dir_name = os.path.dirname(file_name)
        dir_name = os.path.dirname(dir_name)
        cls.df = pd.read_csv(os.path.join(dir_name, "data", "bidding_period_5.csv"))

    def __init__(self, budget=100, name="GodBicbBiddingStrategy", max_ts=1439, advertiser_id=-1, cpc_upper=1e8, cpc_lower=0):
        super().__init__(budget, name, max_ts, advertiser_id, cpc_upper, cpc_lower)
        self._initialize()
        self.local_df = self.df[(self.df["advertiser_id"] == self.advertiser_id)]
        self.real_cost_sum = 0
        self.real_click_sum = 0

    def calc_opt_param(self, now_ts):
        cost, clk = self.calc_cost_and_clk(now_ts, 0, 0, 0)
        total_clk = self.real_click_sum + clk
        total_cost = self.real_cost_sum + cost
        if cost < self.remaining_budget:
            p = 0
            if total_cost - total_clk * self.cpc_upper > 0:
                qu = self.calc_opt_qu(now_ts, p, 0)
                ql = 0
            elif total_cost - total_clk * self.cpc_lower < 0:
                ql = self.calc_opt_ql(now_ts, p, 0)
                qu = 0
            else:
                qu = 0
                ql = 0
            return p, qu, ql
        else:
            p = self.calc_opt_p(now_ts, 0, 0)
            cost, clk = self.calc_cost_and_clk(now_ts, p, 0, 0)
            total_clk = self.real_click_sum + clk
            total_cost = self.real_cost_sum + cost
            if total_cost - total_clk * self.cpc_upper > 0:  # 超上界
                left = 0
                right = 8e3
                while right - left > 1e-4:
                    mid = (left + right) / 2
                    p = self.calc_opt_p(now_ts, mid, 0)
                    cost, clk = self.calc_cost_and_clk(now_ts, p, mid, 0)
                    total_clk = self.real_click_sum + clk
                    total_cost = self.real_cost_sum + cost
                    if total_cost - total_clk * self.cpc_upper > 0:
                        left = mid
                    else:
                        right = mid
                return self.calc_opt_p(now_ts, left, 0), left, 0
            elif total_cost - total_clk * self.cpc_lower < 0:  # 超下界
                left = 0
                right = 8e3
                while right - left > 1e-4:
                    mid = (left + right) / 2
                    p = self.calc_opt_p(now_ts, 0, mid)
                    cost, clk = self.calc_cost_and_clk(now_ts, p, 0, mid)
                    total_clk = self.real_click_sum + clk
                    total_cost = self.real_cost_sum + cost
                    if total_cost - total_clk * self.cpc_lower < 0:
                        left = mid
                    else:
                        right = mid
                return self.calc_opt_p(now_ts, 0, left), 0, left
            else:
                return p, 0, 0

    def calc_opt_p(self, now_ts, qu, ql):
        left = 0
        right = 8e3
        while right - left > 1e-4:
            mid = (left + right) / 2
            cost, clk = self.calc_cost_and_clk(now_ts, mid, qu, ql)
            if cost < self.remaining_budget:
                right = mid
            else:
                left = mid
        return left

    def calc_opt_qu(self, now_ts, p, ql):
        left = 0
        right = 8e3
        while right - left > 1e-4:
            mid = (left + right) / 2
            cost, clk = self.calc_cost_and_clk(now_ts, p, mid, ql)
            total_clk = self.real_click_sum + clk
            total_cost = self.real_cost_sum + cost
            if total_cost - total_clk * self.cpc_upper > 0:
                left = mid
            else:
                right = mid
        return left

    def calc_opt_ql(self, now_ts, p, qu):
        left = 0
        right = 8e3
        while right - left > 1e-4:
            mid = (left + right) / 2
            cost, clk = self.calc_cost_and_clk(now_ts, p, qu, mid)
            total_clk = self.real_click_sum + clk
            total_cost = self.real_cost_sum + cost
            if total_cost - total_clk * self.cpc_lower < 0:
                left = mid
            else:
                right = mid
        return left

    def calc_cost_and_clk(self, now_ts, p, qu, ql):
        local_df = self.local_df[(self.local_df["time_step_index"] >= now_ts)]
        local_df["bid"] = (self.cpc_upper * local_df["p_value"] + self.cpc_upper * qu - self.cpc_lower * ql) / (p + qu - ql + 1e-9) + 1e-9
        win_df = local_df[local_df["bid"] >= local_df["least_winning_cost"]]
        cost = (win_df["least_winning_cost"] * win_df["pctr"]).sum()
        clk = win_df["pctr"].sum()
        return cost, clk

    def reset(self):
        self.remaining_budget = self.budget

    def bidding(self, time_step_index, p_values, history_p_value_info, history_bid,
                history_auction_result, history_impression_result, history_least_winning_cost):
        """
        Bids for all the opportunities in a delivery period

        parameters:
         @time_step_index: the index of the current decision time step.
         @p_values: the traffic value of opportunity.
         @history_p_value_info: the history predicted value for each opportunity.
         @history_bid: the advertiser's history bids for each opportunity.
         @history_auction_result: the history auction results for each opportunity.
         @history_impression_result: the history impression result for each opportunity.
         @history_least_winning_cost: the history least wining costs for each opportunity.

        return:
            Return the bids for all the opportunities in the delivery period.
        """
        if len(history_auction_result) > 0:
            pre_cost = 0
            pre_click = 0
            for row in history_auction_result[-1]:
                tick_status, tick_click, tick_cost = row
                if tick_status:
                    pre_click += tick_click
                    pre_cost += tick_cost
            self.real_cost_sum += pre_cost
            self.real_click_sum += pre_click
        p, qu, ql = self.calc_opt_param(time_step_index)
        pcost, pclk = self.calc_cost_and_clk(time_step_index, p, qu, ql)
        print("remaining_budget {} cpc_upper {} cpc_lower {} p {} qu {} ql {} pcost {} pclk {}".format(
            self.remaining_budget, self.cpc_upper, self.cpc_lower, p, qu, ql, pcost, pclk), flush=True)
        bids = (self.cpc_upper * p_values + self.cpc_upper * qu - self.cpc_lower * ql) / (p + qu - ql) + 1e-5
        return bids
