import pandas as pd
import os
import lightgbm as lgb
import numpy as np

from bidding_train_env.strategy.base_bidding_strategy import BaseBiddingStrategy


class BiCBBiddingStrategy(BaseBiddingStrategy):
    """
    BiCBBidding Strategy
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
        model_path = os.path.join(dir_name, "saved_model", "bicb_model")
        cls.model_cost = lgb.Booster(model_file="{}/cost_model.txt".format(model_path))
        cls.model_clk = lgb.Booster(model_file="{}/clk_model.txt".format(model_path))

    def __init__(self, budget=100, name="BiCBBiddingStrategy", max_ts=1439, advertiser_id=-1, cpc_upper=1e8, cpc_lower=0):
        super().__init__(budget, name, max_ts, advertiser_id, cpc_upper, cpc_lower)
        self._initialize()
        self.raw_pcost_sum = 0
        self.raw_pclick_sum = 0
        self.real_cost_sum = 0
        self.real_click_sum = 0
        self.pcost_calibration_factor = 1
        self.pclick_calibration_factor = 1
        self.his_info = []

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
        base_row = {
            "advertiser_id": self.advertiser_id,
            "budget": self.budget,
            "cpc_upper": self.cpc_upper,
            "cpc_lower": self.cpc_lower
        }
        cat_features = ["advertiser_id"]
        numeric_features = ["budget", "time_step_index", "cpc_upper", "cpc_lower", "p", "qu", "ql", "alpha", "beta"]
        feature_cols = cat_features + numeric_features
        lst = []
        for ts in range(now_ts, self.max_ts + 1):
            row = base_row.copy()
            row["time_step_index"] = ts
            row["p"] = p
            row["qu"] = qu
            row["ql"] = ql
            row["alpha"] = self.cpc_upper / (p + qu - ql + 1e-8)
            row["beta"] = (self.cpc_upper * qu - self.cpc_lower * ql) / (p + qu - ql + 1e-8)
            lst.append(row)
        features = pd.DataFrame(lst)
        X = features[feature_cols]
        y_cost = np.exp(self.model_cost.predict(X, n_jobs=max(os.cpu_count() - 1, 1))) - 1
        y_clk = np.exp(self.model_clk.predict(X, n_jobs=max(os.cpu_count() - 1, 1))) - 1
        cost = np.maximum(np.sum(y_cost), 0) * self.pcost_calibration_factor
        clk = np.maximum(np.sum(y_clk), 0) * self.pclick_calibration_factor
        return cost, clk

    def calc_slice_raw_cost_and_clk(self, now_ts, p, qu, ql):
        row = {
            "advertiser_id": self.advertiser_id,
            "budget": self.budget,
            "cpc_upper": self.cpc_upper,
            "cpc_lower": self.cpc_lower,
            "time_step_index": now_ts,
            "p": p,
            "qu": qu,
            "ql": ql,
            "alpha": self.cpc_upper / (p + qu - ql + 1e-8),
            "beta": (self.cpc_upper * qu - self.cpc_lower * ql) / (p + qu - ql + 1e-8)
        }
        cat_features = ["advertiser_id"]
        numeric_features = ["budget", "time_step_index", "cpc_upper", "cpc_lower", "p", "qu", "ql", "alpha", "beta"]
        feature_cols = cat_features + numeric_features
        features = pd.DataFrame([row])
        X = features[feature_cols]
        y_cost = np.exp(self.model_cost.predict(X, n_jobs=max(os.cpu_count() - 1, 1))) - 1
        y_clk = np.exp(self.model_clk.predict(X, n_jobs=max(os.cpu_count() - 1, 1))) - 1
        cost = np.maximum(np.sum(y_cost), 0)
        clk = np.maximum(np.sum(y_clk), 0)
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
            self.raw_pcost_sum += self.his_info[-1][-2]
            self.raw_pclick_sum += self.his_info[-1][-1]
            self.pcost_calibration_factor = self.real_cost_sum / (self.raw_pcost_sum + 1e-8)
            self.pclick_calibration_factor = self.real_click_sum / (self.raw_pclick_sum + 1e-8)
        p, qu, ql = self.calc_opt_param(time_step_index)
        pcost, pclk = self.calc_cost_and_clk(time_step_index, p, qu, ql)
        print("remaining_budget {} cpc_upper {} cpc_lower {} p {} qu {} ql {} pcost {} pclk {} pcost_calibration_factor {} pclick_calibration_factor {} real_cost_sum {} real_click_sum {} raw_pcost_sum {} raw_pclick_sum {}".format(self.remaining_budget, self.cpc_upper, self.cpc_lower, p, qu, ql, pcost, pclk, self.pcost_calibration_factor, self.pclick_calibration_factor, self.real_cost_sum, self.real_click_sum, self.raw_pcost_sum, self.raw_pclick_sum), flush=True)
        slice_pcost, slice_pclk = self.calc_slice_raw_cost_and_clk(time_step_index, p, qu, ql)
        self.his_info.append([time_step_index, p, qu, ql, slice_pcost, slice_pclk])
        bids = (self.cpc_upper * p_values + self.cpc_upper * qu - self.cpc_lower * ql) / (p + qu - ql) + 1e-5
        return bids
