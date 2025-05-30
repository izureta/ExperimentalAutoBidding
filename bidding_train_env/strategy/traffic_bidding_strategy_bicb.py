import pandas as pd
import os
import pickle
import numpy as np

from bidding_train_env.strategy.base_bidding_strategy_bicb import BaseBiddingStrategy


class TrafficPredBiddingStrategy(BaseBiddingStrategy):
    """
    OnlineLpBidding Strategy
    """
    file_name = os.path.dirname(os.path.realpath(__file__))
    dir_name = os.path.dirname(file_name)
    dir_name = os.path.dirname(dir_name)
    model_path = os.path.join(dir_name, "saved_model", "trafficPredBicbModelTest")

    model_cost = pickle.load(open("{}/fm_model_cost.pkl".format(model_path), 'rb'))
    model_pv = pickle.load(open("{}/fm_model_pv.pkl".format(model_path), 'rb'))
    preprocessor = pickle.load(open("{}/fm_pre.pkl".format(model_path), 'rb'))

    def __init__(self, budget=100, name="TrafficPredBiddingStrategy_bicb", category=1, advertiserId=-1, cpm_upper=1e8, cpm_lower=0):
        super().__init__(budget, name, category, advertiserId, cpm_upper, cpm_lower)

    def calc_opt_param(self, timeStepIndex):
        cost_upper, pv = self.calc_cost_and_pv(timeStepIndex, 0, 0, 0)
        if cost_upper < self.remaining_budget:
            p = 0
            if cost_upper - pv * self.cpm_upper > 0:
                qu = self.calc_opt_qu(timeStepIndex, p, 0)
                ql = 0
            elif cost_upper - pv * self.cpm_lower < 0:
                ql = self.calc_opt_ql(timeStepIndex, p, 0)
                qu = 0
            else:
                qu = 0
                ql = 0
            return p, qu, ql
        else:
            p = self.calc_opt_p(timeStepIndex, 0, 0)
            cost, pv = self.calc_cost_and_pv(timeStepIndex, p, 0, 0)
            if cost - pv * self.cpm_upper > 0:  # 超上界
                left = 0
                right = 1e3
                while right - left > 1e-4:
                    mid = (left + right) / 2
                    p = self.calc_opt_p(timeStepIndex, mid, 0)
                    cost, pv = self.calc_cost_and_pv(timeStepIndex, p, mid, 0)
                    if cost - pv * self.cpm_upper > 0:
                        left = mid
                    else:
                        right = mid
                return self.calc_opt_p(timeStepIndex, left, 0), left, 0
            elif cost - pv * self.cpm_lower < 0:  # 超下界
                left = 0
                right = 1e3
                while right - left > 1e-4:
                    mid = (left + right) / 2
                    p = self.calc_opt_p(timeStepIndex, 0, mid)
                    cost, pv = self.calc_cost_and_pv(timeStepIndex, p, 0, mid)
                    if cost - pv * self.cpm_lower < 0:
                        left = mid
                    else:
                        right = mid
                return self.calc_opt_p(timeStepIndex, 0, left), 0, left
            else:
                return p, 0, 0

    def calc_opt_p(self, timeStepIndex, qu, ql):
        left = 0
        right = 1e3
        while right - left > 1e-4:
            mid = (left + right) / 2
            cost, pv = self.calc_cost_and_pv(timeStepIndex, mid, qu, ql)
            if cost < self.remaining_budget:
                right = mid
            else:
                left = mid
        return left

    def calc_opt_qu(self, timeStepIndex, p, ql):
        left = 0
        right = 1e3
        while right - left > 1e-4:
            mid = (left + right) / 2
            cost, pv = self.calc_cost_and_pv(timeStepIndex, p, mid, ql)
            if cost - pv * self.cpm_upper > 0:
                left = mid
            else:
                right = mid
        return left

    def calc_opt_ql(self, timeStepIndex, p, qu):
        left = 0
        right = 1e3
        while right - left > 1e-4:
            mid = (left + right) / 2
            cost, pv = self.calc_cost_and_pv(timeStepIndex, p, qu, mid)
            if cost - pv * self.cpm_lower < 0:
                left = mid
            else:
                right = mid
        return left

    def calc_cost_and_pv(self, timeStepIndex, p, qu, ql):
        base_row = {
            "advertiserNumber": self.advertiserId,
            "advertiserCategoryIndex": self.category,
            "budget": self.budget,
            "cpm_upper": self.cpm_upper,
            "cpm_lower": self.cpm_lower
        }
        cat_features = ["advertiserNumber", "advertiserCategoryIndex"]
        numeric_features = ["budget", "timeStepIndex", "cpm_upper", "cpm_lower", "p", "qu", "ql"]
        feature_cols = cat_features + numeric_features
        lst = []
        for ts in range(timeStepIndex, 48):
            row = base_row.copy()
            row["timeStepIndex"] = ts
            row["p"] = p
            row["qu"] = qu
            row["ql"] = ql
            lst.append(row)
        features = pd.DataFrame(lst)
        X = features[feature_cols]
        X = self.preprocessor.transform(X).toarray()
        y_cost = np.maximum(self.model_cost.predict(X), 0)
        y_pv = np.maximum(self.model_pv.predict(X), 0)
        cost = np.sum(y_cost)
        pv = np.sum(y_pv)
        # print("advertiserNumber {} budget {} remaining_budget {} cpm_upper {} cpm_lower {} timeStepIndex {} p {} qu {} ql {} cost {} pv {}".format(self.advertiserId, self.budget, self.remaining_budget, self.cpm_upper, self.cpm_lower, timeStepIndex, p, qu, ql, cost, pv))
        return cost, pv

    def reset(self):
        self.remaining_budget = self.budget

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
        p, qu, ql = self.calc_opt_param(timeStepIndex)
        bids = (self.cpm_upper * pValues + self.cpm_upper * qu - self.cpm_lower * ql) / (p + qu - ql) + 1e-5
        return bids
