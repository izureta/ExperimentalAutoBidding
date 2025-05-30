import pandas as pd
import os
import pickle
import numpy as np

from bidding_train_env.strategy.base_bidding_strategy import BaseBiddingStrategy


class TrafficPredBiddingStrategy(BaseBiddingStrategy):
    """
    OnlineLpBidding Strategy
    """

    def __init__(self, budget=100, name="TrafficPredBiddingStrategy", cpa=2, category=1, advertiserId=-1):
        super().__init__(budget, name, cpa, category, advertiserId)
        file_name = os.path.dirname(os.path.realpath(__file__))
        dir_name = os.path.dirname(file_name)
        dir_name = os.path.dirname(dir_name)
        # model_path = os.path.join(dir_name, "saved_model", "trafficPredModelTest", "model.pkl")
        # self.model = pickle.load(open(model_path, 'rb'))
        model_path = os.path.join(dir_name, "saved_model", "trafficPredModelTest")

        self.model = pickle.load(open("{}/fm_model.pkl".format(model_path), 'rb'))
        self.preprocessor = pickle.load(open("{}/fm_pre.pkl".format(model_path), 'rb'))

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
        # if len(historyBid) == 0:
        #     pre_alpha = self.cpa
        # else:
        #     bid_sum = np.sum(historyBid[-1])
        base_row = {
            "advertiserNumber": self.advertiserId,
            "advertiserCategoryIndex": self.category,
            "budget": self.budget,
            "CPAConstraint": self.cpa,
        }
        cat_features = ["advertiserNumber", "advertiserCategoryIndex"]
        numeric_features = ["budget", "CPAConstraint", "timeStepIndex", "alpha"]
        feature_cols = cat_features + numeric_features
        left = 0.0
        right = 100000.0
        pre_alpha = -1.0
        alpha = self.cpa
        while True:
            alpha = (left + right) / 2
            lst = []
            for ts in range(timeStepIndex, 48):
                row = base_row.copy()
                row["timeStepIndex"] = ts
                row["alpha"] = alpha
                lst.append(row)
            features = pd.DataFrame(lst)
            X = features[feature_cols]
            X = self.preprocessor.transform(X).toarray()
            y = self.model.predict(X)
            pcost = np.sum(y)
            if abs(pcost - self.remaining_budget) < 1:
                break
            if pcost > self.remaining_budget:
                right = alpha - 0.001
            else:
                left = alpha + 0.001
            print("user {} ts {} remain_budget {} pcost {} alpha {} pre_alpha {}".format(self.advertiserId, timeStepIndex, self.remaining_budget, pcost, alpha, pre_alpha), flush=True)
            if abs(pre_alpha - alpha) < 0.001:
                print("迭代不能收敛退出", flush=True)
                break
            pre_alpha = alpha

        bids = alpha * pValues
        return bids
