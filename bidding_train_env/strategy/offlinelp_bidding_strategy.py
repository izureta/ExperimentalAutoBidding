import pandas as pd
import os

from bidding_train_env.strategy.base_bidding_strategy import BaseBiddingStrategy


class OfflineLpBiddingStrategy(BaseBiddingStrategy):
    """
    OnlineLpBidding Strategy
    """

    def __init__(self, budget=100, name="OfflineLpBiddingStrategy", cpa=2, category=1, advertiserId=-1):
        super().__init__(budget, name, cpa, category)
        file_name = os.path.dirname(os.path.realpath(__file__))
        dir_name = os.path.dirname(file_name)
        dir_name = os.path.dirname(dir_name)
        model_path = os.path.join(dir_name, "saved_model", "offlineLpTest", f"period.csv")
        self.category = category
        self.advertiserId = advertiserId

        self.model = pd.read_csv(model_path)
        tem = self.model[self.model["advertiserNumber"] == self.advertiserId]
        alpha = self.cpa
        if len(tem) != 0:
            filtered_df = tem[tem["cum_cost"] > budget]
            if not filtered_df.empty:
                alpha = filtered_df.iloc[0]['realCPA']
        self.alpha = alpha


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
        bids = self.alpha * pValues
        return bids
