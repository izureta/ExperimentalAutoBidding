import pandas as pd
import os

from bidding_train_env.strategy.base_bidding_strategy import BaseBiddingStrategy
from bidding_train_env.strategy.pid_controler import PidController


class PidBiddingStrategy(BaseBiddingStrategy):
    """
    OnlineLpBidding Strategy
    """
    file_name = os.path.dirname(os.path.realpath(__file__))
    dir_name = os.path.dirname(file_name)
    dir_name = os.path.dirname(dir_name)
    model_path = os.path.join(dir_name, "saved_model", "onlineLpTest", f"period.csv")
    model = pd.read_csv(model_path)

    def __init__(self, budget=100, name="PidBiddingStrategy", cpa=2, category=1, advertiserId=-1):
        super().__init__(budget, name, cpa, category, advertiserId)
        df = self.model[
            (self.model["timeStepIndex"] == 0) & (self.model["advertiserNumber"] == self.advertiserId)]
        init_params = cpa
        if len(df) > 0:
            filtered_df = df[df["cum_cost"] <= budget]
            if not filtered_df.empty:
                 init_params = filtered_df.iloc[-1]["realCPA"]
        self.controller = PidController(param=init_params, Kp=0.01, Ki=0.1, Kd=0.1, smooth_i=0.8, max_output=2000,
                                    min_output=0)
        self.pre_remaining_budget = budget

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

        expect_value = (self.remaining_budget + 1e-5) / (48 - timeStepIndex)
        actual_value = self.pre_remaining_budget - self.remaining_budget + 1e-5
        self.pre_remaining_budget = self.remaining_budget
        alpha = self.controller.update(actual_value, expect_value, pos_relation=False)
        bids = alpha * pValues
        return bids
