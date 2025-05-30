import pandas as pd
import numpy as np
import os

from bidding_train_env.strategy.base_bidding_strategy import BaseBiddingStrategy


class OnlineLpBiddingStrategy(BaseBiddingStrategy):
    """
    OnlineLpBidding Strategy
    """
    file_name = os.path.dirname(os.path.realpath(__file__))
    dir_name = os.path.dirname(file_name)
    dir_name = os.path.dirname(dir_name)
    model_path = os.path.join(dir_name, "saved_model", "onlineLpTest", f"period.csv")
    model = pd.read_csv(model_path)

    def __init__(self, budget=100, name="OnlineLpBiddingStrategy", cpa=2, category=1, advertiserId=-1):
        super().__init__(budget, name, cpa, category, advertiserId)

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
        tem = self.model[
            (self.model["timeStepIndex"] == timeStepIndex) & (self.model["advertiserNumber"] == self.advertiserId)]
        alpha = self.cpa
        if (len(tem) == 0):
            pass
        else:
            history_conversion = [result[:, 1] for result in historyImpressionResult]
            historical_conversion_sum = np.sum([np.sum(reward) for reward in history_conversion]) if history_conversion else 0
            min_value_sum = max(self.budget / (1.1 * self.cpa) - historical_conversion_sum, 0)
            def find_first_cpa_above_budget(df, budget, value):
                # filtered_df = df[(df['cum_cost'] <= budget) & (df["cum_pValue"] >= value)]
                filtered_df = df[df['cum_cost'] <= budget]

                if not filtered_df.empty:
                    return filtered_df.iloc[-1]['realCPA']
                else:
                    return None

            res = find_first_cpa_above_budget(tem, self.remaining_budget, min_value_sum)
            if res is None:
                pass
            else:
                alpha = res
        bids = alpha * pValues
        return bids
