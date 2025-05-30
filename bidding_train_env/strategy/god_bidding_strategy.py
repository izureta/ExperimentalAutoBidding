import pandas as pd
import os

from bidding_train_env.strategy.base_bidding_strategy import BaseBiddingStrategy


class GodBiddingStrategy(BaseBiddingStrategy):
    """
    OnlineLpBidding Strategy
    """
    file_name = os.path.dirname(os.path.realpath(__file__))
    dir_name = os.path.dirname(file_name)
    dir_name = os.path.dirname(dir_name)
    model_path = os.path.join(dir_name, "saved_model", "onlineLpTest", f"period.csv")
    model = pd.read_csv(model_path)
    df = pd.read_csv(os.path.join(dir_name, "data", "traffic", f"period-13.csv"))
    df = df[df["pValue"] > 0]
    df['realCPA'] = df['leastWinningCost'] / df['pValue']

    def __init__(self, budget=100, name="GodBiddingStrategy", cpa=2, category=1, advertiserId=-1):
        super().__init__(budget, name, cpa, category, advertiserId)
        tem = self.model[self.model["advertiserNumber"] == self.advertiserId]
        alpha = self.cpa
        if len(tem) != 0:
            filtered_df = tem[tem["cum_cost"] > budget]
            if not filtered_df.empty:
                alpha = filtered_df.iloc[0]['realCPA']
        left = max(alpha - 500, 0)
        right = alpha + 500
        local_df = self.df[(self.df["advertiserNumber"] == self.advertiserId)]
        self.alpha = cpa
        pre_alpha = 0
        while True:
            alpha = (left + right) / 2
            cost = local_df[local_df["realCPA"] <= alpha]["leastWinningCost"].sum()
            print(
                "user {} budget {} cost {} alpha {} pre_alpha {}".format(advertiserId, budget, cost, alpha, pre_alpha),
                flush=True)
            diff = budget - cost
            if 0 <= diff < 1e-6:
                break
            if cost > budget:
                right = alpha - 1e-5
            else:
                left = alpha + 1e-5
            if abs(pre_alpha - alpha) < 1e-5:
                print("迭代不能收敛退出", flush=True)
                break
            pre_alpha = alpha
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
