import pandas as pd
import os
import pulp
from pulp import HiGHS

from bidding_train_env.strategy.base_bidding_strategy_bicb import BaseBiddingStrategy


class GodBiddingStrategy(BaseBiddingStrategy):
    """
    OnlineLpBidding Strategy
    """
    file_name = os.path.dirname(os.path.realpath(__file__))
    dir_name = os.path.dirname(file_name)
    dir_name = os.path.dirname(dir_name)
    df = pd.read_csv(os.path.join(dir_name, "data", "traffic", "bicb_test_data_folder", f"period-13-small.csv"))

    def __init__(self, budget=100, name="GodBicbBiddingStrategy", category=1, advertiserId=-1, cpm_upper=1e8, cpm_lower=0):
        super().__init__(budget, name, category, advertiserId, cpm_upper, cpm_lower)
        local_df = self.df[(self.df["advertiserNumber"] == self.advertiserId)]
        N = len(local_df)
        model = pulp.LpProblem("Value_minimize_problem", sense=pulp.LpMinimize)
        R = [pulp.LpVariable(str(i), lowBound=0, cat=pulp.LpContinuous) for i in range(N)]
        p = pulp.LpVariable("p", lowBound=0, cat=pulp.LpContinuous)
        qu = pulp.LpVariable("qu", lowBound=0, cat=pulp.LpContinuous)
        ql = pulp.LpVariable("ql", lowBound=0, cat=pulp.LpContinuous)
        o_lst = [(p, budget)]
        c_lst = []
        for idx, row in enumerate(local_df.itertuples(index=True, name='Pandas')):
            o_lst.append((R[idx], 1.0))
            expression = row.leastWinningCost * p + (row.leastWinningCost - cpm_upper) * qu - (
                        row.leastWinningCost - cpm_lower) * ql + R[idx] - cpm_upper * row.pValue
            c_lst.append(expression >= 0)
        o = pulp.LpAffineExpression(o_lst)
        model += (o, "Value")
        for c in c_lst:
            model += c
        # model.solve(solver=HiGHS(msg=False, threads=os.cpu_count()))
        model.solve(solver=pulp.HiGHS(msg=False, threads=os.cpu_count()))
        print("primal problem solved!")
        ret_status = pulp.LpStatus[model.status]
        print("Status:", ret_status)
        self.p = p.value()
        self.qu = qu.value()
        self.ql = ql.value()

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
        bids = (self.cpm_upper * pValues + self.cpm_upper * self.qu - self.cpm_lower * self.ql) / (
                self.p + self.qu - self.ql)
        return bids
