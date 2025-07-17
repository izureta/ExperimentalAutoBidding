import pandas as pd
import os
import pulp

from bidding_train_env.strategy.base_bidding_strategy import BaseBiddingStrategy


class GodBiddingStrategy(BaseBiddingStrategy):
    """
    GodBidding Strategy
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

    @classmethod
    def init(cls):
        cls._initialize()

    def __init__(self, budget=100, name="GodBiddingStrategy", max_ts=1439, advertiser_id=-1, cpc_upper=1e8, cpc_lower=0):
        super().__init__(budget, name, max_ts, advertiser_id, cpc_upper, cpc_lower)
        self._initialize()
        local_df = self.df[(self.df["advertiser_id"] == self.advertiser_id)]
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
            expression = row.least_winning_cost * row.pctr * p + (row.least_winning_cost - cpc_upper) * row.pctr * qu - (
                        row.least_winning_cost - cpc_lower) * row.pctr * ql + R[idx] - cpc_upper * row.pctr * row.p_value
            c_lst.append(expression >= 0)
        o = pulp.LpAffineExpression(o_lst)
        model += (o, "Value")
        for c in c_lst:
            model += c
        model.solve(solver=pulp.HiGHS(msg=False, threads=os.cpu_count()))
        print("primal problem solved!")
        ret_status = pulp.LpStatus[model.status]
        print("Status:", ret_status)
        self.p = p.value()
        self.qu = qu.value()
        self.ql = ql.value()
        print("primal p: {} qu: {} ql: {}".format(self.p, self.qu, self.ql))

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
        bids = (self.cpc_upper * p_values + self.cpc_upper * self.qu - self.cpc_lower * self.ql) / (
                self.p + self.qu - self.ql)
        return bids
