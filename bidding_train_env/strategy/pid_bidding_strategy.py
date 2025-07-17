import pandas as pd
import os

from bidding_train_env.strategy.base_bidding_strategy import BaseBiddingStrategy
from bidding_train_env.strategy.pid_controler import PidController
from bidding_train_env.strategy.god_bidding_strategy import GodBiddingStrategy


class PidBiddingStrategy(BaseBiddingStrategy):
    """
    PidBidding Strategy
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
        cls.df = pd.read_csv(os.path.join(dir_name, "data", "bidding_period_4.csv"))

    def __init__(self, budget=100, name="PidBiddingStrategy", max_ts=1439, advertiser_id=-1, cpc_upper=1e8, cpc_lower=0, recent_ts_num=10):
        super().__init__(budget, name, max_ts, advertiser_id, cpc_upper, cpc_lower)
        self._initialize()
        local_df = self.df[self.df["advertiser_id"] == advertiser_id]
        GodBiddingStrategy.init()
        GodBiddingStrategy.df = local_df
        agent = GodBiddingStrategy(budget=budget, name="GodPidBiddingStrategy", max_ts=max_ts,
                                   advertiser_id=advertiser_id,
                                   cpc_upper=cpc_upper, cpc_lower=cpc_lower)
        self.init_p = agent.p
        self.init_qu = agent.qu
        self.init_ql = agent.ql

        self.p_controller = PidController(param=self.init_p, Kp=0.15, Ki=0.01, Kd=0.1, smooth_i=0.8, max_output=2000,
                                    min_output=0)
        self.qu_controller = PidController(param=self.init_qu, Kp=0.15, Ki=0.01, Kd=0.1, smooth_i=0.8, max_output=2000,
                                          min_output=0)
        self.ql_controller = PidController(param=self.init_ql, Kp=0.15, Ki=0.01, Kd=0.1, smooth_i=0.8, max_output=2000,
                                           min_output=0)
        self.pre_remaining_budget = budget
        self.recent_ts_num = recent_ts_num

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
        if len(history_auction_result) == 0:
            p, qu, ql = self.init_p, self.init_qu, self.init_ql
        else:
            total_cost = 0
            total_click = 0
            for step_row in history_auction_result:
                for row in step_row:
                    tick_status, tick_click, tick_cost = row
                    if tick_status:
                        total_click += tick_click
                        total_cost += tick_cost
            recent_cost = 0
            recent_click = 0
            recent_ts = 0
            for step_row in history_auction_result[-self.recent_ts_num:]:
                recent_ts += 1
                for row in step_row:
                    tick_status, tick_click, tick_cost = row
                    if tick_status:
                        recent_click += tick_click
                        recent_cost += tick_cost
            expect_cost_speed = (self.remaining_budget + 1e-5) / (self.max_ts - time_step_index + 1)
            actual_cost_speed = (recent_cost + 1e-5) / recent_ts
            p = self.p_controller.update(actual_cost_speed, expect_cost_speed, pos_relation=True)
            # print("p_controller cur_signal {}".format(self.p_controller.cur_signal), flush=True)
            actual_ppc = total_cost / (total_click + 1e-6)
            qu = self.qu_controller.update(actual_ppc, self.cpc_upper, pos_relation=True)
            ql = self.ql_controller.update(actual_ppc, self.cpc_lower, pos_relation=False)
            print("time_step_index {} total_cost {} remaining_budget {} cpc_upper {} cpc_lower {} p {} qu {} ql {} expect_cost_speed {} actual_cost_speed {} actual_ppc {}".format(time_step_index, total_cost,
            self.remaining_budget, self.cpc_upper, self.cpc_lower, p, qu, ql, expect_cost_speed, actual_cost_speed, actual_ppc), flush=True)
        bids = (self.cpc_upper * p_values + self.cpc_upper * qu - self.cpc_lower * ql) / (p + qu - ql) + 1e-5
        return bids
