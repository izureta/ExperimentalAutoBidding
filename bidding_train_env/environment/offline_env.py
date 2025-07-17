import numpy as np


class OfflineEnv:
    """
    Simulate an advertising bidding environment.
    """

    def __init__(self, min_remaining_budget: float = 0.1):
        """
        Initialize the simulation environment.
        :param min_remaining_budget: The minimum remaining budget allowed for bidding advertiser.
        """
        self.min_remaining_budget = min_remaining_budget

    def simulate_ad_bidding(self, p_values: np.ndarray, pctr: np.ndarray, bids: np.ndarray, least_winning_costs: np.ndarray):
        """
        Simulate the advertising bidding process.

        :param p_values: Values of each pv .
        :param pctr: pctr of each pv .
        :param bids: Bids from the bidding advertiser.
        :param least_winning_costs: Market prices for each pv.
        :return: Win values, costs spent, and winning status for each bid.

        """
        tick_status = bids >= least_winning_costs
        tick_click = tick_status * pctr
        tick_cost = least_winning_costs * tick_click
        tick_value = p_values * tick_click
        return tick_value, tick_cost, tick_click, tick_status
