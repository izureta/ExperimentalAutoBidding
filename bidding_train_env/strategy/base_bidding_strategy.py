from abc import ABC, abstractmethod


class BaseBiddingStrategy(ABC):
    """
    Base bidding strategy interface defining methods to be implemented.
    """

    def __init__(self, budget=100, name="BaseStrategy", max_ts=1439, advertiser_id=-1, cpc_upper=1e8, cpc_lower=0):
        """
        Initialize the bidding strategy.
        """
        self.budget = budget
        self.remaining_budget = budget
        self.name = name
        self.max_ts = max_ts
        self.advertiser_id = advertiser_id
        self.cpc_upper = cpc_upper
        self.cpc_lower = cpc_lower

    @abstractmethod
    def reset(self):
        """
        Reset the remaining budget to its initial state.
        Must be implemented in subclasses.
        """
        pass

    @abstractmethod
    def bidding(self, time_step_index, p_values, history_p_value_info, history_bid,
                history_auction_result, history_impression_result, history_least_winning_cost):
        """
        Bids for all the opportunities in a delivery period
        return:
            Return the bids for all the opportunities in the delivery period.
        """
        pass
