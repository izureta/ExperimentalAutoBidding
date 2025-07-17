import numpy as np
import os
import sys
import argparse

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from run.run_evaluate import run_test
from bidding_train_env.strategy.bicb_bidding_strategy import BiCBBiddingStrategy
from bidding_train_env.strategy.god_bicb_bidding_strategy import GodBiCBStrategy
from bidding_train_env.strategy.god_bidding_strategy import GodBiddingStrategy
from bidding_train_env.strategy.offlinelp_bidding_strategy import OfflineLpBiddingStrategy
from bidding_train_env.strategy.pid_bidding_strategy import PidBiddingStrategy



np.random.seed(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "strategy",
        choices=[
            "BiCBBiddingStrategy",
            "GodBiCBStrategy",
            "GodBiddingStrategy",
            "OfflineLpBiddingStrategy",
            "PidBiddingStrategy"
        ],
        help="strategy to test"
    )
    args = parser.parse_args()
    strategy = eval(args.strategy)
    run_test(strategy)
