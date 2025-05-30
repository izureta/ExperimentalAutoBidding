import numpy as np
import torch
import logging
from bidding_train_env.common.utils import normalize_state, normalize_reward, save_normalize_dict
from bidding_train_env.baseline.iql.replay_buffer import ReplayBuffer
from bidding_train_env.baseline.offlineLp.offlineLp import OfflineLp

# Configure logging
logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s] [%(name)s] [%(filename)s(%(lineno)d)] [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def train_offlineLpModel():
    onlineLp = OfflineLp("./data/traffic/")
    onlineLp.train("saved_model/offlineLpTest")


def run_offlineLp():
    """
    Run onlinelp model training and evaluation.
    """
    train_offlineLpModel()


if __name__ == '__main__':
    run_offlineLp()
