import numpy as np
import torch
import logging
from bidding_train_env.common.utils import normalize_state, normalize_reward, save_normalize_dict
from bidding_train_env.baseline.iql.replay_buffer import ReplayBuffer
from bidding_train_env.baseline.trafficPred.trafficPred_bicb import TrafficPred

# Configure logging
logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s] [%(name)s] [%(filename)s(%(lineno)d)] [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def train_trafficPredModel():
    trafficPred = TrafficPred("./data/traffic/bicb_training_data_folder")
    trafficPred.train("saved_model/trafficPredBicbModelTest")


def run_trafficPred():
    """
    Run trafficPred model training and evaluation.
    """
    train_trafficPredModel()


if __name__ == '__main__':
    train_trafficPredModel()
