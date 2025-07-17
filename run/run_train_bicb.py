import logging
from bidding_train_env.algorithm.bicb.train_bicb import BiCB

# Configure logging
logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s] [%(name)s] [%(filename)s(%(lineno)d)] [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def train_bicb_model():
    model = BiCB("./data/bicb_training_data_folder")
    model.train("./saved_model/bicb_model")


def run_train_bicb():
    """
    Run bicb model training and evaluation.
    """
    train_bicb_model()


if __name__ == "__main__":
    train_bicb_model()
