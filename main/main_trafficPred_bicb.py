import numpy as np
import torch
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from run.run_trafficPred_bicb import run_trafficPred

torch.manual_seed(1)
np.random.seed(1)

if __name__ == "__main__":
    run_trafficPred()
