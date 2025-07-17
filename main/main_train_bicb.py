import numpy as np
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from run.run_train_bicb import run_train_bicb

np.random.seed(1)

if __name__ == "__main__":
    run_train_bicb()
