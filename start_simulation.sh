#!/bin/bash
cd /Users/iliakruchinin/code-repositories/BiCB
eval "$(/opt/homebrew/Caskroom/miniforge/base/bin/conda shell.bash hook)"
conda activate bicb
exec python -u run_bicb_simulation.py -a 1 -p 0

