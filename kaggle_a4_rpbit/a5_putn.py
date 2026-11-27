"""Kaggle-only A5 held-out against SEM-RRT* and PUTN at a 20 s cap: the primary A5 arm, the self-stopping C++
SEM-RRT* and the two PUTN arms of heldout_putn, every method stopping on its own convergence, one timed lane.

Same controller as fairtime.py with this experiment's registration: logs/a4_rpbit_a5_putn_20261123/registration.json.
"""
from kaggle_a4_rpbit.fairtime import main

if __name__ == '__main__':
    raise SystemExit(main(experiment='a5_putn'))
