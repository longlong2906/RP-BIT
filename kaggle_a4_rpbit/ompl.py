"""Kaggle-only held-out of the OMPL baselines at a 20 s cap: BIT*, ABIT*, AIT* and Informed RRT* on RP-BIT*'s J, raw and
with rpRefine, and SEM-RRT* + rpRefine, beside RP-BIT* (the primary A5 arm), the self-stopping C++ SEM-RRT* and the safe
lattice arm, one timed lane.

Same controller as fairtime.py with this experiment's registration: logs/a4_rpbit_ompl_20261129/registration.json.
"""
from kaggle_a4_rpbit.fairtime import main

if __name__ == '__main__':
    raise SystemExit(main(experiment='ompl'))
