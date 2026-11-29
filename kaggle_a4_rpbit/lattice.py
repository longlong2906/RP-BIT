"""Kaggle-only held-out of the lattice + rpRefine baseline at a 20 s cap: the c4 and safe lattice arms (no BIT*) beside
RP-BIT* (the primary A5 arm) and the self-stopping C++ SEM-RRT*, one timed lane.

Same controller as fairtime.py with this experiment's registration: logs/a4_rpbit_lattice_20261128/registration.json.
"""
from kaggle_a4_rpbit.fairtime import main

if __name__ == '__main__':
    raise SystemExit(main(experiment='lattice'))
