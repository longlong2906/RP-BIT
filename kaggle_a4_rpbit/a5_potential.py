"""Kaggle-only held-out that turns the risk potential off on RP-BIT* and on the base configuration, 20 s cap: RP-BIT*
(the primary A5 arm), its no-seed arm and that arm without the potential, the base arm with and without the potential and
without RP-Refine, and the self-stopping C++ SEM-RRT*, one timed lane.

Same controller as fairtime.py with this experiment's registration: logs/a4_rpbit_a5_potential_20261202/registration.json.
"""
from kaggle_a4_rpbit.fairtime import main

if __name__ == '__main__':
    raise SystemExit(main(experiment='a5_potential'))
