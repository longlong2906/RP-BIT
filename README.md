# RP-BIT*: risk-aware path planning on 2.5D terrain

RP-BIT* (Risk-Potential BIT*) plans paths for a ground robot on a 2.5D terrain map, z = H(x, y). It minimizes the path
length together with the terrain risk along the path. Its core is the unmodified `ompl::geometric::BITstar` of
OMPL 1.7.0. RP-BIT* adds a length-and-risk objective, a risk-aware lower bound on the cost (the risk potential),
risk-aware sampling, a stopping rule based on convergence, a path refinement step (RP-Refine) and four speed-ups.

The main baseline is SEM-RRT*. This repository uses **our own reconstruction** of it, not the code of its authors: a
Python version, and a C++ version whose results are bit-for-bit identical.

## How RP-BIT* works

- **Objective:** J_λ = L_H + λ·E/40. L_H is the path length on the terrain surface, E = ∫F_R ds_H is the risk
  accumulated along the path, and λ = 33 (chosen on development maps). All methods are compared by J₃₀, which trades
  length against risk at the same rate as SEM-RRT*. J₃₀ is not the objective of SEM-RRT*, which also counts turning.
- **Safe domain**, the same for every method: every cell touched by the center line must have terrain data and a risk of
  at most 40; the whole edge is checked for collisions with the robot's footprint; the slope under the footprint must not
  exceed 35°.
- **Risk potential:** a lower bound on J, computed with Dijkstra's algorithm on an 8-connected grid. It provides the
  bounds ĝ, ĥ and ĉ that BIT* uses, and it guides the sampling.
- **Risk-aware sampling**, a **fast edge integral**, and **RP-Refine**, which improves a path with respect to J.
- **Stopping rule:** stop when J of the published path has not dropped by at least 0.1% over 4,000 samples. SEM-RRT* uses
  the same rule over 4,000 iterations, one sample each.
- **Four speed-ups** (with their names in the code):
  - `batch_growth`: the convergence window is counted in samples, and the batches grow inside it;
  - `fast_validity`: a quick slope test skips the exact slope computation on edges that certainly pass it, so no
    decision changes;
  - `lazy_refine`: only promising solutions are refined;
  - `seed`: an initial path from a grid search, and sampling limited by the J of the published path.

RP-BIT* without the four speed-ups is called **RP-BIT\* base** in this repository.

## Evaluation results

The plan of every evaluation was fixed before its run: new maps from unused seeds (5 terrain families × 10 maps), the
decision rules and the predictions. Each evaluation ran once on Kaggle. S1–S7 ran one trial at a time: 8,900 trials on
350 maps, with no correctness error, and RP-BIT* found a safe path in every one of its 1,450 trials.

| Set (2026) | Question | Trials | Result |
|---|---|---:|---|
| S0 (Nov 16) | Does RP-BIT* base meet the criteria against SEM-RRT* (7,425 iterations)? | 1,500 | All criteria met. Without the risk potential the quality is the same, but the run takes 2.9 times as long |
| S1 (Nov 22) | RP-BIT* against SEM-RRT*, both stopping by themselves, 20 s limit | 1,000 | All criteria met. SEM-RRT* takes 6.20 times as long (ratio of means; ratio of medians 4.92) |
| S2 (Nov 22) | The same with a 10 s limit | 500 | All criteria met. 5.33 times (means), 5.50 times (medians) |
| S3 (Nov 22) | How much does each speed-up contribute? (all 16 on/off combinations) | 2,550 | All four reduce the time with no loss of quality. Shapley shares in the order listed above: 46%, 34%, 13%, 7% |
| S4 (Nov 23) | RP-BIT* against SEM-RRT* and PUTN, 20 s limit | 1,000 | **Not met:** the paths are 1.72% longer than those of SEM-RRT* (upper bound +4.13%, limit +1%), mostly because of two `mixed_obstacles` maps. The speed criterion is met (5.13 times) |
| S5 (Nov 28) | Is BIT* needed, or is a grid search with RP-Refine enough? | 1,000 | Inconclusive: J₃₀ of RP-BIT* is 0.068% lower [−0.129%, −0.031%], which does not clear the 0.1% margin. The grid search with RP-Refine is 4.7 times faster |
| S6 (Nov 29–30) | RP-BIT* against BIT*, ABIT*, AIT* and Informed RRT* from OMPL on the same J, each with and without RP-Refine, and against SEM-RRT* with RP-Refine | 1,800 | RP-BIT* stops sooner in all nine comparisons, with no loss of quality. The closest is BIT* with RP-Refine (4.41 times as long) |
| S7 (Dec 2) | Does the risk potential still help when the four speed-ups are on? | 1,050 | Yes, for the stopping time: with the potential off, RP-BIT* takes 1.56–1.94 times as long to stop (3.06 times for RP-BIT* base). Keeping it on causes no loss of quality |

In short, SEM-RRT* takes 5.1–6.3 times as long as RP-BIT* by the ratio of mean times, and 4.2–5.5 times as long by medians or
by the geometric mean over pairs (S1–S4, S7). In S6 RP-BIT* stops sooner than every sampling-based planner it was compared
with.

**Metrics.**
- PSR: share of trials with a safe path. APL: path length on the terrain surface (m). PRI: mean risk of the cells touched by
  the center line. STI: turns sharper than 30° per meter. Time: solving time until the planner stops or reaches the limit.
- A separate checker recomputes every number from the original map and point cloud.
- Confidence bounds are one-sided 95% bounds from a hierarchical bootstrap (maps, then seeds; 20,000 resamples).
- "No loss of quality": the upper bound of the relative difference in J₃₀ is at most +0.1% and, in S6 and S7, the
  lower bound of the difference in PSR is at least −1 percentage point.

**Limits of these results.**
- The time ratios compare when each planner **stops** under its own rule, not when it reaches the same quality. At 1 s,
  J₃₀ of RP-BIT* is only 0.013% better than SEM-RRT* with RP-Refine and 0.036% better than BIT* with RP-Refine (S6).
- RP-BIT* is **not the fastest method**. The grid search with RP-Refine is 4.7 times (S5) and 5.1 times (S6) faster, with a
  J₃₀ that is 0.07–0.12% worse.
- S4 missed its length criterion, so the paths of RP-BIT* are not always as short as those of SEM-RRT*.
- The risk potential makes RP-BIT* stop sooner; it does not make it reach every quality level sooner. At 0.25 s, 112–116 of
  150 trials have a path with it and all 150 have one without it, because computing it takes about 0.12 s of the solving time.
- These results do not show that RP-BIT* is safer: all methods are judged in the same safe domain.
- The number of sharp turns of SEM-RRT* depends on its stopping rule: 2.59 per path when it stops by itself (S7), 0.97 with
  7,425 iterations (S0).
- All maps are synthetic.

## Repository contents

| Folder | Contents |
|---|---|
| `include/`, `src/`, `apps/` | C++17 planners and the program that runs one trial (`terrain_benchmark`) |
| `tools/` | Python: run the trials, check them independently, write the reports, fetch and build the dependencies |
| `configs/` | methods, maps and seeds of every evaluation, and the pinned versions of the dependencies |
| `tests/`, `cmake/` | tests and their build files |
| `patches/` | two fixes and a MinGW build fix for OMPL; they do not touch BIT* |

Each evaluation has its own file in `configs/`:

| Set | File |
|---|---|
| S0 | `rpbitstar_v1_kaggle.json` |
| S1 | `rpbitstar_v1_fast_kaggle.json` |
| S2 | `rpbitstar_v1_fast_10s_kaggle.json` |
| S3 | `rpbitstar_v1_fast_ablation_kaggle.json` |
| S4 | `rpbitstar_v1_fast_putn_kaggle.json` |
| S5 | `rpbitstar_v1_lattice_kaggle.json` |
| S6 | `rpbitstar_v1_ompl_kaggle.json` |
| S7 | `rpbitstar_v1_fast_potential_kaggle.json` |

Three more evaluations are not in the results table. They ran RP-BIT* base with the same solving time as SEM-RRT*
(`rpbitstar_v1_fairtime_kaggle.json`), with both planners stopping by themselves (`rpbitstar_v1_selfstop_kaggle.json`), and
against PUTN with a 10 s limit (`rpbitstar_v1_putn_kaggle.json`). The other files belong to development.

The repository does not contain the dependencies (a script downloads them), the development maps, the raw results or the
full reports. The `dev_*` phases therefore do not run from a clone. The `smoke` phases and the evaluations create their maps
from seeds.

Files that are no longer on `main` are still in older commits:

- `1df9f7a`: the plans fixed before the evaluations (`logs/`).
- `9c12ed1`: an earlier BIT* variant. S0 also ran it for comparison (250 of the 1,500 trials).
- `17bb515`: the controllers that ran the evaluations on Kaggle.
- `32df201`: the experiments made before RP-BIT*.

The files and methods have other internal names in these commits.

Names of the methods in the code and in the reports:

| Method | Name in the code |
|---|---|
| RP-BIT*; RP-BIT* base | `rpbit_fast_l33_w4000`; `rpbit_base_l33_m20` |
| The other 15 on/off combinations of S3 | `rpbit_abl_0000` … `rpbit_abl_1110`, one digit per speed-up in the order listed above |
| RP-BIT* without the initial path; also without the risk potential | `rpbit_fast_l33_w4000_noseed`; `…_nopot` |
| RP-BIT* base without the risk potential; without RP-Refine | `rpbit_base_l33_m20_nopotential`; `…_norefine` |
| SEM-RRT*; with RP-Refine | `sem_native`; `sem_refine_l33` |
| RP-Refine | `rpRefine` |
| Grid search with RP-Refine; initial path of RP-BIT* only | `lattice_safe_l33`; `lattice_c4_l33` |
| BIT*, ABIT*, AIT*, Informed RRT* from OMPL | `ompl_bit_l33`, `ompl_abit_l33`, `ompl_ait_l33`, `ompl_irrt_l33`; with RP-Refine: `…_refine` |
| PUTN with a slope limit of 35°; with the 10° limit of its source code | `putn_slope35`; `putn_source` |
| Evaluations on unseen maps | phases `heldout_*` |

## Build on Linux x86_64

This is how the project was built on Kaggle. It needs `g++`, `gcc`, `cmake`, `ninja`, `bash` and Python 3.12 (Kaggle used
3.12.7).

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install --require-hashes -r requirements.txt   # numpy, scipy, psutil

python tools/fetch_dependencies.py              # download OMPL 1.7.0, Eigen 3.4.0 and Boost 1.82.0 into .deps/, check SHA-256
python tools/build_dependencies.py --jobs 4     # build Boost, Eigen and the patched OMPL into .deps/install

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER="$(command -v g++)" -DPython3_EXECUTABLE="$(command -v python)" \
  -DCMAKE_PREFIX_PATH="$PWD/.deps/install" \
  -DBOOST_ROOT="$PWD/.deps/boost_1_82_0" -DBOOST_LIBRARYDIR="$PWD/.deps/boost_1_82_0/stage/lib" \
  -DBoost_NO_SYSTEM_PATHS=ON -DBoost_NO_BOOST_CMAKE=ON -DBoost_USE_STATIC_LIBS=ON \
  -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON
cmake --build build --parallel 4
```

`fetch_dependencies.py` stops if a downloaded archive does not match the SHA-256 in `configs/dependencies.lock.json`.
Building Boost and OMPL takes a while (tens of minutes on 4 cores).

## Build on Windows

Tested with MinGW-w64 g++ and Ninja in `C:/mingw64/bin`; some files in `cmake/` contain this path. Clone into a short path
such as `C:\src\rp-bit`: some tests create deep temporary folders, and Windows limits a path to 260 characters. Use Python 3.12
and `pip install numpy==1.26.4 scipy==1.11.4 psutil==5.9.8`. macOS is not supported: `build_dependencies.py` stops there.

```powershell
python tools/fetch_dependencies.py
python tools/build_dependencies.py --jobs 4
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release '-DCMAKE_CXX_COMPILER=C:/mingw64/bin/g++.exe' `
  '-DCMAKE_MAKE_PROGRAM=C:/mingw64/bin/ninja.exe' "-DCMAKE_PREFIX_PATH=$PWD/.deps/install" `
  "-DBOOST_ROOT=$PWD/.deps/boost_1_82_0" "-DBOOST_LIBRARYDIR=$PWD/.deps/boost_1_82_0/stage/lib" `
  -DBoost_NO_SYSTEM_PATHS=ON -DBoost_NO_BOOST_CMAKE=ON -DBoost_USE_STATIC_LIBS=ON `
  "-DPython3_EXECUTABLE=$((Get-Command python).Source)"
cmake --build build --parallel 4
```

## Tests

```bash
ctest --test-dir build --output-on-failure              # all tests
ctest --test-dir build --output-on-failure -L rp_bit    # RP-BIT*, RP-Refine, the OMPL and grid planners, the tools
```

## Smoke run

This runs SEM-RRT*, RP-BIT* base and RP-BIT* (complete, and with only the first two speed-ups) on 7 small maps, 2 s per
trial:

```bash
python -B tools/run_rp_bit.py run --config configs/rpbitstar_v1_fast_kaggle.json --phase smoke_fast_kaggle \
  --output results/smoke --worker build/terrain_benchmark --bridge build/libterrain_compare_c.so --full-validation
```

On Windows use `build/terrain_benchmark.exe` and `build/libterrain_compare_c.dll`. Every other file in `configs/` has its own
smoke phase (`smoke...`). Without `--config` the runner uses `configs/rpbitstar_v1.json`, which has RP-BIT* base but not
the complete RP-BIT*.

| Option of `run` | Meaning |
|---|---|
| `--phase` | a phase of the configuration file |
| `--output` | root folder of the results; the phase goes to `<output>/<phase>/` |
| `--worker`, `--bridge` | the program and the library built above |
| `--config` | another file in `configs/` |
| `--full-validation` | check every path a planner published, not only the last one and those at the time marks |
| `--resume` | run the trials of an existing result folder that have not started yet |
| `--allow-heldout` | required for phases whose name starts with `heldout` |
| `--stop-dispatch-epoch` | start no new trial after this time (Unix seconds) |

The last line it prints looks like
`smoke_fast_kaggle: planned=... validated=... success=... correctness_failures=... collection=...`.
`correctness_failures` must be 0; a trial without a safe path is a result, not a failure of this kind. Exit codes: 0 all
trials done, 1 the collection is incomplete, 3 stopped by `--stop-dispatch-epoch`.

Then write the report:

```bash
python -B tools/analyze_rp_bit.py --input results/smoke/smoke_fast_kaggle --output reports/smoke
```

`--input` takes one or more phase folders. The report is `reports/smoke/REPORT.md` (in Vietnamese); `report.json` holds the
same numbers.

A phase folder contains `manifest.json` (configuration, trials and sessions), `trials/<trial_id>/` (raw data of each trial)
and `summary_full.json` (`summary.json` without `--full-validation`). To check existing results again without running the
planners:

```bash
python -B tools/run_rp_bit.py validate --phase smoke_fast_kaggle --output results/smoke --full-validation
```

Add `--methods <name>...` to check only some methods. Each trial runs in its own process. The runner never overwrites an
existing result folder and never repeats a trial that has started. The evaluations in `configs/` have all been run, so running
them again is no longer a test on unseen maps.

## License

MIT, see [LICENSE](LICENSE). These parts come from other projects and keep their own licenses:

- The patches in `patches/*.patch` change OMPL and stay under its BSD license
  ([patches/OMPL-LICENSE.txt](patches/OMPL-LICENSE.txt)).
- `src/PutnStatic.cpp` and `include/terrain25d/PutnStatic.hpp` are ported from [PUTN](https://github.com/jianzhuozhuthu/putn)
  and are under GPL-3.0 ([patches/PUTN-LICENSE.txt](patches/PUTN-LICENSE.txt)). The library `terrain_compare_c` links them, so
  a distributed build of that library must follow GPL-3.0 as well.
