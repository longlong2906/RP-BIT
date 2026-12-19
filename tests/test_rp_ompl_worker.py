"""Real OMPL baseline worker regression on explicitly labeled synthetic test inputs."""

import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import rp_bit_fast_field
from native_paper_oracle import NativePaperOracle
from native_paper_v3_sem_evaluator import SharedSEMField
from rp_bit_protocol import OMPL_PLANNERS
from rp_bit_validation import validate_trial as score_trial
from terrain_io import write_map
from trial_execution import THREAD_ENV, atomic_json as dump, file_hash
from trial_validation import OBJECTIVE, validate_trial
from test_safe_length_oracle import write_exchange


def run(worker, directory):
    # The fixture of tests/test_rp_bit_fast_worker.py: a tilted
    # plane with an obstacle the SEM field does not know.
    terrain = directory / "synthetic_plane_obstacle.t25d"
    write_map(
        terrain,
        [[0.1 * (i * 0.2) + 0.05 * (j * 0.2) for i in range(31)] for j in range(31)],
        spacing=(0.2, 0.2),
        rectangles=[(2.5, 2.0, 3.5, 4.0)],
        metadata=dict(test_fixture=True, purpose="synthetic_rp_ompl_real_worker_regression"),
    )

    x, y = np.meshgrid(np.arange(0.025, 6.0, 0.05), np.arange(0.025, 6.0, 0.05))
    cloud = directory / "synthetic_cloud.npy"
    np.save(
        cloud,
        np.column_stack((x.ravel(), y.ravel(), (0.1 * x + 0.05 * y).ravel())),
        allow_pickle=False,
    )

    field = SharedSEMField(np.load(cloud, allow_pickle=False), (0.0, 0.0, 6.0, 6.0))
    oracle = NativePaperOracle(terrain)
    exchange = directory / "synthetic_field.txt"
    write_exchange(exchange, field.valid, field.risk)
    container = directory / rp_bit_fast_field.FILE_NAME
    container.write_bytes(
        rp_bit_fast_field.encode((0.0, 0.0, 6.0, 6.0), 0.1, field.valid, field.risk)
    )

    info = dict(
        map_path=str(terrain),
        map_sha256=file_hash(terrain),
        cloud_path=str(cloud),
        cloud_sha256=file_hash(cloud),
        bounds=[0.0, 0.0, 6.0, 6.0],
    )

    across = dict(start=[0.8, 3.0], goal=[5.2, 3.0])

    def request_for(
        planner, refine, query=across, window=500, budget=30.0, seed=771, path=container
    ):
        return dict(
            map_path=str(terrain),
            planner_id="rp_ompl",
            variant_id=f"synthetic_{planner}_{refine}",
            planner_seed=seed,
            planning_budget_s=budget,
            collision_index=True,
            cloud_phase_handshake=False,
            objective_type=OBJECTIVE,
            sem_exposure={"lambda": 30.0, "risk_scale": 40.0},
            rp_ompl=dict(planner=planner, refine=refine, window_samples=window),
            **query,
            safe_length=dict(
                policy_id="safe_length_v1",
                field_path=str(path),
                field_sha256=file_hash(path),
                cloud_sha256=file_hash(cloud),
                builder_source_sha256="labeled_synthetic_exchange_from_independent_test_field",
                risk_cap=40.0,
                slope_cap_deg=35.0,
                atlas_sampling=True,
            ),
        )

    config = dict(
        methods={
            f"synthetic_{planner}_{refine}": dict(kind="rp_ompl")
            for planner in OMPL_PLANNERS
            for refine in (False, True)
        },
        analysis=dict(sem_equivalent_lambda=30.0, checkpoints_s=[0.5, 30.0]),
    )

    env = os.environ.copy()
    env.update({name: "1" for name in THREAD_ENV})
    env["PATH"] = os.pathsep.join((str(ROOT / ".deps/install/lib"), "C:/mingw64/bin", env["PATH"]))
    cases = []

    def score(out, request):
        return score_trial(
            out,
            dict(trial_id="synthetic", method=request["variant_id"]),
            info,
            config,
            oracle=oracle,
            field=field,
            full=True,
        )

    def execute(name, request, expected=0, status="EXACT_SOLUTION", stop=None):
        out = directory / name
        out.mkdir()
        dump(out / "request.json", request)
        completed = subprocess.run(
            [str(worker), str(out / "request.json"), str(out)],
            env=env,
            capture_output=True,
            text=True,
            timeout=200,
        )
        (out / "stdout.log").write_text(completed.stdout, encoding="utf-8")
        (out / "stderr.log").write_text(completed.stderr, encoding="utf-8")
        assert completed.returncode == expected, (name, completed.returncode, completed.stderr)

        cases.append(dict(case=name, exit_code=completed.returncode))
        if expected:
            assert not (out / "worker.json").exists(), name
            return None

        record = json.loads((out / "worker.json").read_text())
        events = [json.loads(line) for line in (out / "progress.jsonl").read_text().splitlines()]
        assert record["planner_status"] == status and (
            stop is None or record["termination_reason"] == stop
        ), (name, record["planner_status"], record["termination_reason"])

        solved = status == "EXACT_SOLUTION"

        # The project's strict independent validator accepts
        # every published snapshot, and so does the scorer.
        checked = validate_trial(
            out,
            request,
            info,
            dict(status="COMPLETED", field_build_s=0.0),
            oracle=oracle,
            field=field,
        )

        assert not checked["correctness_errors"] and checked["success"] == solved, (
            name,
            checked["correctness_errors"],
        )

        dump(out / "execution.json", dict(status="COMPLETED", launched=True, field_build_s=0.0))
        scored = score(out, request)
        assert not scored["correctness_errors"] and scored["success"] == solved, (
            name,
            scored["correctness_errors"],
        )
        assert (
            record["requested_rp_ompl"] == request["rp_ompl"] and record["state_dimension"] == 2
        ), name
        assert record["improvement_count"] == len(events), name

        if solved:
            assert len(scored["events_j_sem"]) == len(events), name
            assert (
                record["fast_integral_max_rel_error"] <= 1e-8
                and record["rp_counters"]["cost_mismatches"] == 0
            ), name

        return record, events, out

    # 1. Every arm solves the query round the obstacle, with its
    # own planner and the same seed giving the same request.
    runs, parameters = {}, {}
    for planner, planner_class in OMPL_PLANNERS.items():
        for refine in (False, True):
            record, events, out = runs[planner, refine] = execute(
                f"{planner}_{'refine' if refine else 'raw'}",
                request_for(planner, refine),
                stop="CONVERGED_NO_IMPROVEMENT",
            )
            assert record["effective_policy"]["planner_class"] == planner_class, planner
            assert any(event["event_origin"] == "rp_refinement" for event in events) == refine, (
                planner,
                refine,
            )
            assert (record["refinement_count"] > 0) == refine, (planner, refine)
            assert record["ompl_counters"]["motion_checks"] > 0, (planner, refine)
            assert record["rp_counters"]["potential_evaluations"] == 0 and record["unit_log"], (
                planner,
                refine,
            )
            assert (record["ompl_counters"]["valid_samples"] is None) == (
                planner == "informed_rrtstar"
            ), planner

            parameters[planner] = record["planner_params"]

    # The planners' own parameters, as OMPL reports them after setup.
    number = lambda planner, key: float(parameters[planner][key])
    for planner in ("bitstar", "abitstar"):
        assert (
            number(planner, "samples_per_batch") == 100 and number(planner, "rewire_factor") == 1.1
        ), parameters[planner]
        assert (
            number(planner, "use_k_nearest") == 1 and number(planner, "use_graph_pruning") == 1
        ), parameters[planner]

    assert (
        number("abitstar", "initial_inflation_factor"),
        number("abitstar", "inflation_scaling_parameter"),
        number("abitstar", "truncation_scaling_parameter"),
    ) == (1e6, 10.0, 5.0), parameters["abitstar"]
    assert (
        number("aitstar", "samples_per_batch") == 100 and number("aitstar", "rewire_factor") == 1.0
    ), parameters["aitstar"]
    assert (
        number("informed_rrtstar", "goal_bias") == 0.05
        and number("informed_rrtstar", "rewire_factor") == 1.1
    ), parameters["informed_rrtstar"]

    # 2. Stops other than convergence: the budget and the
    # identity query; the text field exchange also loads.
    timed = execute(
        "bitstar_time_budget",
        request_for("bitstar", False, window=0, budget=0.3),
        stop="TIME_BUDGET",
    )
    assert all(event["elapsed_s"] <= 0.3 for event in timed[1]) and timed[0]["overshoot_s"] >= 0

    execute(
        "aitstar_identity",
        request_for("aitstar", True, query=dict(start=[0.8, 3.0], goal=[0.8, 3.0])),
        stop="ANALYTIC_IDENTITY_QUERY",
    )
    execute(
        "informed_rrtstar_invalid_start",
        request_for("informed_rrtstar", False, query=dict(start=[3.0, 3.0], goal=[5.2, 3.0])),
        status="INVALID_START",
        stop="INVALID_QUERY",
    )
    execute(
        "bitstar_text_field",
        request_for("bitstar", False, path=exchange),
        stop="CONVERGED_NO_IMPROVEMENT",
    )

    # 3. The scorer catches a worker record that contradicts the request, its bounds or its own log.
    def tampered(name, source, change, expected):
        out = directory / name
        shutil.copytree(source[2], out)
        record = json.loads((out / "worker.json").read_text())
        change(record)
        dump(out / "worker.json", record)
        errors = score(out, json.loads((out / "request.json").read_text()))["correctness_errors"]
        assert expected in errors, (name, errors)

        cases.append(dict(case=name, detected=expected))

    raw, refined = runs["bitstar", False], runs["aitstar", True]

    def set_value(*keys, value):
        def change(record):
            target = record
            for key in keys[:-1]:
                target = target[key]
            target[keys[-1]] = value

        return change

    def extra_unit(record):
        last = dict(record["unit_log"][-1])
        last["unit"] += 1
        last["searched_samples"] += 100
        last["stale_samples"] += 100
        record["unit_log"].append(last)

    for name, source, change, expected in (
        (
            "requested_planner",
            raw,
            set_value("requested_rp_ompl", "planner", value="abitstar"),
            "requested_rp_ompl_mismatch",
        ),
        (
            "effective_refine",
            raw,
            set_value("effective_rp_ompl", "refine", value=True),
            "effective_rp_ompl_mismatch",
        ),
        (
            "unit_size",
            raw,
            set_value("effective_rp_ompl", "unit_samples", value=200),
            "effective_rp_ompl_mismatch",
        ),
        (
            "planner_class",
            raw,
            set_value("effective_policy", "planner_class", value="ompl::geometric::ABITstar"),
            "effective_rp_ompl_mismatch",
        ),
        ("no_parameters", raw, set_value("planner_params", value={}), "effective_rp_ompl_mismatch"),
        (
            "heuristic_violation",
            raw,
            set_value("rp_counters", "heuristic_violations", value=1),
            "heuristic_bound_violation_on_incumbent",
        ),
        (
            "cost_mismatch",
            raw,
            set_value("rp_counters", "cost_mismatches", value=1),
            "planner_cost_differs_from_objective",
        ),
        (
            "risk_potential",
            raw,
            set_value("rp_counters", "potential_evaluations", value=1),
            "baseline_used_risk_potential",
        ),
        (
            "publication_count",
            raw,
            set_value("improvement_count", value=99),
            "rp_ompl_publication_inconsistent",
        ),
        (
            "stop_label",
            raw,
            set_value("termination_reason", value="TIME_BUDGET"),
            "rp_ompl_stop_inconsistent",
        ),
        (
            "unknown_stop",
            raw,
            set_value("termination_reason", value="UNKNOWN_NATIVE_PLANNER_STOP"),
            "rp_ompl_stop_inconsistent",
        ),
        (
            "stale_samples",
            raw,
            set_value("unit_log", 1, "stale_samples", value=7),
            "rp_ompl_stop_inconsistent",
        ),
        ("ran_past_the_window", refined, extra_unit, "rp_ompl_stop_inconsistent"),
        (
            "edge_validity",
            raw,
            set_value("effective_policy", "edge_validity", value="state_checks"),
            "effective_planner_policy_mismatch:edge_validity",
        ),
    ):
        tampered("tampered_" + name, source, change, expected)

    # 4. Requests outside the registered contract are rejected before any planning.
    base, invalid = request_for("bitstar", False), []
    request = copy.deepcopy(base)
    request["rp_ompl"]["planner"] = "eitstar"
    invalid.append(("unknown_planner", request))

    request = copy.deepcopy(base)
    request["rp_ompl"]["window_samples"] = 150
    invalid.append(("partial_unit_window", request))

    request = copy.deepcopy(base)
    request["rp_ompl"]["fast_validity"] = False
    invalid.append(("test_only_switch", request))

    request = copy.deepcopy(base)
    del request["rp_ompl"]["refine"]
    invalid.append(("missing_refine", request))

    request = copy.deepcopy(base)
    request["samples_per_batch"] = 200
    invalid.append(("bitstar_key", request))

    request = copy.deepcopy(base)
    request["rp_lattice"] = {"variant": "safe"}
    invalid.append(("mixed_with_lattice", request))

    request = copy.deepcopy(base)
    request["planner_id"] = "bitstar"
    invalid.append(("planner_id", request))

    request = copy.deepcopy(base)
    request["objective_type"] = "surface_length"
    invalid.append(("objective_mismatch", request))

    request = copy.deepcopy(base)
    request["sem_exposure"]["risk_scale"] = 20.0
    invalid.append(("wrong_scale", request))

    request = copy.deepcopy(base)
    request["safe_length"]["risk_cap"] = 60.0
    invalid.append(("wrong_cap", request))

    request = copy.deepcopy(base)
    request["planning_budget_s"] = 0.0
    invalid.append(("zero_budget", request))

    request = copy.deepcopy(base)
    del request["safe_length"]
    invalid.append(("missing_safety", request))

    for name, request in invalid:
        execute("invalid_" + name, request, expected=2)
    dump(directory / "summary.json", dict(status="PASS", test_fixture=True, cases=cases))

    print(
        json.dumps(
            dict(
                status="PASS",
                cases=len(cases),
                real_trials=sum(case.get("exit_code") == 0 for case in cases),
                independent_all_snapshot_validation=True,
                J={
                    f"{planner}{'+refine' if refine else ''}": record["objective_value"]
                    for (planner, refine), (record, _, _) in runs.items()
                },
                solve_s={
                    f"{planner}{'+refine' if refine else ''}": round(
                        record["actual_solve_wall_s"], 3
                    )
                    for (planner, refine), (record, _, _) in runs.items()
                },
                planner_params=parameters,
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", required=True, type=Path)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(
        prefix="synthetic_rp_ompl_worker_", dir=ROOT / "tests/fixtures"
    ) as folder:
        run(args.worker.resolve(), Path(folder))
