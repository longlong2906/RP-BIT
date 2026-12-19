"""Real lattice + rpRefine baseline worker regression
on explicitly labeled synthetic test inputs."""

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
from rp_bit_validation import validate_trial as score_trial
from terrain_io import write_map
from trial_execution import THREAD_ENV, atomic_json as dump, file_hash
from trial_validation import OBJECTIVE, validate_trial
from test_safe_length_oracle import write_exchange

FAST_FULL = dict(
    refine=True,
    window_samples=0,
    batch_min=500,
    batch_growth=True,
    fast_validity=True,
    lazy_refine=True,
    seed=True,
    test_max_iterations=200,
)


def run(worker, directory):
    # The fixture of tests/test_rp_bit_fast_worker.py: a tilted
    # plane with an obstacle the SEM field does not know.
    terrain = directory / "synthetic_plane_obstacle.t25d"
    write_map(
        terrain,
        [[0.1 * (i * 0.2) + 0.05 * (j * 0.2) for i in range(31)] for j in range(31)],
        spacing=(0.2, 0.2),
        rectangles=[(2.5, 2.0, 3.5, 4.0)],
        metadata=dict(test_fixture=True, purpose="synthetic_rp_lattice_real_worker_regression"),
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
    beside = dict(start=[0.8, 0.8], goal=[5.2, 1.2])

    def safety(path=container):
        return dict(
            policy_id="safe_length_v1",
            field_path=str(path),
            field_sha256=file_hash(path),
            cloud_sha256=file_hash(cloud),
            builder_source_sha256="labeled_synthetic_exchange_from_independent_test_field",
            risk_cap=40.0,
            slope_cap_deg=35.0,
            atlas_sampling=True,
        )

    def request_for(variant, query, seed=771, path=container):
        return dict(
            map_path=str(terrain),
            planner_id="rp_lattice",
            variant_id="synthetic_rp_lattice_" + variant,
            planner_seed=seed,
            planning_budget_s=60.0,
            collision_index=True,
            cloud_phase_handshake=False,
            objective_type=OBJECTIVE,
            sem_exposure={"lambda": 30.0, "risk_scale": 40.0},
            rp_lattice={"variant": variant},
            **query,
            safe_length=safety(path)
        )

    def fast_request(query):
        return dict(
            map_path=str(terrain),
            planner_id="bitstar",
            variant_id="synthetic_rp_bit_fast",
            planner_seed=771,
            planning_budget_s=60.0,
            samples_per_batch=100,
            batch_after_first_solution=500,
            rewire_factor=1.1,
            sample_attempts=100,
            state_cache=True,
            scalar_cost=True,
            collision_index=True,
            sampler_query_cache=True,
            exact_flat_certificate=False,
            objective_type=OBJECTIVE,
            test_only_fixed_work=True,
            sem_exposure={"lambda": 30.0, "risk_scale": 40.0},
            rp_bit_fast=dict(FAST_FULL),
            **query,
            safe_length=safety()
        )

    config = dict(
        methods=dict(
            synthetic_rp_lattice_c4=dict(kind="rp_lattice"),
            synthetic_rp_lattice_safe=dict(kind="rp_lattice"),
        ),
        analysis=dict(sem_equivalent_lambda=30.0, checkpoints_s=[0.5, 60.0]),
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

    def execute(name, request, expected=0, solved=True):
        out = directory / name
        out.mkdir()
        dump(out / "request.json", request)
        command = [str(worker), str(out / "request.json"), str(out)]
        completed = subprocess.run(command, env=env, capture_output=True, text=True, timeout=200)
        (out / "stdout.log").write_text(completed.stdout, encoding="utf-8")
        (out / "stderr.log").write_text(completed.stderr, encoding="utf-8")
        assert completed.returncode == expected, (name, completed.returncode, completed.stderr)

        cases.append(dict(case=name, exit_code=completed.returncode))
        if expected:
            assert not (out / "worker.json").exists(), name
            return None

        record = json.loads((out / "worker.json").read_text())
        events = [json.loads(line) for line in (out / "progress.jsonl").read_text().splitlines()]
        trace = [
            (out / "snapshots" / event["snapshot_id"] / "path_xy.csv").read_bytes()
            for event in events
        ]

        if request["planner_id"] != "rp_lattice":
            return record, events, trace, out

        assert (record["planner_status"] == "EXACT_SOLUTION") == solved and len(events) == solved, (
            name,
            record["lattice_status"],
        )

        # The project's strict independent validator accepts the run, published snapshot included.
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
            record["effective_policy"]["planner_class"]
            == "rp_lattice_" + request["rp_lattice"]["variant"]
        ), name
        assert (
            record["requested_rp_lattice"] == request["rp_lattice"]
            and record["state_dimension"] == 2
        ), name

        if solved:
            assert (
                abs(scored["final_j_sem"] - record["objective_value"])
                <= 1e-8 * record["objective_value"]
            ), name
            assert (
                events[0]["event_origin"] == "rp_lattice_refined"
                and record["fast_integral_max_rel_error"] <= 1e-8
            ), name
            assert scored["events_j_sem"] and len(scored["events_j_sem"]) == 1, name

        return record, events, trace, out

    # 1. c4 is the RP-BIT* seed on its own: same lattice
    # status and, where published, the same path bytes and J.
    c4 = execute("c4_beside", request_for("c4", beside))
    fast = execute("fast_seed_beside", fast_request(beside))
    assert (
        fast[0]["seed_status"] == "published"
        and fast[1][0]["event_origin"] == "lattice_seed_refined"
    ), fast[0]["seed_status"]
    assert (
        c4[2][0] == fast[2][0] and c4[1][0]["objective_value"] == fast[1][0]["objective_value"]
    ), "c4 differs from the RP-BIT* seed"
    assert (
        c4[0]["lattice_expansions"] == fast[0]["fast_counters"]["seed_expansions"]
        and c4[0]["lattice_step_checks"] == 0
    )

    blocked = execute("c4_across", request_for("c4", across), solved=False)
    fast_blocked = execute("fast_seed_across", fast_request(across))
    assert (
        blocked[0]["lattice_status"] == "lattice_unsafe"
        and fast_blocked[0]["seed_status"] == "seed_unsafe"
    ), blocked[0]["lattice_status"]

    # 2. safe checks every lattice step, so it goes round the obstacle the SEM field does not know.
    safe = execute("safe_across", request_for("safe", across))
    assert (
        safe[0]["lattice_status"] == "published" and safe[0]["lattice_step_rejections"] > 0
    ), safe[0]["lattice_status"]
    assert (
        safe[0]["lattice_counters"]["slope_certified"] > 0
        and safe[0]["lattice_expansion_limit"] == 3600
    )

    # 3. No random numbers: another planner seed, the same
    # run; the text field exchange gives the same path.
    other = execute("safe_across_other_seed", request_for("safe", across, seed=99))
    text = execute("safe_across_text_field", request_for("safe", across, path=exchange))
    assert (
        other[2] == safe[2] == text[2]
        and other[0]["lattice_expansions"] == safe[0]["lattice_expansions"]
    ), "safe run is not deterministic"

    # 4. The scorer catches a worker record that contradicts the request or its own publication.
    def tampered(name, source, change, expected):
        out = directory / name
        shutil.copytree(source[3], out)
        record = json.loads((out / "worker.json").read_text())
        events = [json.loads(line) for line in (out / "progress.jsonl").read_text().splitlines()]
        change(record, events)
        dump(out / "worker.json", record)
        (out / "progress.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
        )
        errors = score(out, json.loads((out / "request.json").read_text()))["correctness_errors"]
        assert expected in errors, (name, errors)

        cases.append(dict(case=name, detected=expected))

    def other_request(record, events):
        record["requested_rp_lattice"]["variant"] = "c4"

    def other_variant(record, events):
        record["effective_rp_lattice"]["variant"] = "c4"

    def other_class(record, events):
        record["effective_policy"]["planner_class"] = "rp_lattice_c4"

    def unpublished(record, events):
        record["lattice_status"] = "lattice_unsafe"

    def relabelled(record, events):
        events[0]["event_origin"] = "rp_refinement"

    def claimed(record, events):
        record["lattice_status"] = "published"

    def checked_c4(record, events):
        record["lattice_step_checks"] = 5

    for name, source, change, expected in (
        ("requested_variant", safe, other_request, "requested_rp_lattice_mismatch"),
        ("effective_variant", safe, other_variant, "effective_rp_lattice_mismatch"),
        ("planner_class", safe, other_class, "effective_rp_lattice_mismatch"),
        ("status_without_publication", safe, unpublished, "rp_lattice_publication_inconsistent"),
        ("event_origin", safe, relabelled, "rp_lattice_publication_inconsistent"),
        ("publication_claim", blocked, claimed, "rp_lattice_publication_inconsistent"),
        ("c4_step_checks", c4, checked_c4, "rp_lattice_publication_inconsistent"),
    ):
        tampered("tampered_" + name, source, change, expected)

    # 5. Requests outside the registered contract are rejected before any planning.
    base, invalid = request_for("safe", beside), []
    request = copy.deepcopy(base)
    request["rp_lattice"]["variant"] = "fast"
    invalid.append(("unknown_variant", request))

    request = copy.deepcopy(base)
    request["rp_lattice"]["expansions"] = 10
    invalid.append(("unknown_parameter", request))

    request = copy.deepcopy(base)
    request["rp_lattice"] = {}
    invalid.append(("missing_variant", request))

    request = copy.deepcopy(base)
    request["samples_per_batch"] = 100
    invalid.append(("bitstar_key", request))

    request = copy.deepcopy(base)
    request["rp_bit_fast"] = dict(FAST_FULL)
    invalid.append(("mixed_with_rp_bit_fast", request))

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

    truncated = directory / "truncated_field.bin"
    truncated.write_bytes(container.read_bytes()[:-1])
    invalid.append(("truncated_binary_field", request_for("safe", beside, path=truncated)))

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
                c4_J=c4[0]["objective_value"],
                safe_J=safe[0]["objective_value"],
                safe_step_checks=safe[0]["lattice_step_checks"],
                safe_rejections=safe[0]["lattice_step_rejections"],
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", required=True, type=Path)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(
        prefix="synthetic_rp_lattice_worker_", dir=ROOT / "tests/fixtures"
    ) as folder:
        run(args.worker.resolve(), Path(folder))
