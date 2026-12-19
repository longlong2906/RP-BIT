"""RP-BIT* protocol, runner guard and analysis tests; no planner is launched."""

import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import analyze_rp_bit as analysis
import rp_bit_protocol as protocol
import run_rp_bit as runner
from trial_execution import digest, file_hash as digest_file

HELD_OUT_SEEDS = set(range(61001, 61011))
STOP = dict(relative_eps=1e-3, window_iterations=4000)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.config = protocol.load_config()
        self.info = dict(
            map_path=str(ROOT / "tests/fixtures/map.t25d"),
            cloud_path=str(ROOT / "tests/fixtures/cloud.npy"),
            cloud_sha256="cloud",
            map_sha256="map",
            start=[2.0, 10.0],
            goal=[18.0, 10.0],
        )

        self.field = dict(
            field_sha256="field", cloud_sha256="cloud", builder_source_sha256="builder"
        )
        self.arguments = dict(
            field_path=ROOT / "tests/fixtures/planner_field.txt",
            field_metadata=self.field,
            bridge=ROOT / "tests/fixtures/libbridge.dll",
        )

    def test_schedule_is_paired_and_rotated(self):
        entries = protocol.inventory(self.config, "smoke")
        methods = self.config["phases"]["smoke"]["methods"]
        self.assertEqual(len(entries), 7 * len(methods))
        self.assertEqual(len({entry["trial_id"] for entry in entries}), len(entries))

        for block in range(7):
            rows = [entry for entry in entries if entry["block_index"] == block]
            self.assertEqual(len({(row["map_id"], row["planner_seed"]) for row in rows}), 1)
            offset = block % len(methods)
            self.assertEqual([row["method"] for row in rows], methods[offset:] + methods[:offset])

        dev = protocol.inventory(self.config, "dev_sem")
        self.assertEqual(len(dev), 75)
        self.assertEqual({entry["map_seed"] for entry in dev}, {41001, 41002, 41003})
        self.assertEqual({entry["family"] for entry in dev}, set(protocol.FAMILIES))

    def test_held_out_seeds_only_in_held_out_phases(self):
        for name, phase in self.config["phases"].items():
            if HELD_OUT_SEEDS & set(phase["map_seeds"]):
                self.assertTrue(name.startswith("heldout"), name)
                self.assertEqual(phase["maps"], "generate")
            elif phase["maps"] == "dev":
                self.assertLessEqual(set(phase["map_seeds"]), {41001, 41002, 41003})

    def test_requests(self):
        by_method = {entry["method"]: entry for entry in protocol.inventory(self.config, "smoke")}
        native = protocol.request_for(
            by_method[protocol.NATIVE], self.info, self.config, **self.arguments
        )
        self.assertEqual(
            (native["variant_id"], native["planning_budget_s"], native["planner_seed"]),
            (protocol.NATIVE, 2.0, 11),
        )
        self.assertEqual(
            (native["planner_id"], native["native_objective_id"], native["clearance_metrics"]),
            ("sem_native_paper_v2", "sem_length_turn_risk_paper_v2", False),
        )
        self.assertNotIn("rp_bit", native)
        self.assertNotIn("sem_exposure", native)

        for name, entry in by_method.items():
            method = self.config["methods"][name]
            if method["kind"] == "sem_native":
                continue

            request = protocol.request_for(entry, self.info, self.config, **self.arguments)
            self.assertEqual(request["objective_type"], "surface_length_sem_exposure")
            self.assertEqual(
                request["sem_exposure"], {"lambda": method["lambda"], "risk_scale": 40.0}
            )
            self.assertEqual(
                (request["planner_id"], request["variant_id"], request["planner_seed"]),
                ("bitstar", name, 11),
            )
            self.assertEqual(
                (request["samples_per_batch"], request["batch_after_first_solution"]), (100, 200)
            )
            self.assertEqual(
                (request["safe_length"]["risk_cap"], request["safe_length"]["slope_cap_deg"]),
                (40.0, 35.0),
            )
            self.assertNotIn("work_iterations", request)
            self.assertEqual(
                request["rp_bit"], {k: v for k, v in method.items() if k not in ("kind", "lambda")}
            )
            self.assertIn("refine", request["rp_bit"])

    def test_cpp_sem_engine_request(self):
        """engine=cpp only adds the C++ port (next to
        the bridge, hash-pinned) to the SEM request."""
        entry = next(
            e for e in protocol.inventory(self.config, "smoke") if e["method"] == protocol.NATIVE
        )
        default = protocol.request_for(entry, self.info, self.config, **self.arguments)
        self.assertNotIn("sem_engine", default)

        config = copy.deepcopy(self.config)
        config["methods"][protocol.NATIVE]["engine"] = "cpp"
        with tempfile.TemporaryDirectory() as folder:
            bridge = Path(folder) / "libterrain_compare_c.dll"
            library = Path(folder) / "libsem_rrtstar_c.dll"
            bridge.write_bytes(b"bridge")
            library.write_bytes(b"port")
            request = protocol.request_for(
                entry, self.info, config, **dict(self.arguments, bridge=bridge)
            )
            self.assertEqual(
                (request["sem_engine"], Path(request["sem_library"]).name), ("cpp", library.name)
            )
            self.assertEqual(request["sem_library_sha256"], digest_file(library))

            plain = protocol.request_for(
                entry, self.info, self.config, **dict(self.arguments, bridge=bridge)
            )
            self.assertEqual({k: v for k, v in request.items() if not k.startswith("sem_")}, plain)
            self.assertNotIn("sem_convergence_stop", request)

            # The convergence stop only adds its rule to the C++ SEM request.
            config["methods"][protocol.NATIVE]["convergence_stop"] = dict(STOP)
            stopped = protocol.request_for(
                entry, self.info, config, **dict(self.arguments, bridge=bridge)
            )
            self.assertEqual(stopped, dict(request, sem_convergence_stop=STOP))

    def test_invalid_configs(self):
        for mutate in (
            lambda c: c.update(protocol_id="other"),
            lambda c: c["methods"].update(extra=dict(kind="unknown")),
            lambda c: c["methods"].update(extra=dict(kind="sem_native")),
            lambda c: c["phases"]["smoke"].update(methods=["unregistered"]),
            lambda c: c["phases"]["smoke"].update(maps="elsewhere"),
            lambda c: c["methods"]["sem_native"].update(engine="rust"),
            lambda c: c["methods"]["rpbit_base_l30"].update(engine="cpp"),
            # The convergence stop exists only on the C++ SEM engine, with a valid rule.
            lambda c: c["methods"]["sem_native"].update(convergence_stop=STOP),
            lambda c: c["methods"]["sem_native"].update(
                engine="cpp", convergence_stop=dict(STOP, relative_eps=0.0)
            ),
            lambda c: c["methods"]["sem_native"].update(
                engine="cpp", convergence_stop=dict(STOP, window_iterations=4e3)
            ),
            lambda c: c["methods"]["sem_native"].update(
                engine="cpp", convergence_stop=dict(STOP, extra=1)
            ),
            lambda c: c["methods"]["rpbit_base_l30"].update(convergence_stop=STOP),
        ):
            config = copy.deepcopy(self.config)
            mutate(config)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "config.json"
                path.write_text(json.dumps(config), encoding="utf-8")
                with self.assertRaises(ValueError):
                    protocol.load_config(path)

    def test_phase_hash_ignores_other_phases_and_guards_held_out(self):
        frozen = digest(runner.phase_config(self.config, "smoke"))
        config = copy.deepcopy(self.config)
        config["methods"]["later"] = dict(kind="rp_bit", refine=True, **{"lambda": 24.0})
        config["phases"]["heldout"] = dict(
            maps="generate",
            map_seeds=[61001],
            planner_seeds=[1],
            planning_budget_s=20.0,
            methods=["sem_native", "later"],
        )
        self.assertEqual(digest(runner.phase_config(config, "smoke")), frozen)

        changed = copy.deepcopy(self.config)
        changed["phases"]["smoke"]["planning_budget_s"] = 3.0
        self.assertNotEqual(digest(runner.phase_config(changed, "smoke")), frozen)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "held-out requires"):
                runner.run(
                    Path(folder) / "out", "heldout", "missing.exe", "missing.dll", config_path=path
                )

            with self.assertRaisesRegex(SystemExit, "unregistered phase"):
                runner.run(
                    Path(folder) / "out", "nowhere", "missing.exe", "missing.dll", config_path=path
                )

            self.assertFalse((Path(folder) / "out").exists())

    def test_stop_dispatch_deadline_leaves_trials_pending(self):
        """A past soft deadline starts no trial, skips validation and keeps the phase resumable."""
        original_maps, original_preflight = runner._maps, runner._memory_preflight
        runner._maps = lambda config, phase, directory: {
            f"{family}_{seed}": dict(map_id=f"{family}_{seed}")
            for family, seed in protocol.maps_for(config, phase)
        }
        runner._memory_preflight = lambda config: None

        try:
            with tempfile.TemporaryDirectory() as folder:
                worker, bridge = Path(folder) / "worker.bin", Path(folder) / "bridge.bin"
                worker.write_bytes(b"w")
                bridge.write_bytes(b"b")
                out = Path(folder) / "out"
                self.assertEqual(
                    runner.run(out, "smoke", worker, bridge, stop_dispatch_epoch=0.0), 3
                )

                manifest = json.loads((out / "smoke" / "manifest.json").read_text(encoding="utf-8"))
                session = manifest["sessions"][-1]
                self.assertEqual(
                    (session["collection_status"], session["unstarted"]), ("DEADLINE", 21)
                )
                self.assertFalse((out / "smoke" / "trials").exists())
                self.assertFalse((out / "smoke" / "summary.json").exists())

                with self.assertRaisesRegex(SystemExit, "phase already exists"):
                    runner.run(out, "smoke", worker, bridge, stop_dispatch_epoch=0.0)
                self.assertEqual(
                    runner.run(out, "smoke", worker, bridge, resume=True, stop_dispatch_epoch=0.0),
                    3,
                )
        finally:
            runner._maps, runner._memory_preflight = original_maps, original_preflight


class KaggleConfigTests(unittest.TestCase):
    """The Kaggle held-out config is the locked config
    plus the recorded deviations, nothing else."""

    def setUp(self):
        self.locked = protocol.load_config()
        self.kaggle = protocol.load_config(protocol.KAGGLE_CONFIG)
        self.info = dict(
            map_path=str(ROOT / "tests/fixtures/map.t25d"),
            cloud_path=str(ROOT / "tests/fixtures/cloud.npy"),
            cloud_sha256="cloud",
            map_sha256="map",
            start=[2.0, 10.0],
            goal=[18.0, 10.0],
        )

        self.arguments = dict(
            field_path=ROOT / "tests/fixtures/planner_field.txt",
            field_metadata=dict(
                field_sha256="field", cloud_sha256="cloud", builder_source_sha256="builder"
            ),
            bridge=ROOT / "tests/fixtures/libbridge.dll",
        )

    def test_only_registered_deviations(self):
        locked, kaggle = self.locked, self.kaggle
        for key in ("protocol_id", "schema_version", "safety", "analysis", "methods"):
            self.assertEqual(kaggle[key], locked[key], key)
        self.assertEqual(kaggle["execution"], dict(locked["execution"], cores=[0, 1, 2, 3]))
        self.assertEqual(
            set(kaggle["phases"]),
            set(locked["phases"]) - {"heldout"} | {"heldout_kaggle", "kaggle_gate"},
        )

        for name in set(locked["phases"]) - {"heldout"}:
            self.assertEqual(kaggle["phases"][name], locked["phases"][name], name)
        held = dict(locked["phases"]["heldout"], sem_work_iterations=7425, sem_budget_cap_s=180.0)
        self.assertEqual(kaggle["phases"]["heldout_kaggle"], held)
        self.assertEqual(
            kaggle["phases"]["kaggle_gate"], dict(held, map_seeds=[51001], planner_seeds=[516001])
        )

        before = protocol.inventory(locked, "heldout")
        after = protocol.inventory(kaggle, "heldout_kaggle")
        self.assertEqual(len(after), 1250)
        self.assertEqual(after, [dict(entry, phase="heldout_kaggle") for entry in before])

        for name, phase in kaggle["phases"].items():
            if HELD_OUT_SEEDS & set(phase["map_seeds"]):
                self.assertTrue(name.startswith("heldout"), name)

    def test_fixed_work_sem_request_and_unchanged_others(self):
        old = {entry["method"]: entry for entry in protocol.inventory(self.locked, "heldout")[:5]}
        new = {
            entry["method"]: entry
            for entry in protocol.inventory(self.kaggle, "heldout_kaggle")[:5]
        }

        for name in new:
            before = protocol.request_for(old[name], self.info, self.locked, **self.arguments)
            after = protocol.request_for(new[name], self.info, self.kaggle, **self.arguments)
            if name == protocol.NATIVE:
                self.assertEqual(
                    (before["work_iterations"], before["planning_budget_s"]), (0, 20.0)
                )
                self.assertEqual(
                    (after["work_iterations"], after["planning_budget_s"]), (7425, 180.0)
                )

                after.update(work_iterations=0, planning_budget_s=20.0)

            self.assertEqual(after, before, name)

        smoke = next(
            e
            for e in protocol.inventory(self.kaggle, "smoke_final")
            if e["method"] == protocol.NATIVE
        )
        request = protocol.request_for(smoke, self.info, self.kaggle, **self.arguments)
        self.assertEqual((request["work_iterations"], request["planning_budget_s"]), (0, 2.0))

    def test_invalid_sem_work_budget(self):
        for change in (
            dict(sem_work_iterations=7425),
            dict(sem_budget_cap_s=180.0),
            dict(sem_work_iterations=0, sem_budget_cap_s=180.0),
            dict(sem_work_iterations=7425.0, sem_budget_cap_s=180.0),
            dict(sem_work_iterations=7425, sem_budget_cap_s=10.0),
            dict(sem_work_iterations=7425, sem_budget_cap_s=180),
        ):
            config = copy.deepcopy(self.locked)
            config["phases"]["heldout"].update(change)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "config.json"
                path.write_text(json.dumps(config), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "invalid SEM work budget"):
                    protocol.load_config(path)

    def test_kaggle_held_out_still_needs_the_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(SystemExit, "held-out requires"):
                runner.run(
                    Path(folder) / "out",
                    "heldout_kaggle",
                    "missing",
                    "missing",
                    config_path=protocol.KAGGLE_CONFIG,
                )

            self.assertFalse((Path(folder) / "out").exists())


class FairtimeConfigTests(unittest.TestCase):
    """Same-time Kaggle run: the locked primary unchanged,
    SEM-RRT* on the C++ engine, fresh seeds."""

    def setUp(self):
        self.locked = protocol.load_config()
        self.fair = protocol.load_config(protocol.FAIRTIME_CONFIG)
        self.info = dict(
            map_path=str(ROOT / "tests/fixtures/map.t25d"),
            cloud_path=str(ROOT / "tests/fixtures/cloud.npy"),
            cloud_sha256="cloud",
            map_sha256="map",
            start=[2.0, 10.0],
            goal=[18.0, 10.0],
        )

        self.arguments = dict(
            field_path=ROOT / "tests/fixtures/planner_field.txt",
            field_metadata=dict(
                field_sha256="field", cloud_sha256="cloud", builder_source_sha256="builder"
            ),
        )

    def test_only_the_engine_cores_and_seeds_change(self):
        locked, fair = self.locked, self.fair
        for key in ("protocol_id", "schema_version", "safety", "analysis"):
            self.assertEqual(fair[key], locked[key], key)
        self.assertEqual(fair["execution"], dict(locked["execution"], cores=[0]))

        primary = locked["phases"]["dev_base_balance"]["methods"][0]
        self.assertEqual(primary, "rpbit_base_l33_m20")
        self.assertEqual(
            fair["methods"],
            {
                protocol.NATIVE: dict(kind="sem_native", engine="cpp"),
                primary: locked["methods"][primary],
            },
        )

        held = fair["phases"]["heldout_fairtime"]
        self.assertEqual(
            (held["primary_method"], held["planning_budget_s"], held["methods"]),
            (primary, 20.0, [protocol.NATIVE, primary]),
        )
        self.assertNotIn("sem_work_iterations", held)
        self.assertEqual(len(protocol.inventory(fair, "heldout_fairtime")), 500)

        fresh = set(held["map_seeds"]) | set(held["planner_seeds"])
        self.assertEqual(fresh, set(range(71001, 71011)) | set(range(716001, 716006)))
        for config in (locked, protocol.load_config(protocol.KAGGLE_CONFIG), fair):
            for name, phase in config["phases"].items():
                if name != "heldout_fairtime":
                    self.assertFalse(
                        fresh & (set(phase["map_seeds"]) | set(phase["planner_seeds"])), name
                    )

    def test_requests(self):
        with tempfile.TemporaryDirectory() as folder:
            bridge = Path(folder) / "libterrain_compare_c.so"
            library = Path(folder) / "libsem_rrtstar_c.so"
            bridge.write_bytes(b"bridge")
            library.write_bytes(b"port")
            entries = {
                e["method"]: e for e in protocol.inventory(self.fair, "heldout_fairtime")[:2]
            }
            sem = protocol.request_for(
                entries[protocol.NATIVE], self.info, self.fair, bridge=bridge, **self.arguments
            )
            self.assertEqual(
                (sem["planning_budget_s"], sem["work_iterations"], sem["sem_engine"]),
                (20.0, 0, "cpp"),
            )
            self.assertEqual(
                (Path(sem["sem_library"]).name, sem["sem_library_sha256"]),
                (library.name, digest_file(library)),
            )

            # The RP-BIT* base request is the one the locked config builds for the same slot.
            base = entries["rpbit_base_l33_m20"]
            self.assertEqual(
                protocol.request_for(base, self.info, self.fair, bridge=bridge, **self.arguments),
                protocol.request_for(
                    base, self.info, self.locked, phase="heldout", bridge=bridge, **self.arguments
                ),
            )

    def test_held_out_needs_the_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(SystemExit, "held-out requires"):
                runner.run(
                    Path(folder) / "out",
                    "heldout_fairtime",
                    "missing",
                    "missing",
                    config_path=protocol.FAIRTIME_CONFIG,
                )

            self.assertFalse((Path(folder) / "out").exists())


class SelfstopConfigTests(unittest.TestCase):
    """Self-stop Kaggle run: the fairtime design, SEM-RRT* also
    stopping on convergence by the RP-BIT* rule, fresh seeds."""

    def test_only_the_sem_stop_and_seeds_change(self):
        fair = protocol.load_config(protocol.FAIRTIME_CONFIG)
        stop = protocol.load_config(protocol.SELFSTOP_CONFIG)
        for key in ("protocol_id", "schema_version", "safety", "analysis", "execution"):
            self.assertEqual(stop[key], fair[key], key)
        self.assertEqual(
            stop["methods"],
            dict(
                fair["methods"],
                **{protocol.NATIVE: dict(fair["methods"][protocol.NATIVE], convergence_stop=STOP)},
            ),
        )

        # RP-BIT* base rule: 20 batches of 200 samples after the
        # first solution = 4 000 samples; same relative epsilon.
        locked = protocol.load_config()["methods"]["rpbit_base_l33_m20"]
        self.assertEqual(STOP["window_iterations"], locked["stop_batches"] * 200)
        renamed = dict(
            smoke_fairtime="smoke_selfstop",
            gate_fairtime="gate_selfstop",
            heldout_fairtime="heldout_selfstop",
        )
        self.assertEqual(set(stop["phases"]), set(renamed.values()))

        for old, new in renamed.items():
            changed = {
                k for k in stop["phases"][new] if stop["phases"][new][k] != fair["phases"][old][k]
            }
            self.assertEqual(
                changed, {"map_seeds", "planner_seeds"} if new == "heldout_selfstop" else set(), new
            )

        held = stop["phases"]["heldout_selfstop"]
        fresh = set(held["map_seeds"]) | set(held["planner_seeds"])
        self.assertEqual(fresh, set(range(81001, 81011)) | set(range(816001, 816006)))
        self.assertEqual(len(protocol.inventory(stop, "heldout_selfstop")), 500)

        dev = ROOT / "configs/rpbitstar_v1_selfstop_dev.json"
        for config in (
            protocol.load_config(),
            protocol.load_config(protocol.KAGGLE_CONFIG),
            fair,
            stop,
            protocol.load_config(dev),
        ):
            for name, phase in config["phases"].items():
                if name != "heldout_selfstop":
                    self.assertFalse(
                        fresh & (set(phase["map_seeds"]) | set(phase["planner_seeds"])), name
                    )

    def test_sem_request_carries_the_rule(self):
        stop = protocol.load_config(protocol.SELFSTOP_CONFIG)
        info = dict(
            map_path=str(ROOT / "tests/fixtures/map.t25d"),
            cloud_path=str(ROOT / "tests/fixtures/cloud.npy"),
            cloud_sha256="cloud",
            map_sha256="map",
            start=[2.0, 10.0],
            goal=[18.0, 10.0],
        )

        with tempfile.TemporaryDirectory() as folder:
            bridge = Path(folder) / "libterrain_compare_c.so"
            library = Path(folder) / "libsem_rrtstar_c.so"
            bridge.write_bytes(b"bridge")
            library.write_bytes(b"port")
            entry = next(
                e
                for e in protocol.inventory(stop, "heldout_selfstop")
                if e["method"] == protocol.NATIVE
            )
            sem = protocol.request_for(entry, info, stop, bridge=bridge)

            self.assertEqual(
                (
                    sem["planning_budget_s"],
                    sem["work_iterations"],
                    sem["sem_engine"],
                    sem["sem_convergence_stop"],
                ),
                (20.0, 0, "cpp", STOP),
            )

    def test_held_out_needs_the_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(SystemExit, "held-out requires"):
                runner.run(
                    Path(folder) / "out",
                    "heldout_selfstop",
                    "missing",
                    "missing",
                    config_path=protocol.SELFSTOP_CONFIG,
                )

            self.assertFalse((Path(folder) / "out").exists())


class ValidationEngineTests(unittest.TestCase):
    """A SEM trial must have run on the registered engine (and the exact C++ library)."""

    def verdict(self, engine, provenance):
        from rp_bit_validation import validate_trial

        config = dict(
            methods={
                protocol.NATIVE: dict(kind="sem_native", **({"engine": engine} if engine else {}))
            },
            analysis=dict(sem_equivalent_lambda=30.0, checkpoints_s=[1.0]),
        )
        entry = dict(trial_id="m__s1__sem_native", method=protocol.NATIVE)

        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            for name, body in (
                ("execution.json", dict(status="COMPLETED")),
                ("request.json", dict(planning_budget_s=20.0, sem_library_sha256="lib")),
                (
                    "worker.json",
                    dict(snapshots=[], planner_status="EXACT_SOLUTION", provenance=provenance),
                ),
            ):
                (directory / name).write_text(json.dumps(body), encoding="utf-8")

            verdict = validate_trial(directory, entry, {}, config, oracle=None, field=None)
            return verdict["correctness_errors"]

    def test_engine_mismatch_is_a_correctness_error(self):
        self.assertEqual(self.verdict(None, {}), [])
        self.assertEqual(self.verdict("cpp", dict(sem_engine="cpp", sem_library_sha256="lib")), [])
        self.assertEqual(self.verdict("cpp", {}), ["sem_engine_mismatch"])
        self.assertEqual(
            self.verdict("cpp", dict(sem_engine="cpp", sem_library_sha256="other")),
            ["sem_engine_mismatch"],
        )
        self.assertEqual(self.verdict(None, dict(sem_engine="cpp")), ["sem_engine_mismatch"])


class ValidationConvergenceTests(unittest.TestCase):
    """A SEM trial must have run the registered convergence
    stop, and a converged stop must obey it."""

    def verdict(self, rule, requested, worker_update):
        import rp_bit_validation as validation

        method = dict(
            kind="sem_native", engine="cpp", **({"convergence_stop": rule} if rule else {})
        )
        config = dict(
            methods={protocol.NATIVE: method},
            analysis=dict(sem_equivalent_lambda=30.0, checkpoints_s=[1.0]),
        )
        entry = dict(trial_id="m__s1__sem_native", method=protocol.NATIVE)
        request = dict(
            planning_budget_s=20.0,
            sem_library_sha256="lib",
            start=[0.0, 0.0],
            goal=[1.0, 1.0],
            **({"sem_convergence_stop": requested} if requested else {}),
        )

        worker = dict(
            planner_status="EXACT_SOLUTION",
            provenance=dict(sem_engine="cpp", sem_library_sha256="lib"),
            snapshots=[
                dict(snapshot_id="a", elapsed_s=0.2, native_objective_value=100.0),
                dict(snapshot_id="b", elapsed_s=0.4, native_objective_value=99.95),
            ],
            counters=dict(iterations=5000),
            termination_reason="CONVERGED_NO_IMPROVEMENT",
            sem_convergence=dict(
                converged=True, reference_cost=100.0, reference_iteration=1000, rule=STOP
            ),
        )

        worker.update(worker_update)
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            for name, body in (
                ("execution.json", dict(status="COMPLETED")),
                ("request.json", request),
                ("worker.json", worker),
            ):
                (directory / name).write_text(json.dumps(body), encoding="utf-8")

            with mock.patch.object(
                validation, "score_path", lambda *args: dict(safe=True)
            ), mock.patch.object(validation, "_csv_path", lambda path: []):
                return validation.validate_trial(
                    directory, entry, {}, config, oracle=None, field=None
                )["correctness_errors"]

    def test_rule_and_stop_point(self):
        self.assertEqual(self.verdict(STOP, STOP, {}), [])

        # Stopped by the time cap instead: nothing to check beyond the rule.
        self.assertEqual(
            self.verdict(
                STOP,
                STOP,
                dict(
                    termination_reason="TIME_BUDGET",
                    counters=dict(iterations=7),
                    sem_convergence=dict(
                        converged=False, reference_cost=100.0, reference_iteration=3, rule=STOP
                    ),
                ),
            ),
            [],
        )

        self.assertEqual(self.verdict(None, None, dict(sem_convergence=None)), [])
        mismatch = ["sem_convergence_stop_mismatch"]
        self.assertEqual(self.verdict(STOP, STOP, dict(sem_convergence=None)), mismatch)
        self.assertEqual(self.verdict(STOP, None, {}), mismatch)
        self.assertEqual(self.verdict(None, None, {}), mismatch)
        self.assertEqual(self.verdict(STOP, dict(STOP, window_iterations=10), {}), mismatch)

        inconsistent = ["sem_convergence_inconsistent"]
        self.assertEqual(
            self.verdict(STOP, STOP, dict(counters=dict(iterations=4999))), inconsistent
        )
        self.assertEqual(
            self.verdict(STOP, STOP, dict(termination_reason="TIME_BUDGET")), inconsistent
        )

        # An improvement of 0.1% or more inside the window should have reset the reference.
        self.assertEqual(
            self.verdict(
                STOP,
                STOP,
                dict(snapshots=[dict(snapshot_id="a", elapsed_s=0.2, native_objective_value=99.8)]),
            ),
            inconsistent,
        )


PUTN_ARMS = ("putn_slope35", "putn_source")


class PutnConfigTests(unittest.TestCase):
    """PUTN dev preview: two self-stopping PUTN arms beside the
    self-stop SEM-RRT* and the locked RP-BIT* base, 5 s."""

    def setUp(self):
        self.config = protocol.load_config(protocol.PUTN_DEV_CONFIG)

    def test_arms_and_budget(self):
        selfstop = protocol.load_config(ROOT / "configs/rpbitstar_v1_selfstop_dev.json")
        methods = self.config["methods"]
        for name in (protocol.NATIVE, "rpbit_base_l33_m20"):
            self.assertEqual(methods[name], selfstop["methods"][name], name)

        # Same convergence rule as SEM-RRT*; the declared cap
        # is the protocol slope cap; the source arm has none.
        self.assertEqual(
            methods["putn_slope35"],
            dict(kind=protocol.PUTN, tau_slope_cap_deg=35.0, convergence_stop=STOP),
        )
        self.assertEqual(methods["putn_source"], dict(kind=protocol.PUTN, convergence_stop=STOP))
        self.assertEqual(
            methods["putn_slope35"]["tau_slope_cap_deg"], self.config["safety"]["slope_cap_deg"]
        )

        dev = self.config["phases"]["dev_putn"]
        self.assertEqual(
            (dev["maps"], dev["map_seeds"], dev["planning_budget_s"]),
            ("dev", [41001, 41002, 41003], 5.0),
        )
        self.assertTrue(
            all(t <= dev["planning_budget_s"] for t in self.config["analysis"]["checkpoints_s"])
        )
        self.assertEqual(len(protocol.inventory(self.config, "dev_putn")), 300)
        self.assertFalse(any(name.startswith("heldout") for name in self.config["phases"]))

    def test_putn_requests(self):
        info = dict(
            map_path=str(ROOT / "tests/fixtures/map.t25d"),
            cloud_path=str(ROOT / "tests/fixtures/cloud.npy"),
            cloud_sha256="cloud",
            map_sha256="map",
            start=[2.0, 10.0],
            goal=[18.0, 10.0],
        )

        with tempfile.TemporaryDirectory() as folder:
            bridge = Path(folder) / "libterrain_compare_c.dll"
            bridge.write_bytes(b"bridge")

            entries = protocol.inventory(self.config, "dev_putn")
            for name in PUTN_ARMS:
                request = protocol.request_for(
                    next(e for e in entries if e["method"] == name),
                    info,
                    self.config,
                    bridge=bridge,
                )

                self.assertEqual(
                    (
                        request["backend"],
                        request["track"],
                        request["planner_id"],
                        request["objective_type"],
                    ),
                    ("putn", "native", "putn_native_paper_v2", "native"),
                )

                self.assertEqual(
                    (
                        request["planning_budget_s"],
                        request["work_iterations"],
                        request["variant_id"],
                    ),
                    (5.0, 0, name),
                )

                self.assertEqual(
                    (request["map_sha256"], request["bridge_library"]),
                    ("map", str(bridge.resolve())),
                )
                self.assertEqual(request["putn_convergence_stop"], STOP)
                self.assertEqual(
                    request.get("putn_tau_slope_cap_deg"), 35.0 if name == "putn_slope35" else None
                )

                for key in ("algorithm_budget_policy", "sem_convergence_stop", "sem_engine"):
                    self.assertNotIn(key, request)

    def test_invalid_putn_methods(self):
        for change in (
            dict(engine="cpp"),
            {"lambda": 30.0},
            dict(tau_slope_cap_deg=35),
            dict(tau_slope_cap_deg=0.0),
            dict(tau_slope_cap_deg=90.5),
            dict(convergence_stop=None),
            dict(convergence_stop=dict(STOP, relative_eps=0.0)),
        ):
            config = copy.deepcopy(self.config)
            config["methods"]["putn_slope35"].update(change)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "config.json"
                path.write_text(json.dumps(config), encoding="utf-8")
                with self.assertRaises(ValueError, msg=str(change)):
                    protocol.load_config(path)

    def test_runner_sends_putn_to_the_native_worker(self):
        seen = {}

        def collect(task, *, request_builder, is_native, field_exchange):
            seen.update({name: is_native(dict(method=name)) for name in task["config"]["methods"]})

            # No arm of this config is rp_bit_fast: the planner field stays in the text exchange.
            self.assertTrue(
                all(field_exchange(dict(method=name)) is None for name in task["config"]["methods"])
            )

        with mock.patch.object(runner, "collect_trial", collect):
            runner._collect(dict(config=self.config))
        self.assertEqual(
            seen,
            {
                protocol.NATIVE: True,
                "rpbit_base_l33_m20": False,
                "putn_slope35": True,
                "putn_source": True,
            },
        )


class PutnKaggleConfigTests(unittest.TestCase):
    """PUTN held-out on Kaggle: the dev methods unchanged, 10 s
    cap, one timed lane, fresh seeds, validation on 4 cores."""

    def setUp(self):
        self.config = protocol.load_config(protocol.PUTN_KAGGLE_CONFIG)

    def test_only_budget_execution_and_phases_change(self):
        dev = protocol.load_config(protocol.PUTN_DEV_CONFIG)
        for key in ("protocol_id", "schema_version", "safety", "methods"):
            self.assertEqual(self.config[key], dev[key], key)
        self.assertEqual(
            self.config["analysis"], dict(dev["analysis"], checkpoints_s=[0.5, 1.0, 2.0, 5.0, 10.0])
        )

        selfstop = protocol.load_config(protocol.SELFSTOP_CONFIG)
        self.assertEqual(
            self.config["execution"], dict(selfstop["execution"], validation_cores=[0, 1, 2, 3])
        )

        phases = self.config["phases"]
        self.assertEqual(set(phases), {"smoke_putn", "gate_putn", "heldout_putn"})
        self.assertEqual(phases["smoke_putn"], dev["phases"]["smoke_putn"])

        for name in ("gate_putn", "heldout_putn"):
            self.assertEqual(
                (phases[name]["maps"], phases[name]["planning_budget_s"], phases[name]["methods"]),
                ("generate", 10.0, list(dev["methods"])),
                name,
            )

        self.assertEqual(
            (phases["gate_putn"]["map_seeds"], phases["gate_putn"]["planner_seeds"]),
            ([51001], [516001]),
        )

        held = phases["heldout_putn"]
        fresh = set(held["map_seeds"]) | set(held["planner_seeds"])
        self.assertEqual(fresh, set(range(101001, 101011)) | set(range(1016001, 1016006)))
        self.assertEqual(len(protocol.inventory(self.config, "heldout_putn")), 1000)

        for path in sorted((ROOT / "configs").glob("rpbitstar_v1*.json")):
            config = protocol.load_config(path)
            for name, phase in config["phases"].items():
                if (path, name) != (protocol.PUTN_KAGGLE_CONFIG, "heldout_putn"):
                    self.assertFalse(
                        fresh & (set(phase["map_seeds"]) | set(phase["planner_seeds"])),
                        (path.name, name),
                    )

    def test_invalid_validation_cores(self):
        for value in ([], [0, 0], [-1], [1.0], "0", [True]):
            config = copy.deepcopy(self.config)
            config["execution"]["validation_cores"] = value
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "config.json"
                path.write_text(json.dumps(config), encoding="utf-8")
                with self.assertRaises(ValueError, msg=repr(value)):
                    protocol.load_config(path)

    def test_validation_uses_the_validation_cores(self):
        seen = []

        def lanes(queues, target, control, *, cores):
            seen.append((len(queues), cores))
            return dict(status="COMPLETE")

        for execution, expected in (
            (dict(cores=[0], validation_cores=[0, 1, 2, 3]), [0, 1, 2, 3]),
            (dict(cores=[2]), [2]),
        ):
            config = dict(execution=dict(execution, reserve_bytes_per_worker=1))
            with tempfile.TemporaryDirectory() as folder:
                directory = Path(folder)
                (directory / "trials/t").mkdir(parents=True)
                (directory / "trials/t/raw_inventory.json").write_text("{}", encoding="utf-8")
                manifest = dict(
                    phase="p",
                    config_sha256="c",
                    maps=dict(m={}),
                    entries=[dict(trial_id="t", map_id="m", method="rpbit_base_l33_m20")],
                )
                (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                with mock.patch.object(runner, "run_spawn_lanes", lanes):
                    runner.validate(directory, config, False)

            self.assertEqual(seen.pop(), (len(expected), expected))

    def test_held_out_needs_the_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(SystemExit, "held-out requires"):
                runner.run(
                    Path(folder) / "out",
                    "heldout_putn",
                    "missing",
                    "missing",
                    config_path=protocol.PUTN_KAGGLE_CONFIG,
                )

            self.assertFalse((Path(folder) / "out").exists())


class ValidationPutnTests(unittest.TestCase):
    """A PUTN trial must have run the registered convergence
    stop and tau slope cap, and obey the stop."""

    def verdict(self, method_update, request_update, worker_update):
        import rp_bit_validation as validation

        method = {
            k: v
            for k, v in dict(
                dict(kind=protocol.PUTN, tau_slope_cap_deg=35.0, convergence_stop=STOP),
                **method_update,
            ).items()
            if v is not None
        }

        config = dict(
            methods={"putn_slope35": method},
            analysis=dict(sem_equivalent_lambda=30.0, checkpoints_s=[1.0]),
        )
        entry = dict(trial_id="m__s1__putn_slope35", method="putn_slope35")

        request = {
            k: v
            for k, v in dict(
                dict(
                    planning_budget_s=5.0,
                    start=[0.0, 0.0],
                    goal=[1.0, 1.0],
                    putn_convergence_stop=STOP,
                    putn_tau_slope_cap_deg=35.0,
                ),
                **request_update,
            ).items()
            if v is not None
        }

        worker = dict(
            planner_status="EXACT_SOLUTION",
            native_model=dict(tau_slope_cap_deg=35.0),
            snapshots=[
                dict(snapshot_id="a", elapsed_s=0.2, native_objective_value=100.0),
                dict(snapshot_id="b", elapsed_s=0.4, native_objective_value=99.95),
            ],
            counters=dict(iterations=5000, putn_statistics=[0.0] * 12),
            termination_reason="CONVERGED_NO_IMPROVEMENT",
            putn_convergence=dict(
                converged=True, reference_cost=100.0, reference_iteration=1000, rule=STOP
            ),
        )

        worker.update(worker_update)
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            for name, body in (
                ("execution.json", dict(status="COMPLETED")),
                ("request.json", request),
                ("worker.json", worker),
            ):
                (directory / name).write_text(json.dumps(body), encoding="utf-8")

            with mock.patch.object(
                validation, "score_path", lambda *args: dict(safe=True)
            ), mock.patch.object(validation, "_csv_path", lambda path: []):
                return validation.validate_trial(
                    directory, entry, {}, config, oracle=None, field=None
                )["correctness_errors"]

    def test_rule_cap_and_stop_point(self):
        self.assertEqual(self.verdict({}, {}, {}), [])
        source = dict(tau_slope_cap_deg=None), dict(putn_tau_slope_cap_deg=None)
        self.assertEqual(self.verdict(*source, dict(native_model={})), [])

        # Stopped by the time cap instead (or no solution): nothing to check beyond the rule.
        self.assertEqual(
            self.verdict(
                {},
                {},
                dict(
                    termination_reason="TIME_BUDGET",
                    counters=dict(iterations=7),
                    putn_convergence=dict(
                        converged=False, reference_cost=None, reference_iteration=0, rule=STOP
                    ),
                ),
            ),
            [],
        )

        cap = ["putn_tau_slope_cap_mismatch"]
        self.assertEqual(self.verdict({}, dict(putn_tau_slope_cap_deg=None), {}), cap)
        self.assertEqual(self.verdict({}, {}, dict(native_model={})), cap)
        self.assertEqual(self.verdict(*source, {}), cap)

        mismatch = ["putn_convergence_stop_mismatch"]
        self.assertEqual(self.verdict({}, {}, dict(putn_convergence=None)), mismatch)
        self.assertEqual(self.verdict({}, dict(putn_convergence_stop=None), {}), mismatch)
        self.assertEqual(
            self.verdict({}, dict(putn_convergence_stop=dict(STOP, window_iterations=10)), {}),
            mismatch,
        )
        self.assertEqual(
            self.verdict(dict(convergence_stop=None), dict(putn_convergence_stop=None), {}),
            mismatch,
        )

        # A SEM outcome is not a PUTN outcome.
        self.assertEqual(
            self.verdict(
                {},
                {},
                dict(
                    putn_convergence=None,
                    sem_convergence=dict(
                        converged=True, reference_cost=100.0, reference_iteration=1000, rule=STOP
                    ),
                ),
            ),
            mismatch,
        )

        inconsistent = ["putn_convergence_inconsistent"]
        self.assertEqual(self.verdict({}, {}, dict(counters=dict(iterations=4999))), inconsistent)
        self.assertEqual(self.verdict({}, {}, dict(termination_reason="TIME_BUDGET")), inconsistent)

        self.assertEqual(
            self.verdict(
                {},
                {},
                dict(snapshots=[dict(snapshot_id="a", elapsed_s=0.2, native_objective_value=99.8)]),
            ),
            inconsistent,
        )


def legacy_inventory(config, phase):
    """The schedule before derived methods existed: every method rotates."""
    settings, entries, block = config["phases"][phase], [], 0
    methods = settings["methods"]
    for family, map_seed in protocol.maps_for(config, phase):
        for planner_seed in settings["planner_seeds"]:
            offset = block % len(methods)
            for method in methods[offset:] + methods[:offset]:
                entries.append(
                    dict(
                        trial_id=f"{family}_{map_seed}__s{planner_seed}__{method}",
                        map_id=f"{family}_{map_seed}",
                        family=family,
                        map_seed=map_seed,
                        planner_seed=planner_seed,
                        query_id="q0",
                        method=method,
                        phase=phase,
                        block_index=block,
                    )
                )

            block += 1

    return entries


class FactorialConfigTests(unittest.TestCase):
    """Refine attribution: {SEM-RRT*, plain BIT*, RP-BIT* base} x
    rpRefine {off, on}; sem_refine replays its slot's SEM trial."""

    def setUp(self):
        self.config = protocol.load_config(protocol.FACTORIAL_DEV_CONFIG)

    def test_arms_are_the_registered_ones(self):
        methods, locked = self.config["methods"], protocol.load_config()["methods"]
        for name in (
            "rpbit_base_l33_m20",
            "rpbit_base_l33_m20_norefine",
            "rpbit_base_l33_m20_nopotential",
        ):
            self.assertEqual(methods[name], locked[name], name)

        self.assertEqual(
            methods["bit_plain_l33_m20"],
            dict(locked["rpbit_base_l33_m20_nopotential"], refine=False),
        )
        self.assertEqual(
            methods[protocol.NATIVE],
            protocol.load_config(protocol.SELFSTOP_CONFIG)["methods"][protocol.NATIVE],
        )

        # The SEM post-processing is RP-BIT*'s own refinement at its lambda.
        self.assertEqual(methods["sem_refine"]["lambda"], locked["rpbit_base_l33_m20"]["lambda"])
        self.assertEqual(
            self.config["analysis"]["decision"]["contrast"], ["rpbit_base_l33_m20", "sem_refine"]
        )

        dev = protocol.load_config(ROOT / "configs/rpbitstar_v1_selfstop_dev.json")
        strip = lambda phase: {k: v for k, v in phase.items() if k != "methods"}
        self.assertEqual(
            strip(self.config["phases"]["dev_factorial"]), strip(dev["phases"]["dev_selfstop"])
        )
        self.assertEqual(self.config["execution"], dev["execution"])

    def test_derived_trial_follows_its_source(self):
        entries = protocol.inventory(self.config, "dev_factorial")
        self.assertEqual(len(entries), 450)

        base = [m for m in self.config["phases"]["dev_factorial"]["methods"] if m != "sem_refine"]
        for block in range(75):
            order = [entry["method"] for entry in entries if entry["block_index"] == block]
            offset = block % len(base)
            self.assertEqual([m for m in order if m != "sem_refine"], base[offset:] + base[:offset])
            self.assertEqual(order[order.index("sem_refine") - 1], protocol.NATIVE)

    def test_schedules_without_derived_methods_are_unchanged(self):
        for path in sorted((ROOT / "configs").glob("rpbitstar_v1*.json")):
            config = protocol.load_config(path)
            for phase, settings in config["phases"].items():
                if not any(
                    config["methods"][m]["kind"] == protocol.DERIVED for m in settings["methods"]
                ):
                    self.assertEqual(
                        protocol.inventory(config, phase),
                        legacy_inventory(config, phase),
                        (path.name, phase),
                    )

    def test_invalid_derived_configs(self):
        for mutate in (
            lambda c: c["methods"]["sem_refine"].update(extra=1),
            lambda c: c["methods"]["sem_refine"].update(source="rpbit_base_l33_m20"),
            lambda c: c["methods"]["sem_refine"].pop("source"),
            lambda c: c["methods"]["sem_refine"].update(refine_at_s=[1, 2.0]),
            lambda c: c["methods"]["sem_refine"].update(refine_at_s=[2.0, 1.0]),
            lambda c: c["methods"]["sem_refine"].update(refine_at_s=[0.0, 1.0]),
            lambda c: c["methods"]["sem_refine"].update({"lambda": 33}),
            lambda c: c["methods"]["sem_refine"].update(engine="cpp"),
            lambda c: c["phases"]["dev_factorial"]["methods"].remove(protocol.NATIVE),
            lambda c: c["analysis"]["contrasts"].append(["rpbit_base_l33_m20", "unknown"]),
            lambda c: c["analysis"]["contrasts"].append(
                ["rpbit_base_l33_m20", "rpbit_base_l33_m20"]
            ),
            lambda c: c["analysis"]["contrasts"].append(["rpbit_base_l33_m20", "sem_refine"]),
            lambda c: c["analysis"]["decision"].update(contrast=["sem_refine", "sem_native"]),
            lambda c: c["analysis"]["decision"].update(rule="other"),
            lambda c: c["analysis"].pop("contrasts"),
        ):
            config = copy.deepcopy(self.config)
            mutate(config)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "config.json"
                path.write_text(json.dumps(config), encoding="utf-8")
                with self.assertRaises(ValueError):
                    protocol.load_config(path)

    def test_replay_echo_tolerates_one_ulp(self):
        # Boost.JSON 1.82 parsed 0.24111619999894174 as ...177 in
        # the local smoke; structure must still match exactly.
        from rp_bit_validation import _same

        self.assertTrue(
            _same(
                dict(a=0.24111619999894174, b=[1.0, "x"]), dict(a=0.24111619999894177, b=[1.0, "x"])
            )
        )
        self.assertFalse(_same(dict(a=0.2411), dict(a=0.2412)))
        self.assertFalse(_same(dict(a=1.0), dict(a=1.0, b=2.0)))
        self.assertFalse(_same(["x"], ["y"]))

    def test_replay_request_binds_the_finished_source(self):
        info = dict(
            map_path=str(ROOT / "tests/fixtures/map.t25d"),
            cloud_path=str(ROOT / "tests/fixtures/cloud.npy"),
            cloud_sha256="cloud",
            map_sha256="map",
            start=[2.0, 10.0],
            goal=[18.0, 10.0],
        )

        field = dict(field_sha256="field", cloud_sha256="cloud", builder_source_sha256="builder")
        entry = next(
            e
            for e in protocol.inventory(self.config, "smoke_factorial")
            if e["method"] == "sem_refine"
        )

        with tempfile.TemporaryDirectory() as folder:
            trial = Path(folder) / entry["trial_id"]
            source = Path(folder) / entry["trial_id"].replace("sem_refine", "sem_native")
            trial.mkdir()
            source.mkdir()
            path = [[2.0, 10.0], [10.000000000000002, 10.1], [18.0, 10.0]]
            (source / "execution.json").write_text(
                json.dumps(dict(status="COMPLETED")), encoding="utf-8"
            )

            (source / "worker.json").write_text(
                json.dumps(
                    dict(
                        planner_status="EXACT_SOLUTION",
                        termination_reason="CONVERGED_NO_IMPROVEMENT",
                        phase_timings=dict(solve_s=1.5, total_before_solve_s=0.3),
                        snapshots=[
                            dict(
                                snapshot_id="incumbent_000000",
                                elapsed_s=0.2,
                                path_xy=path,
                                native_objective_value=9.0,
                            )
                        ],
                    )
                ),
                encoding="utf-8",
            )

            build = lambda where: protocol.request_for(
                entry,
                info,
                self.config,
                field_path=where / "planner_sem_field.txt",
                field_metadata=field,
                bridge=ROOT / "tests/fixtures/libbridge.dll",
            )

            request = build(trial)
            self.assertEqual(
                set(request),
                {
                    "planner_id",
                    "variant_id",
                    "planner_seed",
                    "objective_type",
                    "sem_exposure",
                    "map_path",
                    "start",
                    "goal",
                    "planning_budget_s",
                    "collision_index",
                    "cloud_phase_handshake",
                    "safe_length",
                    "rp_refine_replay",
                },
            )

            self.assertEqual(
                (request["planner_id"], request["variant_id"], request["sem_exposure"]["lambda"]),
                ("rp_refine_replay", "sem_refine", 33.0),
            )

            spec = request["rp_refine_replay"]
            self.assertEqual(
                (spec["source_trial_id"], spec["source_solve_s"], spec["source_preprocessing_s"]),
                (source.name, 1.5, 0.3),
            )
            self.assertEqual(spec["source_worker_sha256"], digest_file(source / "worker.json"))
            self.assertEqual(
                spec["refine_at_s"], self.config["methods"]["sem_refine"]["refine_at_s"]
            )

            # Bit patterns carry the exact coordinates.
            decoded = [
                [protocol.coordinate_from_bits(x), protocol.coordinate_from_bits(y)]
                for x, y in spec["incumbents"][0]["path_bits"]
            ]
            self.assertEqual(decoded, path)

            with self.assertRaisesRegex(ValueError, "own trial directory"):
                build(Path(folder) / "elsewhere")
            (source / "execution.json").write_text(
                json.dumps(dict(status="CRASH")), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "did not complete"):
                build(trial)
            shutil.rmtree(source)
            with self.assertRaises(OSError):
                build(trial)


def factorial_phase(directory, base_delta, base_time):
    """Labeled parser fixture: SEM, SEM + refine and RP-BIT* base
    on 2 families x 2 maps x 2 seeds, one registered contrast."""
    methods = {
        "sem_native": dict(kind="sem_native"),
        "sem_refine": {
            "kind": "sem_refine",
            "source": "sem_native",
            "lambda": 33.0,
            "refine_at_s": [1.0],
        },
        "base": {"kind": "rp_bit", "lambda": 33.0, "refine": True},
    }

    settings = dict(
        checkpoints_s=[1.0, 20.0],
        sem_equivalent_lambda=30.0,
        noninferiority_margin=0.01,
        bootstrap_replicates=2000,
        bootstrap_seed=7,
        contrasts=[["base", "sem_refine"]],
        decision=dict(contrast=["base", "sem_refine"], rule="refine_attribution_v1"),
    )

    shifts = dict(
        sem_native=(0.0, 5.0), sem_refine=(-1.0, 5.2), base=(-1.0 + base_delta, base_time)
    )

    replay = dict(
        overhead_s=0.2,
        refinements=2,
        refine_published=1,
        refine_not_improving=1,
        refine_rejected=0,
        late=0,
        raw_rejected=0,
        raw_published=3,
    )

    entries, rows, index = [], [], 0
    for family in ("hill", "ridge"):
        for map_seed in (1, 2):
            for seed in (11, 12):
                base, index = 10.0 + index, index + 1
                for method, (shift, seconds) in shifts.items():
                    trial, cost = f"{family}_{map_seed}__s{seed}__{method}", 2 * base + shift
                    entries.append(
                        dict(
                            trial_id=trial,
                            map_id=f"{family}_{map_seed}",
                            family=family,
                            map_seed=map_seed,
                            planner_seed=seed,
                            query_id="q0",
                            method=method,
                            phase="synthetic",
                            block_index=index,
                        )
                    )

                    point = dict(
                        snapshot_id="s",
                        elapsed_s=0.5,
                        safe=True,
                        cost_terrain_m=base,
                        pri=2.0,
                        j_sem=cost,
                        sharp_turn_count=0,
                    )

                    rows.append(
                        dict(
                            trial_id=trial,
                            success=True,
                            execution_status="COMPLETED",
                            planner_status="EXACT_SOLUTION",
                            correctness_errors=[],
                            final_cost_terrain_m=base,
                            final_pri=2.0,
                            final_j_sem=cost,
                            final_sharp_turn_count=0,
                            solve_time_s=seconds + 0.01 * index,
                            checkpoints={"1": point, "20": point},
                            reported=[[0.5, cost]],
                            events_j_sem=[[0.5, cost]],
                            **(dict(replay=replay) if method == "sem_refine" else {}),
                        )
                    )

    directory.mkdir(parents=True)
    (directory / "manifest.json").write_text(
        json.dumps(
            dict(
                protocol_id=protocol.PROTOCOL_ID,
                phase="synthetic",
                synthetic_fixture=True,
                config=dict(
                    analysis=settings,
                    methods=methods,
                    phases=dict(synthetic=dict(primary_method="base")),
                ),
                config_sha256="fixture",
                binary_sha256="fixture",
                entries=entries,
            )
        ),
        encoding="utf-8",
    )

    (directory / "summary.json").write_text(
        json.dumps(dict(synthetic_fixture=True, rows=rows)), encoding="utf-8"
    )


def synthetic_phase(directory, *, sem_failure=True, sem_work=None):
    """Labeled parser fixture: two families x two maps
    x two seeds, SEM and one RP-BIT* base method."""
    methods = {
        "sem_native": dict(kind="sem_native"),
        "base": {"kind": "rp_bit", "lambda": 30.0, "refine": True},
    }
    settings = dict(
        checkpoints_s=[1.0, 20.0],
        sem_equivalent_lambda=30.0,
        noninferiority_margin=0.01,
        bootstrap_replicates=2000,
        bootstrap_seed=7,
    )

    entries, rows, index = [], [], 0
    for family in ("hill", "ridge"):
        for map_seed in (1, 2):
            for seed in (11, 12):
                base, index = 10.0 + index, index + 1
                for method in methods:
                    native = method == "sem_native"
                    trial = f"{family}_{map_seed}__s{seed}__{method}"
                    entries.append(
                        dict(
                            trial_id=trial,
                            map_id=f"{family}_{map_seed}",
                            family=family,
                            map_seed=map_seed,
                            planner_seed=seed,
                            query_id="q0",
                            method=method,
                            phase="synthetic",
                            block_index=index,
                        )
                    )

                    length, pri, cost = (
                        (base, 2.0, 2 * base) if native else (base - 0.1, 1.9, 2 * base - 1.0)
                    )
                    failed = sem_failure and native and index == 1

                    point = lambda j, safe=True: dict(
                        snapshot_id="s",
                        elapsed_s=0.5,
                        safe=safe,
                        cost_terrain_m=length + 1.0,
                        pri=pri + 0.5,
                        j_sem=j,
                        sharp_turn_count=2 if native else 0,
                    )

                    rows.append(
                        dict(
                            trial_id=trial,
                            success=not failed,
                            execution_status="COMPLETED",
                            planner_status="EXACT_SOLUTION",
                            correctness_errors=[],
                            final_cost_terrain_m=length,
                            final_pri=pri,
                            final_j_sem=cost,
                            final_sharp_turn_count=1 if native else 0,
                            solve_time_s=20.0 if native else 2.0,
                            final_unsafe_reasons=["missing_sem_support"] if failed else None,
                            checkpoints={
                                "1": point(cost + (6.0 if native else 0.5)),
                                "20": point(cost, not failed),
                            },
                            reported=[[0.2, cost + 5.0], [0.8, cost + 0.9], [1.5, cost]],
                        )
                    )

                    if sem_work and native:
                        rows[-1]["iterations"] = sem_work - (index == 1)

    phase = dict(primary_method="base")
    if sem_work:
        phase.update(sem_work_iterations=sem_work, sem_budget_cap_s=60.0)
    directory.mkdir(parents=True)

    (directory / "manifest.json").write_text(
        json.dumps(
            dict(
                protocol_id=protocol.PROTOCOL_ID,
                phase="synthetic",
                synthetic_fixture=True,
                config=dict(analysis=settings, methods=methods, phases=dict(synthetic=phase)),
                config_sha256="fixture",
                binary_sha256="fixture",
                entries=entries,
            )
        ),
        encoding="utf-8",
    )

    (directory / "summary.json").write_text(
        json.dumps(dict(synthetic_fixture=True, rows=rows)), encoding="utf-8"
    )


FAST_ARMS = (
    "rpbit_fast_l33_w4000",
    "rpbit_fast_l33_w1000",
    "rpbit_fast_l33_w4000_noseed",
    "rpbit_fast_l33_w4000_eager",
    "rpbit_fast_l33_w4000_batchonly",
)


class FastConfigTests(unittest.TestCase):
    """RP-BIT* dev preview: the self-stop SEM-RRT*, the locked base
    (M = 20 and M = 5) and five RP-BIT* arms, on seen maps only."""

    def setUp(self):
        self.config = protocol.load_config(protocol.FAST_DEV_CONFIG)

    def test_arms_and_phases(self):
        selfstop = protocol.load_config(ROOT / "configs/rpbitstar_v1_selfstop_dev.json")
        locked, methods = protocol.load_config(), self.config["methods"]
        self.assertEqual(methods[protocol.NATIVE], selfstop["methods"][protocol.NATIVE])

        for name in ("rpbit_base_l33_m20", "rpbit_base_l33"):
            self.assertEqual(methods[name], locked["methods"][name], name)

        # The primary arm keeps the registered stop (the
        # SEM window, in samples) with every mechanism on.
        primary = methods["rpbit_fast_l33_w4000"]
        self.assertEqual(
            primary["window_samples"],
            methods[protocol.NATIVE]["convergence_stop"]["window_iterations"],
        )
        self.assertEqual(
            primary["window_samples"], 200 * methods["rpbit_base_l33_m20"]["stop_batches"]
        )
        self.assertTrue(all(primary[key] for key in protocol.FAST_SWITCHES))
        self.assertEqual(methods["rpbit_fast_l33_w1000"], dict(primary, window_samples=1000))

        # Ablation ladder: each arm drops one mechanism of the arm before it.
        self.assertEqual(methods["rpbit_fast_l33_w4000_noseed"], dict(primary, seed=False))
        self.assertEqual(
            methods["rpbit_fast_l33_w4000_eager"], dict(primary, seed=False, lazy_refine=False)
        )
        self.assertEqual(
            methods["rpbit_fast_l33_w4000_batchonly"],
            dict(primary, seed=False, lazy_refine=False, fast_validity=False),
        )
        self.assertEqual(
            {name for name, method in methods.items() if method["kind"] == protocol.FAST},
            set(FAST_ARMS),
        )
        self.assertEqual(set(self.config["phases"]), {"smoke_fast", "probe_fast", "dev_fast"})

        for name, phase in self.config["phases"].items():
            self.assertEqual(
                (phase["methods"], phase["primary_method"]),
                (list(methods), "rpbit_fast_l33_w4000"),
                name,
            )

        dev, probe = self.config["phases"]["dev_fast"], self.config["phases"]["probe_fast"]
        self.assertEqual(
            (dev["maps"], dev["map_seeds"], dev["planning_budget_s"]),
            ("dev", [41001, 41002, 41003], 20.0),
        )
        self.assertEqual(
            (probe["maps"], probe["map_seeds"], probe["planner_seeds"]),
            ("dev", dev["map_seeds"], dev["planner_seeds"][:1]),
        )
        self.assertEqual(
            (
                len(protocol.inventory(self.config, "dev_fast")),
                len(protocol.inventory(self.config, "probe_fast")),
            ),
            (600, 120),
        )
        self.assertTrue(all(pair[0] in FAST_ARMS for pair in self.config["analysis"]["contrasts"]))

    def test_requests(self):
        info = dict(
            map_path=str(ROOT / "tests/fixtures/map.t25d"),
            cloud_path=str(ROOT / "tests/fixtures/cloud.npy"),
            cloud_sha256="cloud",
            map_sha256="map",
            start=[2.0, 10.0],
            goal=[18.0, 10.0],
        )

        arguments = dict(
            field_path=ROOT / "tests/fixtures/planner_field.txt",
            bridge=ROOT / "tests/fixtures/libbridge.dll",
            field_metadata=dict(
                field_sha256="field", cloud_sha256="cloud", builder_source_sha256="builder"
            ),
        )
        entries = {
            entry["method"]: entry for entry in protocol.inventory(self.config, "probe_fast")[:8]
        }
        base = protocol.request_for(entries["rpbit_base_l33_m20"], info, self.config, **arguments)
        self.assertNotIn("rp_bit_fast", base)

        strip = lambda r: {
            k: v
            for k, v in r.items()
            if k not in ("rp_bit", "rp_bit_fast", "batch_after_first_solution", "variant_id")
        }

        for name in FAST_ARMS:
            method = self.config["methods"][name]
            request = protocol.request_for(entries[name], info, self.config, **arguments)
            self.assertEqual(
                request["rp_bit_fast"],
                {k: v for k, v in method.items() if k not in ("kind", "lambda")},
            )
            self.assertEqual(
                (request["samples_per_batch"], request["batch_after_first_solution"]),
                (100, method["batch_min"]),
            )

            # Apart from its own block, the batch size after the
            # first solution and its name, it is the base request.
            self.assertEqual(strip(request), strip(base))
            self.assertEqual(request["variant_id"], name)
            self.assertNotIn("rp_bit", request)

    def test_invalid_fast_methods(self):
        changes = [
            dict(refine=False),
            dict(refine=False, seed=False),
            dict(refine=False, lazy_refine=False),
            dict(window_samples=-1),
            dict(window_samples=4000.0),
            dict(batch_min=0),
            dict(batch_growth=1),
            dict(extra=1),
            {"lambda": 33},
            dict(stop_batches=20),
            dict(engine="cpp"),
            dict(convergence_stop=STOP),
        ]

        changes += [{key: None} for key in ("window_samples", "batch_min", *protocol.FAST_SWITCHES)]
        for change in changes:
            config = copy.deepcopy(self.config)
            method = config["methods"]["rpbit_fast_l33_w4000"]
            for key, value in change.items():
                if value is None:
                    del method[key]
                else:
                    method[key] = value

            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "config.json"
                path.write_text(json.dumps(config), encoding="utf-8")
                with self.assertRaises(ValueError, msg=str(change)):
                    protocol.load_config(path)

    def test_runner_sends_fast_to_the_cpp_worker(self):
        import rp_bit_fast_field

        seen, exchange = {}, {}

        def collect(task, *, request_builder, is_native, field_exchange):
            for name in task["config"]["methods"]:
                seen[name] = is_native(dict(method=name))
                exchange[name] = field_exchange(dict(method=name))

        with mock.patch.object(runner, "collect_trial", collect):
            runner._collect(dict(config=self.config))
        self.assertEqual(seen, {name: name == protocol.NATIVE for name in self.config["methods"]})

        # Only rp_bit_fast receives the binary container; SEM-RRT*
        # has no field file and the base keeps the text exchange.
        binary = (rp_bit_fast_field.FILE_NAME, rp_bit_fast_field.build_field_file)
        self.assertEqual(
            exchange,
            {name: binary if name in FAST_ARMS else None for name in self.config["methods"]},
        )

    def test_binary_field_holds_the_cells_of_the_text_exchange(self):
        import hashlib
        import struct
        import numpy as np
        import rp_bit_fast_field
        import safe_length_field

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)

            # Labeled synthetic cloud: a rough plane with a hole, so some cells are unsupported.
            x, y = (
                v.ravel()
                for v in np.meshgrid(np.arange(0.025, 6.0, 0.05), np.arange(0.025, 6.0, 0.05))
            )
            z = 0.1 * x + 0.05 * y + 0.02 * np.random.default_rng(5).standard_normal(len(x))
            keep = ~((x > 2.0) & (x < 2.6) & (y > 3.0) & (y < 3.5))
            cloud, terrain, bounds = folder / "cloud.npy", folder / "map.t25d", (0.0, 0.0, 6.0, 6.0)
            np.save(cloud, np.column_stack((x, y, z))[keep], allow_pickle=False)
            terrain.write_text("test fixture: only hashed\n", encoding="ascii")
            text = safe_length_field.build_field_file(
                cloud, terrain, bounds, folder / "planner_sem_field.txt"
            )
            target = folder / rp_bit_fast_field.FILE_NAME

            binary = rp_bit_fast_field.build_field_file(cloud, terrain, bounds, target)
            for key in (
                "version",
                "cloud_sha256",
                "map_sha256",
                "builder_source_sha256",
                "supported_cells",
                "observed_cells",
                "input_points",
                "shape_yx",
            ):
                self.assertEqual(binary[key], text[key], key)

            data = target.read_bytes()
            self.assertEqual(
                (binary["field_sha256"], data[:8]),
                (hashlib.sha256(data).hexdigest(), rp_bit_fast_field.MAGIC),
            )

            lines = (folder / "planner_sem_field.txt").read_text(encoding="ascii").split("\n")
            nx, ny, *grid = struct.unpack_from("<2i5d", data, 8)
            self.assertEqual([nx, ny, *grid], [float(value) for value in lines[1].split()])
            self.assertEqual(len(data), 56 + 9 * nx * ny)

            cells = np.array([[float(value) for value in line.split()] for line in lines[2:-1]])
            support = np.frombuffer(data, np.uint8, nx * ny, 56)
            risk = np.frombuffer(data, "<f8", nx * ny, 56 + nx * ny)
            self.assertTrue(
                np.array_equal(support, cells[:, 0]) and 0 < support.sum() < support.size
            )

            # Bit for bit, not merely equal as numbers.
            self.assertTrue(
                np.array_equal(
                    risk.view(np.uint64), np.ascontiguousarray(cells[:, 1]).view(np.uint64)
                )
            )
            self.assertTrue(len(set(risk.tolist())) > 100)

            with self.assertRaises(FileExistsError):
                rp_bit_fast_field.build_field_file(cloud, terrain, bounds, target)

    def test_scorer_restates_the_batch_schedule(self):
        from rp_bit_validation import fast_next_batch

        def sizes(options):
            out, stale, drawn = [], 0, options["batch_min"]
            while True:
                out.append(drawn)
                following = fast_next_batch(stale, drawn, options)
                stale += drawn
                if stale >= options["window_samples"]:
                    return out
                drawn = following

        primary = self.config["methods"]["rpbit_fast_l33_w4000"]
        self.assertEqual(sizes(primary), [500, 500, 1000, 2000])
        self.assertEqual(sizes(self.config["methods"]["rpbit_fast_l33_w1000"]), [500, 500])
        self.assertEqual(sizes(dict(primary, batch_growth=False, batch_min=200)), [200] * 20)


class FastKaggleConfigTests(unittest.TestCase):
    """RP-BIT* held-out on Kaggle: four dev arms unchanged, 20 s
    cap, one timed lane, fresh seeds, validation on 4 cores."""

    ARMS = [
        "sem_native",
        "rpbit_base_l33_m20",
        "rpbit_fast_l33_w4000",
        "rpbit_fast_l33_w4000_eager",
    ]

    def setUp(self):
        self.config = protocol.load_config(protocol.FAST_KAGGLE_CONFIG)

    def test_dev_arms_budget_and_fresh_seeds(self):
        dev = protocol.load_config(protocol.FAST_DEV_CONFIG)
        self.assertEqual(self.config["methods"], {name: dev["methods"][name] for name in self.ARMS})
        for key in ("protocol_id", "schema_version", "safety"):
            self.assertEqual(self.config[key], dev[key], key)
        contrasts = [
            ["rpbit_fast_l33_w4000", "rpbit_base_l33_m20"],
            ["rpbit_fast_l33_w4000", "rpbit_fast_l33_w4000_eager"],
            ["rpbit_fast_l33_w4000_eager", "rpbit_base_l33_m20"],
        ]
        self.assertEqual(self.config["analysis"], dict(dev["analysis"], contrasts=contrasts))
        self.assertEqual(
            self.config["execution"], protocol.load_config(protocol.PUTN_KAGGLE_CONFIG)["execution"]
        )

        phases = self.config["phases"]
        self.assertEqual(
            list(phases), ["smoke_fast_kaggle", "gate_fast_kaggle", "heldout_fast_kaggle"]
        )

        for name, phase in phases.items():
            self.assertEqual(
                (phase["methods"], phase["primary_method"]),
                (self.ARMS, "rpbit_fast_l33_w4000"),
                name,
            )

        without = lambda phase: {key: value for key, value in phase.items() if key != "methods"}
        self.assertEqual(without(phases["smoke_fast_kaggle"]), without(dev["phases"]["smoke_fast"]))
        gate, held = phases["gate_fast_kaggle"], phases["heldout_fast_kaggle"]
        self.assertEqual(
            (gate["maps"], gate["map_seeds"], gate["planner_seeds"], gate["planning_budget_s"]),
            ("generate", [51001], [516001], 20.0),
        )
        self.assertEqual((held["maps"], held["planning_budget_s"]), ("generate", 20.0))

        fresh = set(held["map_seeds"]) | set(held["planner_seeds"])
        self.assertEqual(fresh, set(range(111001, 111011)) | set(range(1116001, 1116006)))
        self.assertEqual(
            [len(protocol.inventory(self.config, name)) for name in phases], [28, 20, 1000]
        )

        for path in sorted((ROOT / "configs").glob("rpbitstar_v1*.json")):
            config = protocol.load_config(path)
            for name, phase in config["phases"].items():
                if (path, name) != (protocol.FAST_KAGGLE_CONFIG, "heldout_fast_kaggle"):
                    self.assertFalse(
                        fresh & (set(phase["map_seeds"]) | set(phase["planner_seeds"])),
                        (path.name, name),
                    )

    def test_held_out_needs_the_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(SystemExit, "held-out requires"):
                runner.run(
                    Path(folder) / "out",
                    "heldout_fast_kaggle",
                    "missing",
                    "missing",
                    config_path=protocol.FAST_KAGGLE_CONFIG,
                )

            self.assertFalse((Path(folder) / "out").exists())


class FastVerdictTests(unittest.TestCase):
    """tools/analyze_rp_bit_fast.py applies the registered
    thresholds of its plan to the verdicts and the report."""

    ARMS = ("sem_native", "rpbit_base_l33_m20", "rpbit_fast_l33_w4000")

    def setUp(self):
        import analyze_rp_bit_fast

        self.tool = analyze_rp_bit_fast
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def verdict(
        self,
        sem,
        rpbit,
        *,
        unsafe=(),
        sem_unsafe=(),
        strict=True,
        upper=1e-3,
        checks=True,
        sources=None,
    ):
        """Slot i: SEM-RRT* takes sem[i] s and RP-BIT* rpbit[i] s; RP-BIT* (SEM-RRT*) is unsafe
        in the slots of `unsafe` (`sem_unsafe`). Slot 0 is the only slot of its family."""
        phase = Path(self.folder.name) / f"phase{len(list(Path(self.folder.name).iterdir()))}"
        phase.mkdir()
        config = protocol.load_config(protocol.FAST_KAGGLE_CONFIG)
        config["phases"] = dict(
            p=dict(config["phases"]["gate_fast_kaggle"], methods=list(self.ARMS))
        )

        entries, fast, full = [], [], []
        for slot, times in enumerate(zip(sem, [1.0] * len(sem), rpbit)):
            for method, time in zip(self.ARMS, times):
                trial = f"m{slot}__s1__{method}"
                entries.append(
                    dict(
                        trial_id=trial,
                        map_id=f"m{slot}",
                        family="flat" if slot == 0 else "ridge_pass",
                        planner_seed=1,
                        method=method,
                    )
                )

                failed = (
                    slot in unsafe
                    if method == self.ARMS[2]
                    else slot in sem_unsafe if method == self.ARMS[0] else False
                )

                row = dict(
                    trial_id=trial,
                    success=not failed,
                    solve_time_s=time,
                    preprocessing_s=0.1,
                    field_build_s=0.2,
                    final_j_sem=100.0,
                    termination_reason="CONVERGED_NO_IMPROVEMENT",
                    full_validation=False,
                )

                fast.append(row)
                if method == self.ARMS[2]:
                    full.append(dict(row, full_validation=True))

        manifest = dict(
            protocol_id=protocol.PROTOCOL_ID,
            phase="p",
            config=config,
            entries=entries,
            config_sha256="c",
            binary_sha256="b",
        )

        (phase / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (phase / "summary.json").write_text(json.dumps(dict(rows=fast)), encoding="utf-8")
        if strict:
            (phase / "summary_full.json").write_text(json.dumps(dict(rows=full)), encoding="utf-8")
        primary = self.ARMS[2]

        report = dict(
            sources=sources or analysis.load([phase])[3],
            complete=True,
            correctness_failures=0,
            criteria=[dict(method=primary, **{key: checks for key in self.tool.CHECKS})],
            contrasts=[
                dict(
                    method=primary,
                    baseline=self.ARMS[1],
                    comparisons=[
                        dict(
                            safe_pairs=len(sem),
                            metrics=dict(
                                j_sem=dict(
                                    relative_pooled=0.0,
                                    relative_bootstrap=dict(upper95_one_sided=upper),
                                )
                            ),
                        )
                    ],
                )
            ],
        )

        out = self.tool.build(phase, report)
        return {key: value["pass"] for key, value in out["criteria"].items()}, out

    def test_thresholds_are_inclusive(self):
        passed, out = self.verdict([5.0] * 10, [1.0] * 10)
        self.assertTrue(all(passed.values()) and out["all_pass"], passed)
        self.assertEqual(out["criteria"]["3_speed_vs_sem"]["ratio_of_means"], 5.0)
        self.assertFalse(self.verdict([5.0] * 10, [1.000001] * 10)[0]["3_speed_vs_sem"])
        self.assertFalse(self.verdict([5.0] * 10, [1.0] * 10, upper=1.0001e-3)[0]["2b_j30_vs_base"])
        self.assertFalse(
            self.verdict([5.0] * 10, [1.0] * 10, checks=False)[0]["2a_ten_checks_vs_sem"]
        )

        # Before-solve time is reported beside the solve time only: (5 + .3) / (1 + .3).
        self.assertAlmostEqual(
            out["methods"][self.ARMS[2]]["speed_vs_sem"]["with_before_solve"]["ratio_of_means"],
            5.3 / 1.3,
        )

    def test_faster_share(self):
        # 9/10 faster, ratio 5
        self.assertTrue(self.verdict([5.5] * 9 + [0.5], [1.0] * 10)[0]["3_speed_vs_sem"])
        passed, out = self.verdict([6.25] * 8 + [0.5] * 2, [1.0] * 10)  # 8/10 faster, ratio 5.1
        self.assertFalse(passed["3_speed_vs_sem"])
        self.assertAlmostEqual(out["criteria"]["3_speed_vs_sem"]["ratio_of_means"], 5.1)

    def test_correctness_needs_strict_validation_not_every_slot_safe(self):
        self.assertFalse(self.verdict([5.0] * 10, [1.0] * 10, strict=False)[0]["1_correctness"])

        # An unsafe RP-BIT* slot is judged by the PSR checks
        # of 2a, not by criterion 1; speed pairs leave it out.
        passed, out = self.verdict([5.0] * 10, [1.0] * 10, unsafe=(3,))
        self.assertTrue(passed["1_correctness"])
        self.assertEqual(
            (
                out["criteria"]["1_correctness"]["primary_safe"],
                out["criteria"]["3_speed_vs_sem"]["pairs"],
            ),
            (9, 9),
        )

    def test_a_family_or_a_phase_without_safe_pairs(self):
        # SEM-RRT* fails the only slot of a family (as on the smoke
        # fixture nodata_thin_obstacle): that family has no pair.
        passed, out = self.verdict([5.0] * 10, [1.0] * 10, sem_unsafe=(0,))
        speed = out["methods"][self.ARMS[2]]["speed_vs_sem"]
        self.assertEqual(
            (
                speed["pairs"],
                speed["by_family"]["flat"]["pairs"],
                speed["by_family"]["flat"]["ratio_of_means"],
            ),
            (9, 0, None),
        )

        self.assertTrue(passed["3_speed_vs_sem"])
        self.assertIn("| flat | 0 | — | — | — |", self.tool.markdown(out))

        # No pair at all: criterion 3 fails with its reason instead of raising.
        passed, out = self.verdict([5.0] * 10, [1.0] * 10, sem_unsafe=range(10))
        self.assertFalse(passed["3_speed_vs_sem"])
        self.assertIn("no slot where both", self.tool.markdown(out))

    def test_report_of_other_verdicts_is_refused(self):
        with self.assertRaisesRegex(ValueError, "not written for these verdicts"):
            self.verdict(
                [5.0] * 10,
                [1.0] * 10,
                sources=[
                    dict(
                        config_sha256="other",
                        planned=30,
                        validated=30,
                        verdicts="summary.json+summary_full.json",
                    )
                ],
            )


class FastTenSecondConfigTests(unittest.TestCase):
    """RP-BIT* against SEM-RRT* only on Kaggle: the two arms
    of the 20 s held-out unchanged, 10 s cap, fresh seeds."""

    ARMS = ["sem_native", "rpbit_fast_l33_w4000"]
    PATH = ROOT / "configs/rpbitstar_v1_fast_10s_kaggle.json"

    def setUp(self):
        self.config = protocol.load_config(self.PATH)

    def test_arms_budget_and_fresh_seeds(self):
        earlier = protocol.load_config(protocol.FAST_KAGGLE_CONFIG)
        self.assertEqual(
            self.config["methods"], {name: earlier["methods"][name] for name in self.ARMS}
        )

        for key in ("protocol_id", "schema_version", "safety", "execution"):
            self.assertEqual(self.config[key], earlier[key], key)

        # No contrast: the base and the C1 + C2 arm are not
        # run; the anytime checkpoints stop at the 10 s cap.
        analysis_10s = {
            key: value for key, value in earlier["analysis"].items() if key != "contrasts"
        }
        self.assertEqual(
            self.config["analysis"],
            dict(analysis_10s, checkpoints_s=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]),
        )

        phases = self.config["phases"]
        self.assertEqual(list(phases), ["smoke_fast_10s", "gate_fast_10s", "heldout_fast_10s"])
        for name, phase in phases.items():
            self.assertEqual(
                (phase["methods"], phase["primary_method"]),
                (self.ARMS, "rpbit_fast_l33_w4000"),
                name,
            )

        without = lambda phase: {key: value for key, value in phase.items() if key != "methods"}
        self.assertEqual(
            without(phases["smoke_fast_10s"]), without(earlier["phases"]["smoke_fast_kaggle"])
        )

        gate, held = phases["gate_fast_10s"], phases["heldout_fast_10s"]
        self.assertEqual(
            (gate["maps"], gate["map_seeds"], gate["planner_seeds"], gate["planning_budget_s"]),
            ("generate", [51001], [516001], 10.0),
        )
        self.assertEqual((held["maps"], held["planning_budget_s"]), ("generate", 10.0))

        fresh = set(held["map_seeds"]) | set(held["planner_seeds"])
        self.assertEqual(fresh, set(range(121001, 121011)) | set(range(1216001, 1216006)))
        self.assertEqual(
            [len(protocol.inventory(self.config, name)) for name in phases], [14, 10, 500]
        )

        for path in sorted((ROOT / "configs").glob("rpbitstar_v1*.json")):
            config = protocol.load_config(path)
            for name, phase in config["phases"].items():
                if (path, name) != (self.PATH, "heldout_fast_10s"):
                    self.assertFalse(
                        fresh & (set(phase["map_seeds"]) | set(phase["planner_seeds"])),
                        (path.name, name),
                    )

    def test_held_out_needs_the_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(SystemExit, "held-out requires"):
                runner.run(
                    Path(folder) / "out",
                    "heldout_fast_10s",
                    "missing",
                    "missing",
                    config_path=self.PATH,
                )

            self.assertFalse((Path(folder) / "out").exists())


class FastSemVerdictTests(unittest.TestCase):
    """tools/analyze_rp_bit_fast_sem.py: criteria 1, 2a and
    3 of the plan when only SEM-RRT* runs beside RP-BIT*."""

    ARMS = ("sem_native", "rpbit_fast_l33_w4000")

    def setUp(self):
        import analyze_rp_bit_fast_sem

        self.tool = analyze_rp_bit_fast_sem
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def verdict(self, sem, rpbit, *, unsafe=(), strict=True, checks=True, arms=ARMS):
        """Slot i: SEM-RRT* takes sem[i] s and RP-BIT* rpbit[i]
        s; RP-BIT* is unsafe in the slots of `unsafe`."""
        phase = Path(self.folder.name) / f"phase{len(list(Path(self.folder.name).iterdir()))}"
        phase.mkdir()
        config = protocol.load_config(FastTenSecondConfigTests.PATH)
        base = protocol.load_config(protocol.FAST_KAGGLE_CONFIG)["methods"]["rpbit_base_l33_m20"]
        config["methods"]["rpbit_base_l33_m20"] = base
        config["phases"] = dict(p=dict(config["phases"]["gate_fast_10s"], methods=list(arms)))

        primary = "rpbit_fast_l33_w4000"
        entries, fast, full = [], [], []
        for slot, (sem_time, rpbit_time) in enumerate(zip(sem, rpbit)):
            for method in arms:
                trial = f"m{slot}__s1__{method}"
                entries.append(
                    dict(
                        trial_id=trial,
                        map_id=f"m{slot}",
                        family="ridge_pass",
                        planner_seed=1,
                        method=method,
                    )
                )

                row = dict(
                    trial_id=trial,
                    success=not (method == primary and slot in unsafe),
                    solve_time_s=(
                        rpbit_time if method == primary else sem_time if method == arms[0] else 1.0
                    ),
                    preprocessing_s=0.1,
                    field_build_s=0.2,
                    final_j_sem=100.0,
                    termination_reason="CONVERGED_NO_IMPROVEMENT",
                    full_validation=False,
                )

                fast.append(row)
                if method == primary:
                    full.append(dict(row, full_validation=True))

        manifest = dict(
            protocol_id=protocol.PROTOCOL_ID,
            phase="p",
            config=config,
            entries=entries,
            config_sha256="c",
            binary_sha256="b",
        )

        (phase / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (phase / "summary.json").write_text(json.dumps(dict(rows=fast)), encoding="utf-8")
        if strict:
            (phase / "summary_full.json").write_text(json.dumps(dict(rows=full)), encoding="utf-8")
        report = dict(
            sources=analysis.load([phase])[3],
            complete=True,
            correctness_failures=0,
            criteria=[dict(method=primary, **{key: checks for key in self.tool.CHECKS})],
        )
        out = self.tool.build(phase, report)

        return {key: value["pass"] for key, value in out["criteria"].items()}, out

    def test_three_criteria_with_the_registered_thresholds(self):
        passed, out = self.verdict([5.0] * 10, [1.0] * 10)
        self.assertEqual(set(passed), {"1_correctness", "2a_ten_checks_vs_sem", "3_speed_vs_sem"})
        self.assertTrue(all(passed.values()) and out["all_pass"], passed)
        self.assertIn("2b_j30_vs_base", out["not_judged"])
        self.assertFalse(self.verdict([5.0] * 10, [1.000001] * 10)[0]["3_speed_vs_sem"])

        # ratio 5.1, 8/10 faster
        self.assertFalse(self.verdict([6.25] * 8 + [0.5] * 2, [1.0] * 10)[0]["3_speed_vs_sem"])

        # ratio 5, 9/10 faster
        self.assertTrue(self.verdict([5.5] * 9 + [0.5], [1.0] * 10)[0]["3_speed_vs_sem"])
        self.assertFalse(
            self.verdict([5.0] * 10, [1.0] * 10, checks=False)[0]["2a_ten_checks_vs_sem"]
        )
        self.assertFalse(self.verdict([5.0] * 10, [1.0] * 10, strict=False)[0]["1_correctness"])

        passed, out = self.verdict([5.0] * 10, [1.0] * 10, unsafe=(3,))
        self.assertEqual(
            (passed["1_correctness"], out["criteria"]["3_speed_vs_sem"]["pairs"]), (True, 9)
        )

        speed = out["methods"]["rpbit_fast_l33_w4000"]["speed_vs_sem"]
        self.assertAlmostEqual(speed["with_before_solve"]["ratio_of_means"], 5.3 / 1.3)
        text = self.tool.markdown(out)
        self.assertIn("Cả ba:", text)
        self.assertIn("không chấm vì pha này không chạy RP-BIT* base", text)

    def test_only_sem_and_fast(self):
        with self.assertRaisesRegex(
            ValueError, "exactly SEM-RRT\\* and an rp_bit_fast primary arm"
        ):
            self.verdict(
                [5.0] * 10,
                [1.0] * 10,
                arms=("sem_native", "rpbit_base_l33_m20", "rpbit_fast_l33_w4000"),
            )


class FastAblationConfigTests(unittest.TestCase):
    """RP-BIT* ablation on Kaggle: the 2^4 factorial of C1-C4 beside
    SEM-RRT*, 20 s cap, fresh seeds; the base only in the gate."""

    PATH = ROOT / "configs/rpbitstar_v1_fast_ablation_kaggle.json"

    def setUp(self):
        self.config = protocol.load_config(self.PATH)

    def test_factorial_cells(self):
        import analyze_rp_bit_fast_ablation as tool

        earlier = protocol.load_config(protocol.FAST_KAGGLE_CONFIG)["methods"]
        methods = self.config["methods"]
        cell = tool.cells(methods)
        primary = earlier["rpbit_fast_l33_w4000"]
        self.assertEqual(
            (cell[tool.FULL], methods[cell[tool.FULL]]), ("rpbit_fast_l33_w4000", primary)
        )
        self.assertEqual(methods[cell[1, 1, 0, 0]], earlier["rpbit_fast_l33_w4000_eager"])

        for bits, name in cell.items():
            spec = methods[name]
            self.assertEqual(
                spec,
                dict(
                    primary,
                    batch_min=500 if bits[0] else 200,
                    batch_growth=bool(bits[0]),
                    fast_validity=bool(bits[1]),
                    lazy_refine=bool(bits[2]),
                    seed=bool(bits[3]),
                ),
                name,
            )

        # Cell 0000 is the base batch window: 20 batches of 200 samples, every switch off.
        self.assertEqual(4000, methods[cell[tool.NONE]]["window_samples"])
        self.assertEqual(
            200 * earlier["rpbit_base_l33_m20"]["stop_batches"],
            methods[cell[tool.NONE]]["window_samples"],
        )

        for name in ("sem_native", "rpbit_base_l33_m20"):
            self.assertEqual(methods[name], earlier[name])
        self.assertEqual(set(methods), {"sem_native", "rpbit_base_l33_m20", *cell.values()})

    def test_phases_budget_and_fresh_seeds(self):
        earlier = protocol.load_config(protocol.FAST_KAGGLE_CONFIG)
        for key in ("protocol_id", "schema_version", "safety", "execution"):
            self.assertEqual(self.config[key], earlier[key], key)
        self.assertEqual(
            self.config["analysis"],
            {k: v for k, v in earlier["analysis"].items() if k != "contrasts"},
        )

        phases = self.config["phases"]
        self.assertEqual(list(phases), ["smoke_fast_abl", "gate_fast_abl", "heldout_fast_abl"])
        arms = [name for name in self.config["methods"] if name != "rpbit_base_l33_m20"]
        self.assertEqual(phases["smoke_fast_abl"]["methods"], arms)
        self.assertEqual(phases["heldout_fast_abl"]["methods"], arms)
        self.assertEqual(
            phases["gate_fast_abl"]["methods"], ["sem_native", "rpbit_base_l33_m20", *arms[1:]]
        )
        self.assertEqual(
            {phase["primary_method"] for phase in phases.values()}, {"rpbit_fast_l33_w4000"}
        )

        without = lambda phase: {key: value for key, value in phase.items() if key != "methods"}
        self.assertEqual(
            without(phases["smoke_fast_abl"]), without(earlier["phases"]["smoke_fast_kaggle"])
        )
        self.assertEqual(
            without(phases["gate_fast_abl"]), without(earlier["phases"]["gate_fast_kaggle"])
        )

        held = phases["heldout_fast_abl"]
        self.assertEqual((held["maps"], held["planning_budget_s"]), ("generate", 20.0))
        fresh = set(held["map_seeds"]) | set(held["planner_seeds"])
        self.assertEqual(fresh, set(range(131001, 131011)) | set(range(1316001, 1316004)))
        self.assertEqual(
            [len(protocol.inventory(self.config, name)) for name in phases], [119, 90, 2550]
        )

        for path in sorted((ROOT / "configs").glob("rpbitstar_v1*.json")):
            config = protocol.load_config(path)
            for name, phase in config["phases"].items():
                if (path, name) != (self.PATH, "heldout_fast_abl"):
                    self.assertFalse(
                        fresh & (set(phase["map_seeds"]) | set(phase["planner_seeds"])),
                        (path.name, name),
                    )

    def test_held_out_needs_the_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(SystemExit, "held-out requires"):
                runner.run(
                    Path(folder) / "out",
                    "heldout_fast_abl",
                    "missing",
                    "missing",
                    config_path=self.PATH,
                )

            self.assertFalse((Path(folder) / "out").exists())


class FastAblationAnalysisTests(unittest.TestCase):
    """tools/analyze_rp_bit_fast_ablation.py: factorial effects,
    Shapley shares and the final-path identity checks."""

    STEP = (-1.0, -0.3, -0.01, -0.05)  # seconds each mechanism removes on its own
    C1_C3 = 0.2  # C3 saves 0.2 s less once C1 is on

    def setUp(self):
        import analyze_rp_bit_fast_ablation

        self.tool = analyze_rp_bit_fast_ablation
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.config = protocol.load_config(FastAblationConfigTests.PATH)
        self.cell = self.tool.cells(self.config["methods"])

    def time(self, bits, slot):
        return (
            3.0
            + 0.1 * slot
            + sum(s * b for s, b in zip(self.STEP, bits))
            + self.C1_C3 * bits[0] * bits[2]
        )

    def phase(self, *, maps=4, seeds=2, change=None, with_base=False, drop=None):
        """Every slot follows the additive model above; C4
        raises J by 0.05%, nothing else changes the path."""
        phase = Path(self.folder.name) / f"phase{len(list(Path(self.folder.name).iterdir()))}"
        phase.mkdir()
        names = (
            ["sem_native"]
            + (["rpbit_base_l33_m20"] if with_base else [])
            + [self.cell[b] for b in self.tool.BITS]
        )
        names = [n for n in names if n != drop]
        config = copy.deepcopy(self.config)
        config["analysis"]["bootstrap_replicates"] = 2000
        config["phases"] = dict(p=dict(config["phases"]["gate_fast_abl"], methods=names))

        bits_of = {name: bits for bits, name in self.cell.items()}
        entries, rows = [], []
        for m in range(maps):
            for seed in range(1, seeds + 1):
                slot = m * seeds + seed
                for name in names:
                    trial = f"m{m}__s{seed}__{name}"
                    entries.append(
                        dict(
                            trial_id=trial,
                            map_id=f"m{m}",
                            family="ridge_pass" if m % 2 else "flat",
                            planner_seed=seed,
                            method=name,
                        )
                    )

                    bits = bits_of.get(name, self.tool.NONE)
                    row = dict(
                        trial_id=trial,
                        success=True,
                        solve_time_s=10.0 if name == "sem_native" else self.time(bits, slot),
                        final_j_sem=100.0 * (1 + 5e-4 * bits[3]),
                        final_cost_terrain_m=30.0,
                        final_length_xy_m=29.0,
                        final_pri=1.0,
                        final_vertex_count=9,
                        final_sharp_turn_count=0,
                        first_safe_s=0.1,
                        checkpoints={},
                        termination_reason="CONVERGED_NO_IMPROVEMENT",
                        full_validation=True,
                    )

                    if change:
                        row.update(change.get(trial, {}))
                    rows.append(row)

        manifest = dict(
            protocol_id=protocol.PROTOCOL_ID,
            phase="p",
            config=config,
            entries=entries,
            config_sha256="c",
            binary_sha256="b",
        )

        (phase / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (phase / "summary.json").write_text(json.dumps(dict(rows=rows)), encoding="utf-8")
        return phase

    def build(self, phase):
        report = dict(
            sources=analysis.load([phase])[3], complete=True, correctness_failures=0, criteria=[]
        )
        return self.tool.build(phase, report)

    def test_effects_shapley_and_reading(self):
        out = self.build(self.phase())
        est = out["estimates"]
        expected_main = dict(C1=-1.0 + self.C1_C3 / 2, C2=-0.3, C3=-0.01 + self.C1_C3 / 2, C4=-0.05)
        for name, value in expected_main.items():
            self.assertAlmostEqual(est["time.main_" + name]["estimate"], value)

            # The interaction is split evenly between C1 and C3 in the Shapley shares.
            self.assertAlmostEqual(est["time.shapley_" + name]["estimate"], value)

        self.assertAlmostEqual(est["time.interaction_C1xC3"]["estimate"], self.C1_C3)
        self.assertAlmostEqual(est["time.interaction_C1xC2"]["estimate"], 0.0)
        self.assertAlmostEqual(
            sum(est["time.shapley_" + f]["estimate"] for f in self.tool.FACTORS),
            est["time.total"]["estimate"],
        )
        self.assertAlmostEqual(est["time.remove_C1"]["estimate"], 1.0 - self.C1_C3)
        self.assertAlmostEqual(est["time.add_C3"]["estimate"], -0.01)
        self.assertAlmostEqual(est["j_rel.main_C4"]["estimate"], 5e-4)
        self.assertAlmostEqual(est["j_rel.main_C2"]["estimate"], 0.0)
        self.assertEqual(out["reading"]["C3"], dict(reduces_time=False, costs_no_quality=True))
        self.assertEqual(out["reading"]["C1"], dict(reduces_time=True, costs_no_quality=True))
        self.assertEqual(
            (out["usable_slots"], out["cells"]["1111"]["vs_sem"]["faster_pairs"]), (8, 8)
        )
        self.assertEqual(out["identity"]["c2_pairs"], dict(checked=64, skipped=0, differing=[]))
        self.assertNotIn("cell_0000_vs_base", out["identity"])

        text = self.tool.markdown(out)
        self.assertIn("| C3 × C4 |", text)
        self.assertIn("| 0000 |", text)

    def test_identity_checks(self):
        cell = self.cell
        change = {
            f"m0__s1__{cell[1, 1, 0, 1]}": dict(final_length_xy_m=29.5),
            f"m1__s2__{cell[0, 1, 1, 0]}": dict(termination_reason="TIME_BUDGET"),
            "m2__s1__rpbit_base_l33_m20": dict(final_pri=1.5),
        }
        checks = self.tool.identity_checks(self.phase(change=change, with_base=True))
        self.assertEqual(
            checks["c2_pairs"]["differing"], [f"m0__s1: {cell[1, 0, 0, 1]} vs {cell[1, 1, 0, 1]}"]
        )
        self.assertEqual((checks["c2_pairs"]["checked"], checks["c2_pairs"]["skipped"]), (63, 1))
        self.assertEqual(
            checks["cell_0000_vs_base"]["differing"],
            [f"m2__s1: {cell[0, 0, 0, 0]} vs rpbit_base_l33_m20"],
        )
        self.assertEqual(checks["basis"], "verdict final-path fields")

    def test_refuses_anything_but_the_factorial(self):
        with self.assertRaisesRegex(ValueError, "all 16 cells"):
            self.build(self.phase(drop="rpbit_abl_0110"))
        changed = copy.deepcopy(self.config["methods"])
        changed["rpbit_abl_1000"]["batch_min"] = 200
        with self.assertRaisesRegex(ValueError, "not the registered RP-BIT\\* factorial"):
            self.tool.cells(changed)


class FastPutnConfigTests(unittest.TestCase):
    """RP-BIT* against SEM-RRT* and PUTN on Kaggle: arms of
    the earlier held-outs unchanged, 20 s cap, fresh seeds."""

    PRIMARY = "rpbit_fast_l33_w4000"
    ARMS = ["sem_native", PRIMARY, "putn_slope35", "putn_source"]
    PATH = ROOT / "configs/rpbitstar_v1_fast_putn_kaggle.json"

    def setUp(self):
        self.config = protocol.load_config(self.PATH)

    def test_arms_budget_and_fresh_seeds(self):
        rpbit = protocol.load_config(protocol.FAST_KAGGLE_CONFIG)
        putn = protocol.load_config(protocol.PUTN_KAGGLE_CONFIG)
        self.assertEqual(
            self.config["methods"],
            {
                name: (rpbit if name in rpbit["methods"] else putn)["methods"][name]
                for name in self.ARMS
            },
        )
        self.assertEqual(rpbit["methods"]["sem_native"], putn["methods"]["sem_native"])

        for key in ("protocol_id", "schema_version", "safety", "execution"):
            self.assertEqual(self.config[key], rpbit[key], key)
        contrasts = [
            [self.PRIMARY, "putn_slope35"],
            [self.PRIMARY, "putn_source"],
            ["putn_slope35", "putn_source"],
        ]
        self.assertEqual(self.config["analysis"], dict(rpbit["analysis"], contrasts=contrasts))

        phases = self.config["phases"]
        self.assertEqual(list(phases), ["smoke_fast_putn", "gate_fast_putn", "heldout_fast_putn"])
        for name, phase in phases.items():
            self.assertEqual(
                (phase["methods"], phase["primary_method"]), (self.ARMS, self.PRIMARY), name
            )

        without = lambda phase: {key: value for key, value in phase.items() if key != "methods"}
        self.assertEqual(
            without(phases["smoke_fast_putn"]), without(rpbit["phases"]["smoke_fast_kaggle"])
        )

        gate, held = phases["gate_fast_putn"], phases["heldout_fast_putn"]
        self.assertEqual(
            (gate["maps"], gate["map_seeds"], gate["planner_seeds"], gate["planning_budget_s"]),
            ("generate", [51001], [516001], 20.0),
        )
        self.assertEqual((held["maps"], held["planning_budget_s"]), ("generate", 20.0))

        fresh = set(held["map_seeds"]) | set(held["planner_seeds"])
        self.assertEqual(fresh, set(range(141001, 141011)) | set(range(1416001, 1416006)))
        self.assertEqual(
            [len(protocol.inventory(self.config, name)) for name in phases], [28, 20, 1000]
        )

        for path in sorted((ROOT / "configs").glob("rpbitstar_v1*.json")):
            config = protocol.load_config(path)
            for name, phase in config["phases"].items():
                if (path, name) != (self.PATH, "heldout_fast_putn"):
                    self.assertFalse(
                        fresh & (set(phase["map_seeds"]) | set(phase["planner_seeds"])),
                        (path.name, name),
                    )

    def test_held_out_needs_the_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(SystemExit, "held-out requires"):
                runner.run(
                    Path(folder) / "out",
                    "heldout_fast_putn",
                    "missing",
                    "missing",
                    config_path=self.PATH,
                )

            self.assertFalse((Path(folder) / "out").exists())


class FastPutnVerdictTests(unittest.TestCase):
    """tools/analyze_rp_bit_fast_putn.py: criteria 1, 2a and 3
    against SEM-RRT*, the ten checks against each PUTN arm."""

    PRIMARY = FastPutnConfigTests.PRIMARY
    PUTN = ("putn_slope35", "putn_source")

    def setUp(self):
        import analyze_rp_bit_fast_putn

        self.tool = analyze_rp_bit_fast_putn
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def verdict(
        self, sem, rpbit, *, putn_unsafe=(), strict=True, checks=True, arms=None, contrasts=PUTN
    ):
        """Slot i: SEM-RRT* takes sem[i] s, RP-BIT* rpbit[i] s and PUTN
        20 s; putn_source is unsafe in the slots of putn_unsafe."""
        arms = arms or ("sem_native", self.PRIMARY, *self.PUTN)
        phase = Path(self.folder.name) / f"phase{len(list(Path(self.folder.name).iterdir()))}"
        phase.mkdir()
        config = protocol.load_config(FastPutnConfigTests.PATH)
        base = protocol.load_config(protocol.FAST_KAGGLE_CONFIG)["methods"]["rpbit_base_l33_m20"]
        config["methods"]["rpbit_base_l33_m20"] = base
        config["phases"] = dict(p=dict(config["phases"]["gate_fast_putn"], methods=list(arms)))

        entries, fast, full = [], [], []
        for slot, (sem_time, rpbit_time) in enumerate(zip(sem, rpbit)):
            for method in arms:
                trial = f"m{slot}__s1__{method}"
                entries.append(
                    dict(
                        trial_id=trial,
                        map_id=f"m{slot}",
                        family="ridge_pass" if slot % 2 else "narrow_passage",
                        planner_seed=1,
                        method=method,
                    )
                )

                row = dict(
                    trial_id=trial,
                    success=not (method == "putn_source" and slot in putn_unsafe),
                    solve_time_s={"sem_native": sem_time, self.PRIMARY: rpbit_time}.get(
                        method, 20.0
                    ),
                    preprocessing_s=0.1,
                    field_build_s=0.2,
                    final_j_sem=100.0,
                    full_validation=False,
                    termination_reason=(
                        "TIME_BUDGET" if method.startswith("putn") else "CONVERGED_NO_IMPROVEMENT"
                    ),
                )

                fast.append(row)
                if method == self.PRIMARY:
                    full.append(dict(row, full_validation=True))

        manifest = dict(
            protocol_id=protocol.PROTOCOL_ID,
            phase="p",
            config=config,
            entries=entries,
            config_sha256="c",
            binary_sha256="b",
        )

        (phase / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (phase / "summary.json").write_text(json.dumps(dict(rows=fast)), encoding="utf-8")
        if strict:
            (phase / "summary_full.json").write_text(json.dumps(dict(rows=full)), encoding="utf-8")

        pooled = dict(
            scope="all",
            safe_pairs=len(sem) - len(putn_unsafe),
            metrics=dict(
                apl=dict(relative_pooled=0.05, relative_bootstrap=dict(upper95_one_sided=0.08)),
                pri=dict(relative_pooled=-0.4, relative_bootstrap=dict(upper95_one_sided=-0.35)),
                j_sem=dict(
                    mean_difference=-50.0, difference_bootstrap=dict(upper95_one_sided=-45.0)
                ),
                time=dict(
                    mean_difference=-19.0, difference_bootstrap=dict(upper95_one_sided=-18.5)
                ),
            ),
        )

        ten = {key: key not in ("apl_noninferior", "apl_target_lower") for key in self.tool.CHECKS}
        report = dict(
            sources=analysis.load([phase])[3],
            complete=True,
            correctness_failures=0,
            criteria=[dict(method=self.PRIMARY, **{key: checks for key in self.tool.CHECKS})],
            contrasts=[
                dict(
                    method=self.PRIMARY,
                    baseline=name,
                    criteria=dict(ten, method=self.PRIMARY),
                    comparisons=[pooled, dict(pooled, scope="ridge_pass")],
                )
                for name in contrasts
            ],
        )

        out = self.tool.build(phase, report)
        return {key: value["pass"] for key, value in out["criteria"].items()}, out

    def test_sem_criteria_with_the_registered_thresholds(self):
        passed, out = self.verdict([5.0] * 10, [1.0] * 10)
        self.assertEqual(set(passed), {"1_correctness", "2a_ten_checks_vs_sem", "3_speed_vs_sem"})
        self.assertTrue(all(passed.values()) and out["all_pass"], passed)
        self.assertIn("2b_j30_vs_base", out["not_judged"])
        self.assertFalse(self.verdict([5.0] * 10, [1.000001] * 10)[0]["3_speed_vs_sem"])

        # ratio 5, 9/10 faster
        self.assertTrue(self.verdict([5.5] * 9 + [0.5], [1.0] * 10)[0]["3_speed_vs_sem"])
        self.assertFalse(
            self.verdict([5.0] * 10, [1.0] * 10, checks=False)[0]["2a_ten_checks_vs_sem"]
        )
        self.assertFalse(self.verdict([5.0] * 10, [1.0] * 10, strict=False)[0]["1_correctness"])

    def test_ten_checks_against_each_putn_arm_are_reported_not_judged(self):
        passed, out = self.verdict([5.0] * 10, [1.0] * 10, putn_unsafe=(2, 3))

        # PUTN failures and failed PUTN checks do not enter the RP-BIT* verdict
        self.assertTrue(out["all_pass"])
        self.assertEqual(set(out["vs_putn"]), set(self.PUTN))
        source = out["vs_putn"]["putn_source"]
        self.assertEqual(
            (source["passed"], source["safe_pairs"], source["apl_relative_upper95"]), (8, 8, 0.08)
        )

        self.assertEqual(
            (
                source["speed"]["pairs"],
                source["speed"]["ratio_of_means"],
                source["speed"]["faster_pairs"],
            ),
            (8, 20.0, 8),
        )

        methods = out["methods"]
        self.assertEqual(
            (methods["putn_source"]["success"], methods["putn_slope35"]["success"]), (8, 10)
        )
        self.assertEqual(
            methods["putn_source"]["success_by_family"], {"narrow_passage": 4, "ridge_pass": 4}
        )
        self.assertEqual(methods["putn_slope35"]["terminations"], {"TIME_BUDGET": 10})

        text = self.tool.markdown(out)
        for line in (
            "Cả ba: đạt",
            "so với PUTN",
            "| `putn_source` | 8/10 | 8 | +5.00% [+8.00%]",
            "8/10 | apl_noninferior, " "apl_target_lower |",
            "## Lượt an toàn theo họ bản đồ",
            "| ridge_pass | 5 | 5 | 5 | 4 |",
        ):
            self.assertIn(line, text)

    def test_refuses_other_arms_or_a_missing_contrast(self):
        with self.assertRaisesRegex(
            ValueError, "exactly SEM-RRT\\*, an rp_bit_fast primary arm and PUTN arms"
        ):
            self.verdict([5.0] * 4, [1.0] * 4, arms=("sem_native", self.PRIMARY))

        with self.assertRaisesRegex(
            ValueError, "exactly SEM-RRT\\*, an rp_bit_fast primary arm and PUTN arms"
        ):
            self.verdict(
                [5.0] * 4,
                [1.0] * 4,
                arms=("sem_native", "rpbit_base_l33_m20", self.PRIMARY, "putn_source"),
            )

        with self.assertRaisesRegex(
            ValueError, "no registered contrast rpbit_fast_l33_w4000 - putn_source"
        ):
            self.verdict([5.0] * 4, [1.0] * 4, contrasts=("putn_slope35",))


class LatticeConfigTests(unittest.TestCase):
    """Lattice + rpRefine baseline beside RP-BIT* and SEM-RRT*:
    dev on seen maps, Kaggle held-out on fresh seeds."""

    PRIMARY = "rpbit_fast_l33_w4000"
    ARMS = ["sem_native", PRIMARY, "lattice_c4_l33", "lattice_safe_l33"]
    DEV = ROOT / "configs/rpbitstar_v1_lattice_dev.json"
    KAGGLE = ROOT / "configs/rpbitstar_v1_lattice_kaggle.json"

    def setUp(self):
        self.dev, self.kaggle = protocol.load_config(self.DEV), protocol.load_config(self.KAGGLE)
        self.rpbit = protocol.load_config(protocol.FAST_KAGGLE_CONFIG)

    def test_arms_and_phases(self):
        contrasts = [
            [self.PRIMARY, "lattice_c4_l33"],
            [self.PRIMARY, "lattice_safe_l33"],
            ["lattice_safe_l33", "lattice_c4_l33"],
        ]

        for config in (self.dev, self.kaggle):
            methods = config["methods"]
            self.assertEqual(list(methods), self.ARMS)
            for name in ("sem_native", self.PRIMARY):
                self.assertEqual(methods[name], self.rpbit["methods"][name], name)

            # Same lambda as RP-BIT*; the two variants differ only in the step check.
            self.assertEqual(
                methods["lattice_c4_l33"],
                dict(
                    kind=protocol.LATTICE,
                    variant="c4",
                    **{"lambda": methods[self.PRIMARY]["lambda"]},
                ),
            )

            self.assertEqual(
                methods["lattice_safe_l33"], dict(methods["lattice_c4_l33"], variant="safe")
            )
            self.assertEqual(config["analysis"], dict(self.rpbit["analysis"], contrasts=contrasts))

            for name, phase in config["phases"].items():
                self.assertEqual(
                    (phase["methods"], phase["primary_method"]), (self.ARMS, self.PRIMARY), name
                )

        self.assertEqual(self.kaggle["execution"], self.rpbit["execution"])
        dev = self.dev["phases"]["dev_lattice"]
        self.assertEqual(
            (dev["maps"], dev["map_seeds"], dev["planner_seeds"], dev["planning_budget_s"]),
            ("dev", [41001, 41002, 41003], list(range(416001, 416006)), 20.0),
        )
        self.assertEqual(
            [len(protocol.inventory(self.dev, name)) for name in self.dev["phases"]], [28, 300]
        )

        phases = self.kaggle["phases"]
        self.assertEqual(list(phases), ["smoke_lattice", "gate_lattice", "heldout_lattice"])
        without = lambda phase: {key: value for key, value in phase.items() if key != "methods"}
        self.assertEqual(
            without(phases["smoke_lattice"]), without(self.rpbit["phases"]["smoke_fast_kaggle"])
        )
        self.assertEqual(
            without(phases["gate_lattice"]), without(self.rpbit["phases"]["gate_fast_kaggle"])
        )

        held = phases["heldout_lattice"]
        self.assertEqual((held["maps"], held["planning_budget_s"]), ("generate", 20.0))
        fresh = set(held["map_seeds"]) | set(held["planner_seeds"])
        self.assertEqual(fresh, set(range(151001, 151011)) | set(range(1516001, 1516006)))
        self.assertEqual(
            [len(protocol.inventory(self.kaggle, name)) for name in phases], [28, 20, 1000]
        )

        for path in sorted((ROOT / "configs").glob("rpbitstar_v1*.json")):
            config = protocol.load_config(path)
            for name, phase in config["phases"].items():
                if (path, name) != (self.KAGGLE, "heldout_lattice"):
                    self.assertFalse(
                        fresh & (set(phase["map_seeds"]) | set(phase["planner_seeds"])),
                        (path.name, name),
                    )

    def test_requests_carry_no_bitstar_keys(self):
        info = dict(
            map_path=str(ROOT / "tests/fixtures/map.t25d"),
            cloud_path=str(ROOT / "tests/fixtures/cloud.npy"),
            cloud_sha256="cloud",
            map_sha256="map",
            start=[2.0, 10.0],
            goal=[18.0, 10.0],
        )

        arguments = dict(
            field_path=ROOT / "tests/fixtures/planner_field.txt",
            bridge=ROOT / "tests/fixtures/libbridge.dll",
            field_metadata=dict(
                field_sha256="field", cloud_sha256="cloud", builder_source_sha256="builder"
            ),
        )

        entries = {
            entry["method"]: entry for entry in protocol.inventory(self.kaggle, "gate_lattice")[:4]
        }
        rpbit = protocol.request_for(entries[self.PRIMARY], info, self.kaggle, **arguments)
        for variant in ("c4", "safe"):
            name = f"lattice_{variant}_l33"
            request = protocol.request_for(entries[name], info, self.kaggle, **arguments)

            # Exactly the fields the lattice worker accepts (apps/RpLatticeWorker.inc).
            self.assertEqual(
                set(request),
                {
                    "planner_id",
                    "variant_id",
                    "planner_seed",
                    "objective_type",
                    "sem_exposure",
                    "map_path",
                    "start",
                    "goal",
                    "planning_budget_s",
                    "collision_index",
                    "cloud_phase_handshake",
                    "safe_length",
                    "rp_lattice",
                },
            )

            self.assertEqual(
                (request["planner_id"], request["variant_id"], request["rp_lattice"]),
                ("rp_lattice", name, {"variant": variant}),
            )

            for key in (
                "map_path",
                "start",
                "goal",
                "planning_budget_s",
                "safe_length",
                "sem_exposure",
                "planner_seed",
                "objective_type",
            ):
                self.assertEqual(request[key], rpbit[key], key)

    def test_invalid_lattice_methods(self):
        for change in (
            dict(variant="fast"),
            dict(variant=None),
            {"lambda": 33},
            {"lambda": -1.0},
            dict(seed=True),
        ):
            config = copy.deepcopy(self.dev)
            method = {
                k: v
                for k, v in dict(config["methods"]["lattice_c4_l33"], **change).items()
                if v is not None
            }
            config["methods"]["lattice_c4_l33"] = method

            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "config.json"
                path.write_text(json.dumps(config), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "invalid lattice method"):
                    protocol.load_config(path)

    def test_runner_sends_lattice_to_the_cpp_worker_with_the_binary_field(self):
        import rp_bit_fast_field

        seen, exchange = {}, {}

        def collect(task, *, request_builder, is_native, field_exchange):
            for name in task["config"]["methods"]:
                seen[name] = is_native(dict(method=name))
                exchange[name] = field_exchange(dict(method=name))

        with mock.patch.object(runner, "collect_trial", collect):
            runner._collect(dict(config=self.kaggle))
        self.assertEqual(seen, {name: name == protocol.NATIVE for name in self.ARMS})

        binary = (rp_bit_fast_field.FILE_NAME, rp_bit_fast_field.build_field_file)
        self.assertEqual(
            exchange, {name: None if name == protocol.NATIVE else binary for name in self.ARMS}
        )

    def test_held_out_needs_the_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(SystemExit, "held-out requires"):
                runner.run(
                    Path(folder) / "out",
                    "heldout_lattice",
                    "missing",
                    "missing",
                    config_path=self.KAGGLE,
                )

            self.assertFalse((Path(folder) / "out").exists())


class ValidationLatticeTests(unittest.TestCase):
    """A lattice trial ran the registered variant and
    published at most one path, consistent with its status."""

    def verdict(self, request_update=None, worker_update=None, events=1, variant="safe"):
        import rp_bit_validation as validation

        config = dict(
            methods={"lattice": dict(kind=protocol.LATTICE, variant=variant, **{"lambda": 33.0})},
            analysis=dict(sem_equivalent_lambda=30.0, checkpoints_s=[1.0]),
        )
        entry = dict(trial_id="m__s1__lattice", method="lattice")

        request = dict(
            dict(
                planning_budget_s=5.0,
                start=[0.0, 0.0],
                goal=[1.0, 1.0],
                rp_lattice=dict(variant=variant),
            ),
            **(request_update or {}),
        )

        worker = dict(
            planner_status="EXACT_SOLUTION" if events else "NO_SOLUTION",
            lattice_status="published" if events else "lattice_unsafe",
            requested_rp_lattice=dict(variant=variant),
            effective_rp_lattice=dict(
                variant=variant, expansion_limit=60000 if variant == "c4" else 160000
            ),
            effective_policy=dict(planner_class="rp_lattice_" + variant),
            lattice_step_checks=0 if variant == "c4" else 900,
        )

        worker.update(worker_update or {})
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            for name, body in (
                ("execution.json", dict(status="COMPLETED")),
                ("request.json", request),
                ("worker.json", worker),
            ):
                (directory / name).write_text(json.dumps(body), encoding="utf-8")

            lines = [
                dict(
                    event_type="improvement",
                    snapshot_id=f"snapshot_{i}",
                    elapsed_s=0.2,
                    objective_value=10.0,
                    event_origin="rp_lattice_refined",
                )
                for i in range(events)
            ]

            (directory / "progress.jsonl").write_text(
                "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8"
            )

            with mock.patch.object(
                validation, "score_path", lambda *args: dict(safe=True)
            ), mock.patch.object(validation, "_csv_path", lambda path: []):
                return validation.validate_trial(
                    directory, entry, {}, config, oracle=None, field=None
                )["correctness_errors"]

    def test_variant_and_publication(self):
        self.assertEqual(self.verdict(), [])
        self.assertEqual(self.verdict(variant="c4"), [])

        # no safe lattice path is a result, not an error
        self.assertEqual(self.verdict(events=0), [])
        self.assertEqual(
            self.verdict(worker_update=dict(requested_rp_lattice=dict(variant="c4"))),
            ["requested_rp_lattice_mismatch"],
        )

        mismatch = ["effective_rp_lattice_mismatch"]
        self.assertEqual(
            self.verdict(worker_update=dict(effective_rp_lattice=dict(variant="c4"))), mismatch
        )
        self.assertEqual(
            self.verdict(worker_update=dict(effective_policy=dict(planner_class="rp_lattice_c4"))),
            mismatch,
        )
        self.assertEqual(
            self.verdict(
                variant="c4",
                worker_update=dict(effective_rp_lattice=dict(variant="c4", expansion_limit=1)),
            ),
            mismatch,
        )

        inconsistent = ["rp_lattice_publication_inconsistent"]
        self.assertEqual(self.verdict(events=2), inconsistent)
        self.assertEqual(
            self.verdict(worker_update=dict(lattice_status="lattice_unsafe")), inconsistent
        )
        self.assertEqual(
            self.verdict(events=0, worker_update=dict(lattice_status="published")), inconsistent
        )
        self.assertEqual(
            self.verdict(worker_update=dict(lattice_status="improvised")), inconsistent
        )
        self.assertEqual(
            self.verdict(variant="c4", worker_update=dict(lattice_step_checks=3)), inconsistent
        )


class LatticeVerdictTests(unittest.TestCase):
    """tools/analyze_rp_bit_lattice.py: the registered A
    / B / C reading and the paper framing it implies."""

    PRIMARY, C4, SAFE = LatticeConfigTests.PRIMARY, "lattice_c4_l33", "lattice_safe_l33"

    def setUp(self):
        import analyze_rp_bit_lattice

        self.tool = analyze_rp_bit_lattice
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def verdict(
        self,
        *,
        safe_j=1.0005,
        safe_time=0.2,
        safe_fail=(),
        c4_fail=(),
        maps=10,
        strict=True,
        arms=None,
    ):
        """Map i, one planner seed: RP-BIT* J = 100, 0.8 s; the lattice
        arms J = 100 * safe_j, safe_time s, failing on the listed maps."""
        arms = arms or ("sem_native", self.PRIMARY, self.C4, self.SAFE)
        phase = Path(self.folder.name) / f"phase{len(list(Path(self.folder.name).iterdir()))}"
        phase.mkdir()
        config = protocol.load_config(LatticeConfigTests.KAGGLE)
        config["phases"] = dict(p=dict(config["phases"]["gate_lattice"], methods=list(arms)))
        base = protocol.load_config(protocol.FAST_KAGGLE_CONFIG)["methods"]["rpbit_base_l33_m20"]
        config["methods"]["rpbit_base_l33_m20"] = base

        entries, fast, full = [], [], []
        for slot in range(maps):
            for method in arms:
                trial = f"m{slot}__s1__{method}"
                entries.append(
                    dict(
                        trial_id=trial,
                        map_id=f"m{slot}",
                        family="ridge_pass" if slot % 2 else "narrow_passage",
                        planner_seed=1,
                        method=method,
                    )
                )

                failed = (method == self.SAFE and slot in safe_fail) or (
                    method == self.C4 and slot in c4_fail
                )

                row = dict(
                    trial_id=trial,
                    success=not failed,
                    final_j_sem=100.0 * (safe_j if method.startswith("lattice") else 1.0),
                    solve_time_s={"sem_native": 4.0, self.PRIMARY: 0.8}.get(method, safe_time),
                    preprocessing_s=0.1,
                    field_build_s=0.2,
                    full_validation=False,
                    termination_reason="DONE",
                )

                fast.append(row)
                if method != "sem_native":
                    full.append(dict(row, full_validation=strict or method == self.PRIMARY))

        manifest = dict(
            protocol_id=protocol.PROTOCOL_ID,
            phase="p",
            config=config,
            entries=entries,
            config_sha256="c",
            binary_sha256="b",
        )

        (phase / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (phase / "summary.json").write_text(json.dumps(dict(rows=fast)), encoding="utf-8")
        (phase / "summary_full.json").write_text(json.dumps(dict(rows=full)), encoding="utf-8")

        report = dict(
            sources=analysis.load([phase])[3],
            complete=True,
            correctness_failures=0,
            criteria=[
                dict(method=name, **{key: True for key in self.tool.CHECKS})
                for name in arms
                if name != "sem_native"
            ],
        )

        return self.tool.build(phase, report)

    def test_outcomes_and_framing(self):
        out = self.verdict()
        self.assertTrue(out["criteria"]["1_correctness"]["pass"])
        safe = out["decision"][self.SAFE]
        self.assertEqual(
            (safe["outcome"], safe["lattice_faster"], out["paper_framing"]), ("B", True, "reframe")
        )
        self.assertAlmostEqual(safe["j30_relative"], 1 / 1.0005 - 1)
        self.assertEqual((safe["psr_difference"], safe["safe_pairs"]), (0.0, 10))

        # B, but the lattice is slower: the story stays, with the same-quality claim.
        self.assertEqual(
            self.verdict(safe_time=2.0)["paper_framing"], "keep_with_same_quality_faster_claim"
        )

        # RP-BIT* better by more than 0.1% of J with confidence: A.
        out = self.verdict(safe_j=1.01)
        self.assertEqual(
            (out["decision"][self.SAFE]["outcome"], out["paper_framing"]), ("A", "keep")
        )

        # The lattice fails on most maps: A by PSR.
        self.assertEqual(
            self.verdict(safe_fail=(0, 1, 2, 3, 4, 5))["decision"][self.SAFE]["outcome"], "A"
        )

        # One failing map out of ten: neither bound settles it, C.
        out = self.verdict(c4_fail=(3,))
        c4 = out["decision"][self.C4]
        self.assertEqual((c4["outcome"], c4["lattice_safe"], c4["psr_difference"]), ("C", 9, 0.1))
        self.assertEqual(c4["psr_difference_bootstrap"]["lower95_one_sided"], 0.0)
        self.assertEqual(out["paper_framing"], "reframe")  # the framing follows the safe arm only

        text = self.tool.markdown(out)
        for line in (
            "Hướng paper (theo nhánh `lattice_safe_l33`): **reframe**",
            "| `lattice_c4_l33` | 10/10 / 9/10 |",
            "**C** |",
        ):
            self.assertIn(line, text)

    def test_correctness_and_arm_set(self):
        self.assertFalse(self.verdict(strict=False)["criteria"]["1_correctness"]["pass"])
        with self.assertRaisesRegex(ValueError, "the c4 and safe lattice arms"):
            self.verdict(arms=("sem_native", self.PRIMARY, self.SAFE))

        with self.assertRaisesRegex(ValueError, "the c4 and safe lattice arms"):
            self.verdict(
                arms=("sem_native", "rpbit_base_l33_m20", self.PRIMARY, self.C4, self.SAFE)
            )


class OmplConfigTests(unittest.TestCase):
    """OMPL baselines on RP-BIT*'s J (raw and + rpRefine) and
    SEM-RRT* + rpRefine: dev on seen maps, Kaggle on fresh seeds."""

    PRIMARY = "rpbit_fast_l33_w4000"
    PLANNERS = dict(bit="bitstar", abit="abitstar", ait="aitstar", irrt="informed_rrtstar")
    RAW = [f"ompl_{short}_l33" for short in PLANNERS]
    REFINED = [name + "_refine" for name in RAW]
    ARMS = ["sem_native", "sem_refine_l33", PRIMARY, "lattice_safe_l33", *RAW, *REFINED]
    DEV = ROOT / "configs/rpbitstar_v1_ompl_dev.json"
    KAGGLE = ROOT / "configs/rpbitstar_v1_ompl_kaggle.json"

    def setUp(self):
        self.dev, self.kaggle = protocol.load_config(self.DEV), protocol.load_config(self.KAGGLE)

    def test_arms_and_phases(self):
        factorial = protocol.load_config(protocol.FACTORIAL_DEV_CONFIG)
        for config, source in (
            (self.dev, LatticeConfigTests.DEV),
            (self.kaggle, LatticeConfigTests.KAGGLE),
        ):
            before, methods = protocol.load_config(source), config["methods"]
            self.assertEqual(list(methods), self.ARMS)

            # The anchors are the arms of the lattice run, unchanged;
            # SEM + rpRefine is the arm of the factorial dev.
            for name in ("sem_native", self.PRIMARY, "lattice_safe_l33"):
                self.assertEqual(methods[name], before["methods"][name], name)
            self.assertEqual(methods["sem_refine_l33"], factorial["methods"]["sem_refine"])

            # Same lambda and window as RP-BIT*; raw and refined
            # arms of a planner differ only in `refine`.
            rp = methods[self.PRIMARY]
            for short, planner in self.PLANNERS.items():
                raw = dict(
                    kind=protocol.OMPL,
                    planner=planner,
                    refine=False,
                    window_samples=rp["window_samples"],
                    **{"lambda": rp["lambda"]},
                )
                self.assertEqual(methods[f"ompl_{short}_l33"], raw)
                self.assertEqual(methods[f"ompl_{short}_l33_refine"], dict(raw, refine=True))

            judged = [*self.RAW, *self.REFINED, "sem_refine_l33", "lattice_safe_l33"]
            self.assertEqual(
                config["analysis"],
                dict(before["analysis"], contrasts=[[self.PRIMARY, name] for name in judged]),
            )
            self.assertEqual(config["execution"], before["execution"])

            for name, phase in config["phases"].items():
                self.assertEqual(
                    (phase["methods"], phase["primary_method"]), (self.ARMS, self.PRIMARY), name
                )

        dev = self.dev["phases"]["dev_ompl"]
        self.assertEqual(
            (dev["maps"], dev["map_seeds"], dev["planner_seeds"], dev["planning_budget_s"]),
            ("dev", [41001, 41002, 41003], list(range(416001, 416006)), 20.0),
        )
        self.assertEqual(
            [len(protocol.inventory(self.dev, name)) for name in self.dev["phases"]], [84, 900]
        )

        phases = self.kaggle["phases"]
        lattice = protocol.load_config(LatticeConfigTests.KAGGLE)["phases"]
        self.assertEqual(list(phases), ["smoke_ompl", "gate_ompl", "heldout_ompl"])

        without = lambda phase: {key: value for key, value in phase.items() if key != "methods"}
        self.assertEqual(without(phases["smoke_ompl"]), without(lattice["smoke_lattice"]))
        self.assertEqual(without(phases["gate_ompl"]), without(lattice["gate_lattice"]))

        held = phases["heldout_ompl"]
        self.assertEqual((held["maps"], held["planning_budget_s"]), ("generate", 20.0))
        fresh = set(held["map_seeds"]) | set(held["planner_seeds"])
        self.assertEqual(fresh, set(range(161001, 161011)) | set(range(1616001, 1616004)))
        self.assertEqual(
            [len(protocol.inventory(self.kaggle, name)) for name in phases], [84, 60, 1800]
        )

        for path in sorted((ROOT / "configs").glob("rpbitstar_v1*.json")):
            config = protocol.load_config(path)
            for name, phase in config["phases"].items():
                if (path, name) != (self.KAGGLE, "heldout_ompl"):
                    self.assertFalse(
                        fresh & (set(phase["map_seeds"]) | set(phase["planner_seeds"])),
                        (path.name, name),
                    )

    def test_sem_refine_follows_its_source(self):
        entries = protocol.inventory(self.kaggle, "heldout_ompl")
        base = [name for name in self.ARMS if name != "sem_refine_l33"]
        for block in range(150):
            order = [entry["method"] for entry in entries if entry["block_index"] == block]
            offset = block % len(base)
            self.assertEqual(
                [name for name in order if name != "sem_refine_l33"], base[offset:] + base[:offset]
            )
            self.assertEqual(order[order.index("sem_refine_l33") - 1], protocol.NATIVE)

    def test_requests_carry_exactly_the_worker_fields(self):
        info = dict(
            map_path=str(ROOT / "tests/fixtures/map.t25d"),
            cloud_path=str(ROOT / "tests/fixtures/cloud.npy"),
            cloud_sha256="cloud",
            map_sha256="map",
            start=[2.0, 10.0],
            goal=[18.0, 10.0],
        )

        arguments = dict(
            field_path=ROOT / "tests/fixtures/planner_field.txt",
            bridge=ROOT / "tests/fixtures/libbridge.dll",
            field_metadata=dict(
                field_sha256="field", cloud_sha256="cloud", builder_source_sha256="builder"
            ),
        )

        entries = {
            entry["method"]: entry for entry in protocol.inventory(self.kaggle, "gate_ompl")[:12]
        }
        rpbit = protocol.request_for(entries[self.PRIMARY], info, self.kaggle, **arguments)
        for name in (*self.RAW, *self.REFINED):
            request = protocol.request_for(entries[name], info, self.kaggle, **arguments)
            method = self.kaggle["methods"][name]

            # Exactly the fields the worker accepts (apps/RpOmplWorker.inc).
            self.assertEqual(
                set(request),
                {
                    "planner_id",
                    "variant_id",
                    "planner_seed",
                    "objective_type",
                    "sem_exposure",
                    "map_path",
                    "start",
                    "goal",
                    "planning_budget_s",
                    "collision_index",
                    "cloud_phase_handshake",
                    "safe_length",
                    "rp_ompl",
                },
            )

            self.assertEqual(
                (request["planner_id"], request["variant_id"], request["rp_ompl"]),
                (
                    "rp_ompl",
                    name,
                    {key: method[key] for key in ("planner", "refine", "window_samples")},
                ),
            )

            for key in (
                "map_path",
                "start",
                "goal",
                "planning_budget_s",
                "safe_length",
                "sem_exposure",
                "planner_seed",
                "objective_type",
            ):
                self.assertEqual(request[key], rpbit[key], key)

    def test_invalid_ompl_methods(self):
        for change in (
            dict(planner="eitstar"),
            dict(planner=None),
            dict(refine=1),
            dict(refine=None),
            dict(window_samples=150),
            dict(window_samples=-100),
            dict(window_samples=4000.0),
            dict(window_samples=True),
            {"lambda": 33},
            {"lambda": -1.0},
            dict(fast_validity=True),
        ):
            config = copy.deepcopy(self.dev)
            config["methods"]["ompl_bit_l33"] = {
                k: v
                for k, v in dict(config["methods"]["ompl_bit_l33"], **change).items()
                if v is not None
            }

            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "config.json"
                path.write_text(json.dumps(config), encoding="utf-8")
                with self.assertRaisesRegex(
                    ValueError, "invalid OMPL baseline method", msg=str(change)
                ):
                    protocol.load_config(path)

    def test_runner_sends_the_baselines_to_the_cpp_worker_with_the_binary_field(self):
        import rp_bit_fast_field

        seen, exchange = {}, {}

        def collect(task, *, request_builder, is_native, field_exchange):
            for name in task["config"]["methods"]:
                seen[name] = is_native(dict(method=name))
                exchange[name] = field_exchange(dict(method=name))

        with mock.patch.object(runner, "collect_trial", collect):
            runner._collect(dict(config=self.kaggle))
        self.assertEqual(seen, {name: name == protocol.NATIVE for name in self.ARMS})

        binary = (rp_bit_fast_field.FILE_NAME, rp_bit_fast_field.build_field_file)

        # The replay arm keeps the text exchange of the factorial.
        self.assertEqual(
            exchange,
            {
                name: None if name in (protocol.NATIVE, "sem_refine_l33") else binary
                for name in self.ARMS
            },
        )

    def test_held_out_needs_the_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(SystemExit, "held-out requires"):
                runner.run(
                    Path(folder) / "out",
                    "heldout_ompl",
                    "missing",
                    "missing",
                    config_path=self.KAGGLE,
                )

            self.assertFalse((Path(folder) / "out").exists())


class ValidationOmplTests(unittest.TestCase):
    """An OMPL baseline ran the registered planner and
    options, and its stop follows from its own unit log."""

    def verdict(
        self,
        *,
        planner="bitstar",
        refine=False,
        window=300,
        request_update=None,
        worker_update=None,
        log=None,
        published=((10.0, 0.1), (9.0, 0.2)),
        origin="ompl_intermediate_solution_callback",
        late=0,
    ):
        import rp_bit_validation as validation

        options = dict(planner=planner, refine=refine, window_samples=window)
        config = dict(
            methods={"ompl": dict(kind=protocol.OMPL, **options, **{"lambda": 33.0})},
            analysis=dict(sem_equivalent_lambda=30.0, checkpoints_s=[1.0]),
        )
        request = dict(
            dict(planning_budget_s=5.0, start=[0.0, 0.0], goal=[1.0, 1.0], rp_ompl=options),
            **(request_update or {}),
        )
        lag = 0 if planner == "informed_rrtstar" else 1

        if log is None:  # J 10, then 9, then no improvement until the window closes
            values, stale = (None, 10.0, 9.0, 9.0, 9.0, 9.0), (0, 0, 0, 100, 200, 300)
            log = [
                dict(
                    unit=k + 1, searched_samples=100 * (k + 1 - lag), stale_samples=s, published_J=j
                )
                for k, (j, s) in enumerate(zip(values, stale))
            ]

        worker = dict(
            planner_status="EXACT_SOLUTION" if published else "NO_SOLUTION",
            termination_reason="CONVERGED_NO_IMPROVEMENT",
            actual_solve_wall_s=1.0,
            improvement_count=len(published) + late,
            requested_rp_ompl=options,
            effective_rp_ompl=dict(options, unit_samples=100, stop_relative_eps=1e-3),
            effective_policy=dict(planner_class=protocol.OMPL_PLANNERS.get(planner)),
            planner_params=dict(rewire_factor="1.1"),
            rp_counters=dict(heuristic_violations=0, cost_mismatches=0, potential_evaluations=0),
            unit_log=log,
        )

        worker.update(worker_update or {})
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            for name, body in (
                ("execution.json", dict(status="COMPLETED")),
                ("request.json", request),
                ("worker.json", worker),
            ):
                (directory / name).write_text(json.dumps(body), encoding="utf-8")

            # the late ones are stamped after the 5 s budget
            events = [*published, *((8.0, 6.0),) * late]
            lines = [
                dict(
                    event_type="improvement",
                    snapshot_id=f"snapshot_{i}",
                    elapsed_s=t,
                    objective_value=j,
                    event_origin=origin,
                )
                for i, (j, t) in enumerate(events)
            ]

            (directory / "progress.jsonl").write_text(
                "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8"
            )

            with mock.patch.object(
                validation, "score_path", lambda *args: dict(safe=True)
            ), mock.patch.object(validation, "_csv_path", lambda path: []):
                return validation.validate_trial(
                    directory,
                    dict(trial_id="m__s1__ompl", method="ompl"),
                    {},
                    config,
                    oracle=None,
                    field=None,
                )["correctness_errors"]

    def test_planner_options_bounds_and_publications(self):
        for planner in protocol.OMPL_PLANNERS:
            self.assertEqual(self.verdict(planner=planner), [], planner)
        self.assertEqual(self.verdict(refine=True, origin="rp_refinement"), [])
        self.assertEqual(self.verdict(origin="rp_refinement"), ["refinement_event_with_refine_off"])
        self.assertEqual(
            self.verdict(worker_update=dict(requested_rp_ompl={})), ["requested_rp_ompl_mismatch"]
        )

        for change in (
            dict(
                effective_rp_ompl=dict(
                    planner="abitstar",
                    refine=False,
                    window_samples=300,
                    unit_samples=100,
                    stop_relative_eps=1e-3,
                )
            ),
            dict(
                effective_rp_ompl=dict(
                    planner="bitstar",
                    refine=False,
                    window_samples=300,
                    unit_samples=200,
                    stop_relative_eps=1e-3,
                )
            ),
            dict(effective_policy=dict(planner_class="ompl::geometric::ABITstar")),
            dict(planner_params={}),
        ):
            self.assertEqual(
                self.verdict(worker_update=change), ["effective_rp_ompl_mismatch"], change
            )

        for key, error in (
            ("heuristic_violations", "heuristic_bound_violation_on_incumbent"),
            ("cost_mismatches", "planner_cost_differs_from_objective"),
            ("potential_evaluations", "baseline_used_risk_potential"),
        ):
            counters = dict(heuristic_violations=0, cost_mismatches=0, potential_evaluations=0)
            self.assertEqual(
                self.verdict(worker_update=dict(rp_counters=dict(counters, **{key: 1}))), [error]
            )

            del counters[key]  # a counter the worker does not report is not a zero
            self.assertEqual(self.verdict(worker_update=dict(rp_counters=counters)), [error])

        self.assertEqual(self.verdict(origin="invented"), ["rp_ompl_publication_inconsistent"])
        self.assertEqual(self.verdict(late=1), ["rp_ompl_publication_inconsistent"])

    def test_failures_and_invalid_queries_are_results(self):
        capped = dict(termination_reason="TIME_BUDGET", actual_solve_wall_s=5.01)
        empty = [dict(unit=1, searched_samples=0, stale_samples=0, published_J=None)]
        self.assertEqual(self.verdict(published=(), log=empty, worker_update=capped), [])

        # An invalid query ends before the planner exists,
        # so there is no class or parameter to report.
        invalid = dict(
            planner_status="INVALID_START",
            termination_reason="INVALID_QUERY",
            planner_params={},
            effective_policy=dict(planner_class=""),
        )
        self.assertEqual(self.verdict(published=(), log=[], worker_update=invalid), [])
        self.assertEqual(
            self.verdict(log=[], worker_update=dict(termination_reason="ANALYTIC_IDENTITY_QUERY")),
            [],
        )

    def test_stop_follows_from_the_unit_log(self):
        bad = ["rp_ompl_stop_inconsistent"]
        for reason in (
            "TIME_BUDGET",
            "LOWER_BOUND_REACHED",
            "UNKNOWN_NATIVE_PLANNER_STOP",
            "WORK_BUDGET",
            None,
        ):
            self.assertEqual(
                self.verdict(worker_update=dict(termination_reason=reason)), bad, reason
            )

        unit = lambda n, j, stale, searched=None: dict(
            unit=n,
            searched_samples=100 * (n - 1) if searched is None else searched,
            stale_samples=stale,
            published_J=j,
        )
        capped = dict(termination_reason="TIME_BUDGET", actual_solve_wall_s=5.0)
        self.assertEqual(
            self.verdict(log=[unit(1, 10.0, 0), unit(2, 10.0, 100)], worker_update=capped), []
        )
        self.assertEqual(
            self.verdict(
                log=[unit(1, 10.0, 0), unit(2, 10.0, 100)],
                worker_update=dict(capped, actual_solve_wall_s=4.9),
            ),
            bad,
        )

        for log in (
            # stale samples out of step
            [unit(1, 10.0, 0), unit(2, 10.0, 50)],
            # an improvement below eps does not reset the window
            [unit(1, 10.0, 0), unit(2, 9.995, 0)],
            # units repeat
            [unit(1, 10.0, 0), unit(1, 10.0, 0)],
            # a batch counted before it was searched
            [unit(1, 10.0, 0), unit(2, 10.0, 200, searched=200)],
            # ran on after the window closed
            [unit(1, 10.0, 0), unit(4, 10.0, 300), unit(5, 10.0, 400)],
        ):
            self.assertEqual(self.verdict(log=log, worker_update=capped), bad, log)

        # A published J on the threshold itself: the worker's decision stands, either way.
        edge = 10.0 * (1 - 1e-3)
        for stale in (0, 100):
            self.assertEqual(
                self.verdict(log=[unit(1, 10.0, 0), unit(2, edge, stale)], worker_update=capped), []
            )

        # window_samples = 0 switches the convergence stop off.
        self.assertEqual(
            self.verdict(window=0, log=[unit(1, 10.0, 0), unit(2, 10.0, 0)], worker_update=capped),
            [],
        )


class OmplVerdictTests(unittest.TestCase):
    """tools/analyze_rp_bit_ompl.py: the registered W / L / U
    reading, the claim it allows and the integrity criterion."""

    PRIMARY, ARMS = OmplConfigTests.PRIMARY, OmplConfigTests.ARMS
    JUDGED = [*OmplConfigTests.RAW, *OmplConfigTests.REFINED, "sem_refine_l33"]
    STRICT = (PRIMARY, "sem_refine_l33", "lattice_safe_l33")

    def setUp(self):
        import analyze_rp_bit_ompl

        self.tool = analyze_rp_bit_ompl
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def verdict(
        self,
        *,
        j=None,
        seconds=None,
        fail=None,
        rows=None,
        drop=(),
        not_strict=(),
        arms=None,
        maps=10,
        sessions=None,
    ):
        """Map i, one planner seed. RP-BIT*: J = 100 in 0.8 s; every other
        arm: J = 100 * j[arm] in seconds[arm] (default 1, 2 s), failing on the
        maps fail[arm]; rows[arm] overrides fields of its verdict on map 0."""
        j = j or {}
        seconds = seconds or {}
        fail = fail or {}
        rows = rows or {}
        arms = arms or self.ARMS
        campaign = Path(self.folder.name) / f"campaign{len(list(Path(self.folder.name).iterdir()))}"
        phase = campaign / "results/p"
        phase.mkdir(parents=True)
        config = protocol.load_config(OmplConfigTests.KAGGLE)
        config["phases"] = dict(p=dict(config["phases"]["gate_ompl"], methods=list(arms)))

        entries, fast, full = [], [], []
        for slot in range(maps):
            for method in arms:
                trial = f"m{slot}__s1__{method}"
                entries.append(
                    dict(
                        trial_id=trial,
                        map_id=f"m{slot}",
                        family="ridge_pass" if slot % 2 else "narrow_passage",
                        planner_seed=1,
                        method=method,
                    )
                )

                cost = 100.0 * j.get(method, 1.0)
                row = dict(
                    trial_id=trial,
                    success=slot not in fail.get(method, ()),
                    final_j_sem=cost,
                    final_cost_terrain_m=0.4 * cost,
                    final_exposure=0.8 * cost,
                    solve_time_s=seconds.get(method, 0.8 if method == self.PRIMARY else 2.0),
                    preprocessing_s=0.1,
                    field_build_s=0.2,
                    full_validation=False,
                    termination_reason="CONVERGED_NO_IMPROVEMENT",
                    execution_status="COMPLETED",
                )

                if slot == 0:
                    row.update(rows.get(method, {}))
                if trial in drop:
                    continue

                fast.append(row)
                if method in self.STRICT and method not in not_strict:
                    full.append(dict(row, full_validation=True))

        manifest = dict(
            protocol_id=protocol.PROTOCOL_ID,
            phase="p",
            config=config,
            entries=entries,
            config_sha256="c",
            binary_sha256="b",
        )

        (phase / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (phase / "summary.json").write_text(json.dumps(dict(rows=fast)), encoding="utf-8")
        (phase / "summary_full.json").write_text(json.dumps(dict(rows=full)), encoding="utf-8")

        for k, (utc, model) in enumerate(sessions[0] if sessions else ()):
            (campaign / "setup").mkdir(exist_ok=True)
            (campaign / f"setup/hardware_{k}.json").write_text(
                json.dumps(dict(utc=utc, cpu_model=model)), encoding="utf-8"
            )

        for trial, started in (sessions[1] if sessions else {}).items():
            (phase / "trials" / trial).mkdir(parents=True)
            (phase / "trials" / trial / "execution.json").write_text(
                json.dumps(dict(started_utc=started)), encoding="utf-8"
            )

        report = dict(sources=analysis.load([phase])[3], complete=not drop, correctness_failures=0)
        return self.tool.build(phase, report)

    def test_every_baseline_slower_allows_the_joint_claim(self):
        out = self.verdict(j={"ompl_bit_l33": 1.02}, seconds={"lattice_safe_l33": 0.1})
        self.assertTrue(out["criteria"]["1_integrity"]["pass"])

        # nine judged baselines; the lattice arm is not one of them
        self.assertEqual(list(out["decision"]), self.JUDGED)
        self.assertEqual({row["outcome"] for row in out["decision"].values()}, {"W"})
        self.assertEqual(out["claim"], "joint_claim")

        row = out["decision"]["ompl_bit_l33"]
        self.assertAlmostEqual(row["j30_relative"], 1 / 1.02 - 1)
        self.assertAlmostEqual(row["j33_relative"], 1 / 1.02 - 1)
        self.assertAlmostEqual(row["rp_minus_baseline_s"], -1.2)
        self.assertEqual((row["rp_faster_pairs"], row["safe_pairs"]), (10, 10))

        for value in row["baseline_over_rp"].values():
            self.assertAlmostEqual(value, 2.5)
        self.assertAlmostEqual(
            out["methods"][self.PRIMARY]["j33"]["mean"], 40.0 + 33.0 * 80.0 / 40.0
        )

        # SEM-RRT* and the lattice arm are described, never judged, even where one is faster.
        self.assertEqual(list(out["described"]), ["sem_native", "lattice_safe_l33"])
        self.assertTrue(all("outcome" not in described for described in out["described"].values()))
        self.assertAlmostEqual(out["described"]["lattice_safe_l33"]["rp_minus_baseline_s"], 0.7)
        self.assertEqual(
            [(e["raw"], e["refined"]) for e in out["refine_effect"]],
            [*zip(OmplConfigTests.RAW, OmplConfigTests.REFINED), ("sem_native", "sem_refine_l33")],
        )
        self.assertAlmostEqual(out["refine_effect"][0]["relative_pooled"], 1 / 1.02 - 1)

        text = self.tool.markdown(out)
        for line in (
            "**Claim được phép:** `joint_claim`",
            "| `ompl_bit_l33` | 10/10 / 10/10 |",
            "**W** |",
            "## Chỉ mô tả: SEM-RRT* và lưới",
        ):
            self.assertIn(line, text)

    def test_one_faster_baseline_drops_the_general_claim(self):
        out = self.verdict(seconds={"ompl_ait_l33_refine": 0.3})
        self.assertEqual(
            {k: row["outcome"] for k, row in out["decision"].items() if row["outcome"] != "W"},
            {"ompl_ait_l33_refine": "L"},
        )
        self.assertEqual(out["claim"], "no_general_speed_claim")
        self.assertGreater(
            out["decision"]["ompl_ait_l33_refine"]["rp_minus_baseline_bounds"]["lower95_one_sided"],
            0.0,
        )

        # Faster but clearly worse than RP-BIT*, or worse at PSR, is a trade-off.
        out = self.verdict(seconds={"ompl_bit_l33": 0.3}, j={"ompl_bit_l33": 1.01})
        self.assertEqual(
            (out["decision"]["ompl_bit_l33"]["outcome"], out["claim"]), ("U", "individual_w_only")
        )

        out = self.verdict(seconds={"ompl_bit_l33": 0.3}, fail={"ompl_bit_l33": (0, 1, 2, 3, 4, 5)})
        self.assertEqual(
            (out["decision"]["ompl_bit_l33"]["outcome"], out["claim"]), ("U", "individual_w_only")
        )

    def test_quality_and_psr_margins(self):
        # RP-BIT* is sooner but worse by more than 0.1%: not W, and not L because it is not slower.
        out = self.verdict(j={"sem_refine_l33": 0.99})
        self.assertEqual(
            (out["decision"]["sem_refine_l33"]["outcome"], out["claim"]), ("U", "individual_w_only")
        )
        self.assertEqual(
            self.verdict(j={"sem_refine_l33": 0.9995})["decision"]["sem_refine_l33"]["outcome"], "W"
        )

        # A failing RP-BIT* loses the PSR margin against every baseline that solves the slot.
        out = self.verdict(fail={self.PRIMARY: (2, 3)})
        self.assertEqual({row["outcome"] for row in out["decision"].values()}, {"U"})

        # No pair of safe runs: U, with the PSR numbers only.
        out = self.verdict(fail={"ompl_irrt_l33": range(10)})
        row = out["decision"]["ompl_irrt_l33"]
        self.assertEqual((row["outcome"], row["safe_pairs"], row["psr_difference"]), ("U", 0, 1.0))
        self.assertNotIn("j30_relative", row)

        text = self.tool.markdown(out)
        self.assertIn("| `ompl_irrt_l33` | 10/10 / 0/10 |", text)

    def test_integrity_comes_before_any_claim(self):
        for arm in ("ompl_bit_l33", protocol.NATIVE, "sem_refine_l33"):
            for change in (
                dict(execution_status="CRASH"),
                dict(execution_status="FAILED"),
                dict(execution_status="WATCHDOG"),
                dict(unavailable_reason="no_worker_output"),
            ):
                out = self.verdict(rows={arm: dict(change, success=False)})
                one = out["criteria"]["1_integrity"]
                self.assertEqual(
                    (one["pass"], one["execution_failures"]),
                    (False, [f"m0__s1__{arm}"]),
                    (arm, change),
                )
                self.assertEqual(out["claim"], "no_claim_integrity_failed")

        for arm in self.STRICT:
            out = self.verdict(not_strict=(arm,))
            self.assertFalse(out["criteria"]["1_integrity"]["pass"], arm)
            self.assertEqual(out["claim"], "no_claim_integrity_failed")

        # A planner that finds nothing in a completed process is a result, not a failure of the run.
        out = self.verdict(rows={"ompl_bit_l33": dict(success=False)})
        self.assertTrue(out["criteria"]["1_integrity"]["pass"])
        out = self.verdict(drop=("m0__s1__ompl_bit_l33",))
        self.assertEqual(
            (out["decision"], out["claim"], out["reason"]), (None, None, "missing verdicts")
        )
        self.assertIn("missing verdicts", self.tool.markdown(out))

    def test_capped_runs_and_late_replay_steps_are_counted(self):
        out = self.verdict(
            rows={
                "ompl_ait_l33": dict(solve_time_s=20.002, termination_reason="TIME_BUDGET"),
                "sem_refine_l33": dict(replay=dict(late=2)),
            }
        )
        self.assertEqual(
            (out["methods"]["ompl_ait_l33"]["at_cap"], out["methods"]["ompl_bit_l33"]["at_cap"]),
            (1, 0),
        )
        self.assertEqual(out["methods"]["sem_refine_l33"]["runs_with_a_late_step"], 1)

        # The capped run keeps its measured time.
        self.assertAlmostEqual(
            out["decision"]["ompl_ait_l33"]["baseline_mean_s"], (9 * 2.0 + 20.002) / 10
        )

    def test_arm_set(self):
        for arms in (
            [a for a in self.ARMS if a != "ompl_ait_l33"],
            [a for a in self.ARMS if a != "lattice_safe_l33"],
            [a for a in self.ARMS if a != "sem_refine_l33"],
            [a for a in self.ARMS if a != protocol.NATIVE],
        ):
            with self.assertRaisesRegex(ValueError, "the phase needs exactly"):
                self.verdict(arms=arms)

    def test_blocks_split_between_sessions_are_listed(self):
        records = [("2026-11-30T01:00:00+00:00", "CPU A"), ("2026-11-30T11:00:00+00:00", "CPU B")]
        started = {
            "m0__s1__sem_native": "2026-11-30T02:00:00+00:00",
            "m0__s1__ompl_bit_l33": "2026-11-30T12:00:00+00:00",
            "m1__s1__sem_native": "2026-11-30T12:01:00+00:00",
        }
        out = self.verdict(sessions=(records, started))["hardware"]

        self.assertEqual(
            (
                [(s["cpu_model"], s["trials"]) for s in out["sessions"]],
                out["blocks"],
                out["split_blocks"],
            ),
            ([("CPU A", 1), ("CPU B", 2)], 2, ["m0__s1"]),
        )

        self.assertIsNone(self.verdict()["hardware"])


class FastPotentialConfigTests(unittest.TestCase):
    """The risk potential turned off on RP-BIT* and on the base
    configuration: dev on seen maps, Kaggle on fresh seeds."""

    PRIMARY = "rpbit_fast_l33_w4000"
    ARMS = [
        "sem_native",
        PRIMARY,
        "rpbit_fast_l33_w4000_noseed",
        "rpbit_fast_l33_w4000_nopot",
        "rpbit_base_l33_m20",
        "rpbit_base_l33_m20_nopotential",
        "rpbit_base_l33_m20_norefine",
    ]
    CONTRASTS = [
        ["rpbit_fast_l33_w4000_noseed", "rpbit_fast_l33_w4000_nopot"],
        [PRIMARY, "rpbit_fast_l33_w4000_nopot"],
        ["rpbit_base_l33_m20", "rpbit_base_l33_m20_nopotential"],
        ["rpbit_base_l33_m20", "rpbit_base_l33_m20_norefine"],
    ]
    DEV = ROOT / "configs/rpbitstar_v1_fast_potential_dev.json"
    KAGGLE = ROOT / "configs/rpbitstar_v1_fast_potential_kaggle.json"

    def setUp(self):
        self.dev, self.kaggle = protocol.load_config(self.DEV), protocol.load_config(self.KAGGLE)

    def test_arms_and_phases(self):
        rpbit = protocol.load_config(protocol.FAST_DEV_CONFIG)
        factorial = protocol.load_config(protocol.FACTORIAL_DEV_CONFIG)
        ompl = protocol.load_config(OmplConfigTests.KAGGLE)
        for config in (self.dev, self.kaggle):
            methods = config["methods"]
            self.assertEqual(list(methods), self.ARMS)

            # Every existing arm is the arm of its earlier runs, unchanged;
            # the new arm differs from the no-seed arm only in the potential.
            self.assertEqual(methods["sem_native"], ompl["methods"]["sem_native"])
            for name in (self.PRIMARY, "rpbit_fast_l33_w4000_noseed"):
                self.assertEqual(methods[name], rpbit["methods"][name], name)

            for name in (
                "rpbit_base_l33_m20",
                "rpbit_base_l33_m20_nopotential",
                "rpbit_base_l33_m20_norefine",
            ):
                self.assertEqual(methods[name], factorial["methods"][name], name)

            self.assertEqual(
                methods["rpbit_fast_l33_w4000_nopot"],
                dict(methods["rpbit_fast_l33_w4000_noseed"], potential=False),
            )
            self.assertEqual(config["analysis"], dict(ompl["analysis"], contrasts=self.CONTRASTS))

            for name, phase in config["phases"].items():
                self.assertEqual(
                    (phase["methods"], phase["primary_method"]), (self.ARMS, self.PRIMARY), name
                )

        self.assertEqual(self.kaggle["execution"], ompl["execution"])
        dev = self.dev["phases"]["dev_fast_pot"]
        self.assertEqual(
            (dev["maps"], dev["map_seeds"], dev["planner_seeds"], dev["planning_budget_s"]),
            ("dev", [41001, 41002, 41003], list(range(416001, 416006)), 20.0),
        )
        self.assertEqual(
            [len(protocol.inventory(self.dev, name)) for name in self.dev["phases"]], [49, 525]
        )

        phases = self.kaggle["phases"]
        self.assertEqual(list(phases), ["smoke_fast_pot", "gate_fast_pot", "heldout_fast_pot"])
        without = lambda phase: {key: value for key, value in phase.items() if key != "methods"}
        self.assertEqual(without(phases["smoke_fast_pot"]), without(ompl["phases"]["smoke_ompl"]))
        self.assertEqual(without(phases["gate_fast_pot"]), without(ompl["phases"]["gate_ompl"]))

        held = phases["heldout_fast_pot"]
        self.assertEqual((held["maps"], held["planning_budget_s"]), ("generate", 20.0))
        fresh = set(held["map_seeds"]) | set(held["planner_seeds"])
        self.assertEqual(fresh, set(range(171001, 171011)) | set(range(1716001, 1716004)))
        self.assertEqual(
            [len(protocol.inventory(self.kaggle, name)) for name in phases], [49, 35, 1050]
        )

        for path in sorted((ROOT / "configs").glob("rpbitstar_v1*.json")):
            config = protocol.load_config(path)
            for name, phase in config["phases"].items():
                if (path, name) != (self.KAGGLE, "heldout_fast_pot"):
                    self.assertFalse(
                        fresh & (set(phase["map_seeds"]) | set(phase["planner_seeds"])),
                        (path.name, name),
                    )

    def test_only_the_new_arm_requests_the_potential_off(self):
        info = dict(
            map_path=str(ROOT / "tests/fixtures/map.t25d"),
            cloud_path=str(ROOT / "tests/fixtures/cloud.npy"),
            cloud_sha256="cloud",
            map_sha256="map",
            start=[2.0, 10.0],
            goal=[18.0, 10.0],
        )

        arguments = dict(
            field_path=ROOT / "tests/fixtures/planner_field.txt",
            bridge=ROOT / "tests/fixtures/libbridge.dll",
            field_metadata=dict(
                field_sha256="field", cloud_sha256="cloud", builder_source_sha256="builder"
            ),
        )
        entries = {
            entry["method"]: entry for entry in protocol.inventory(self.kaggle, "gate_fast_pot")[:7]
        }
        requests = {
            name: protocol.request_for(entries[name], info, self.kaggle, **arguments)
            for name in self.ARMS[1:]
        }

        self.assertEqual(
            {
                name: "potential" in request.get("rp_bit_fast", request.get("rp_bit"))
                for name, request in requests.items()
            },
            {
                name: name in ("rpbit_fast_l33_w4000_nopot", "rpbit_base_l33_m20_nopotential")
                for name in self.ARMS[1:]
            },
        )

        self.assertIs(requests["rpbit_fast_l33_w4000_nopot"]["rp_bit_fast"]["potential"], False)

    def test_the_potential_key_is_only_false_and_only_without_the_seed(self):
        for change in (dict(potential=True), dict(potential=0), dict(seed=True)):
            config = copy.deepcopy(self.dev)
            config["methods"]["rpbit_fast_l33_w4000_nopot"] = dict(
                config["methods"]["rpbit_fast_l33_w4000_nopot"], **change
            )

            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "config.json"
                path.write_text(json.dumps(config), encoding="utf-8")
                with self.assertRaisesRegex(
                    ValueError, "invalid rp_bit_fast method", msg=str(change)
                ):
                    protocol.load_config(path)

    def test_held_out_needs_the_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(SystemExit, "held-out requires"):
                runner.run(
                    Path(folder) / "out",
                    "heldout_fast_pot",
                    "missing",
                    "missing",
                    config_path=self.KAGGLE,
                )

            self.assertFalse((Path(folder) / "out").exists())


class ValidationPotentialTests(unittest.TestCase):
    """The potential ran exactly when registered: judged
    on the worker's counters, not only on its label."""

    def setUp(self):
        import rp_bit_validation

        self.validation = rp_bit_validation

    def check(self, registered, reported, counters, termination="CONVERGED_NO_IMPROVEMENT"):
        worker = dict(
            rp_counters=dict(
                zip(("potential_evaluations", "box_bound_calls", "sampler_cell_draws"), counters)
            ),
            termination_reason=termination,
        )

        return self.validation._potential_checks(registered, worker, reported)

    def test_label_and_counters(self):
        bad = ["potential_switch_inconsistent"]

        # box bounds may never be needed (flat map)
        self.assertEqual(self.check({}, True, (10, 0, 5)), [])

        # labelled on, never used
        self.assertEqual(self.check({}, True, (0, 0, 0)), bad)

        # a label the request did not register
        self.assertEqual(self.check({}, None, (10, 3, 5)), bad)
        self.assertEqual(self.check(dict(potential=False), False, (0, 0, 0)), [])
        self.assertEqual(self.check(dict(potential=False), False, (0, 0, 1)), bad)
        self.assertEqual(self.check(dict(potential=False), True, (0, 0, 0)), bad)
        self.assertEqual(self.check({}, True, (0, 0, 0), termination="INVALID_QUERY"), [])

    def test_fast_records_carry_the_field_only_when_registered(self):
        def errors(options, effective, counters):
            worker = dict(
                requested_rp_bit_fast=options,
                effective_rp_bit_fast=dict(effective, stop_relative_eps=1e-3),
                rp_counters=dict(
                    potential_evaluations=counters,
                    box_bound_calls=0,
                    sampler_cell_draws=0,
                    heuristic_violations=0,
                ),
                termination_reason="TIME_BUDGET",
                batch_log=[],
            )

            return self.validation._fast_checks(dict(rp_bit_fast=options), worker, [])

        options = dict(
            refine=True,
            window_samples=4000,
            batch_min=500,
            batch_growth=True,
            fast_validity=True,
            lazy_refine=True,
            seed=False,
        )

        self.assertNotIn("potential_switch_inconsistent", errors(options, options, 5))
        self.assertIn(
            "potential_switch_inconsistent", errors(options, dict(options, potential=True), 5)
        )

        off = dict(options, potential=False)
        self.assertNotIn("potential_switch_inconsistent", errors(off, off, 0))
        self.assertIn("potential_switch_inconsistent", errors(off, options, 0))
        self.assertIn("potential_switch_inconsistent", errors(off, off, 7))


class FastPotentialVerdictTests(unittest.TestCase):
    """tools/analyze_rp_bit_fast_potential.py: the registered H /
    N / U reading on J30 and J33, the equal-time wording limit."""

    ARMS = FastPotentialConfigTests.ARMS
    STRICT = ARMS[1:4]
    FAST = dict(
        rpbit_fast_l33_w4000=0.5,
        rpbit_fast_l33_w4000_noseed=0.8,
        rpbit_fast_l33_w4000_nopot=2.0,
        rpbit_base_l33_m20=1.5,
        rpbit_base_l33_m20_nopotential=4.0,
        rpbit_base_l33_m20_norefine=1.2,
        sem_native=3.0,
    )

    def setUp(self):
        import analyze_rp_bit_fast_potential

        self.tool = analyze_rp_bit_fast_potential
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def verdict(
        self,
        *,
        seconds=None,
        j30=None,
        j33=None,
        fail=None,
        checkpoints=None,
        not_strict=(),
        arms=None,
        maps=10,
    ):
        """Map i, one planner seed. Arm X: J30 = 100 * j30[X], J33 = 106 * j33[X]
        (default the J30 factor), time seconds[X] (default FAST), failing on the
        maps fail[X]; checkpoints[X] = {T: J30 factor} of the path published by T.
        """
        seconds = dict(self.FAST, **(seconds or {}))
        j30 = j30 or {}
        j33 = j33 or {}
        fail = fail or {}
        arms = arms or self.ARMS
        checkpoints = checkpoints or {}
        phase = (
            Path(self.folder.name)
            / f"campaign{len(list(Path(self.folder.name).iterdir()))}"
            / "results/p"
        )
        phase.mkdir(parents=True)
        config = protocol.load_config(FastPotentialConfigTests.KAGGLE)
        config["phases"] = dict(p=dict(config["phases"]["gate_fast_pot"], methods=list(arms)))

        entries, fast, full = [], [], []
        for slot in range(maps):
            for method in arms:
                trial = f"m{slot}__s1__{method}"
                entries.append(
                    dict(
                        trial_id=trial,
                        map_id=f"m{slot}",
                        family="ridge_pass" if slot % 2 else "narrow_passage",
                        planner_seed=1,
                        method=method,
                    )
                )

                factor = j30.get(method, 1.0)

                # J33 = L + 33 E / 40 = 106 * j33 with E = 80: L = 106 * j33 - 66.
                length = 106.0 * j33.get(method, factor) - 66.0
                row = dict(
                    trial_id=trial,
                    success=slot not in fail.get(method, ()),
                    final_j_sem=100.0 * factor,
                    final_cost_terrain_m=length,
                    final_exposure=80.0,
                    final_sharp_turn_count=0,
                    solve_time_s=seconds[method],
                    preprocessing_s=0.1,
                    field_build_s=0.2,
                    full_validation=False,
                    termination_reason="CONVERGED_NO_IMPROVEMENT",
                    execution_status="COMPLETED",
                    checkpoints={
                        format(t, "g"): dict(
                            safe=True,
                            j_sem=100.0 * value,
                            cost_terrain_m=100.0 * value - 60.0,
                            exposure=80.0,
                        )
                        for t, value in checkpoints.get(method, {}).items()
                    },
                )

                fast.append(row)
                if method in self.STRICT and method not in not_strict:
                    full.append(dict(row, full_validation=True))

        manifest = dict(
            protocol_id=protocol.PROTOCOL_ID,
            phase="p",
            config=config,
            entries=entries,
            config_sha256="c",
            binary_sha256="b",
        )

        (phase / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (phase / "summary.json").write_text(json.dumps(dict(rows=fast)), encoding="utf-8")
        (phase / "summary_full.json").write_text(json.dumps(dict(rows=full)), encoding="utf-8")
        report = dict(sources=analysis.load([phase])[3], complete=True, correctness_failures=0)

        return self.tool.build(phase, report)

    def test_the_potential_helps_everywhere(self):
        out = self.verdict(j30={"rpbit_base_l33_m20_norefine": 1.003})
        self.assertTrue(out["criteria"]["1_integrity"]["pass"])
        self.assertEqual(list(out["decision"]), ["K_acc", "K_full", "K_base", "R_base"])
        self.assertEqual(
            {k: out["decision"][k]["outcome"] for k in ("K_acc", "K_full", "K_base")},
            dict.fromkeys(("K_acc", "K_full", "K_base"), "H"),
        )
        self.assertEqual(
            out["claim"], dict(main="potential_shortens_stop_time", base_replicated=True)
        )

        row = out["decision"]["K_acc"]
        self.assertEqual(
            (row["a"], row["b"]), ("rpbit_fast_l33_w4000_noseed", "rpbit_fast_l33_w4000_nopot")
        )
        self.assertAlmostEqual(row["rp_minus_baseline_s"], -1.2)
        self.assertAlmostEqual(row["baseline_over_rp"]["geometric_mean"], 2.5)

        # Without checkpoints the equal-time table has no pairs: it contradicts neither arm.
        self.assertEqual(row["wording"], "stops_sooner_and_same_quality_sooner")
        self.assertTrue(out["decision"]["R_base"]["refine_lowers_j"])
        self.assertAlmostEqual(out["interaction"]["base_over_acc"], (4.0 / 1.5) / 2.5)
        self.assertNotIn("outcome", out["described"]["sem_native"])

        text = self.tool.markdown(out)
        for line in (
            "**Claim:** `potential_shortens_stop_time`",
            "| K_acc | `rpbit_fast_l33_w4000_noseed` / `rpbit_fast_l33_w4000_nopot` |",
            "**H** | `stops_sooner_and_same_quality_sooner` |",
            "**R_base** (`rpbit_base_l33_m20` − `rpbit_base_l33_m20_norefine`)",
        ):
            self.assertIn(line, text)

    def test_quality_is_judged_on_j33_as_well(self):
        # Same J30, but the no-potential arm is better on J33
        # by 0.5%: H needs both, so K_acc and K_full become U.
        out = self.verdict(j33={"rpbit_fast_l33_w4000_nopot": 0.995})
        self.assertEqual(
            [out["decision"][k]["outcome"] for k in ("K_acc", "K_full", "K_base")], ["U", "U", "H"]
        )
        self.assertEqual(out["claim"], dict(main="no_potential_claim", base_replicated=True))

        # Better on J33 only, by RP-Refine: not enough to say it lowers J.
        out = self.verdict(j33={"rpbit_base_l33_m20_norefine": 1.003})
        self.assertFalse(out["decision"]["R_base"]["refine_lowers_j"])

    def test_n_is_stated_only_where_the_equal_time_table_agrees(self):
        quick = dict(rpbit_fast_l33_w4000_nopot=0.3)
        out = self.verdict(seconds=quick)
        self.assertEqual([out["decision"][k]["outcome"] for k in ("K_acc", "K_full")], ["N", "N"])
        self.assertEqual(out["decision"]["K_acc"]["wording"], "n_stated")
        self.assertEqual(out["claim"]["main"], "potential_not_needed_in_a_configuration")

        # The arm without the potential stops sooner, but at 1
        # s the arm with it is 0.5% better: N is not stated.
        early = {
            "rpbit_fast_l33_w4000_noseed": {0.25: 1.01, 1.0: 1.0},
            self.ARMS[1]: {0.25: 1.01, 1.0: 1.0},
            "rpbit_fast_l33_w4000_nopot": {0.25: 1.01, 1.0: 1.005},
        }
        out = self.verdict(seconds=quick, checkpoints=early)
        row = out["decision"]["K_acc"]
        self.assertEqual(
            (row["outcome"], row["wording"]), ("N", "n_not_stated_equal_time_disagrees")
        )
        self.assertEqual([r["pairs"] for r in row["equal_time"]["table"]], [10, 0, 10, 0, 0, 0, 0])
        self.assertAlmostEqual(row["equal_time"]["table"][2]["d30"], 1 / 1.005 - 1)
        self.assertEqual(out["claim"]["main"], "no_potential_claim")

        # A path that only one arm has by T counts against "same quality sooner" for the other.
        late = {
            "rpbit_fast_l33_w4000_noseed": {1.0: 1.0},
            "rpbit_fast_l33_w4000_nopot": {0.5: 1.0, 1.0: 1.0},
        }
        out = self.verdict(checkpoints=late)
        row = out["decision"]["K_acc"]
        self.assertEqual((row["outcome"], row["wording"]), ("H", "stops_sooner_only"))
        self.assertEqual(
            (row["equal_time"]["table"][1]["paths_a"], row["equal_time"]["table"][1]["paths_b"]),
            (0, 10),
        )

    def test_integrity_and_arm_set(self):
        out = self.verdict(not_strict=("rpbit_fast_l33_w4000_nopot",))
        self.assertFalse(out["criteria"]["1_integrity"]["pass"])
        self.assertEqual(out["claim"]["main"], "no_claim_integrity_failed")

        with self.assertRaisesRegex(ValueError, "the phase needs exactly"):
            self.verdict(arms=[name for name in self.ARMS if name != "rpbit_base_l33_m20_norefine"])


class AnalysisTests(unittest.TestCase):
    def test_report_on_labeled_fixture(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / "synthetic"
            synthetic_phase(directory)
            report = analysis.build_report([directory])
            self.assertTrue(report["complete"])

            table = {(row["scope"], row["method"]): row for row in report["tables"]}
            sem, base = table["all", "sem_native"], table["all", "base"]

            # A failed attempt stays in the PSR denominator and leaves the quality means.
            self.assertEqual(
                (sem["success"], sem["attempted"], base["success"], base["attempted"]), (7, 8, 8, 8)
            )
            self.assertAlmostEqual(sem["psr"], 7 / 8)
            self.assertAlmostEqual(sem["apl"], sum(range(11, 18)) / 7)
            self.assertAlmostEqual(sem["sti"], 7 / sum(range(11, 18)))
            self.assertEqual((base["sti"], base["time"]), (0.0, 2.0))

            pooled = next(row for row in report["paired_comparisons"] if row["scope"] == "all")
            self.assertEqual(
                (pooled["safe_pairs"], pooled["planned_pairs"], pooled["safe_maps"]), (7, 8, 4)
            )

            metrics = pooled["metrics"]
            self.assertAlmostEqual(metrics["apl"]["mean_difference"], -0.1)
            self.assertAlmostEqual(metrics["apl"]["relative_pooled"], -0.7 / sum(range(11, 18)))
            self.assertAlmostEqual(metrics["j_sem"]["mean_difference"], -1.0)
            self.assertAlmostEqual(metrics["time"]["mean_difference"], -18.0)
            self.assertEqual((metrics["pri"]["wins"], metrics["pri"]["losses"]), (7, 0))

            low, high = metrics["apl"]["relative_bootstrap"]["ci95"]
            self.assertTrue(low <= metrics["apl"]["relative_pooled"] <= high < 0.0)
            self.assertAlmostEqual(
                metrics["j_sem"]["difference_bootstrap"]["upper95_one_sided"], -1.0
            )
            self.assertLess(pooled["sti_difference"]["bootstrap"]["upper95_one_sided"], 0.0)

            family = next(row for row in report["paired_comparisons"] if row["scope"] == "ridge")
            self.assertNotIn("difference_bootstrap", family["metrics"]["apl"])

            # Anytime rows use the checkpoint paths, never the final ones.
            early = {row["method"]: row for row in report["anytime"] if row["checkpoint_s"] == 1.0}
            self.assertEqual((early["sem_native"]["success"], early["base"]["safe_pairs"]), (8, 8))
            self.assertAlmostEqual(early["base"]["difference"]["j_sem"], -6.5)

            # Equal-time differences carry the same hierarchical
            # bootstrap bound as the final comparison.
            self.assertAlmostEqual(early["base"]["difference_upper95"]["j_sem"], -6.5)
            self.assertIsNone(early["base"]["time"])
            late = {row["method"]: row for row in report["anytime"] if row["checkpoint_s"] == 20.0}
            self.assertEqual((late["sem_native"]["success"], late["base"]["safe_pairs"]), (7, 7))

            # RP-BIT* base traces: J_sem - .1 is first reached
            # at 0.8 s (cost + .9 <= SEM final = cost + 1).
            quality = {row["tolerance"]: row for row in report["time_to_quality"]["base"]}
            self.assertEqual(
                (quality[0.0]["pairs"], quality[0.0]["reached"], quality[0.0]["median_s"]),
                (7, 7, 0.8),
            )

            checks = report["criteria"][0]
            self.assertFalse(
                [key for key, value in checks.items() if key != "method" and value is not True]
            )
            self.assertEqual(
                [row["trial_id"] for row in report["failures"]], ["hill_1__s11__sem_native"]
            )

            text = analysis.markdown(report, "SYNTHETIC TEST FIXTURE")
            self.assertIn("SYNTHETIC TEST FIXTURE", text)
            self.assertIn("| all | base | 8/8 |", text)
            self.assertIn("| base **(cấu hình chính đã đăng ký)** | đạt |", text)

            self.assertEqual(
                analysis.main(
                    [
                        "--input",
                        str(directory),
                        "--output",
                        str(Path(folder) / "report"),
                        "--title",
                        "SYNTHETIC TEST FIXTURE",
                    ]
                ),
                0,
            )

            self.assertTrue((Path(folder) / "report" / "REPORT.md").is_file())
            self.assertIsNone(report["sem_work"])
            self.assertNotIn("cố định theo số vòng lặp", text)
            self.assertIn("ΔJ₃₀ [cận trên]", text)
            self.assertIn("bản tái dựng Python đã khóa", text)

            report["methods"]["sem_native"]["engine"] = "cpp"
            self.assertIn(
                "SEM-RRT* chạy bằng bản C++", analysis.markdown(report, "SYNTHETIC TEST FIXTURE")
            )

    def test_contrasts_and_refine_attribution_decision(self):
        # A: J lower; B: J equal (non-inferior) and faster; C:
        # neither (slower, or J worse by more than the margin).
        for delta, seconds, outcome in (
            (-0.5, 2.0, "A"),
            (0.0, 2.0, "B"),
            (0.0, 8.0, "C"),
            (0.5, 2.0, "C"),
        ):
            with tempfile.TemporaryDirectory() as folder:
                directory = Path(folder) / "synthetic"
                factorial_phase(directory, delta, seconds)
                report = analysis.build_report([directory])
                self.assertEqual(report["decision"]["outcome"], outcome, (delta, seconds))

                text = analysis.markdown(report, "SYNTHETIC TEST FIXTURE")
                self.assertIn(f"**{outcome} —", text)

        contrast = report["contrasts"][0]
        pooled = contrast["comparisons"][0]
        self.assertEqual(
            (contrast["method"], contrast["baseline"], pooled["scope"], pooled["sign"]),
            ("base", "sem_refine", "all", "method_minus_baseline"),
        )
        self.assertAlmostEqual(pooled["metrics"]["j_sem"]["mean_difference"], 0.5)
        self.assertIn("mean_baseline", pooled["metrics"]["j_sem"])
        self.assertEqual([row["checkpoint_s"] for row in contrast["anytime"]], [1.0, 20.0])
        self.assertAlmostEqual(contrast["anytime"][0]["difference"]["j_sem"], 0.5)
        self.assertFalse(contrast["criteria"]["j_sem_mean_lower"])
        self.assertEqual(contrast["time_to_quality"][0]["pairs"], 8)
        self.assertEqual(report["replay"]["sem_refine"]["trials"], 8)
        self.assertEqual(report["replay"]["sem_refine"]["refinements"], 16)
        self.assertIn("## 9. Replay SEM-RRT* + rpRefine", text)

        # Every arm is still compared with SEM by default, including the replay.
        self.assertEqual(
            {c["method"] for c in report["paired_comparisons"]}, {"sem_refine", "base"}
        )

        # Reports of phases without contrasts gain nothing.
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / "synthetic"
            synthetic_phase(directory)
            plain = analysis.build_report([directory])
            self.assertFalse({"contrasts", "decision", "replay"} & set(plain))
            self.assertNotIn("## 7.", analysis.markdown(plain, "SYNTHETIC TEST FIXTURE"))

    def test_fixed_work_sem_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / "synthetic"
            synthetic_phase(directory, sem_work=100)
            report = analysis.build_report([directory])
            work = report["sem_work"]
            self.assertEqual(
                (work["budgets"], work["planned"], work["verdicts"], work["full_work"]),
                ([(100, 60.0)], 8, 8, 7),
            )
            self.assertEqual(
                (work["iterations_min"], work["iterations_max"], work["solve_time_mean_s"]),
                (99, 100, 20.0),
            )
            self.assertIn(
                "Chạy đủ số vòng lặp: **7/8**", analysis.markdown(report, "SYNTHETIC TEST FIXTURE")
            )
            self.assertEqual(
                report["sem_iterations"], dict(engine="python", runs=8, min=99, median=100, max=100)
            )

    def test_rejects_duplicates_and_reports_missing_verdicts(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / "synthetic"
            synthetic_phase(directory, sem_failure=False)
            with self.assertRaisesRegex(ValueError, "duplicate slot"):
                analysis.build_report([directory, directory])
            summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            summary["rows"] = [
                row for row in summary["rows"] if not row["trial_id"].startswith("ridge_2__s12")
            ]
            (directory / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            report = analysis.build_report([directory])
            self.assertFalse(report["complete"])

            # A strict verdict overrides the fast verdict of
            # the same trial; other trials keep the fast one.
            strict = copy.deepcopy(summary["rows"][0])
            strict.update(success=False, final_unsafe_reasons=["strict"])
            (directory / "summary_full.json").write_text(
                json.dumps(dict(rows=[strict])), encoding="utf-8"
            )
            merged = analysis.build_report([directory])
            self.assertEqual([row["trial_id"] for row in merged["failures"]], [strict["trial_id"]])
            self.assertEqual(sum(row["attempted"] for row in merged["trials"]), 14)

            table = {(row["scope"], row["method"]): row for row in report["tables"]}
            self.assertEqual(
                (table["all", "base"]["planned"], table["all", "base"]["attempted"]), (8, 7)
            )

            pooled = next(row for row in report["paired_comparisons"] if row["scope"] == "all")
            self.assertEqual(pooled["safe_pairs"], 7)


if __name__ == "__main__":
    unittest.main()
