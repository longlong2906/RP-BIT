"""RP-BIT* local protocol: phases, methods, trial schedule and worker requests.

The method has two versions: RP-BIT* (kind rp_bit_fast, methods rpbit_fast_*) and RP-BIT*
base (kind rp_bit, methods rpbit_base_*), the same planner without the four speed-ups.

Lean by design: one JSON config, an explicit trial inventory, and request
builders that reuse the registered SEM-native and SEM-exposure request shapes.
Dev maps are the already-seen maps of data/dev_maps (kept locally); they are not held-out.
"""

from __future__ import annotations

import math
from pathlib import Path
import struct

from trial_execution import file_hash, read

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_ID = "rpbitstar_v1"
CONFIG = ROOT / "configs/rpbitstar_v1.json"

# Kaggle held-out: same protocol, 4 lanes, SEM-RRT*
# on a fixed iteration budget (recorded deviation).
KAGGLE_CONFIG = ROOT / "configs/rpbitstar_v1_kaggle.json"

# Same-time comparison on Kaggle: the locked RP-BIT* base against the C++ SEM-RRT* port, both 20 s.
FAIRTIME_CONFIG = ROOT / "configs/rpbitstar_v1_fairtime_kaggle.json"

# Self-stop comparison on Kaggle: as fairtime, with SEM-RRT*
# (C++) also stopping on convergence by the RP-BIT* rule.
SELFSTOP_CONFIG = ROOT / "configs/rpbitstar_v1_selfstop_kaggle.json"

# Refine-attribution factorial (dev preview): planner
# {SEM-RRT*, plain BIT*, RP-BIT* base} x rpRefine {off, on}.
FACTORIAL_DEV_CONFIG = ROOT / "configs/rpbitstar_v1_refine_factorial_dev.json"

# PUTN baseline (dev preview): source slope weight and the
# declared 35-degree tau slope cap, both self-stopping.
PUTN_DEV_CONFIG = ROOT / "configs/rpbitstar_v1_putn_dev.json"

# PUTN held-out on Kaggle: the dev design (both PUTN arms,
# self-stop SEM-RRT*, locked RP-BIT* base) at 10 s, fresh seeds.
PUTN_KAGGLE_CONFIG = ROOT / "configs/rpbitstar_v1_putn_kaggle.json"

NATIVE = "sem_native"

# sem_refine: a derived trial that replays the finished
# SEM-RRT* trial of the same slot with RP-BIT*'s rpRefine.
DERIVED = "sem_refine"

# putn_native: PUTN/PF-RRT* paper-first static port on
# its own objective, run by the native worker like SEM.
PUTN = "putn_native"

# RP-BIT*: the base version plus the sample window on growing
# batches, the slope shortcut, lazy refinement and the seed.
FAST = "rp_bit_fast"
FAST_DEV_CONFIG = ROOT / "configs/rpbitstar_v1_fast_dev.json"

# RP-BIT* held-out on Kaggle: the primary arm, its C1 + C2 arm, the
# locked RP-BIT* base and the self-stop SEM-RRT*, 20 s, fresh seeds.
FAST_KAGGLE_CONFIG = ROOT / "configs/rpbitstar_v1_fast_kaggle.json"
FAST_SWITCHES = ("refine", "batch_growth", "fast_validity", "lazy_refine", "seed")

# rp_lattice: baseline "lattice + rpRefine" without BIT* (src/RpLattice.cpp); variant c4
# = RP-BIT*'s seed stage alone, safe = the same search on safety-checked lattice steps.
LATTICE = "rp_lattice"
LATTICE_VARIANTS = ("c4", "safe")

# rp_ompl: baseline OMPL planners on RP-BIT*'s J (src/RpOmpl.cpp), each with the
# class that must run; with refine, rpRefine runs inside the planner's own clock.
OMPL = "rp_ompl"
OMPL_PLANNERS = {
    "bitstar": "ompl::geometric::BITstar",
    "abitstar": "ompl::geometric::ABITstar",
    "aitstar": "ompl::geometric::AITstar",
    "informed_rrtstar": "ompl::geometric::InformedRRTstar",
}
OMPL_KEYS = ("planner", "refine", "window_samples")
OMPL_UNIT = 100

KINDS = ("sem_native", "rp_bit", DERIVED, PUTN, FAST, LATTICE, OMPL)
NATIVE_KINDS = ("sem_native", PUTN)
NATIVE_OBJECTIVES = {
    "sem": "sem_length_turn_risk_paper_v2",
    "putn": "putn_com_traversability_paper_v2",
}

DECISION_RULE = "refine_attribution_v1"
FAMILIES = (
    "traversable_hill",
    "ridge_pass",
    "rolling_terrain",
    "narrow_passage",
    "mixed_obstacles",
)

SMOKE_FAMILIES = (
    "flat",
    "tilted",
    "unsafe_short_safe_detour",
    "two_corridors_slope",
    "two_corridors_clearance",
    "nodata_thin_obstacle",
    "flat_40m",
)

DEV_MANIFEST = ROOT / "data/dev_maps/manifest.json"


def load_config(path=CONFIG):
    config = read(path)
    if config.get("protocol_id") != PROTOCOL_ID:
        raise ValueError("not an RP-BIT* config")

    for name, method in config["methods"].items():
        if method.get("kind") not in KINDS or (method["kind"] == "sem_native") != (name == NATIVE):
            raise ValueError("invalid method definition: " + name)

        # SEM search engine: the Python reconstruction (default) or its bit-identical C++ port.
        if method.get("engine", "python") not in ("python", "cpp") or (
            "engine" in method and method["kind"] != "sem_native"
        ):
            raise ValueError("invalid SEM engine: " + name)

        # Optional convergence stop of the C++ SEM search or
        # of PUTN: {"relative_eps", "window_iterations"}.
        if "convergence_stop" in method:
            from sem_native_cpp import check_convergence_stop

            rule = method["convergence_stop"]
            if rule is None or (method["kind"] != PUTN and method.get("engine") != "cpp"):
                raise ValueError("convergence stop needs the C++ SEM engine: " + name)
            check_convergence_stop(rule)

        if method["kind"] == PUTN:
            cap = method.get("tau_slope_cap_deg")
            if set(method) - {"kind", "convergence_stop", "tau_slope_cap_deg"} or (
                "tau_slope_cap_deg" in method
                and (type(cap) is not float or not math.isfinite(cap) or not 0 < cap <= 90)
            ):
                raise ValueError("invalid PUTN method: " + name)

        if method["kind"] == FAST:
            # Every switch and size is registered explicitly; lazy refinement and the seed need
            # refinement. Optional "potential": only false (the ablation control, which has no
            # seed); absent means on, so the arms registered before it was added load as they did.
            sizes = [method.get("window_samples"), method.get("batch_min")]
            if (
                set(method) - {"potential"}
                != {"kind", "lambda", "window_samples", "batch_min", *FAST_SWITCHES}
                or (
                    "potential" in method
                    and (method["potential"] is not False or method.get("seed") is not False)
                )
                or type(method["lambda"]) is not float
                or not math.isfinite(method["lambda"])
                or method["lambda"] < 0
                or any(type(method[key]) is not bool for key in FAST_SWITCHES)
                or any(type(size) is not int for size in sizes)
                or sizes[0] < 0
                or sizes[1] <= 0
                or ((method["seed"] or method["lazy_refine"]) and not method["refine"])
            ):
                raise ValueError("invalid rp_bit_fast method: " + name)

        if method["kind"] == LATTICE and (
            set(method) != {"kind", "lambda", "variant"}
            or method["variant"] not in LATTICE_VARIANTS
            or type(method["lambda"]) is not float
            or not math.isfinite(method["lambda"])
            or method["lambda"] < 0
        ):
            raise ValueError("invalid lattice method: " + name)
        if method["kind"] == OMPL and (
            set(method) != {"kind", "lambda", *OMPL_KEYS}
            or method["planner"] not in tuple(OMPL_PLANNERS)
            or type(method["refine"]) is not bool
            or type(method["window_samples"]) is not int
            or method["window_samples"] < 0
            or method["window_samples"] % OMPL_UNIT
            or type(method["lambda"]) is not float
            or not math.isfinite(method["lambda"])
            or method["lambda"] < 0
        ):
            raise ValueError("invalid OMPL baseline method: " + name)

        if method["kind"] == DERIVED:
            times = method.get("refine_at_s")
            if (
                set(method) != {"kind", "source", "lambda", "refine_at_s"}
                or method["source"] != NATIVE
                or config["methods"].get(NATIVE, {}).get("kind") != "sem_native"
                or type(method["lambda"]) is not float
                or not math.isfinite(method["lambda"])
                or method["lambda"] < 0
                or type(times) is not list
                or any(type(t) is not float or not math.isfinite(t) or t <= 0 for t in times)
                or any(b <= a for a, b in zip(times, times[1:]))
            ):
                raise ValueError("invalid derived method: " + name)

    # Optional validation lanes: validation is not timed,
    # so it may use more cores than the timed collection.
    lanes = config["execution"].get("validation_cores")
    if lanes is not None and (
        type(lanes) is not list
        or not lanes
        or len(set(lanes)) != len(lanes)
        or any(type(core) is not int or core < 0 for core in lanes)
    ):
        raise ValueError("invalid validation cores")

    for name, phase in config["phases"].items():
        unknown = set(phase["methods"]) - set(config["methods"])
        if phase["maps"] not in ("smoke", "dev", "generate") or unknown:
            raise ValueError("invalid phase definition: " + name)
        if any(
            config["methods"][m]["kind"] == DERIVED
            and config["methods"][m]["source"] not in phase["methods"]
            for m in phase["methods"]
        ):
            raise ValueError("derived method without its source: " + name)

        # Optional fixed SEM-RRT* work: stop at this many
        # iterations, with a wall-clock cap instead of the budget.
        work, cap = phase.get("sem_work_iterations"), phase.get("sem_budget_cap_s")
        if (work, cap) != (None, None) and not (
            type(work) is int
            and work > 0
            and type(cap) is float
            and math.isfinite(cap)
            and cap >= phase["planning_budget_s"]
        ):
            raise ValueError("invalid SEM work budget: " + name)

    # Optional extra paired comparisons [method, baseline]
    # and the registered decision on one of them.
    analysis = config["analysis"]
    if "contrasts" in analysis:
        pairs = analysis["contrasts"]
        if (
            type(pairs) is not list
            or not pairs
            or any(
                type(p) is not list
                or len(p) != 2
                or p[0] == p[1]
                or set(p) - set(config["methods"])
                for p in pairs
            )
            or len({tuple(p) for p in pairs}) != len(pairs)
        ):
            raise ValueError("invalid analysis contrasts")

        decision = analysis.get("decision")
        if decision is not None and (
            set(decision) != {"contrast", "rule"}
            or decision["contrast"] not in pairs
            or decision["rule"] != DECISION_RULE
        ):
            raise ValueError("invalid analysis decision")
    elif "decision" in analysis:
        raise ValueError("an analysis decision needs contrasts")

    return config


def maps_for(config, phase):
    """Registered (family, map_seed) pairs of a phase, in schedule order."""
    settings = config["phases"][phase]
    families = SMOKE_FAMILIES if settings["maps"] == "smoke" else FAMILIES
    return [(family, seed) for seed in settings["map_seeds"] for family in families]


def inventory(config, phase):
    """One block per (map, planner seed); method order rotates between blocks.

    A derived method is not rotated: it replays its source's output, so it runs right after the
    source in the same block (same lane, sequential)."""

    settings = config["phases"][phase]
    methods, entries, block = settings["methods"], [], 0
    derived = [m for m in methods if config["methods"][m]["kind"] == DERIVED]
    base = [m for m in methods if m not in derived]
    for family, map_seed in maps_for(config, phase):
        map_id = f"{family}_{map_seed}"
        for planner_seed in settings["planner_seeds"]:
            offset = block % len(base)
            order = [
                name
                for m in base[offset:] + base[:offset]
                for name in [m] + [d for d in derived if config["methods"][d]["source"] == m]
            ]

            for method in order:
                entries.append(
                    dict(
                        trial_id=f"{map_id}__s{planner_seed}__{method}",
                        map_id=map_id,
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


def _native_request(backend, entry, info, budget, bridge):
    """Request of the native worker (SEM-RRT*, PUTN): the raw
    map and the shared point cloud, no planner SEM field."""
    bridge = Path(bridge).resolve()

    return dict(
        map_path=str(Path(info["map_path"]).resolve()),
        map_sha256=info["map_sha256"],
        cloud_path=str(Path(info["cloud_path"]).resolve()),
        cloud_sha256=info["cloud_sha256"],
        start=info["start"],
        goal=info["goal"],
        planner_id=f"{backend}_native_paper_v2",
        variant_id=entry["method"],
        planner_seed=entry["planner_seed"],
        planning_budget_s=budget,
        work_iterations=0,
        track="native",
        backend=backend,
        objective_type="native",
        native_objective_id=NATIVE_OBJECTIVES[backend],
        representation_config=dict(
            master_cloud_spacing_m=0.05,
            obstacle_height_m=2.0,
            sem_resolution_m=0.1,
            putn_voxel_m=0.1,
            observation_noise="none",
        ),
        cloud_phase_handshake=True,
        clearance_metrics=False,
        protocol_id="sem_putn_native_v3",
        campaign_schema_version=12,
        bridge_library=str(bridge),
        library_search_paths=[str(bridge.parent), "C:/mingw64/bin"],
    )


def request_for(entry, info, config, phase=None, field_path=None, field_metadata=None, bridge=None):
    phase = phase or entry["phase"]
    method = config["methods"][entry["method"]]
    budget = config["phases"][phase]["planning_budget_s"]

    if method["kind"] == "sem_native":
        work = config["phases"][phase].get("sem_work_iterations", 0)
        request = _native_request(
            "sem",
            entry,
            info,
            config["phases"][phase]["sem_budget_cap_s"] if work else budget,
            bridge,
        )
        request.update(work_iterations=work, algorithm_budget_policy="algorithm_clock_v1")

        if method.get("engine") == "cpp":
            from sem_native_cpp import library_beside

            library = library_beside(bridge).resolve()
            request.update(
                sem_engine="cpp", sem_library=str(library), sem_library_sha256=file_hash(library)
            )

        if "convergence_stop" in method:
            request["sem_convergence_stop"] = dict(method["convergence_stop"])
        return request

    if method["kind"] == PUTN:
        # Same native request shape, master cloud and budget as SEM-RRT*; no SEM-only clock policy.
        request = _native_request("putn", entry, info, budget, bridge)
        if "convergence_stop" in method:
            request["putn_convergence_stop"] = dict(method["convergence_stop"])
        if "tau_slope_cap_deg" in method:
            request["putn_tau_slope_cap_deg"] = method["tau_slope_cap_deg"]
        return request

    # Query, safety domain and objective shared by every planner on J.
    request = dict(
        map_path=info["map_path"],
        start=info["start"],
        goal=info["goal"],
        planning_budget_s=budget,
        collision_index=True,
        cloud_phase_handshake=True,
        variant_id=entry["method"],
        planner_seed=entry["planner_seed"],
        objective_type="surface_length_sem_exposure",
        sem_exposure={"lambda": method["lambda"], "risk_scale": 40.0},
        safe_length=dict(
            field_path=str(Path(field_path).resolve()),
            risk_cap=config["safety"]["risk_cap"],
            slope_cap_deg=config["safety"]["slope_cap_deg"],
            atlas_sampling=True,
            policy_id="safe_length_v1",
            **{
                key: field_metadata[key]
                for key in ("field_sha256", "cloud_sha256", "builder_source_sha256")
            },
        ),
    )

    if method["kind"] == DERIVED:
        trial = Path(field_path).parent
        if trial.name != entry["trial_id"]:
            raise ValueError("a derived request is built inside its own trial directory")

        source = trial.parent / f"{entry['map_id']}__s{entry['planner_seed']}__{method['source']}"
        return dict(
            request, planner_id="rp_refine_replay", rp_refine_replay=replay_spec(source, method)
        )

    if method["kind"] == LATTICE:
        # No BIT* keys: the lattice worker accepts exactly the safety, objective and query fields.
        return dict(request, planner_id=LATTICE, rp_lattice={"variant": method["variant"]})
    if method["kind"] == OMPL:
        # The planner's own settings are fixed in C++; the worker accepts exactly these fields.
        return dict(request, planner_id=OMPL, rp_ompl={key: method[key] for key in OMPL_KEYS})

    request.update(
        planner_id="bitstar",
        samples_per_batch=100,
        batch_after_first_solution=200,
        rewire_factor=1.1,
        sample_attempts=100,
        progress_interval_s=0.05,
        state_cache=True,
        scalar_cost=True,
        sampler_query_cache=True,
        exact_flat_certificate=False,
    )

    if method["kind"] == "rp_bit":
        request["rp_bit"] = {
            key: value for key, value in method.items() if key not in ("kind", "lambda")
        }

    if method["kind"] == FAST:
        request["rp_bit_fast"] = {
            key: value for key, value in method.items() if key not in ("kind", "lambda")
        }
        request["batch_after_first_solution"] = method["batch_min"]

    return request


def coordinate_bits(value):
    """IEEE-754 bit pattern of a coordinate (the C++ JSON parser is not exact on decimals)."""
    return struct.pack(">d", value).hex()


def coordinate_from_bits(bits):
    return struct.unpack(">d", bytes.fromhex(bits))[0]


def replay_spec(source, method):
    """Replay input of a derived trial: every published
    incumbent of the finished SEM-RRT* trial `source`."""
    source = Path(source)
    if read(source / "execution.json").get("status") != "COMPLETED":
        raise ValueError("replay source did not complete: " + source.name)

    worker = read(source / "worker.json")
    timings = worker["phase_timings"]
    return dict(
        source_trial_id=source.name,
        source_worker_sha256=file_hash(source / "worker.json"),
        refine_at_s=list(method["refine_at_s"]),
        source_solve_s=timings["solve_s"],
        source_preprocessing_s=timings["total_before_solve_s"],
        source_planner_status=worker["planner_status"],
        source_termination_reason=worker["termination_reason"],
        incumbents=[
            dict(
                snapshot_id=item["snapshot_id"],
                elapsed_s=item["elapsed_s"],
                path_bits=[[coordinate_bits(x), coordinate_bits(y)] for x, y in item["path_xy"]],
            )
            for item in worker.get("snapshots") or []
        ],
    )
