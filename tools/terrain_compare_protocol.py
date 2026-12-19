"""Map model, file hashes and worker requests shared by the terrain comparison tools."""
import copy
import hashlib
from pathlib import Path

from experiment_common import digest
from a3_traversability_protocol import DEFAULT_TRAVERSABILITY

ROOT = Path(__file__).resolve().parents[1]
MODEL = {"state": "xy", "robot_radius_m": .3, "safety_margin_m": .1,
         "max_slope_deg": 35., "roughness_limit_m": None,
         "local_connector": "straight_xy_lifted_to_piecewise_affine_heightfield",
         "goal": "singleton", "goal_roundoff_tolerance_m": 1e-9}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""): h.update(block)
    return h.hexdigest()


def source_identity(root=ROOT):
    files = []
    for directory in ("src", "include", "apps", "tools", "tests", "cmake", "configs", "patches", "external"):
        for p in sorted((root/directory).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                files.append([p.relative_to(root).as_posix(), sha256(p)])
    for p in sorted(root.glob("requirements-terrain-compare*")):
        files.append([p.name, sha256(p)])
    files.append(["CMakeLists.txt", sha256(root/"CMakeLists.txt")])
    return {"source_sha256": digest(files), "source_files": files}


def request_for(backend, track, q, map_path, seed, budget):
    request = dict(map_path=str(map_path.resolve()), planner_seed=seed, start=q["start"], goal=q["goal"],
        planning_budget_s=budget, track=track, backend=backend, cloud_phase_handshake=True,
        objective_type="surface_length_traversability", traversability=copy.deepcopy(DEFAULT_TRAVERSABILITY),
        samples_per_batch=200, rewire_factor=1.1, sample_attempts=100, progress_interval_s=.05,
        collision_index=True, state_cache=True, scalar_cost=True,
        traversability_build_policy="skip_dominated", sampler_query_cache=backend=="a3",
        exact_flat_certificate=backend=="a3", batch_after_first_solution=0)
    request["planner_id"] = {"a3": "bitstar_a3", "sem": "sem_rrtstar_common_t_v1"}[backend]
    request["variant_id"] = f"{backend}_static_{track}_v1"
    if backend == "sem": request.update(sem_range_m=1., sem_neighbor_radius_m=3.)
    return request
