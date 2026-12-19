"""Synthetic terrain maps: the five families of the experiments and the seven smoke fixtures.

No planner runs here. The independent oracle decides whether a generated map
qualifies; a failed criterion stops the generation and no seed is replaced.
"""
import math
from pathlib import Path
import random

import numpy as np

from independent_verifier import Oracle
from native_point_cloud import generate_cloud
from terrain_io import write_map
from trial_execution import atomic_json, digest, file_hash

SPACING_M = .2
GENERATOR_VERSION = "a3t_pri_pathsearch_v1"
MODEL = {"state": "xy", "robot_radius_m": .3, "safety_margin_m": .1,
         "max_slope_deg": 35., "roughness_limit_m": None,
         "local_connector": "straight_xy_lifted_to_piecewise_affine_heightfield",
         "goal": "singleton", "goal_roundoff_tolerance_m": 1e-9}
FAMILIES = ("traversable_hill", "ridge_pass", "rolling_terrain",
            "narrow_passage", "mixed_obstacles")
QUERY_IDS = ("q0", "q1", "q2", "q3")
PARAMETER_RANGES = {
    "traversable_hill": {"height_m": [2.5, 6.], "radial_slope": [.32, .44],
        "center_x": [18., 22.], "center_y": [17., 23.],
        "plane_x": [0., .04], "plane_y": [-.025, .025]},
    "ridge_pass": {"height_m": [2., 5.5], "radial_slope": [.20, .45],
        "center_x": [18., 22.], "wall_thickness_m": [.4, .9],
        "narrow_center_y": [10., 14.], "narrow_width_m": [1.2, 2.4],
        "wide_center_y": [27., 31.], "wide_width_m": [3., 6.],
        "plane_x": [0., .05], "plane_y": [-.03, .03]},
    "rolling_terrain": {"amplitude_m": [.5, 1.6], "x_scale_m": [4.5, 8.],
        "y_scale_m": [4.5, 9.], "phase_x_rad": [0., 2*math.pi],
        "phase_y_rad": [0., 2*math.pi], "plane_x": [0., .08],
        "plane_y": [-.02, .04], "obstacle_center_x": [18., 22.],
        "obstacle_center_y": [18., 22.], "obstacle_halfwidth_m": [1.5, 3.],
        "obstacle_halfheight_m": [3., 6.]},
    "narrow_passage": {"center_x": [18., 22.], "wall_thickness_m": [.35, .8],
        "narrow_center_y": [14., 18.], "narrow_width_m": [.95, 1.8],
        "wide_center_y": [28., 32.], "wide_width_m": [2.5, 5.],
        "plane_x": [-.03, .09], "plane_y": [-.03, .05],
        "amplitude_m": [.2, .7]},
    "mixed_obstacles": {"height_m": [1., 3.], "sigma_m": [5., 8.],
        "center_x": [18., 22.], "center_y": [17., 23.],
        "amplitude_m": [.2, .8], "y_scale_m": [5., 9.],
        "plane_x": [.01, .07], "plane_y": [-.025, .025],
        "obstacle_center_x": [19., 21.], "obstacle_center_y": [18., 22.],
        "obstacle_halfwidth_m": [2., 3.5], "obstacle_halfheight_m": [4., 5.5],
        "nodata_shift_x": [-.5, .5], "nodata_shift_y": [-.5, .5],
        "left_obstacle_shift_x": [-.8, .8], "right_obstacle_shift_x": [-.8, .8]},
}


def query_seed(family, map_seed, query_index):
    return 900000 + 10000*FAMILIES.index(family) + 100*map_seed + query_index


def geometry_definition(family, seed):
    """Return formula, obstacles, four fixed query constructions and parameters."""
    if family not in FAMILIES:
        raise ValueError("unsupported family")
    rng = random.Random(seed + 100000*FAMILIES.index(family))
    params = {key: rng.uniform(*bounds) for key, bounds in PARAMETER_RANGES[family].items()}
    p = params
    ax, by = p["plane_x"], p["plane_y"]
    rectangles = []
    if family == "traversable_hill":
        cx, cy, a, slope = p["center_x"], p["center_y"], p["height_m"], p["radial_slope"]
        radius = a/slope
        params["radius_m"] = radius
        fn = lambda x, y: ax*x + by*y + max(0., a-slope*math.hypot(x-cx, y-cy))
        levels = [max(5., cy-.65*radius), cy, min(35., cy+.65*radius), 35.]
    elif family in ("ridge_pass", "narrow_passage"):
        cx, thickness = p["center_x"], p["wall_thickness_m"]
        centers = [p["narrow_center_y"], p["wide_center_y"]]
        widths = [p["narrow_width_m"], p["wide_width_m"]]
        gaps = [(c-w/2, c+w/2) for c, w in zip(centers, widths)]
        rectangles = [(cx-thickness/2, 0., cx+thickness/2, gaps[0][0]),
                      (cx-thickness/2, gaps[0][1], cx+thickness/2, gaps[1][0]),
                      (cx-thickness/2, gaps[1][1], cx+thickness/2, 40.)]
        params["gaps_y"] = gaps
        params["centerline_clearance_widths_m"] = [w-.8 for w in widths]
        if family == "ridge_pass":
            fn = lambda x, y: ax*x + by*y + max(0., p["height_m"]-p["radial_slope"]*abs(x-cx))
            levels = [19., 23., *centers]
        else:
            fn = lambda x, y: ax*x + by*y + p["amplitude_m"]*math.sin(x/5.)*math.cos(y/7.)
            params["x_scale_m"], params["y_scale_m"] = 5., 7.
            levels = [22., 24., *centers]
    elif family == "rolling_terrain":
        fn = lambda x, y: ax*x + by*y + p["amplitude_m"]*math.sin(x/p["x_scale_m"]+p["phase_x_rad"])*math.cos(y/p["y_scale_m"]+p["phase_y_rad"])
        cx, cy = p["obstacle_center_x"], p["obstacle_center_y"]
        hw, hh = p["obstacle_halfwidth_m"], p["obstacle_halfheight_m"]
        rectangles = [(cx-hw, cy-hh, cx+hw, cy+hh)]
        levels = [cy, cy-1., 7., 33.]
    else:
        sx, sy = p["nodata_shift_x"], p["nodata_shift_y"]
        nodata = [10.5+sx, 17.5+sy, 12.+sx, 20.5+sy]
        params["nodata_node_rectangle"] = nodata
        def fn(x, y):
            if nodata[0] <= x <= nodata[2] and nodata[1] <= y <= nodata[3]:
                return None
            return (ax*x + by*y + p["amplitude_m"]*math.sin(y/p["y_scale_m"]) +
                    p["height_m"]*math.exp(-.5*((x-p["center_x"])**2+(y-p["center_y"])**2)/p["sigma_m"]**2))
        cx, cy = p["obstacle_center_x"], p["obstacle_center_y"]
        hw, hh = p["obstacle_halfwidth_m"], p["obstacle_halfheight_m"]
        left, right = p["left_obstacle_shift_x"], p["right_obstacle_shift_x"]
        rectangles = [(cx-hw, cy-hh, cx+hw, cy+hh),
                      (9.+left, 27., 12.+left, 34.), (28.+right, 6., 31.+right, 12.)]
        levels = [19., 21., 5., 36.]
    definitions = []
    for index, level in enumerate(levels):
        qseed = query_seed(family, seed, index)
        qrng = random.Random(qseed)
        # Endpoints are generated solely from a separate, predeclared query RNG.
        y = level + qrng.uniform(-.02 if index >= 2 else -.2, .02 if index >= 2 else .2)
        start, goal = [qrng.uniform(3.5, 4.5), y], [qrng.uniform(35.5, 36.5), y]
        if family == "traversable_hill":
            candidates = [[start, [cx-2., cross], [cx+2., cross], goal]
                          for cross in (max(3., cy-radius-1.), min(37., cy+radius+1.))]
            label = "valid_direct_terrain_crossing" if index < 3 else "valid_direct_control"
        elif family in ("ridge_pass", "narrow_passage"):
            xl, xr = cx-thickness/2-1.2, cx+thickness/2+1.2
            if index < 2:
                candidates = [[start, [xl, cross], [xr, cross], goal] for cross in centers]
                label = "blocked_direct_two_pass_routes"
            else:
                cross = centers[index-2]
                candidates = [[start, [8., y+.75], [xl, cross], [xr, cross], goal]]
                label = "valid_direct_narrow_pass_control" if index == 2 else "valid_direct_wide_pass_control"
        elif family == "rolling_terrain":
            if index < 2:
                candidates = [[start, [cx-hw-1.2, cross], [cx+hw+1.2, cross], goal]
                              for cross in (cy-hh-1.2, cy+hh+1.2)]
                label = "blocked_direct_competing_routes"
            else:
                candidates = [[start, [20., y+.75], goal]]
                label = "valid_direct_rolling_control"
        else:
            if index < 2:
                candidates = [[start, [14., 8.], [26., 8.], [26., 15.], goal],
                              [start, [6., 35.5], [34., 35.5], goal]]
                label = "blocked_direct_mixed_routes"
            else:
                candidates = [[start, [20., y+(-.75 if index == 2 else .75)], goal]]
                label = "valid_direct_mixed_control"
        definitions.append({"query_id": QUERY_IDS[index], "query_seed": qseed,
                            "start": start, "goal": goal, "paths": candidates,
                            "geometry_label": label})
    return fn, rectangles, definitions, params


def qualify_queries(oracle, definitions, map_hash, model):
    """Witness paths and the straight edge of each query, checked by the oracle; the witnesses never reach a planner."""
    queries = []
    for definition in definitions:
        start, goal = definition["start"], definition["goal"]
        witnesses = []
        for index, xy in enumerate(definition["paths"]):
            validation = oracle.validate_path(xy, start, goal, clearance_metrics=False)
            if not validation["valid"]:
                raise ValueError(f"witness criterion failed: {definition['query_id']}/w{index}: {validation}")
            witnesses.append({"witness_id": f"w{index}", "path_xy": xy,
                              "sha256": digest(xy), "validation": validation})
        direct = oracle.validate_path([start, goal], start, goal, clearance_metrics=False)
        if direct["valid"] != definition["geometry_label"].startswith("valid_direct"):
            raise ValueError(f"direct-edge geometry criterion failed: {definition['query_id']}")
        best = min(witnesses, key=lambda witness: witness["validation"]["cost_terrain_m"])
        query = {key: definition[key] for key in ("query_id", "query_seed", "start", "goal", "geometry_label")}
        query.update({"feasibility": "feasible_witness_validated", "witnesses": witnesses,
            "direct_edge_validation": direct,
            "query_hash": digest({"start": start, "goal": goal, "map_hash": map_hash, "model": model}),
            "reference": {"reference_type": "WITNESS_UPPER_BOUND",
                "cost_terrain_m": best["validation"]["cost_terrain_m"],
                "path_xy": best["path_xy"], "path_sha256": best["sha256"],
                "map_sha256": map_hash, "witness_id": best["witness_id"],
                "validation": best["validation"],
                "provenance": "minimum of predeclared geometric witness polylines validated by independent Oracle before planners; feasible upper bound, not optimum; never provided as incumbent"}})
        queries.append(query)
    return queries


def fixture_geometry(family):
    """Deterministic geometric fixtures; witnesses never seed a planner."""
    start, goal = [2., 10.], [18., 10.]
    rectangles = []
    label = "valid_direct_control"
    if family == "flat":
        height = lambda x, y: 2.
        paths = [[start, goal]]
    elif family == "tilted":
        height = lambda x, y: .24*x + .10*y + 2.
        paths = [[start, goal]]
    elif family == "unsafe_short_safe_detour":
        height = lambda x, y: max(0., 3.-1.2*math.hypot(x-10., y-10.))
        paths = [[start, [6., 5.], [14., 5.], goal]]
        label = "blocked_direct_excessive_slope_safe_detour"
    elif family == "two_corridors_slope":
        start, goal = [2., 9.], [18., 9.]
        height = lambda x, y: max(0., 1.5-.5*abs(y-6.))
        rectangles = [(8., 7., 12., 12.)]
        paths = [[start, [6.5, 6.], [13.5, 6.], goal],
                 [start, [6.5, 14.], [13.5, 14.], goal]]
        label = "blocked_direct_short_sloped_long_flat_corridors"
    elif family == "two_corridors_clearance":
        start, goal = [2., 8.], [18., 8.]
        height = lambda x, y: 0.
        rectangles = [(9.8, 0., 10.2, 7.4), (9.8, 8.6, 10.2, 12.),
                      (9.8, 16., 10.2, 20.)]
        paths = [[start, goal], [start, [8., 14.2], [12., 14.2], goal]]
        label = "valid_direct_narrow_short_wide_long_corridors"
    elif family == "nodata_thin_obstacle":
        height = lambda x, y: None if 9. <= x <= 10. and 7. <= y <= 13. else 0.
        rectangles = [(12., 6., 12.05, 14.)]
        paths = [[start, [7., 4.], [15., 4.], goal]]
        label = "blocked_direct_nodata_and_thin_obstacle"
    else:
        raise ValueError("unsupported smoke fixture: " + family)
    return height, rectangles, start, goal, paths, label


def prepare_map(directory, map_id, family, seed, *, smoke):
    """Write the map, its metadata and its point cloud below `directory`/inputs; return the paths, hashes and query."""
    if smoke:
        extent = 40. if family == "flat_40m" else 20.
        if family == "flat_40m":
            height, rectangles, start, goal = (lambda x, y: 0.), [], [2., 20.], [38., 20.]
            label = "flat_full_scale_control"
        else:
            height, rectangles, start, goal, _, label = fixture_geometry(family)
        parameters, definition = dict(geometry_label=label), None
    else:
        height, rectangles, definitions, parameters = geometry_definition(family, seed)
        definition = definitions[0]
        extent, start, goal = 40., definition["start"], definition["goal"]
    n = round(extent / SPACING_M) + 1
    path = Path(directory) / "inputs" / (map_id + ".t25d")
    metadata = write_map(path, [[height(i*SPACING_M, j*SPACING_M) for i in range(n)] for j in range(n)],
        spacing=(SPACING_M, SPACING_M), rectangles=rectangles,
        metadata=dict(map_id=map_id, family=family, generator_seed=seed,
            generator_version=GENERATOR_VERSION, parameters=parameters,
            purpose="registered_synthetic_terrain_for_real_planning_not_measured_sensor_data"))
    if definition is not None:
        metadata["queries"] = qualify_queries(Oracle(path), [definition], file_hash(path), MODEL)
        atomic_json(path.with_suffix(".json"), metadata)
    cloud = path.with_suffix(".cloud.npy")
    np.save(cloud, generate_cloud(path), allow_pickle=False)
    return dict(map_id=map_id, family=family, map_seed=seed, map_path=str(path),
        map_sha256=file_hash(path), metadata_sha256=file_hash(path.with_suffix(".json")),
        cloud_path=str(cloud), cloud_sha256=file_hash(cloud), bounds=[0., 0., extent, extent],
        start=list(start), goal=list(goal), query_id="q0",
        query_hash=metadata.get("queries", [{}])[0].get("query_hash"))
