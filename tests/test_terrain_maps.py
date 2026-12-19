"""Map families and smoke fixtures; correctness only, no held-out map is generated here."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from independent_verifier import Oracle
from rp_bit_protocol import FAMILIES as PROTOCOL_FAMILIES, SMOKE_FAMILIES
from terrain_io import write_map
from terrain_maps import (
    FAMILIES,
    PARAMETER_RANGES,
    fixture_geometry,
    geometry_definition,
    prepare_map,
    qualify_queries,
    query_seed,
)


class TerrainMapTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="terrain_maps_fixture_")
        self.path = Path(self.temporary.name) / "fixture.t25d"

    def tearDown(self):
        self.temporary.cleanup()

    def test_development_geometry_witnesses_and_query_determinism(self):
        # 301 is a test seed, never one of the held-out map seeds.
        model = {"fixture": "synthetic_not_experimental_results"}
        for family in FAMILIES:
            fn, rectangles, definitions, params = geometry_definition(family, 301)
            _, _, repeated, params_again = geometry_definition(family, 301)
            self.assertEqual(definitions, repeated)
            self.assertEqual(params, params_again)

            for key, bounds in PARAMETER_RANGES[family].items():
                self.assertLessEqual(bounds[0], params[key])
                self.assertLessEqual(params[key], bounds[1])

            # A coarser synthetic fixture exercises construction/qualification.
            meta = write_map(
                self.path,
                [[fn(x * 0.5, y * 0.5) for x in range(81)] for y in range(81)],
                spacing=(0.5, 0.5),
                rectangles=rectangles,
            )
            queries = qualify_queries(Oracle(self.path), definitions, meta["data_sha256"], model)
            self.assertEqual(len(queries), 4)
            self.assertTrue(
                all(
                    query["reference"]["reference_type"] == "WITNESS_UPPER_BOUND"
                    for query in queries
                )
            )
            self.assertTrue(all(query["reference"]["validation"]["valid"] for query in queries))

        self.assertEqual(FAMILIES, PROTOCOL_FAMILIES)
        self.assertEqual(
            len(
                {
                    query_seed(family, seed, index)
                    for family in FAMILIES
                    for seed in range(1001, 1009)
                    for index in range(4)
                }
            ),
            160,
        )

    def test_qualification_rejects_invalid_witness_without_reselection(self):
        write_map(self.path, [[0.0] * 11 for _ in range(11)], rectangles=[(4.0, 0.0, 6.0, 10.0)])
        definition = {
            "query_id": "q0",
            "query_seed": 1,
            "start": [1.0, 5.0],
            "goal": [9.0, 5.0],
            "paths": [[[1.0, 5.0], [9.0, 5.0]]],
            "geometry_label": "blocked_direct",
        }

        with self.assertRaisesRegex(ValueError, "witness criterion failed"):
            qualify_queries(Oracle(self.path), [definition], "fixture_hash", {})

    def test_smoke_fixtures_are_solvable_and_prepared_with_matching_hashes(self):
        for family in SMOKE_FAMILIES:
            if family == "flat_40m":
                continue

            with self.subTest(family=family):
                height, rectangles, start, goal, paths, label = fixture_geometry(family)
                write_map(
                    self.path,
                    [[height(i * 0.2, j * 0.2) for i in range(101)] for j in range(101)],
                    spacing=(0.2, 0.2),
                    rectangles=rectangles,
                )
                oracle = Oracle(self.path)
                for path in paths:
                    self.assertTrue(oracle.validate_path(path, start, goal)["valid"], path)
                self.assertEqual(oracle.valid_edge(start, goal), label.startswith("valid_direct"))

        with self.assertRaisesRegex(ValueError, "unsupported smoke fixture"):
            fixture_geometry("elsewhere")

        info = prepare_map(self.temporary.name, "tilted_101", "tilted", 101, smoke=True)
        for key in ("map", "cloud"):
            self.assertEqual(
                hashlib.sha256(Path(info[key + "_path"]).read_bytes()).hexdigest(),
                info[key + "_sha256"],
            )

        self.assertEqual(
            (info["bounds"], info["start"], info["goal"]),
            ([0.0, 0.0, 20.0, 20.0], [2.0, 10.0], [18.0, 10.0]),
        )
        self.assertEqual(
            json.loads(Path(info["map_path"]).with_suffix(".json").read_text())["family"], "tilted"
        )

        points = np.load(info["cloud_path"])
        np.testing.assert_allclose(
            points[:, 2], 0.24 * points[:, 0] + 0.10 * points[:, 1] + 2.0, atol=1e-9
        )


if __name__ == "__main__":
    unittest.main()
