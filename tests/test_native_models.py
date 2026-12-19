"""Synthetic analytic fixtures and real C-ABI checks, never benchmark results."""

import argparse
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from terrain_io import write_map
from native_point_cloud import generate_cloud
from terrain_compare_bridge import TerrainBridge, PutnBridge

LIBRARY = None


class NativeModels(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="native_model_test_")
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def map(self, name="map", f=lambda x, y: 0.0, rectangles=(), missing=False):
        h = [[f(i * 0.2, j * 0.2) for i in range(31)] for j in range(31)]
        if missing:
            h[15][15] = None
        path = self.root / (name + ".t25d")
        write_map(path, h, spacing=(0.2, 0.2), rectangles=rectangles)

        return path

    def test_cloud_plane_top_walls_and_nodata(self):
        path = self.map(f=lambda x, y: 0.1 * x + 0.2 * y, rectangles=[(2, 2, 3, 3)], missing=True)
        points = generate_cloud(path)
        self.assertTrue(np.isfinite(points).all())

        interior = (
            (points[:, 0] > 2) & (points[:, 0] < 2.8) & (points[:, 1] > 2) & (points[:, 1] < 2.8)
        )
        np.testing.assert_allclose(
            points[interior, 2] - 0.1 * points[interior, 0] - 0.2 * points[interior, 1], 2.0
        )

        hole = (
            (points[:, 0] > 2.8)
            & (points[:, 0] < 3.2)
            & (points[:, 1] > 2.8)
            & (points[:, 1] < 3.2)
        )
        self.assertFalse(hole.any())

        wall = (points[:, 0] == 2) & (points[:, 1] > 2) & (points[:, 1] < 2.8)
        offsets = points[wall, 2] - 0.1 * points[wall, 0] - 0.2 * points[wall, 1]
        self.assertTrue(((offsets > 0) & (offsets < 2)).any())
        np.testing.assert_array_equal(points, generate_cloud(path))

    def test_cabi_paper_objective_and_features(self):
        self.assertIsNotNone(LIBRARY, "--library required; native C ABI must be tested")
        path = self.map()
        search = [str(LIBRARY.parent), "C:/mingw64/bin"] if os.name == "nt" else []
        with TerrainBridge(LIBRARY, path, search) as terrain:
            native = PutnBridge(terrain, paper=True, points=generate_cloud(path))
            try:
                events = []
                status = native.solve(
                    [2.1, 2.1], [2.7, 2.1], 11, 1.0, True, 20, lambda *e: events.append(e)
                )
                self.assertEqual(status, 1)
                self.assertTrue(events)
                self.assertAlmostEqual(events[0][3], 0.6)

                evidence = native.path_features(events[0][1])
                self.assertTrue(all(abs(e["traversability"]) < 1e-12 for e in evidence))
                cost = sum(
                    math.dist(a["center_of_mass"], b["center_of_mass"])
                    * (
                        1
                        + 0.1 * (1 / (1 - a["traversability"]) + 1 / (1 - b["traversability"]) - 2)
                    )
                    for a, b in zip(evidence, evidence[1:])
                )

                self.assertAlmostEqual(cost, events[0][3])
                self.assertGreater(native.paper_statistics["informed_proposals"], 0)
            finally:
                native.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--library", type=Path, required=True)
    a, rest = p.parse_known_args()
    LIBRARY = a.library.resolve()
    unittest.main(argv=[sys.argv[0], *rest])
