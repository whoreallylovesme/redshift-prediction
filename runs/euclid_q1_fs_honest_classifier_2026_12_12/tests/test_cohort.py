from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from source.cohort import deduplicate_sources, spatial_components, split_roles  # noqa: E402


def source_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "object_id": [30, 10, 20, 40],
            "field": ["F", "F", "F", "F"],
            "tile": [1, 1, 2, 2],
            "source": ["SDSS", "SDSS", "SDSS", "PRIMUS"],
            "source_id": ["a", "a", "b", pd.NA],
            "target": [2, 2, 1, 0],
            "separation_arcsec": [0.4, 0.1, 0.2, 0.3],
            "ra_deg": [100.0, 100.0, 101.0, 102.0],
            "dec_deg": [-50.0] * 4,
        }
    )


def stratified_frame() -> pd.DataFrame:
    rows = []
    object_id = 0
    for field_index, field in enumerate(("F", "S")):
        for target in range(3):
            for _fold in range(7):
                object_id += 1
                rows.append(
                    {
                        "object_id": object_id,
                        "field": field,
                        "tile": 1000 + object_id,
                        "source": "SDSS",
                        "source_id": f"spectrum-{object_id}",
                        "target": target,
                        "separation_arcsec": 0.1,
                        "ra_deg": 100.0 + object_id * 0.01,
                        "dec_deg": -50.0 + field_index,
                    }
                )
    return pd.DataFrame(rows)


class CohortTest(unittest.TestCase):
    def test_dedup_uses_nearest_separation_and_keeps_missing_ids_separate(self) -> None:
        result = deduplicate_sources(source_frame())
        self.assertEqual(result.object_id.tolist(), [10, 20, 40])
        self.assertEqual(result.target.tolist(), [2, 1, 0])

    def test_dedup_rejects_conflicting_classes_and_north_rows(self) -> None:
        conflict = source_frame()
        conflict.loc[0, "target"] = 1
        with self.assertRaisesRegex(ValueError, "conflicting"):
            deduplicate_sources(conflict)
        north = source_frame()
        north.loc[0, "field"] = "N"
        with self.assertRaisesRegex(ValueError, "F/S"):
            deduplicate_sources(north)

    def test_spatial_components_join_close_pairs_across_tiles(self) -> None:
        frame = source_frame().iloc[:3].copy()
        frame["ra_deg"] = [100.0, 100.0, 100.0]
        frame["dec_deg"] = [0.0, 5.0 / 3600.0, 1.0]
        components = spatial_components(frame, guard_arcsec=10.0)
        self.assertEqual(components[0], components[1])
        self.assertNotEqual(components[0], components[2])

    def test_split_has_four_disjoint_roles_with_all_field_classes(self) -> None:
        frame = stratified_frame()
        components = spatial_components(frame)
        roles = split_roles(frame, components, min_qso=2)
        self.assertEqual(set(roles), {"train", "validation", "calibration", "test"})
        self.assertEqual(sum(map(len, roles.values())), len(frame))
        for selected in roles.values():
            self.assertEqual(set(selected.target), {0, 1, 2})
            self.assertGreaterEqual(selected.target.eq(2).sum(), 2)
            for field in ("F", "S"):
                self.assertEqual(set(selected.loc[selected.field == field, "target"]), {0, 1, 2})
        for first in roles:
            for second in roles:
                if first >= second:
                    continue
                self.assertFalse(set(roles[first].object_id) & set(roles[second].object_id))
                self.assertFalse(set(roles[first].tile) & set(roles[second].tile))
                self.assertFalse(set(roles[first].component) & set(roles[second].component))

    def test_split_stops_when_qso_requirement_fails(self) -> None:
        frame = stratified_frame()
        with self.assertRaisesRegex(ValueError, "QSO"):
            split_roles(frame, np.arange(len(frame)), min_qso=3)


if __name__ == "__main__":
    unittest.main()
