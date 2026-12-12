from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from source.audit_cohort import cross_role_close_pairs, role_columns  # noqa: E402


class AuditTest(unittest.TestCase):
    def test_cross_role_close_pairs_detects_only_role_boundary(self) -> None:
        frame = pd.DataFrame(
            {
                "object_id": [1, 2, 3],
                "ra_deg": [100.0, 100.0 + 5.0 / 3600.0, 110.0],
                "dec_deg": [0.0, 0.0, 0.0],
                "role": ["train", "test", "test"],
            }
        )
        self.assertEqual(cross_role_close_pairs(frame, guard_arcsec=10.0), 1)
        frame.loc[1, "role"] = "train"
        self.assertEqual(cross_role_close_pairs(frame, guard_arcsec=10.0), 0)

    def test_pretraining_audit_does_not_request_test_target(self) -> None:
        self.assertNotIn("target", role_columns("test", include_test_labels=False))
        self.assertIn("target", role_columns("validation", include_test_labels=False))
        self.assertIn("target", role_columns("test", include_test_labels=True))


if __name__ == "__main__":
    unittest.main()
