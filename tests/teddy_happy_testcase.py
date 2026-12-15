from __future__ import annotations

import importlib
import math
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

MISSING = object()


class MonkeyPatch:
    def __init__(self) -> None:
        self._attributes: list[tuple[Any, str, Any]] = []
        self._environment: list[tuple[str, str | None]] = []

    def setitem(self, target: Any, name: str, value: Any) -> None:
        try:
            previous = target[name]
        except (KeyError, AttributeError):
            previous = MISSING
        self._attributes.append((target, name, previous))
        target[name] = value

    def setenv(self, name: str, value: str) -> None:
        self._environment.append((name, os.environ.get(name)))
        os.environ[name] = value

    def undo(self) -> None:
        for target, name, previous in reversed(self._attributes):
            if previous is MISSING:
                del target[name]
            else:
                target[name] = previous
        for name, previous in reversed(self._environment):
            if previous is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = previous


class TeddyHappyTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_path = Path(tempfile.mkdtemp(prefix="teddy-happy-test-"))
        self.addCleanup(shutil.rmtree, self.tmp_path, True)
        self.monkeypatch = MonkeyPatch()
        self.addCleanup(self.monkeypatch.undo)

    def assertApprox(
        self, actual: Any, expected: Any, rel_tol: float = 1e-6, abs_tol: float = 1e-9
    ) -> None:
        if isinstance(expected, dict):
            self.assertEqual(set(actual), set(expected))
            for key in expected:
                self.assertApprox(actual[key], expected[key], rel_tol, abs_tol)
            return
        if isinstance(expected, (list, tuple, np.ndarray)):
            np.testing.assert_allclose(actual, expected, rtol=rel_tol, atol=abs_tol)
            return
        self.assertTrue(
            math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol),
            f"{actual!r} != {expected!r} (rel_tol={rel_tol}, abs_tol={abs_tol})",
        )

    def importOrSkip(self, name: str) -> Any:
        try:
            return importlib.import_module(name)
        except ImportError as error:
            self.skipTest(f"Optional dependency {name!r} is unavailable: {error}")
