"""Isolate test imports from the caller's home, media libraries and runtime paths."""

from __future__ import annotations

import atexit
import os
import tempfile
from pathlib import Path

from scripts.smoke_test import isolated_environment

_TEMP = tempfile.TemporaryDirectory(prefix="fam-tests-")
atexit.register(_TEMP.cleanup)
# Overwrite, rather than setdefault: a developer may already have live FAM_*
# settings. Bind all paths before the first app.* import, just as in the smoke test.
os.environ.pop("FAM_EXTRA_LIBRARY", None)
os.environ.update(isolated_environment(Path(_TEMP.name).resolve()))
