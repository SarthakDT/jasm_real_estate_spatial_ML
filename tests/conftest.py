"""
Shared test setup.

- Pipeline outputs go to a temporary folder (JASM_OUTPUT_ROOT), so running the
  tests never overwrites the committed figures in docs/figures/. This must be
  set before anything imports src.config.
- Tests that need the MLIT downloads are marked `requires_raw_data` and are
  skipped on a fresh clone; the unit tests run without any downloads.
"""

import os
import tempfile

os.environ.setdefault("JASM_OUTPUT_ROOT", tempfile.mkdtemp(prefix="jasm_test_outputs_"))

import pytest  # noqa: E402

from src import config  # noqa: E402

HAS_RAW_DATA = os.path.isdir(os.path.join(config.CHIKA_KOUJI_RAW_DIR, "L01-26_43_GML"))

requires_raw_data = pytest.mark.skipif(
    not HAS_RAW_DATA, reason="MLIT raw data not downloaded (run scripts/download_data.py)"
)
