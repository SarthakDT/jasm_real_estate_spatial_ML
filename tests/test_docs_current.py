"""
README.md must match a fresh render from the template and the pipeline
outputs in the repository (data/analysis/). Skipped when those outputs have
not been generated.
"""

import importlib.util
import os

import pytest

from src import config, report

spec = importlib.util.spec_from_file_location("render_docs", os.path.join(config.BASE_DIR, "scripts", "render_docs.py"))
render_docs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(render_docs)

requires_outputs = pytest.mark.skipif(
    not all(os.path.isfile(p) for p in report.required_paths(config.BASE_DIR)),
    reason="pipeline outputs missing (run python main.py --all)",
)


@requires_outputs
def test_readme_matches_outputs():
    with open(render_docs.README, encoding="utf-8") as fh:
        assert fh.read() == render_docs.render(config.BASE_DIR), "run python scripts/render_docs.py"


def test_formatting():
    assert report.pp(2.26) == "+2.3 pp"
    assert report.signed(-0.04) == "+0.0"
    assert report.interval(-1.0, 2.0) == "−1.0 to +2.0"
    assert report.pvalue(0.0001) == "p < 0.001"
