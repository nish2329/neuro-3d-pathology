"""README results block must equal what scripts/summarize_results.py generates.

Uses the saved results files (not synthetic); skipped if results are absent.
"""

import importlib.util

import pytest

from neuro3d.utils import load_config, repo_path


def test_readme_matches_results():
    if not repo_path("results", "part1", "brain_totals.csv").exists():
        pytest.skip("results not present")
    spec = importlib.util.spec_from_file_location(
        "summarize", repo_path("scripts", "summarize_results.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _, md = mod.build(load_config())
    text = repo_path("README.md").read_text()
    block = text[text.index(mod.START) + len(mod.START):text.index(mod.END)].strip()
    assert block == md.strip(), "README results are stale: run summarize_results.py --write-readme"
