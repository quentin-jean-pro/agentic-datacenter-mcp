"""README numbers must be exactly what the committed results render to."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "results" / "eval.json").exists(), reason="results not built")
def test_readme_is_in_sync_with_results():
    spec = importlib.util.spec_from_file_location("r", ROOT / "scripts" / "render_readme.py")
    r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    tpl = (ROOT / "docs" / "README.template.md").read_text(encoding="utf-8")
    assert (ROOT / "README.md").read_text(encoding="utf-8") == r.render(tpl, r.context()), (
        "README.md is out of date: run `uv run python scripts/render_readme.py`"
    )
