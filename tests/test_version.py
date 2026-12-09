"""The version lives in pyproject.toml only; gpuwarden.__version__ must follow it."""
import re
from pathlib import Path

import gpuwarden


def test_version_matches_pyproject():
    # regex, not tomllib: Python 3.10 is supported and has no tomllib
    text = (Path(__file__).parent.parent / "pyproject.toml").read_text()
    declared = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M).group(1)
    assert gpuwarden.__version__ == declared


def test_version_is_not_hardcoded():
    # a module-level literal would be a second copy that every release has to keep in sync
    source = Path(gpuwarden.__file__).read_text()
    assert not re.search(r'^__version__\s*=\s*["\']', source, re.M)
