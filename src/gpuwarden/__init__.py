"""gpuwarden — lifecycle control for rented RunPod GPU pods."""
from importlib.metadata import PackageNotFoundError, version

# The version is declared once, in pyproject.toml; release-please bumps it there.
try:
    __version__ = version("gpuwarden")
except PackageNotFoundError:  # run from a source tree that was never installed
    __version__ = "0.0.0+unknown"
