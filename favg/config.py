"""Central configuration: repo paths, conda-env resolution, tunable constants."""

import os
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent

# Tunables that used to be magic numbers scattered across the code.
DEPTH_CALIB_MAX_DEPTH_M = 1.0        # calibrate: ignore GT depth beyond this
IMPORTANCE_PER_PAIR = 200.0          # assemble_pkl: importance = num_pairs * this
LINEAR_MIN_LUFS = -70.0              # loudness linearization floor


def resolve_envs_root():
    """Best-effort location of the conda envs directory.

    Order: $ENVS_ROOT override, first entry of $CONDA_ENVS_DIRS, the envs dir of
    the active conda install ($CONDA_PREFIX), then a /home/envs fallback.
    """
    override = os.environ.get("ENVS_ROOT")
    if override:
        return Path(override)
    envs_dirs = os.environ.get("CONDA_ENVS_DIRS", "")
    first = next((p for p in envs_dirs.split(os.pathsep) if p.strip()), "")
    if first:
        return Path(first)
    prefix = os.environ.get("CONDA_PREFIX")
    if prefix:
        p = Path(prefix)
        # Running inside a named env (.../envs/<name>) -> envs root is the parent.
        if p.parent.name == "envs":
            return p.parent
        # Otherwise treat the prefix as the base install (.../<conda>/envs).
        if (p / "envs").is_dir():
            return p / "envs"
    return Path("/home/envs")
