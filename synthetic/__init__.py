"""Synthetic benchmarks of the JaSpec-LID paper: data, training and evaluation.

Importing this package puts ``third_party/dgm_geometry`` on ``sys.path``, so
that the MIT-licensed modules copied from that project (``data.*`` and
``models.*``) can be imported.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DGM_GEOMETRY = REPO_ROOT / "third_party" / "dgm_geometry"
if str(DGM_GEOMETRY) not in sys.path:
    sys.path.insert(0, str(DGM_GEOMETRY))
