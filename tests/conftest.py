# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

import sys
from pathlib import Path

# make the src/ layout importable without requiring the editable install to have run
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for p in (str(ROOT), str(SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)
